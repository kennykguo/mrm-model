# advance independent plant worlds through the sensors, controller, thermal model and metrics.
# start with `_world_loop` for the event order.
# `_world_block` prepares one world's views and tables.
# `get_run_block` returns the compiled runner and distributes worlds across a thread pool.
# fn = get_run_block(P, S)                                      # compiled once per argument types (disk cache)
# done = np.zeros(B, np.int64)
# fn(step_fn, fast_fn, P, S, k0, n_ticks, mode, resume, done)   # the worlds run in parallel on a thread pool
# one call advances each world from k0 by up to n_ticks plant ticks.
# each tick lasts P.dt seconds.
# P (`KParams`) holds fixed parameters.
# S (`KState`) holds changing state.
# both are namedtuples of arrays built by `mrm.plant.plant.Plant`.
# field meanings, units, shapes and writers are in mrm/sim/state_spec.py and the generated tables in docs/VARIABLES.md.
# the scalar state uses named rows in S.ring_float, S.ring_int, S.ring_int8, S.ring_bool, S.world_int, S.world_float and S.line_float.
# for example, S.ring_float[b, RF_T_RING, n] is ring n's temperature (K) in world b.
# the prefixes RF, RI, R8, RB, WI, WF and LF identify these seven blocks in the same order.
# step_fn and fast_fn use the compiled-controller ABI in mrm.control.api - `step(p_i64, p_f64, s_i64, s_f64, obs_i64, act_i64)`.
# their first-class function type lets one cached kernel serve every controller.
# `null_step` supplies an inactive controller or fast kernel.
# mode selects the controller path -
# MODE_OPEN (0) releases sensors at controller edges and issues no commands.
# MODE_COMPILED (1) runs the controller inside the kernel at each edge.
# MODE_PYTHON (2) stops after packing an edge observation.
# the caller runs the Python controller, writes S.act and calls again with resume = 1 to queue the command and continue.
# done[b] receives the ticks advanced by world b.
# all delays use integer ticks.
# each plant module owns its DAC, ADC, sensor or readback delay.
# this kernel owns the controller command pipeline.
# the fixed policy advances one tick per step.
# the auto policy can advance h = 1, 2, 4, ...
# ticks when the guards in `_auto_substep_a` allow it.
# the event order beside `_world_loop` then spans [k, k + h).
# cached index constants define array layouts.
# fidelity switches remain explicit parameters in P.
# the table-based thermal and self-heating paths preserve the reference arithmetic and its order.
# `swing_capacitance_row` uses a cumulative charge table and agrees with the electrical model to 1e-12 relative.
# the reference engine uses that same function for bit parity.
# see tests/verification/test_kernel_parity.py for reference-engine parity checks.
# see docs/ENGINE.md, section 7 "Internals", for the array views, tables and numba runtime rules used here.
from __future__ import annotations

import math
from collections import namedtuple

import numba as nb
import numpy as np
from numba import njit, types

from mrm.control.api import FO_HEADER, FO_N, FO_TICK
from mrm.core import rng
from mrm.core.timing import edge_jitter
from mrm.plant import electrical, optics, phase
from mrm.plant.datapath import (physics_monitor_bit_window_for_world, physics_receiver_bit_error_probability, io_release_error_counts_for_world, physics_accumulate_errors_from_ber_for_world,
                                physics_transmit_pattern_for_world)
from mrm.plant.io import (AM_DST, AM_MAX, AM_MIN, AM_OFFSET, AM_PER_RING, AM_SIZE, DST_BIAS, DST_HEATER, io_latch_actuator_registers,
                          validation_clip_actuator_codes, packing_released_observation, io_release_due_command_vector, io_enqueue_command_vector)
from mrm.plant.laser import physics_emit_laser_lines_for_world
from mrm.plant.selfheat import STATUS_BOUND, STATUS_CONVERGED, STATUS_MAX_ITER, STATUS_NAN_GAIN, validation_require_converged_temperature
from mrm.plant.sensing import (ADC_REF_MONITOR_PD, FAULT_DAC_GLITCH, SAMPLE_CODE_MASK, SAMPLE_DROPPED,
                               SAMPLE_FLAG_SHIFT, PR_BG, PR_RESP, PW_DARK_EA, PW_DARK_I0, PW_DARK_T0, PW_GAIN_SCALE,
                               physics_photodiode_dark_current, packing_ring_fault_flags, physics_monitor_level_statistics_row, io_release_monitor_row,
                               physics_monitor_tick_row, io_release_heater_readback_row, physics_heater_readback_tick_row, io_release_temperature_row,
                               physics_temperature_sensor_tick_row)
from mrm.plant.thermal import LAG_EXOGENOUS, LAG_OPT_CROSS_RING, LAG_OPT_SELF
from mrm.scenarios import generators
from mrm.sim import state_spec
from mrm.sim.metrics import (AI_WIN_TICKS, MPI_BER_WIN, TR, metrics_tick_row, record_tick_row)
from mrm.units import C0

__all__ = ["KParams", "KState", "STEP_SIG", "STEP_FT", "null_step", "get_run_block", "release_row", "truth_row",
           "eng_pabs", "eng_commit", "extend_selfheat_rows", "swing_capacitance_row",
           "cumulative_capacitance",
           "MODE_OPEN", "MODE_COMPILED", "MODE_PYTHON", "POLICY_FIXED", "POLICY_AUTO",
           "RF", "RI", "R8", "RB", "WI", "WF", "LF", "NRF", "NRI", "NR8", "NRB", "NWI", "NWF", "NLF"]

# constants
MODE_OPEN = 0            # open loop - sensors release at the edges, nothing is commanded
MODE_COMPILED = 1        # the compiled controller steps inside the kernel
MODE_PYTHON = 2          # the kernel stops at each controller edge for a Python controller
POLICY_FIXED = 0         # substep policy - every step is one tick
POLICY_AUTO = 1          # substep policy - a step may span a power of two ticks (_auto_substep_a)
_TWO_PI = 2.0 * math.pi
_INF = math.inf

# unsigned indices avoid numba's negative-index wraparound checks.
# use this cast only when construction guarantees a nonnegative offset, as in mrm.plant.optics._as_unsigned_array_index.
_as_unsigned_array_index = np.uint64

# the per-lag thermal coefficients of one substep length, packed per lag (_pack_lag_coefs) - coef[4 m + _COEF_*].
_COEF_STRIDE = 4         # values per lag
_COEF_A = 0              # a - lag decay factor exp(-h / tau) over the step (1)
_COEF_C0 = 1             # c0 - input gain of the source power at the start of the step (K/W)
_COEF_C1 = 2             # c1 - input gain of the source power at the end of the step (K/W)
_COEF_W = 3              # w = src_scale (c0 + c1) - gain of a power held over the step (K/W)

# index tables of the lag passes, packed side by side so that a lag pass reads the indices of one lag with one load.
# pairs (lag, source) - the live exogenous lags (source index), the cross-ring lags (source ring) and the heater-split table (source index, or -1 for the ring's own heater).
# triples (lag, observer, source ring) - the optical lags.
_PAIR_STRIDE = 2         # values per pair
_PAIR_LAG = 0            # the lag index m
_PAIR_SRC = 1            # the source of lag m (source index, source ring, or -1)
_TRIPLE_STRIDE = 3       # values per optical-lag triple
_TRIPLE_LAG = 0          # the lag index m
_TRIPLE_OBS = 1          # the observer that lag m feeds
_TRIPLE_RING = 2         # the ring whose absorbed power drives lag m
# the source powers side by side (_pack_source_inputs) - uu[2 s + _UU_*].
_UU_STRIDE = 2           # values per source
_UU_START = 0            # power of source s at the start of the step (W)
_UU_END = 1              # power of source s at the end of the step (W)

# rows of S.junction (B, 3, N, 2) - junction values of each ring at each NRZ level (written by phase.ring_optics_*).
_JUNCTION_SHIFT = 0      # resonance shift of the junction (m)
_JUNCTION_C = 1          # junction capacitance (F)
_JUNCTION_RS = 2         # series resistance (ohm)

# columns of P.rec_i (R, 5), one row per record (mrm.sim.metrics.RecordSet).
_REC_FIELD = 0           # truth row the record reads (TR_*)
_REC_DECIMATION = 1      # ticks per recorded sample
_REC_SAMPLES = 4         # samples the record holds

# state blocks
# mrm/sim/state_spec.py defines each row's meaning, unit, writer and inputs.
# docs/VARIABLES.md and docs/variables/ are generated from it.
# change row names or order there, then run tools/clear_numba_cache.py for the new layout.
# each block below maps its row names to indices.
_RF_NAMES = state_spec.RF.names
RF = state_spec.RF.index          # per-ring floats S.ring_float (B, NRF, N)
_RI_NAMES = state_spec.RI.names
RI = state_spec.RI.index          # per-ring int64 S.ring_int (B, NRI, N)
_R8_NAMES = state_spec.R8.names
R8 = state_spec.R8.index          # per-ring int8 flags S.ring_int8 (B, NR8, N)
_RB_NAMES = state_spec.RB.names
RB = state_spec.RB.index          # per-ring booleans S.ring_bool (B, NRB, N)
_WI_NAMES = state_spec.WI.names
WI = state_spec.WI.index          # per-world int64 S.world_int (B, NWI)
_WF_NAMES = state_spec.WF.names
WF = state_spec.WF.index          # per-world floats S.world_float (B, NWF)
_LF_NAMES = state_spec.LF.names
LF = state_spec.LF.index          # per-line floats S.line_float (B, NLF, L)

# Numba compiles row indices as integer constants. Look up each field by its registry name.
NRF = len(RF)
RF_BI_YS = RF["bi_ys"]
RF_BI_YO = RF["bi_yo"]
RF_BI_HOLD = RF["bi_hold"]
RF_BI_VT = RF["bi_vt"]
RF_BI_VAVG = RF["bi_vavg"]
RF_BI_VEND = RF["bi_vend"]
RF_HE_YS = RF["he_ys"]
RF_HE_YO = RF["he_yo"]
RF_HE_UT = RF["he_ut"]
RF_HE_UAVG = RF["he_uavg"]
RF_HE_P = RF["he_p"]
RF_HE_V = RF["he_v"]
RF_HE_I = RF["he_i"]
RF_HE_R = RF["he_r"]
RF_HE_TPRE = RF["he_tpre"]
RF_HE_G = RF["he_g"]
RF_P_PREV = RF["p_prev"]
RF_T_BRANCH = RF["t_branch"]
RF_T_RING = RF["t_ring"]
RF_T_HEATER = RF["t_heater"]
RF_P_NEW = RF["p_new"]
RF_T_NEW = RF["t_new"]
RF_PMAX = RF["pmax"]
RF_D2P = RF["d2p"]
RF_DPDT = RF["dpdt"]
RF_V_LO = RF["v_lo"]
RF_V_HI = RF["v_hi"]
RF_CJ = RF["cj"]
RF_RS = RF["rs"]
RF_PJ = RF["pj"]
RF_PD = RF["pd"]
RF_RHO = RF["rho"]
RF_DENS = RF["dens"]
RF_TD = RF["td"]
RF_SWING = RF["swing"]
RF_EN = RF["en"]
RF_BOFF = RF["boff"]
RF_BIAS_V = RF["bias_v"]
RF_GLITCH = RF["glitch"]
RF_P_PD = RF["p_pd"]
RF_P_BG = RF["p_bg"]
RF_T_PD = RF["t_pd"]
RF_OMA = RF["oma"]
RF_DP_LAM = RF["dp_lam"]
RF_MU1 = RF["mu1"]
RF_MU0 = RF["mu0"]
RF_SIG1 = RF["sig1"]
RF_SIG0 = RF["sig0"]
RF_ORACLE = RF["oracle"]
RF_ORACLE_UNR = RF["oracle_unr"]
RF_DET = RF["det"]
RF_BER = RF["ber"]
RF_BITS = RF["bits"]
RF_P_ABS = RF["p_abs"]
RF_SWING_V = RF["swing_v"]
RF_PPD_PREV = RF["ppd_prev"]
RF_TPD_PREV = RF["tpd_prev"]
RF_LAMRES_PREV = RF["lamres_prev"]
RF_PABS_PREV = RF["pabs_prev"]
RF_T_SENS_PREV = RF["t_sens_prev"]
RF_PBG_PREV = RF["pbg_prev"]
RF_BI_VT0 = RF["bi_vt0"]
RF_I_DARK = RF["i_dark"]
RF_T_ADC = RF["t_adc"]

NRI = len(RI)
RI_BI_REG = RI["bi_reg"]
RI_BI_PEND = RI["bi_pend"]
RI_BI_LAST = RI["bi_last"]
RI_BI_CODE = RI["bi_code"]
RI_BI_CMD = RI["bi_cmd"]
RI_BI_EFF = RI["bi_eff"]
RI_HE_REG = RI["he_reg"]
RI_HE_PEND = RI["he_pend"]
RI_HE_LAST = RI["he_last"]
RI_HE_CODE = RI["he_code"]
RI_HE_CMD = RI["he_cmd"]
RI_HE_ADD = RI["he_add"]
RI_HE_EFF = RI["he_eff"]
RI_N_ITER = RI["n_iter"]
RI_DP_BITPOS = RI["dp_bitpos"]
RI_DP_ONES = RI["dp_ones"]
RI_DP_BITS = RI["dp_bits"]
RI_DP_N1 = RI["dp_n1"]
RI_DP_NB = RI["dp_nb"]
RI_DP_ERR = RI["dp_err"]
RI_BS_ABOVE = RI["bs_above"]
RI_BS_N1 = RI["bs_n1"]
RI_BS_A1 = RI["bs_a1"]
RI_BS_A0 = RI["bs_a0"]
RI_MO_COUNT = RI["mo_count"]
RI_MO_LATEST = RI["mo_latest"]
RI_RB_V = RI["rb_v"]
RI_RB_I = RI["rb_i"]
RI_ASSIGN = RI["assign"]
RI_BS_THR = RI["bs_thr"]
RI_PGA = RI["pga"]
RI_ORDER = RI["order"]
RI_LINE_ON = RI["line_on"]
RI_DECL = RI["decl"]
RI_FAST_SEEN = RI["fast_seen"]
RI_HE_TCODE = RI["he_tcode"]
RI_BI_TCODE = RI["bi_tcode"]

NR8 = len(R8)
R8_BI_HAS = R8["bi_has"]
R8_HE_HAS = R8["he_has"]
R8_HE_FLAGS = R8["he_flags"]
R8_JFLAGS = R8["jflags"]
R8_LFLAGS = R8["lflags"]
R8_FAULT = R8["fault"]
R8_MO_SAMPLED = R8["mo_sampled"]
R8_RB_SAMPLED = R8["rb_sampled"]
R8_DP_NEW = R8["dp_new"]

NRB = len(RB)
RB_VAL_H = RB["val_h"]
RB_VAL_B = RB["val_b"]
RB_DP_ON = RB["dp_on"]
RB_ERR_VALID = RB["err_valid"]
RB_MO_VALID = RB["mo_valid"]
RB_MO_OVER = RB["mo_over"]
RB_MO_NEW = RB["mo_new"]
RB_RB_NEW = RB["rb_new"]
RB_WRONG = RB["wrong"]
RB_POPPED = RB["popped"]
RB_ERR_NEW = RB["err_new"]

NWI = len(WI)
WI_EDGE_NEXT = WI["edge_next"]
WI_EDGE_IDX = WI["edge_idx"]
WI_K_RESET = WI["k_reset"]
WI_N_FAIL = WI["n_fail"]
WI_PIPE_OVER = WI["pipe_over"]
WI_MON_LOST = WI["mon_lost"]
WI_MON_FIFO_LOST = WI["mon_fifo_lost"]
WI_BS_NEW = WI["bs_new"]
WI_ORACLE_NEXT = WI["oracle_next"]
WI_PENDING_EDGE = WI["pending_edge"]
WI_CTRL_RESET = WI["ctrl_reset"]
WI_CTRL_RESET_PREV = WI["ctrl_reset_prev"]
WI_N_SUBSTEPS = WI["n_substeps"]
WI_N_TICKS = WI["n_ticks"]
WI_SAT_TOTAL = WI["sat_total"]
WI_TEMP_LOST = WI["temp_lost"]
WI_RB_LOST = WI["rb_lost"]
WI_ERR_LOST = WI["err_lost"]
WI_SUB_H_MAX = WI["sub_h_max"]
WI_FAST_CALLS = WI["fast_calls"]
WI_SH_ITER = WI["sh_iter"]
WI_LAST_H = WI["last_h"]
WI_SAT_FIRST_TICK = WI["sat_first_tick"]
WI_SAT_FIRST_ELEM = WI["sat_first_elem"]
WI_SAT_FIRST_VAL = WI["sat_first_val"]

NWF = len(WF)
WF_T_BASE0 = WF["t_base0"]
WF_T_BASE1 = WF["t_base1"]
WF_HE_SCALE = WF["he_scale"]
WF_RATE = WF["rate_m_per_tick"]
WF_BI_SCALE = WF["bi_scale"]
WF_RAMP = WF["ramp"]
WF_LOSS_KEY = WF["loss_key"]
WF_LOSS_VAL = WF["loss_val"]

NLF = len(LF)
LF_F = LF["f"]
LF_P = LF["p"]
LF_PCHIP = LF["pchip"]
LF_LAM = LF["lam"]
LF_EN = LF["en"]
LF_DF = LF["df"]
LF_PS = LF["ps"]
LF_TUNE_HZ = LF["tune_hz"]
LF_EN_B = LF["en_b"]
LF_PDB_KEY = LF["pdb_key"]
LF_PDB_POW = LF["pdb_pow"]

# the compiled layout (state_spec.layout_signature).
# _layout_sig returns its compiled value.
_LAYOUT_SIG = state_spec.layout_signature()

# rows of the truth array S.truth (B, N_TR, N) - mrm.sim.metrics.TRUTH_FIELDS.
TR_T_RING = TR["t_ring_k"]
TR_T_HEATER = TR["t_heater_k"]
TR_T_PD = TR["t_pd_k"]
TR_P_HEATER = TR["p_heater_w"]
TR_P_ABS = TR["p_abs_w"]
TR_LAM_RES = TR["lam_res_m"]
TR_DET = TR["detuning_m"]
TR_DET_HW = TR["detuning_hwhm"]
TR_P_DROP = TR["p_drop_w"]
TR_I_MON = TR["i_monitor_a"]
TR_P_IN = TR["p_in_w"]
TR_OMA = TR["oma_w"]
TR_RELOMA = TR["reloma"]
TR_ER = TR["er_db"]
TR_IL = TR["il_db"]
TR_CODE = TR["heater_code"]
TR_BIAS = TR["bias_v"]
TR_ORDER = TR["order"]
TR_LINE_ON = TR["line_on"]
TR_T_BASE = TR["t_base_k"]
TR_MON_CODE = TR["monitor_code"]
TR_ORACLE = TR["oracle_reloma"]
TR_BER = TR["ber"]
TR_DECL = TR["declared_line"]

# scenario signal ids (mrm.scenarios.generators SIG_*) and columns of the signal table P.sc_sig_i.
_SIG_T_BASE = generators.SIG_T_BASE_K                       # package base temperature (K)
_SIG_XPU_RISE = generators.SIG_XPU_RISE_K                   # temperature rise from the XPU (K)
_SIG_AGGRESSOR = generators.SIG_AGGRESSOR_W                 # power of each aggressor heat site (W)
_SIG_LASER_DFREQ = generators.SIG_LASER_DFREQ_HZ            # frequency offset of each line (Hz)
_SIG_LASER_POWER_DB = generators.SIG_LASER_POWER_DELTA_DB   # power step of each line (dB)
_SIG_LINE_ENABLE = generators.SIG_LASER_LINE_ENABLE         # enable factor of each line (0 to 1)
_SIG_INPUT_LOSS_DB = generators.SIG_INPUT_LOSS_DELTA_DB     # extra chip input loss (dB)
_SIG_ONES_DENSITY = generators.SIG_ONES_DENSITY             # ones density of each lane (1)
_SIG_TRANSITION_DENSITY = generators.SIG_TRANSITION_DENSITY  # transition density of each lane (1)
_SIG_SWING_SCALE = generators.SIG_SWING_SCALE               # scale of the driver swing (1)
_SIG_DRIVER_ENABLE = generators.SIG_DRIVER_ENABLE           # 1 sends data, 0 is idle
_SIG_BIAS_OFFSET = generators.SIG_BIAS_OFFSET_V             # offset on the bias voltage (V)
_SIG_BIAS_V = generators.SIG_BIAS_V                         # absolute bias when the scenario owns tx.bias (V)
_SIG_FAULT_ADC_DROP = generators.SIG_FAULT_ADC_DROP          # fault flags of each ring (>= 0.5 - on)
_SIG_FAULT_ADC_STUCK = generators.SIG_FAULT_ADC_STUCK
_SIG_FAULT_ADC_SATURATE = generators.SIG_FAULT_ADC_SATURATE
_SIG_FAULT_DAC_GLITCH = generators.SIG_FAULT_DAC_GLITCH_CODES  # heater code offset of the dac_glitch fault (codes)
_SIG_CONTROLLER_RESET = generators.SIG_FAULT_CONTROLLER_RESET  # controller-reset fault (rising edge)
_SI_OFF = generators.SI_OFF       # column - offset of the signal's values in the output vector
_SI_NC = generators.SI_NC         # column - number of components (0 - the signal keeps its default)

# argument types
# state_spec.KPARAM_GROUPS groups each field with its meaning, unit, shape and PlantParams source.
KParams = namedtuple("KParams", state_spec.KPARAMS_NAMES)

# state_spec.KSTATE defines every array's meaning, unit, shape, writer and inputs.
# state_spec.BLOCKS defines rows.
KState = namedtuple("KState", state_spec.KSTATE_NAMES)

STEP_SIG = types.void(types.int64[::1], types.float64[::1], types.int64[::1], types.float64[::1], types.int64[::1],
                      types.int64[::1])
# first-class function type of the compiled-controller ABI (mrm.control.api) - one kernel for every controller.
STEP_FT = types.FunctionType(STEP_SIG)


# leave controller state and commands unchanged for an inactive controller or fast kernel.
@njit(STEP_SIG, cache=True)
def null_step(p_i64, p_f64, s_i64, s_f64, obs_i64, act_i64):
    return None


# return the state layout frozen into the compiled cache.
# numba keys its disk cache on kernel.py.
# changes to row names in mrm/sim/state_spec.py can leave cached index constants stale.
# `get_run_block` checks this value before it uses cached code.
@njit(cache=True)
def _layout_sig():
    return _LAYOUT_SIG


# small helpers
# return row b, or row 0 when one parameter row is shared by all worlds.
@njit(cache=True, inline="always")
def _world_row(a, b):
    return a[b] if a.shape[0] > 1 else a[0]


# return the offset of scenario signal sig (_SIG_*) in S.sc_v0 and S.sc_v1.
@njit(cache=True, inline="always")
def _signal_offset(P, sig):
    return P.sc_sig_i[sig, _SI_OFF]


# write world b's scenario signals at tick into out, a vector of signal values.
# each signal keeps its own units.
# signals without components retain the defaults written at reset.
@njit(cache=True)
def _scenario_eval(P, S, b, tick, out):
    bb = b if P.sc_comp_f.shape[0] > 1 else 0
    generators.scen_eval_b(tick, P.sc_comp, P.sc_sig_i, P.sc_sig_f, P.sc_def, P.sc_comp_i, P.sc_comp_f[bb],
                           P.sc_tab[bb], P.sc_keys[b], S.sc_cache[b], out)


# return ring n's declared line in world b through the tuple-based interface.
@njit(cache=True)
def _declared_line(P, S, b, n):
    return _declared_line_a(S.ring_int[b, RI_ASSIGN], P.ring_to_line, P.n_lines, n)


# return tx.assignment[n] when it is a valid line index, else channel_plan.ring_to_line[n].
# array arguments avoid copying the KParams and KState array descriptors at each tick.
@njit(cache=True, inline="always")
def _declared_line_a(assign, ring_to_line, n_lines, n):
    a = assign[n]
    return a if (a >= 0 and a < n_lines) else ring_to_line[n]


# return views of the packed ring inputs (SELF_HEATING_RING_ROW_COUNT, N) and ring-line inputs (SELF_HEATING_RING_LINE_ROW_COUNT, N, L).
# only these two views are needed here.
# optics.packing_view_self_heating_optical_state builds all 29 views.
@njit(cache=True, inline="always")
def _input_row_views(packed_f, packed_i):
    n_rings = packed_i[optics.SELF_HEATING_HEADER_INDEX_RING_COUNT]
    n_lines = packed_i[optics.SELF_HEATING_HEADER_INDEX_LASER_LINE_COUNT]
    offset = packed_i[optics.SELF_HEATING_HEADER_INDEX_RING_PARAMETER_BLOCK_OFFSET]
    ring_rows = packed_f[offset : offset + optics.SELF_HEATING_RING_ROW_COUNT * n_rings].reshape(
        (optics.SELF_HEATING_RING_ROW_COUNT, n_rings)
    )
    offset = packed_i[optics.SELF_HEATING_HEADER_INDEX_RING_LINE_PARAMETER_BLOCK_OFFSET]
    line_rows = packed_f[
        offset : offset + optics.SELF_HEATING_RING_LINE_ROW_COUNT * n_rings * n_lines
    ].reshape((optics.SELF_HEATING_RING_LINE_ROW_COUNT, n_rings, n_lines))
    return ring_rows, line_rows


# return packed output views for ring-line, ring and line values.
# the shapes are (RING_LINE_OUTPUT_ROW_COUNT, N, L), (RING_OUTPUT_ROW_COUNT, N) and (LASER_LINE_OUTPUT_ROW_COUNT, L).
# these are the same views as optics.packing_view_self_heating_optical_outputs.
# inline the reshapes so callers without the numba runtime can use them safely.
@njit(cache=True, inline="always")
def _output_row_views(packed_f, packed_i):
    n_rings = packed_i[optics.SELF_HEATING_HEADER_INDEX_RING_COUNT]
    n_lines = packed_i[optics.SELF_HEATING_HEADER_INDEX_LASER_LINE_COUNT]
    offset = packed_i[optics.SELF_HEATING_HEADER_INDEX_RING_LINE_OUTPUTS_OFFSET]
    out_rl = packed_f[offset : offset + optics.RING_LINE_OUTPUT_ROW_COUNT * n_rings * n_lines].reshape(
        (optics.RING_LINE_OUTPUT_ROW_COUNT, n_rings, n_lines)
    )
    offset = packed_i[optics.SELF_HEATING_HEADER_INDEX_RING_OUTPUTS_OFFSET]
    out_r = packed_f[offset : offset + optics.RING_OUTPUT_ROW_COUNT * n_rings].reshape(
        (optics.RING_OUTPUT_ROW_COUNT, n_rings)
    )
    offset = packed_i[optics.SELF_HEATING_HEADER_INDEX_LASER_LINE_OUTPUTS_OFFSET]
    out_l = packed_f[offset : offset + optics.LASER_LINE_OUTPUT_ROW_COUNT * n_lines].reshape(
        (optics.LASER_LINE_OUTPUT_ROW_COUNT, n_lines)
    )
    return out_rl, out_r, out_l


# return the round-trip phase slope d phi / d lambda_res (rad/m) at lam_l (m).
# shift (m) moves the cold phase curve rigidly.
# t_rt (s) is the group delay n_g(x) L / c from mrm.plant.phase.physics_evaluate_ring_optical_inputs.
# at the shifted coordinate x = lam_l - shift, d phi / d lambda_res = 2 pi n_g(x) L / x^2 = 2 pi c t_rt / x^2
# see mrm.plant.phase equation 2.
# evaluating at lam_l instead of x would add about 1.2 % error for the 7.6 nm shift of the heated g26 rings.
@njit(cache=True, _nrt=False)
def dphi_dlamres(lam_l, shift, t_rt):
    x = lam_l - shift
    return _TWO_PI * C0 * t_rt / (x * x)


# return the cold wavelength x (m) whose round-trip phase is 2 pi target.
# rp_row holds one ring's phase constants (RP_* columns of mrm.plant.phase).
# x0 (m) starts the Newton search for n(x) L / x = target.
# the cold curve is mrm.plant.phase equation 2 -
# n(x) = n_eff + (n_eff - n_g) D / lam_res - (dn_g/dlambda) D^2 / (2 lam_res),   D = x - lam_res
# the exact derivative is -n_g(x) L / x^2, where n_g(x) = n - x n'(x) = n_g + dn_g D +
# dn_g D^2 / (2 lam_res).
# five iterations give an error below 1e-21 m from half an FSR (5 nm) away.
# an exact floating-point fixed point ends the search early.
# an integer target m selects that order's cold resonance.
# a state with phase phi at the line
# sits at x(phi / 2 pi).
# its order-m resonance is lambda_res = lam_l + x(m) - x(phi / 2 pi).
@njit(cache=True, _nrt=False)
def cold_coordinate(rp_row, x0, target):
    lam_r = rp_row[phase.RING_PARAMETER_COLUMN_COLD_RESONANCE_WAVELENGTH]
    ne = rp_row[phase.RING_PARAMETER_COLUMN_EFFECTIVE_INDEX]
    ng = rp_row[phase.RING_PARAMETER_COLUMN_GROUP_INDEX]
    dng = rp_row[phase.RING_PARAMETER_COLUMN_GROUP_INDEX_WAVELENGTH_DERIVATIVE]
    ln = rp_row[phase.RING_PARAMETER_COLUMN_ROUND_TRIP_LENGTH]
    x = x0
    for _ in range(5):
        dd = x - lam_r
        n_x = ne + (ne - ng) * dd / lam_r - 0.5 * dng * dd * dd / lam_r
        ng_x = ng + dng * dd + 0.5 * dng * dd * dd / lam_r
        g = n_x * ln / x - target
        x_new = x + g * x * x / (ng_x * ln)
        if x_new == x:
            # an exact floating-point fixed point - every remaining iteration would return x again (the update is a function of x alone), so stopping here is bit-identical to the five iterations
            break
        x = x_new
    return x


# return lambda_res - lam_l (m) for longitudinal order m and rigid shift (m).
# the detuning is x_m - (lam_l - shift).
# `cold_coordinate` gives the order-m cold resonance x_m.
@njit(cache=True, _nrt=False)
def resonance_detuning(rp_row, lam_l, shift, m):
    x_end = lam_l - shift
    return cold_coordinate(rp_row, x_end, float(m)) - x_end


# self-heating optics adapter
# the self-heating solver asks pabs_fn for one ring's absorbed power at a trial temperature, then calls commit_fn at the chosen temperature.
# this adapter uses optics.packing_build_self_heating_optical_state rows (S.selfheat_float, P.selfheat_int).
# extend_selfheat_rows appends N_EXT int64 offsets and the corresponding float blocks -
# E_THRU  (L,)     through power of the last evaluation of a backscatter ring (general path) (W)
# E_LAM   (L,)     line wavelengths that the K^2 rows were computed for (NaN - none yet) (m)
# E_FWHM  (N, L)   linewidth lam_l^2 fwhm_hz / c of every ring at every line, for the wrong-line window of truth (m)
#
# every ring uses the same two-direction field calculation.
# an identical final trial may be reused at commit without changing its result.
#
# sum P_abs and dP_abs/dT in the order of optics.physics_evaluate_ring_absorbed_power_and_resonance_wavelength_derivative.
# reuse the last evaluation when the solver commits at the same temperature.
# this adapter also fills RING_LINE_OUTPUT_ROW_ABSORBED_POWER_ROUND_TRIP_PHASE_DERIVATIVE and RING_OUTPUT_ROW_ABSORBED_POWER_RESONANCE_WAVELENGTH_DERIVATIVE on the general path.
# the optics adapter fills those slopes only when commit_slope is enabled.
N_EXT = 3                                # number of extension blocks
E_THRU, E_LAM, E_FWHM = range(N_EXT)    # extension block ids


# return packed rows with space for the engine optics adapter.
# append N_EXT int64 offsets to packed_i and the corresponding E_* blocks to packed_f.
# keep the float row length even.
# E_LAM starts as NaN so the first wavelength check refreshes K^2.
def extend_selfheat_rows(packed_f, packed_i):
    B = packed_f.shape[0]
    N = int(packed_i[0, optics.SELF_HEATING_HEADER_INDEX_RING_COUNT])
    L = int(packed_i[0, optics.SELF_HEATING_HEADER_INDEX_LASER_LINE_COUNT])
    nf = packed_f.shape[1]
    sizes = (L, L, N * L)
    offs = []
    o = nf
    for sz in sizes:
        offs.append(o)
        o += sz
    extra = o - nf
    extra += (nf + extra) % 2
    af = np.zeros((B, nf + extra))
    af[:, :nf] = packed_f
    ai = np.zeros((B, packed_i.shape[1] + N_EXT), np.int64)
    ai[:, :packed_i.shape[1]] = packed_i
    for j, oo in enumerate(offs):
        ai[:, packed_i.shape[1] + j] = oo
    af[:, offs[E_LAM]:offs[E_LAM] + L] = np.nan
    return np.ascontiguousarray(af), np.ascontiguousarray(ai)


# return extension block j's offset in packed_f, where j is an E_* index.
@njit(cache=True, inline="always")
def _ext_offset(packed_i, j):
    return packed_i[packed_i.shape[0] - N_EXT + j]


# record line wavelengths lam_l (L,) (m) and return whether the cached wavelengths changed.
# an uninitialized NaN also counts as a change.
# K^2 depends only on wavelength and the world's fixed ring constants, so unchanged wavelengths need no update to mrm.plant.phase.physics_evaluate_coupler_power_fractions.
@njit(cache=True, _nrt=False)
def cache_update_laser_wavelengths(packed_f, packed_i, lam_l):
    o = _ext_offset(packed_i, E_LAM)
    changed = False
    for l in range(lam_l.shape[0]):
        if not (packed_f[o + l] == lam_l[l]):
            changed = True
            packed_f[o + l] = lam_l[l]
    return changed


# keep previous names available to existing callers.
eng_lines_changed = cache_update_laser_wavelengths


# return absorbed power (W) and dP_abs/dT (W/K) for a backscatter ring at t (K).
# optics.physics_evaluate_ring_optical_outputs supplies the response and slope.
# save ring k and temperature t so `eng_commit` can reuse this evaluation.
@njit(cache=True, _nrt=False)
def _eng_pabs_general(t, k, packed_f, packed_i):
    p_in, pcur, ring_rows, line_rows, rbk, cw, fw = optics.packing_view_self_heating_optical_inputs(packed_f, packed_i)
    orl, orr, ol = optics.packing_view_self_heating_optical_outputs(packed_f, packed_i)
    n = packed_i[optics.SELF_HEATING_HEADER_INDEX_RING_COUNT]
    o_thru = _ext_offset(packed_i, E_THRU)
    nl = p_in.shape[0]
    d_resonance_wavelength_dtemp = optics._physics_set_trial_temperature_phase(
        t, k, packed_i[optics.SELF_HEATING_HEADER_FIXED_FIELD_COUNT + n + k], p_in, pcur, ring_rows, line_rows
    )
    two = packed_i[optics.SELF_HEATING_HEADER_INDEX_TWO_DATA_LEVELS_FLAG] != 0
    pth = packed_f[o_thru : o_thru + nl]
    optics.physics_evaluate_ring_optical_outputs(
        k,
        pcur,
        ring_rows[optics.SELF_HEATING_RING_ROW_PROBABILITY_OF_ONE, k],
        line_rows[optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ZERO_CURRENT_ROUND_TRIP_PHASE],
        line_rows[optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ONE_CURRENT_ROUND_TRIP_PHASE],
        line_rows[optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ZERO_ROUND_TRIP_FIELD_TRANSMISSION],
        line_rows[optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ONE_ROUND_TRIP_FIELD_TRANSMISSION],
        line_rows[optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ZERO_ABSORBED_SHARE_OF_INTRINSIC_LOSS],
        line_rows[optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ONE_ABSORBED_SHARE_OF_INTRINSIC_LOSS],
        line_rows[optics.SELF_HEATING_RING_LINE_ROW_COUPLER_PHASE],
        line_rows[optics.SELF_HEATING_RING_LINE_ROW_THROUGH_COUPLER_POWER_COUPLING],
        line_rows[optics.SELF_HEATING_RING_LINE_ROW_DROP_COUPLER_POWER_COUPLING],
        line_rows[optics.SELF_HEATING_RING_LINE_ROW_ROUND_TRIP_GROUP_DELAY],
        rbk,
        line_rows[optics.SELF_HEATING_RING_LINE_ROW_PHASE_RESONANCE_WAVELENGTH_DERIVATIVE],
        two,
        packed_i[optics.SELF_HEATING_HEADER_INDEX_RESERVED_MODEL_FLAG] != 0,
        packed_i[optics.SELF_HEATING_HEADER_INDEX_RESERVED_MODE_ORDER_COUNT],
        True,
        orl,
        orr,
        pth,
        cw,
        fw,
    )
    res0 = fw[
        optics.REAL_WORKSPACE_LEVEL_ZERO_RESPONSE_START_ROW : optics.REAL_WORKSPACE_LEVEL_ZERO_RESPONSE_START_ROW
        + optics.RING_RESPONSE_ROW_COUNT
    ]
    res1 = fw[
        optics.REAL_WORKSPACE_LEVEL_ONE_RESPONSE_START_ROW : optics.REAL_WORKSPACE_LEVEL_ONE_RESPONSE_START_ROW
        + optics.RING_RESPONSE_ROW_COUNT
    ]
    q1 = ring_rows[optics.SELF_HEATING_RING_ROW_PROBABILITY_OF_ONE, k] if two else 0.0
    q0 = 1.0 - q1
    level0_absorbed_share_of_loss = line_rows[
        optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ZERO_ABSORBED_SHARE_OF_INTRINSIC_LOSS
    ]
    level1_absorbed_share_of_loss = line_rows[
        optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ONE_ABSORBED_SHARE_OF_INTRINSIC_LOSS
    ]
    d_phase_d_resonance_wavelength = line_rows[
        optics.SELF_HEATING_RING_LINE_ROW_PHASE_RESONANCE_WAVELENGTH_DERIVATIVE
    ]
    absorbed_power_w = 0.0
    d_absorbed_power_d_resonance_wavelength = 0.0
    for l in range(nl):
        absorbed_power_fraction = (
            q0
            * level0_absorbed_share_of_loss[k, l]
            * res0[optics.RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION, l]
        )
        d_absorbed_fraction_dphi = (
            q0
            * level0_absorbed_share_of_loss[k, l]
            * res0[optics.RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION_ROUND_TRIP_PHASE_DERIVATIVE, l]
        )
        if two:
            absorbed_power_fraction += (
                q1
                * level1_absorbed_share_of_loss[k, l]
                * res1[optics.RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION, l]
            )
            d_absorbed_fraction_dphi += (
                q1
                * level1_absorbed_share_of_loss[k, l]
                * res1[optics.RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION_ROUND_TRIP_PHASE_DERIVATIVE, l]
            )
        absorbed_power_w += pcur[l] * absorbed_power_fraction
        d_absorbed_power_d_resonance_wavelength += (
            pcur[l] * d_absorbed_fraction_dphi * d_phase_d_resonance_wavelength[k, l]
        )
    o_last = (
        packed_i[optics.SELF_HEATING_HEADER_INDEX_LAST_EVALUATION_CACHE_OFFSET]
        + 2 * nl * optics.LAST_EVALUATION_CACHE_FIELD_COUNT
    )
    packed_f[o_last] = k
    packed_f[o_last + 1] = t
    return absorbed_power_w, d_absorbed_power_d_resonance_wavelength * d_resonance_wavelength_dtemp


# return ring k's absorbed power (W) and slope dP_abs/dT (W/K) at temperature t (K).
# keep the last evaluation for `eng_commit`.
# this adapter preserves the results of mrm.plant.optics.physics_absorbed_power_at_trial_temperature.
@njit(cache=True, _nrt=False, inline="always")
def eng_pabs(t, k, packed_f, packed_i):
    return _eng_pabs_general(t, k, packed_f, packed_i)


# write ring k's outputs at t (K) and pass its through power to the next ring on the bus.
# reuse the last evaluation when it was for ring k at t.
# full only controls final reflection diagnostics; optical ring outputs are always available.
# the last step of each block uses full = True because Plant.io_snapshot_physical_state and parity checks read every output after the block.
# mrm.plant.optics.physics_commit_optics_at_solved_temperature defines the reference behavior.
@njit(cache=True, _nrt=False)
def eng_commit(t, k, packed_f, packed_i, full):
    if optics.cache_matches_last_optical_evaluation(k, t, packed_f, packed_i):
        o_thru = _ext_offset(packed_i, E_THRU)
        o_pcur = packed_i[optics.SELF_HEATING_HEADER_INDEX_CURRENT_RING_INPUT_POWER_OFFSET]
        for l in range(packed_i[optics.SELF_HEATING_HEADER_INDEX_LASER_LINE_COUNT]):
            packed_f[o_pcur + l] = packed_f[o_thru + l]
        optics.physics_pass_through_power_to_next_ring(k, packed_f, packed_i, full)
    else:
        optics.physics_commit_optics_at_solved_temperature(t, k, packed_f, packed_i)
    optics.cache_clear_last_optical_evaluation(packed_f, packed_i)


# write each ring's charge-equivalent NRZ swing capacitance (F) into out_c_eff (N,).
# C_eff = f L (Q(V_hi) - Q(V_lo)) / (V_hi - V_lo)
# f is the junction fill fraction (1).
# L is the ring length (m).
# V_lo and V_hi are reverse voltages (V).
# Q(V) (C/m) integrates capacitance per length c'(V) (F/m) from grid[0] to V.
# c' is piecewise linear on the bias grid and constant beyond its ends.
# cum_q (G,) holds Q at the grid nodes from `cumulative_capacitance`.
# for |V_hi - V_lo| <= 1e-9 V, use f L c'(mid).
# this computes the quantity in electrical.physics_effective_swing_capacitance_row through two charge lookups.
# the segment-walking implementation agrees to 1e-12 relative.
@njit(cache=True, _nrt=False)
def swing_capacitance_row(v_lo, v_hi, grid, c_col, cum_q, fill, length_m, out_c_eff):
    g = grid.shape[0]
    for n in range(out_c_eff.shape[0]):
        lo = v_lo[n]
        hi = v_hi[n]
        fl = fill[electrical.helper_shared_axis_index(fill, n)] * length_m[electrical.helper_shared_axis_index(length_m, n)]
        if abs(hi - lo) > 1e-9:
            out_c_eff[n] = fl * (_charge_at(hi, grid, c_col, cum_q, g)
                                 - _charge_at(lo, grid, c_col, cum_q, g)) / (hi - lo)
        else:
            cp, _ = electrical.helper_interpolate_voltage_column(0.5 * (lo + hi), grid, c_col)
            out_c_eff[n] = fl * cp


# return integrated charge Q(x) (C/m) from grid[0] to reverse bias x (V).
# col (G,) holds piecewise-linear capacitance per length (F/m).
# cum (G,) holds charge at the grid nodes.
# outside the grid, hold the endpoint capacitance constant.
@njit(cache=True, inline="always")
def _charge_at(x, grid, col, cum, g):
    if x <= grid[0]:
        return col[0] * (x - grid[0])
    if x >= grid[g - 1]:
        return cum[g - 1] + col[g - 1] * (x - grid[g - 1])
    j = _as_unsigned_array_index(
        electrical.helper_voltage_interval_index(x, grid)
    )  # np.searchsorted(grid, x) - 1, without the binary search
    gj = grid[j]
    h = grid[j + _as_unsigned_array_index(1)] - gj
    d = x - gj
    cj = col[j]
    return cum[j] + d * (cj + 0.5 * (d / h) * (col[j + _as_unsigned_array_index(1)] - cj))


# return integrated charge cum_q (Bt, G) (C/m) at each bias-grid node.
# c_tab (Bt, G) holds capacitance per length (F/m), linear between grid nodes (V).
# integrate from grid[0] with the trapezoid rule, which is exact for each linear segment.
def cumulative_capacitance(grid, c_tab):
    c = np.asarray(c_tab, float)
    g = np.asarray(grid, float)
    seg = 0.5 * (c[:, 1:] + c[:, :-1]) * np.diff(g)[None, :]
    out = np.zeros_like(c)
    out[:, 1:] = np.cumsum(seg, axis=1)
    return np.ascontiguousarray(out)


# implicit self-heating step (copy)
# solve ring k's implicit temperature equation with the engine optics adapter.
# F(T) = T - t_other - g P_abs(T) = 0
# T and t_other are in K.
# t_other excludes this step's own absorbed power.
# g is the implicit self-heating gain (K/W).
# t_start (K) starts the search.
# NaN selects t_other, +inf selects the high bracket end, and -inf selects the low end.
# p_max (W) and d2p_max (W/K^2) bound absorbed power and its second temperature derivative.
# tol_k (K) bounds |F|.
# return (T, P_abs (W), dP_abs/dT (W/K), iterations, STATUS_*).
# a NaN g skips the solve and returns t_other with STATUS_NAN_GAIN.
# the arithmetic follows mrm.plant.selfheat.solver_ring_temperature, with direct calls to `eng_pabs`.
@njit(cache=True, _nrt=False)
def _solve_ring_eng(k, packed_f, packed_i, t_other, g, t_start, p_max, d2p_max, max_iter, tol_k):
    if g == 0.0:
        p, d = eng_pabs(t_other, k, packed_f, packed_i)
        return t_other, p, d, 0, STATUS_CONVERGED
    if g != g:                                # NaN gain - no bracket exists. counted as a failed solve by the caller
        p, d = eng_pabs(t_other, k, packed_f, packed_i)
        return t_other, p, d, 0, STATUS_NAN_GAIN
    # F(lo) = (lo - t_other) - g P(lo) <= 0 and F(hi) >= 0 for either sign of g when 0 <= P <= p_max
    lo = min(t_other, t_other + g * p_max)
    hi = max(t_other, t_other + g * p_max)
    t0 = t_start
    if t0 != t0:                              # NaN - start at the cold end. +-inf select the high/low end (below)
        t0 = t_other
    if t0 < lo:
        t0 = lo
    if t0 > hi:
        t0 = hi
    p0, d0 = eng_pabs(t0, k, packed_f, packed_i)
    f0 = t0 - t_other - g * p0
    if abs(f0) <= tol_k:
        return t0, p0, d0, 0, STATUS_CONVERGED
    sgn = 1.0 if f0 < 0.0 else -1.0          # the root lies in the direction sgn from t0
    near, f_near, p_near, d_near = t0, f0, p0, d0
    far = hi if sgn > 0.0 else lo
    f_far, p_far, d_far = 0.0, 0.0, 0.0
    have_far = False
    curv_k = abs(g) * d2p_max if d2p_max > 0.0 else 0.0
    used = 0
    for it in range(1, max_iter + 1):
        if (far - near) * sgn <= tol_k:
            break
        used = it
        fp = 1.0 - g * d_near                # F'(near). |F| decreases at this rate along sgn
        af = abs(f_near)
        cand = math.nan
        if curv_k > 0.0 and math.isfinite(fp):
            step = 2.0 * af / (fp + math.sqrt(fp * fp + 2.0 * curv_k * af))
            c = near + sgn * step
            if (far - c) * sgn > 0.0:
                cand = c
            elif not have_far:
                cand = far                    # the bracket end - F(far) has the root's sign by the p_max bound
            # if this reaches a known sign change, use the secant fallback below
        elif math.isfinite(fp) and fp > 0.0:
            c = near + sgn * af / fp
            if (c - near) * sgn > 0.0 and (far - c) * sgn > 0.0:
                cand = c
        if math.isnan(cand):
            # keep the secant before the midpoint. the two endpoint errors help pick a trial inside the bounds
            # when the slope is inaccurate. eng_pabs checks the absorbed power at either trial below.
            if have_far and f_far != f_near:
                c = near - f_near * (far - near) / (f_far - f_near)
                if (c - near) * sgn > 0.0 and (far - c) * sgn > 0.0:
                    cand = c
            if math.isnan(cand):
                cand = 0.5 * (near + far)
        pc, dc = eng_pabs(cand, k, packed_f, packed_i)
        fc = cand - t_other - g * pc
        if abs(fc) <= tol_k:
            return cand, pc, dc, it, STATUS_CONVERGED
        if fc * f_near > 0.0:
            near, f_near, p_near, d_near = cand, fc, pc, dc
        else:
            far, f_far, p_far, d_far = cand, fc, pc, dc
            have_far = True
    if (far - near) * sgn <= tol_k:
        if have_far:
            if abs(f_far) < abs(f_near):
                return far, p_far, d_far, used, STATUS_CONVERGED
            return near, p_near, d_near, used, STATUS_CONVERGED
        # no sign change met up to the bracket end - with a valid p_max, F(bracket end) has the root's sign or is 0 (then |F| <= tol_k returned above).
        # here P_abs exceeded p_max
        return near, p_near, d_near, used, STATUS_BOUND
    return near, p_near, d_near, used, STATUS_MAX_ITER


# thermal lag-pass tables
# each first-order thermal lag m connects heat source lag_src[m] to observer lag_obs[m].
# its state x[m] is a temperature rise (K).
# each observer adds its lag states to the base temperature.
# over a step of length h -
# x[m] = a[m] x[m] + src_scale[s] (c0[m] u0[s] + c1[m] u1[s])
# u0 and u1 are source powers at the step's start and end (W).
# build lag-kind lists and own-heater ranges once per block.
# build w = src_scale (c0 + c1), observer gains and heater-split gains once per block and substep length.
# these tables replace the per-lag tests in selfheat.solver_coupled_temperatures_for_world and thermal.physics_separate_known_heat_and_source_gain_for_observer.
# keep the same arithmetic and each observer's summation order for bit-identical results.
# build one block's lag-index lists and contiguous heater ranges.
# return (idx_exo, idx_cross, idx_ax, unit, hs_lo, hs_hi).
# the lists select LAG_EXOGENOUS, LAG_OPT_CROSS_RING and all remaining kinds.
# the last group gets only a x in the first pass.
# unit is True when every src_scale is exactly 1.0, so the multiplication can be skipped. [hs_lo[n], hs_hi[n]) selects the own-heater lags in heater observer n.
# hs_lo[n] = -1 means the own-heater lags are absent or are not contiguous.
@njit(cache=True)
def _lag_lists(lag_src, lag_kind, obs_ptr, heater_obs, heater_src, src_scale):
    m_tot = lag_kind.shape[0]
    n_exo = 0
    n_cross = 0
    for m in range(m_tot):
        if lag_kind[m] == LAG_EXOGENOUS:
            n_exo += 1
        elif lag_kind[m] == LAG_OPT_CROSS_RING:
            n_cross += 1
    idx_exo = np.empty(n_exo, np.int64)
    idx_cross = np.empty(n_cross, np.int64)
    idx_ax = np.empty(m_tot - n_exo - n_cross, np.int64)
    i0 = 0
    i1 = 0
    i2 = 0
    for m in range(m_tot):
        if lag_kind[m] == LAG_EXOGENOUS:
            idx_exo[i0] = m
            i0 += 1
        elif lag_kind[m] == LAG_OPT_CROSS_RING:
            idx_cross[i1] = m
            i1 += 1
        else:
            idx_ax[i2] = m
            i2 += 1
    unit = True
    for s in range(src_scale.shape[0]):
        if not (src_scale[s] == 1.0):
            unit = False
    nr = heater_obs.shape[0]
    hs_lo = np.full(nr, -1, np.int64)
    hs_hi = np.full(nr, -1, np.int64)
    for n in range(nr):
        o = heater_obs[n]
        lo = -1
        hi = -1
        for m in range(obs_ptr[o], obs_ptr[o + 1]):
            if lag_src[m] == heater_src[n]:
                if lo < 0:
                    lo = m
                hi = m + 1
        ok = lo >= 0
        for m in range(max(lo, 0), max(hi, 0)):
            if lag_src[m] != heater_src[n]:
                ok = False
        if ok:
            hs_lo[n] = lo
            hs_hi[n] = hi
    return idx_exo, idx_cross, idx_ax, unit, hs_lo, hs_hi


# write lag, observer and heater-split gains (K/W) for one substep length.
# w[m] = src_scale[s] (c0[m] + c1[m]).
# gobs[o] sums w over observer o's LAG_OPT_SELF lags.
# gsplit[n] sums w over heater_src[n]'s lags in heater observer n.
# preserve the lag order and expressions from selfheat.solver_coupled_temperatures_for_world and thermal.physics_separate_known_heat_and_source_gain_for_observer.
@njit(cache=True, _nrt=False)
def _thermal_gains(c0, c1, lag_src, lag_kind, obs_ptr, heater_obs, heater_src, src_scale, w, gobs, gsplit):
    for m in range(lag_kind.shape[0]):
        w[m] = src_scale[lag_src[m]] * (c0[m] + c1[m])
    for o in range(obs_ptr.shape[0] - 1):
        g = 0.0
        for m in range(obs_ptr[o], obs_ptr[o + 1]):
            if lag_kind[m] == LAG_OPT_SELF:
                g += src_scale[lag_src[m]] * (c0[m] + c1[m])
        gobs[o] = g
    for n in range(heater_obs.shape[0]):
        o = heater_obs[n]
        g = 0.0
        for m in range(obs_ptr[o], obs_ptr[o + 1]):
            if lag_src[m] == heater_src[n]:
                g += src_scale[lag_src[m]] * (c0[m] + c1[m])
        gsplit[n] = g


# return the heater observer's end temperature rise (K) without its own heater power this step.
# this is pre in thermal.physics_separate_known_heat_and_source_gain_for_observer.
# `_thermal_gains` supplies the corresponding gain.
# when unit is True and own-heater lags form [lo_s, hi_s), skip their per-lag source tests.
# obs_end excludes trailing dead lags that would each add +0.0.
# keep the reference sum order.
@njit(cache=True, _nrt=False)
def _heater_split(x, a, c0, c1, lag_src, obs_ptr, obs_end, obs, self_src, lo_s, hi_s, unit, u0, u1, src_scale):
    pre = 0.0
    lo = obs_ptr[obs]
    hi = obs_end[obs]
    if lo_s < 0 or not unit:
        for m in range(lo, hi):
            s = lag_src[m]
            pre += a[m] * x[m]
            if s != self_src:
                pre += src_scale[s] * (c0[m] * u0[s] + c1[m] * u1[s])
        return pre
    for m in range(lo, lo_s):
        s = lag_src[m]
        pre += a[m] * x[m]
        pre += c0[m] * u0[s] + c1[m] * u1[s]
    for m in range(lo_s, hi_s):
        pre += a[m] * x[m]
    for m in range(hi_s, max(hi, hi_s)):
        s = lag_src[m]
        pre += a[m] * x[m]
        pre += c0[m] * u0[s] + c1[m] * u1[s]
    return pre


# write the lag/source pairs for `_heater_split_all` into hs_tab (2 N max_lags,).
# return the common lag count ln up to obs_end, or -1 when heater observers have different counts.
# at lag position j and ring n, hs_tab[2 (j N + n)] starts the pair (lag, source).
# source = -1 marks the ring's own heater.
# the lockstep loop can read the pair together.
@njit(cache=True, _nrt=False)
def _heater_split_table(obs_ptr, obs_end, lag_src, heater_obs, heater_src, hs_tab):
    nr = heater_obs.shape[0]
    ln = obs_end[heater_obs[0]] - obs_ptr[heater_obs[0]] if nr > 0 else 0
    for n in range(nr):
        if obs_end[heater_obs[n]] - obs_ptr[heater_obs[n]] != ln:
            ln = -1
    for j in range(max(ln, 0)):
        for n in range(nr):
            m = obs_ptr[heater_obs[n]] + j
            q = _PAIR_STRIDE * (j * nr + n)
            hs_tab[q + _PAIR_LAG] = m
            hs_tab[q + _PAIR_SRC] = -1 if lag_src[m] == heater_src[n] else lag_src[m]
    return ln


# mark zero exogenous sources in dead and return their count.
# dead[s] is True when the source has lags, all are LAG_EXOGENOUS, and all are exactly +0.0 with a clear sign bit.
# examples include an undriven aggressor site or a cold driver.
# while its input is zero, each such lag stays +0.0 -
# a (+0.0) + (c0 0 + c1 0) = +0.0
# the input term can be either signed zero, and +0.0 + -0.0 = +0.0 in round-to-nearest.
# the lag pass can skip these lags.
# the observer sum can omit their +0.0 contributions.
@njit(cache=True)
def _find_dead_sources(x, lag_src, lag_kind, n_src, dead):
    for s in range(n_src):
        dead[s] = False
    n_lags = np.zeros(n_src, np.int64)
    ok = np.ones(n_src, np.bool_)
    for m in range(lag_src.shape[0]):
        s = lag_src[m]
        n_lags[s] += 1
        if lag_kind[m] != LAG_EXOGENOUS or not (x[m] == 0.0 and math.copysign(1.0, x[m]) > 0.0):
            ok[s] = False
    nd = 0
    for s in range(n_src):
        if ok[s] and n_lags[s] > 0:
            dead[s] = True
            nd += 1
    return nd


# write live exogenous (lag, source) pairs into out_ms and return their count.
# exclude idx_exo entries driven by dead sources.
# write each observer's lag-range end into out_obs_end after removing trailing dead lags.
# dead lags inside the range still add +0.0.
@njit(cache=True, _nrt=False)
def _live_lags(dead, lag_src, obs_ptr, idx_exo, out_ms, out_obs_end):
    n = 0
    for i in range(idx_exo.shape[0]):
        m = idx_exo[i]
        if not dead[lag_src[m]]:
            out_ms[_PAIR_STRIDE * n + _PAIR_LAG] = m
            out_ms[_PAIR_STRIDE * n + _PAIR_SRC] = lag_src[m]
            n += 1
    for o in range(obs_ptr.shape[0] - 1):
        e = obs_ptr[o + 1]
        while e > obs_ptr[o] and dead[lag_src[e - 1]]:
            e -= 1
        out_obs_end[o] = e
    return n


# build cross-ring (lag, source ring) pairs and optical (lag, observer, source ring) triples.
# build these tables once per block so a lag pass reads each set of indices together.
@njit(cache=True)
def _lag_pair_tables(idx_cross, opt_lags, lag_src, lag_obs, src_ring):
    ms_cross = np.empty(_PAIR_STRIDE * idx_cross.shape[0], np.int64)
    for i in range(idx_cross.shape[0]):
        m = idx_cross[i]
        ms_cross[_PAIR_STRIDE * i + _PAIR_LAG] = m
        ms_cross[_PAIR_STRIDE * i + _PAIR_SRC] = src_ring[lag_src[m]]
    opt_tab = np.empty(_TRIPLE_STRIDE * opt_lags.shape[0], np.int64)
    for i in range(opt_lags.shape[0]):
        m = opt_lags[i]
        opt_tab[_TRIPLE_STRIDE * i + _TRIPLE_LAG] = m
        opt_tab[_TRIPLE_STRIDE * i + _TRIPLE_OBS] = lag_obs[m]
        opt_tab[_TRIPLE_STRIDE * i + _TRIPLE_RING] = src_ring[lag_src[m]]
    return ms_cross, opt_tab


# pack one substep length's a, c0, c1 and w at coef[4 m + _COEF_*] for lag m.
# adjacent coefficients let lag passes load two values together.
@njit(cache=True, _nrt=False)
def _pack_lag_coefs(a, c0, c1, w, coef):
    for m in range(a.shape[0]):
        q = _COEF_STRIDE * m
        coef[q + _COEF_A] = a[m]
        coef[q + _COEF_C0] = c0[m]
        coef[q + _COEF_C1] = c1[m]
        coef[q + _COEF_W] = w[m]


# pack source power (W) at the start and end of the step.
# uu[2 s] = u0[s] and uu[2 s + 1] = u1[s] for source s.
@njit(cache=True, _nrt=False)
def _pack_source_inputs(u0, u1, uu):
    for s in range(u0.shape[0]):
        uu[_UU_STRIDE * s + _UU_START] = u0[s]
        uu[_UU_STRIDE * s + _UU_END] = u1[s]


# mark dead sources live when u0 or u1 is nonzero and return whether any woke.
# the caller must rebuild the lag tables when this returns True.
@njit(cache=True, _nrt=False)
def _wake_dead_sources(dead, u0, u1):
    woke = False
    for s in range(dead.shape[0]):
        if dead[s] and (u0[s] != 0.0 or u1[s] != 0.0):
            dead[s] = False
            woke = True
    return woke


# write every ring's heater split into out_pre (N,) (K).
# ln >= 0 means each heater observer has the same lag count.
# use `_heater_split_table` to sum lag j of all rings before lag j + 1.
# independent CPU addition chains can then overlap, while each ring keeps the reference addition order.
# otherwise call `_heater_split` per ring.
# coef holds packed lag coefficients.
# uu holds packed source powers.
# sums (N,) is scratch.
@njit(cache=True, _nrt=False, inline="always")
def _heater_split_all(
    x,
    a,
    c0,
    c1,
    lag_src,
    obs_ptr,
    obs_end,
    heater_obs,
    heater_src,
    hs_lo,
    hs_hi,
    unit,
    u0,
    u1,
    src_scale,
    ln,
    hs_tab,
    coef,
    uu,
    sums,
    out_pre,
):
    nr = heater_obs.shape[0]
    if ln < 0 or not unit:
        for n in range(nr):
            out_pre[n] = _heater_split(
                x,
                a,
                c0,
                c1,
                lag_src,
                obs_ptr,
                obs_end,
                heater_obs[n],
                heater_src[n],
                hs_lo[n],
                hs_hi[n],
                unit,
                u0,
                u1,
                src_scale,
            )
        return
    for n in range(nr):
        sums[n] = 0.0
    q = 0
    for j in range(ln):
        for n in range(nr):
            m = _as_unsigned_array_index(hs_tab[q + _PAIR_LAG])
            sv = hs_tab[q + _PAIR_SRC]  # source of lag m. -1 for the ring's own heater
            q += _PAIR_STRIDE
            m_coef = m * _as_unsigned_array_index(_COEF_STRIDE)
            pre = sums[n] + coef[m_coef + _as_unsigned_array_index(_COEF_A)] * x[m]
            if sv >= 0:
                s_uu = _as_unsigned_array_index(
                    _UU_STRIDE * sv
                )  # uu[s_uu] - the power at the start of the step
                pre = pre + (
                    coef[m_coef + _as_unsigned_array_index(_COEF_C0)] * uu[s_uu]
                    + coef[m_coef + _as_unsigned_array_index(_COEF_C1)]
                    * uu[s_uu + _as_unsigned_array_index(_UU_END)]
                )
            sums[n] = pre
    for n in range(nr):
        out_pre[n] = sums[n]


# advance the thermal state and solve self-heating in bus order.
# return the failed-ring count.
# x holds lag temperature rises (K).
# t_base (K) is the end-of-step base temperature.
# t_obs and t_ring receive observer and ring temperatures (K).
# p_new receives absorbed powers (W), and n_iter receives the iteration count per ring.
# p_prev and t_prev start the solve.
# this follows mrm.plant.selfheat.solver_coupled_temperatures_for_world with direct `eng_pabs` and `eng_commit` calls.
# passing adapters as function values embeds dispatcher addresses in numba code and prevents disk caching.
# tests/verification/test_kernel_parity.py checks the reference-engine parity.
# coef packs a, c0, c1 and w per lag.
# uu packs source powers u0 and u1.
# ms_exo holds (lag, source) pairs, ms_cross holds (lag, source ring) pairs, and opt_tab holds (lag, observer, source ring) triples.
# gobs holds implicit observer gains (K/W).
# the tables replace per-lag tests and keep the reference arithmetic order.
# ms_exo omits dead-source lags.
# obs_end omits each observer's trailing dead lags.
# these lags stay exactly +0.0 while their input stays zero.
# p_cross (N,) is scratch (W).
# full selects whether `eng_commit` writes every optics output.
@njit(cache=True, _nrt=False)
def _implicit_step_eng(
    x,
    coef,
    uu,
    ms_exo,
    ms_cross,
    idx_ax,
    opt_tab,
    lag_obs,
    obs_ptr,
    obs_end,
    ring_obs,
    bus_order,
    src_scale,
    unit,
    t_base,
    p_prev,
    t_prev,
    packed_f,
    packed_i,
    p_max,
    d2p_max,
    max_iter,
    tol_k,
    n_outer,
    g_work,
    t_obs,
    p_new,
    t_ring,
    n_iter,
    gobs,
    full,
    p_cross,
):
    nr = ring_obs.shape[0]
    if bus_order.shape[0] != nr:
        raise ValueError("implicit_step: bus_order must list every ring once")
    for k in range(nr):
        n_iter[k] = 0
    for q in range(nr):  # bus_order must be a permutation of 0..N-1 (n_iter as the marker)
        k = bus_order[q]
        if k < 0 or k >= nr or n_iter[k] != 0:
            raise ValueError("implicit_step: bus_order must be a permutation of the ring indices")
        if ring_obs[k] < 0:
            raise ValueError("implicit_step needs the ring_mode_weighted observer of every ring")
        n_iter[k] = 1
    # every lag advanced with the known inputs (observer sums and implicit gains)
    n_obs = obs_ptr.shape[0] - 1
    # advance each lag with its known input, then sum lags per observer.
    # the kind lists and gobs table replace repeated tests and gain sums.
    # skip src_scale only when every scale is exactly 1.0.
    # unsigned indices avoid negative-index checks.
    # each observer keeps the reference summation order.
    n_exo = ms_exo.shape[0] // _PAIR_STRIDE
    if unit:
        for i in range(n_exo):
            m = _as_unsigned_array_index(ms_exo[_PAIR_STRIDE * i + _PAIR_LAG])
            s_uu = _as_unsigned_array_index(_UU_STRIDE * ms_exo[_PAIR_STRIDE * i + _PAIR_SRC])
            m_coef = m * _as_unsigned_array_index(_COEF_STRIDE)
            x[m] = coef[m_coef + _as_unsigned_array_index(_COEF_A)] * x[m] + (
                coef[m_coef + _as_unsigned_array_index(_COEF_C0)] * uu[s_uu]
                + coef[m_coef + _as_unsigned_array_index(_COEF_C1)]
                * uu[s_uu + _as_unsigned_array_index(_UU_END)]
            )
    else:
        for i in range(n_exo):
            m = _as_unsigned_array_index(ms_exo[_PAIR_STRIDE * i + _PAIR_LAG])
            sv = _as_unsigned_array_index(ms_exo[_PAIR_STRIDE * i + _PAIR_SRC])
            s_uu = sv * _as_unsigned_array_index(_UU_STRIDE)
            m_coef = m * _as_unsigned_array_index(_COEF_STRIDE)
            x[m] = coef[m_coef + _as_unsigned_array_index(_COEF_A)] * x[m] + src_scale[sv] * (
                coef[m_coef + _as_unsigned_array_index(_COEF_C0)] * uu[s_uu]
                + coef[m_coef + _as_unsigned_array_index(_COEF_C1)]
                * uu[s_uu + _as_unsigned_array_index(_UU_END)]
            )
    n_cross = ms_cross.shape[0] // _PAIR_STRIDE
    for i in range(n_cross):
        m = _as_unsigned_array_index(ms_cross[_PAIR_STRIDE * i + _PAIR_LAG])
        m_coef = m * _as_unsigned_array_index(_COEF_STRIDE)
        x[m] = (
            coef[m_coef + _as_unsigned_array_index(_COEF_A)] * x[m]
            + coef[m_coef + _as_unsigned_array_index(_COEF_W)]
            * p_prev[_as_unsigned_array_index(ms_cross[_PAIR_STRIDE * i + _PAIR_SRC])]
        )
    for i in range(idx_ax.shape[0]):
        m = _as_unsigned_array_index(idx_ax[i])
        x[m] = coef[m * _as_unsigned_array_index(_COEF_STRIDE) + _as_unsigned_array_index(_COEF_A)] * x[m]
    for o in range(n_obs):
        e = t_base
        for m in range(obs_ptr[o], obs_end[o]):
            e += x[_as_unsigned_array_index(m)]
        t_obs[o] = e  # everything except the new optical inputs
        g_work[o] = gobs[o]
    # ring solves in bus order
    # p_cross - the P_abs currently driving the LAG_OPT_CROSS_RING lags
    for k in range(nr):
        p_cross[k] = p_prev[k]
        t_ring[k] = t_prev[k]
        n_iter[k] = 0
    for sweep in range(max(n_outer, 1)):
        for q in range(nr):
            k = bus_order[q]
            o = ring_obs[k]
            if o < 0:
                raise ValueError("implicit_step needs the ring_mode_weighted observer of every ring")
            # ring solve (Newton, ring evaluations)
            t, p, d, it, st = _solve_ring_eng(
                k, packed_f, packed_i, t_obs[o], g_work[o], t_ring[k], p_max[k], d2p_max[k], max_iter, tol_k
            )
            validation_require_converged_temperature(st)
            t_ring[k] = t
            p_new[k] = p
            n_iter[k] += it
            # commit (outputs of the ring, through power to the next ring)
            eng_commit(t, k, packed_f, packed_i, full)
        if sweep + 1 >= n_outer:
            break
        # Gauss-Seidel - drive the cross-ring lags with the newest P_abs, then sweep again
        change = 0.0
        scale = 0.0
        for k in range(nr):
            change = max(change, abs(p_new[k] - p_cross[k]))
            scale = max(scale, abs(p_new[k]))
        if change <= 1e-12 * scale:
            break
        for i in range(n_cross):
            m = _as_unsigned_array_index(ms_cross[_PAIR_STRIDE * i + _PAIR_LAG])
            j = _as_unsigned_array_index(ms_cross[_PAIR_STRIDE * i + _PAIR_SRC])
            dx = coef[m * _as_unsigned_array_index(_COEF_STRIDE) + _as_unsigned_array_index(_COEF_W)] * (
                p_new[j] - p_cross[j]
            )
            x[m] += dx
            t_obs[_as_unsigned_array_index(lag_obs[m])] += dx
        for k in range(nr):
            p_cross[k] = p_new[k]
    # optical lags with the new absorbed powers
    # carry an observer's sum across its consecutive lags to avoid a store and reload per lag.
    # keep the additions in the same order as t_obs[lag_obs[m]] += dx.
    o_cur = -1
    t_run = 0.0
    for i in range(opt_tab.shape[0] // _TRIPLE_STRIDE):
        m = _as_unsigned_array_index(opt_tab[_TRIPLE_STRIDE * i + _TRIPLE_LAG])
        o = opt_tab[_TRIPLE_STRIDE * i + _TRIPLE_OBS]
        if o != o_cur:
            if o_cur >= 0:
                t_obs[_as_unsigned_array_index(o_cur)] = t_run
            o_cur = o
            t_run = t_obs[_as_unsigned_array_index(o)]
        dx = (
            coef[m * _as_unsigned_array_index(_COEF_STRIDE) + _as_unsigned_array_index(_COEF_W)]
            * p_new[_as_unsigned_array_index(opt_tab[_TRIPLE_STRIDE * i + _TRIPLE_RING])]
        )
        x[m] += dx
        t_run += dx
    if o_cur >= 0:
        t_obs[o_cur] = t_run
    return 0


# controller edge and sensors
# release world b's sensor FIFOs at controller edge k and pack obs_i64.
# release monitor, temperature, heater-readback and error-counter data, then run the bit-statistics window.
# `_release_a` supplies the array-based implementation.
# `_active_ring` selects the ring written to the observation header at this edge.
@njit(cache=True)
def release_row(P, S, b, k):
    _release_a(k, P.n_rings, _world_row(P.mo_lat, b), S.mo_fv[b], S.mo_fr[b], S.mo_fm[b], S.mo_samples[b],
               S.mo_ticks[b], S.ring_float[b], S.ring_int[b], S.ring_bool[b], S.world_int[b], S.ts_fv[b], S.ts_fr[b],
               S.ts_fm[b], S.ts_latest[b], S.ts_new[b], P.rb_on, S.rb_fv[b], S.rb_fr[b], S.rb_fm[b], S.dp_fv[b],
               S.dp_fr[b], S.dp_fm[b], S.selfheat_float[b], P.selfheat_int[b], P.mo_pr[b], P.mo_pw[b], P.mo_pga,
               P.mo_shot, P.dp_bs_tau, P.dp_bs_stia, P.dp_rin[b], P.dp_win_bits, P.dp_mode, P.dp_words, P.dp_pre,
               P.dp_period, P.dp_key_dp[b], S.obs[b], P.obs_map, _active_ring(S.world_int[b], P.schedule, P.n_rings))


# release sensors and pack the observation for one world's arrays.
# preserve `release_row` call order.
# active selects the updated ring under round_robin, or -1 for all rings.
# pack it into observation-header field OBS_ACTIVE_RING.
@njit(cache=True, _nrt=False)
def _release_a(
    k,
    n_r,
    mo_lat,
    mo_fv,
    mo_fr,
    mo_fm,
    mo_samples,
    mo_ticks,
    ring_float,
    ring_int,
    ring_bool,
    world_int,
    ts_fv,
    ts_fr,
    ts_fm,
    ts_latest,
    ts_new,
    rb_on,
    rb_fv,
    rb_fr,
    rb_fm,
    dp_fv,
    dp_fr,
    dp_fm,
    packed_f,
    packed_i,
    mo_pr,
    mo_pw,
    mo_pga,
    mo_shot,
    dp_bs_tau,
    dp_bs_stia,
    dp_rin,
    dp_win_bits,
    dp_mode,
    dp_words,
    dp_pre,
    dp_period,
    dp_key,
    obs,
    obs_map,
    active,
):
    lost = io_release_monitor_row(
        k,
        mo_lat,
        mo_fv,
        mo_fr,
        mo_fm,
        mo_samples,
        mo_ticks,
        ring_int[RI_MO_COUNT],
        ring_int[RI_MO_LATEST],
        ring_bool[RB_MO_VALID],
        ring_bool[RB_MO_OVER],
        ring_bool[RB_MO_NEW],
    )
    world_int[WI_MON_LOST] += lost
    if ts_latest.shape[0] > 0:
        io_release_temperature_row(k, ts_fv, ts_fr, ts_fm, ts_latest, ts_new)
    if rb_on != 0:
        io_release_heater_readback_row(
            k, rb_fv, rb_fr, rb_fm, ring_int[RI_RB_V], ring_int[RI_RB_I], ring_bool[RB_RB_NEW]
        )
    io_release_error_counts_for_world(k, dp_fv, dp_fr, dp_fm, ring_int[RI_DP_ERR], ring_bool[RB_ERR_VALID])
    # form NRZ monitor-code distributions through the sampler bandwidth, then count the last window's bits.
    # use the scenario's ones density RF_DENS.
    # RF_RHO = n1 / nb describes only one realized tick and would not reproduce the exact PRBS window.
    o = packed_i[optics.SELF_HEATING_HEADER_INDEX_RING_OUTPUTS_OFFSET]
    n_sh = packed_i[optics.SELF_HEATING_HEADER_INDEX_RING_COUNT]
    physics_monitor_level_statistics_row(
        packed_f[
            o
            + optics.RING_OUTPUT_ROW_LEVEL_ONE_TOTAL_CLOCKWISE_DROP_POWER * n_sh : o
            + (optics.RING_OUTPUT_ROW_LEVEL_ONE_TOTAL_CLOCKWISE_DROP_POWER + 1) * n_sh
        ],
        packed_f[
            o
            + optics.RING_OUTPUT_ROW_LEVEL_ZERO_TOTAL_CLOCKWISE_DROP_POWER * n_sh : o
            + (optics.RING_OUTPUT_ROW_LEVEL_ZERO_TOTAL_CLOCKWISE_DROP_POWER + 1) * n_sh
        ],
        ring_float[RF_P_BG],
        ring_float[RF_T_PD],
        ring_float[RF_T_ADC],
        ring_int[RI_PGA],
        mo_pr,
        mo_pw,
        mo_pga,
        mo_shot,
        dp_bs_tau,
        ring_float[RF_MU1],
        ring_float[RF_MU0],
        ring_float[RF_SIG1],
        ring_float[RF_SIG0],
        dp_bs_stia,
        dp_rin,
    )
    physics_monitor_bit_window_for_world(
        k,
        dp_win_bits,
        dp_mode,
        ring_float[RF_DENS],
        ring_float[RF_MU1],
        ring_float[RF_MU0],
        ring_float[RF_SIG1],
        ring_float[RF_SIG0],
        ring_int[RI_BS_THR],
        dp_words,
        dp_pre,
        dp_period,
        ring_int[RI_DP_BITPOS],
        dp_key,
        ring_int[RI_BS_ABOVE],
        ring_int[RI_BS_N1],
        ring_int[RI_BS_A1],
        ring_int[RI_BS_A0],
    )
    packing_released_observation(
        obs,
        obs_map,
        k,
        active,
        mo_samples,
        mo_ticks,
        ring_int[RI_MO_COUNT],
        ring_int[RI_MO_LATEST],
        ring_bool[RB_MO_VALID],
        ring_bool[RB_MO_OVER],
        ring_bool[RB_MO_NEW],
        ts_latest,
        ts_new,
        ring_int[RI_RB_V],
        ring_int[RI_RB_I],
        ring_bool[RB_RB_NEW],
        ring_int[RI_DP_ONES],
        ring_int[RI_DP_BITS],
        ring_int[RI_BS_ABOVE],
        True,
        ring_int[RI_DP_ERR],
        ring_bool[RB_ERR_VALID],
        ring_int[RI_HE_REG],
        ring_int[RI_BI_REG],
    )
    for n in range(n_r):
        ring_int[RI_DP_ONES, n] = 0
        ring_int[RI_DP_BITS, n] = 0


# run the fast kernel on monitor samples released by k, before the controller step.
# deliver the oldest unseen sample from each ring, at most one per call.
# mark dropped samples
# seen and skip them.
# repeat while any ring has another sample with release tick <= k.
# release tick equals sample tick plus ADC latency.
# fobs = [tick, N, new[N], code[N], sample_tick[N]] uses mrm.control.api FO_* fields.
# fact = [heater offset[N], bias offset[N]] (codes) stays held until the next call.
# add offsets to latched registers before the DAC FIFOs.
# keep samples queued for the controller edge's sensor release.
@njit(cache=True)
def _fast_tick(fast_fn, P, S, b, k):
    _fast_tick_a(fast_fn, k, P.n_rings, _world_row(P.mo_lat, b), S.fobs[b], S.ring_int[b], S.mo_fv[b], S.mo_fr[b],
                 S.mo_fm[b], _world_row(S.ctrl_p_i64, b), _world_row(S.ctrl_p_f64, b), S.ctrl_s_i64[b], S.ctrl_s_f64[b],
                 S.fact[b], S.world_int[b])


# run `_fast_tick` on one world's arrays without the numba runtime.
# fv, fr and fm hold FIFO values, release ticks and [head, count].
# fo is the fast observation.
@njit(cache=True, _nrt=False)
def _fast_tick_a(fast_fn, k, n_r, lat, fo, ring_int, fv, fr, fm, ctrl_p_i64, ctrl_p_f64, ctrl_s_i64, ctrl_s_f64, fact,
                 world_int):
    cap = fv.shape[1]
    while True:
        any_new = False
        fo[FO_TICK] = k
        fo[FO_N] = n_r
        for n in range(n_r):
            fo[FO_HEADER + n] = 0                    # new-sample flag of ring n
            fo[FO_HEADER + n_r + n] = 0              # its ADC code
            fo[FO_HEADER + 2 * n_r + n] = 0          # its sample tick
            h = fm[n, 0]
            cnt = fm[n, 1]
            for i in range(cnt):
                idx = (h + i) % cap
                rel = fr[n, idx]
                if rel > k:
                    break
                if rel <= ring_int[RI_FAST_SEEN, n]:
                    continue
                val = fv[n, idx]
                ring_int[RI_FAST_SEEN, n] = rel
                if ((val >> SAMPLE_FLAG_SHIFT) & SAMPLE_DROPPED) != 0:
                    continue
                fo[FO_HEADER + n] = 1
                fo[FO_HEADER + n_r + n] = val & SAMPLE_CODE_MASK
                fo[FO_HEADER + 2 * n_r + n] = rel - lat
                any_new = True
                break
        if not any_new:
            break
        fast_fn(ctrl_p_i64, ctrl_p_f64, ctrl_s_i64, ctrl_s_f64, fo, fact)
        world_int[WI_FAST_CALLS] += 1


# copy latched heater and bias registers (codes) into held command act after a controller reset.
# mrm.control.api requires the held command to match these registers before the next step.
@njit(cache=True, _nrt=False)
def _sync_act_a(act, act_map, he_reg, bi_reg):
    for i in range(act_map.shape[0]):
        o = act_map[i, AM_OFFSET]
        for j in range(act_map[i, AM_SIZE]):
            if act_map[i, AM_DST] == DST_HEATER:
                act[o + j] = he_reg[j]
            elif act_map[i, AM_DST] == DST_BIAS:
                act[o + j] = bi_reg[j]


# record the world's first out-of-range command before clipping.
# write its tick, act_i64 index and value to world_int[WI_SAT_FIRST_*].
# the runner uses them to raise ActionRangeError when the experiment sets `on_out_of_range: error`.
@njit(cache=True, _nrt=False)
def _first_out_of_range_a(act, act_map, world_int, k):
    for i in range(act_map.shape[0]):
        o = act_map[i, AM_OFFSET]
        lo = act_map[i, AM_MIN]
        hi = act_map[i, AM_MAX]
        for j in range(act_map[i, AM_SIZE]):
            v = act[o + j]
            if v < lo or v > hi:
                world_int[WI_SAT_FIRST_TICK] = k
                world_int[WI_SAT_FIRST_ELEM] = o + j
                world_int[WI_SAT_FIRST_VAL] = v
                return


# clip held commands, count clipped elements and queue the command for tick k + latency.
# clip act itself so the next controller call sees its clipped command.
# also record the first out-of-range element in world_int[WI_SAT_FIRST_*].
# a full pipeline increments WI_PIPE_OVER.
@njit(cache=True, _nrt=False)
def _push_act_a(act, act_map, sat, pipe_vals, pipe_ticks, pipe_meta, world_int, k, latency):
    if world_int[WI_SAT_FIRST_TICK] < 0:
        _first_out_of_range_a(act, act_map, world_int, k)
    world_int[WI_SAT_TOTAL] += validation_clip_actuator_codes(act, act_map, sat)
    if not io_enqueue_command_vector(pipe_vals, pipe_ticks, pipe_meta, act, k + latency):
        world_int[WI_PIPE_OVER] += 1


# return the ring updated at this controller edge, or -1 for all rings.
# under round_robin, use j % N with j = world_int[WI_EDGE_IDX], counted from controller phase.
# simultaneous scheduling updates all rings.
# controller_interface.schedule selects the mode.
@njit(cache=True, _nrt=False)
def _active_ring(world_int, schedule, n_r):
    if schedule != 0 and n_r > 0:
        return world_int[WI_EDGE_IDX] % n_r
    return np.int64(-1)


# save the held command before a round-robin controller edge writes it.
# save is S.act_popped[b].
# its pipeline-pop use comes after the edge, so this storage is free.
@njit(cache=True, _nrt=False)
def _round_robin_save_a(act, save):
    for i in range(act.shape[0]):
        save[i] = act[i]


# keep only the active ring's changes in each per-ring command channel.
# AM_PER_RING marks these channels in act_map.
# restore every other ring's saved command.
# apply line and global channels in full, as mrm.control.api.CompositeController does.
@njit(cache=True, _nrt=False)
def _round_robin_apply_a(act, save, act_map, active):
    for i in range(act_map.shape[0]):
        if act_map[i, AM_PER_RING] == 0:
            continue
        o = act_map[i, AM_OFFSET]
        for j in range(act_map[i, AM_SIZE]):
            if j != active:
                act[o + j] = save[o + j]


# set the next controller edge at phase_tick + j period + jitter (ticks).
# increment edge index j first.
# mrm.core.timing.edge_jitter supplies the keyed jitter.
@njit(cache=True, _nrt=False)
def _advance_edge_a(world_int, phase_tick, period, jitter, key_sched):
    j = world_int[WI_EDGE_IDX] + 1
    world_int[WI_EDGE_IDX] = j
    e = phase_tick + j * period
    if jitter > 0:
        e += edge_jitter(key_sched, j, jitter)
    world_int[WI_EDGE_NEXT] = e


# truth and oracle
# write one world's truth arrays at the end of the last step.
# truth has shape (N_TR, N), with rows from mrm.sim.metrics.TRUTH_FIELDS.
# truth_line (3, L) holds chip input power (W), bus output power (W) and wavelength (m).
# also update RF_DET (m), RI_ORDER, RI_LINE_ON and RB_WRONG against the declared line.
# controllers never receive truth.
# pw = P.mo_pw[b], mo_pr = P.mo_pr[b], ring_phase = P.ph_ring[b] and fwhm_b = P.fwhm_hz[b].
# with_db also computes er_db and il_db when records or the block's final output need them.
# dark_known reuses the monitor's RF_I_DARK (A), else compute it here.
# ws (3, N) is scratch.
# run `resonance_detuning` Newton iterations for all rings in lockstep.
# each ring keeps its own iterate sequence and fixed-point stop, so independent division chains overlap while preserving every result.
@njit(cache=True, _nrt=False, inline="always")
def _truth_a(
    n_r,
    n_l,
    ring_float,
    ring_int,
    ring_bool,
    truth,
    line_float,
    truth_line,
    t_base,
    packed_f,
    packed_i,
    pw,
    mo_pr,
    ring_phase,
    junction,
    fwhm_b,
    wrong_window,
    assign_mode,
    with_db,
    dark_known,
    ws,
):
    ring_rows, line_rows = _input_row_views(packed_f, packed_i)
    phi0r, phi1r, dpl = (
        line_rows[optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ZERO_REFERENCE_ROUND_TRIP_PHASE],
        line_rows[optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ONE_REFERENCE_ROUND_TRIP_PHASE],
        line_rows[optics.SELF_HEATING_RING_LINE_ROW_PHASE_RESONANCE_WAVELENGTH_DERIVATIVE],
    )
    tref, s0v, betav = (
        ring_rows[optics.SELF_HEATING_RING_ROW_REFERENCE_TEMPERATURE],
        ring_rows[optics.SELF_HEATING_RING_ROW_REFERENCE_THERMAL_TUNING_SLOPE],
        ring_rows[optics.SELF_HEATING_RING_ROW_RELATIVE_THERMAL_TUNING_CURVATURE],
    )
    out_rl, out_r, out_l = _output_row_views(packed_f, packed_i)
    o_fwhm = _ext_offset(packed_i, E_FWHM)
    # per ring - line search, exact detuning of the declared line, truth fields
    for n in range(n_r):
        dT = ring_float[RF_T_RING, n] - tref[n]
        shift = s0v[n] * (dT + 0.5 * betav[n] * dT * dT)  # thermal shift (m) from T_ref (the previous T_ring)
        dl = ring_int[RI_DECL, n]
        best = -1
        best_d = _INF
        order_decl = 0
        o_fw = o_fwhm + n * n_l
        for l in range(n_l):
            dpl_nl = dpl[n, l]
            ph = 0.5 * (phi0r[n, l] + phi1r[n, l]) + dpl_nl * shift
            m = math.floor(ph / _TWO_PI + 0.5)
            num = ph - _TWO_PI * m
            if l == dl:
                order_decl = np.int64(m)
            lim = (
                wrong_window * packed_f[_as_unsigned_array_index(o_fw + l)]
            )  # window x linewidth lam_l^2 fwhm_hz / c (m)
            # d = num / dpl = lambda_res - lambda_line (m, first order in d).
            # the division runs only for a line that can be inside the window - |num| > lim |dpl| (1 + 1e-12) gives fl(|num / dpl|) > lim, so the skipped lines are exactly the ones that the test below rejects (bit-identical).
            if abs(num) <= lim * abs(dpl_nl) * (1.0 + 1e-12):
                d = num / dpl_nl
                if abs(d) <= lim and abs(d) < best_d:
                    best_d = abs(d)
                    best = l
        # compute the declared line's exact detuning for the nearest order.
        # shift the cold curve by the mean junction shift of the two NRZ levels at T_ref, plus the thermal shift since T_ref.
        # resonance_detuning(ring_phase[n], lam_l, 0.5 (j0 + j1) + shift, order) = x_m - x_end.
        # the lockstep Newton loop below computes x_m.
        ring_int[RI_ORDER, n] = order_decl
        ring_int[RI_LINE_ON, n] = best
        x_end = line_float[LF_LAM, _as_unsigned_array_index(dl)] - (
            0.5 * (junction[_JUNCTION_SHIFT, n, 0] + junction[_JUNCTION_SHIFT, n, 1]) + shift
        )
        ws[0, n] = x_end  # ws rows - x_end, the Newton iterate x, 1.0 while the ring iterates
        ws[1, n] = x_end
        ws[2, n] = 1.0
    # cold_coordinate(ring_phase[n], x_end, order) of every ring, in lockstep
    for _ in range(5):
        busy = False
        for n in range(n_r):
            if ws[2, n] == 0.0:
                continue
            lam_r = ring_phase[n, phase.RING_PARAMETER_COLUMN_COLD_RESONANCE_WAVELENGTH]
            ne = ring_phase[n, phase.RING_PARAMETER_COLUMN_EFFECTIVE_INDEX]
            ng = ring_phase[n, phase.RING_PARAMETER_COLUMN_GROUP_INDEX]
            dng = ring_phase[n, phase.RING_PARAMETER_COLUMN_GROUP_INDEX_WAVELENGTH_DERIVATIVE]
            ln = ring_phase[n, phase.RING_PARAMETER_COLUMN_ROUND_TRIP_LENGTH]
            x = ws[1, n]
            dd = x - lam_r
            n_x = ne + (ne - ng) * dd / lam_r - 0.5 * dng * dd * dd / lam_r
            ng_x = ng + dng * dd + 0.5 * dng * dd * dd / lam_r
            g = n_x * ln / x - float(ring_int[RI_ORDER, n])
            x_new = x + g * x * x / (ng_x * ln)
            if x_new == x:
                ws[2, n] = 0.0  # an exact fixed point (cold_coordinate stops here)
            else:
                ws[1, n] = x_new
                busy = True
        if not busy:
            break
    # truth fields
    for n in range(n_r):
        dl = ring_int[RI_DECL, n]
        dlu = _as_unsigned_array_index(dl)
        lam_l = line_float[LF_LAM, dlu]
        det_decl = ws[1, n] - ws[0, n]
        order_decl = ring_int[RI_ORDER, n]
        best = ring_int[RI_LINE_ON, n]
        ring_float[RF_DET, n] = det_decl
        hw = 0.5 * lam_l * lam_l * fwhm_b[n] / C0
        truth[TR_T_RING, n] = ring_float[RF_T_RING, n]
        truth[TR_T_HEATER, n] = ring_float[RF_T_HEATER, n]
        truth[TR_T_PD, n] = ring_float[RF_T_PD, n]
        truth[TR_P_HEATER, n] = ring_float[RF_HE_P, n]
        pabs = out_r[optics.RING_OUTPUT_ROW_TOTAL_ABSORBED_POWER, n]
        ring_float[RF_P_ABS, n] = pabs
        truth[TR_P_ABS, n] = pabs
        truth[TR_LAM_RES, n] = lam_l + det_decl
        truth[TR_DET, n] = det_decl
        truth[TR_DET_HW, n] = det_decl / hw
        truth[TR_P_DROP, n] = out_r[optics.RING_OUTPUT_ROW_TOTAL_CLOCKWISE_DROP_POWER, n]
        i_sig = (
            pw[PW_GAIN_SCALE]
            * mo_pr[n, PR_RESP]
            * (
                out_r[optics.RING_OUTPUT_ROW_TOTAL_CLOCKWISE_DROP_POWER, n]
                + mo_pr[n, PR_BG] * ring_float[RF_P_BG, n]
            )
        )
        if dark_known:
            truth[TR_I_MON, n] = i_sig + ring_float[RF_I_DARK, n]
        else:
            truth[TR_I_MON, n] = i_sig + physics_photodiode_dark_current(
                pw[PW_DARK_I0], ring_float[RF_T_PD, n], pw[PW_DARK_T0], pw[PW_DARK_EA]
            )
        pin = out_rl[optics.RING_LINE_OUTPUT_ROW_INPUT_POWER, n, dlu]
        t1 = out_rl[optics.RING_LINE_OUTPUT_ROW_LEVEL_ONE_THROUGH_POWER, n, dlu]
        t0 = out_rl[optics.RING_LINE_OUTPUT_ROW_LEVEL_ZERO_THROUGH_POWER, n, dlu]
        truth[TR_P_IN, n] = pin
        truth[TR_OMA, n] = ring_float[RF_OMA, n]
        rel = abs(t1 - t0) / pin if pin > 0.0 else 0.0
        truth[TR_RELOMA, n] = rel
        if with_db:
            hi = t1 if t1 > t0 else t0
            lo = t0 if t1 > t0 else t1
            truth[TR_ER, n] = 10.0 * math.log10(hi / lo) if lo > 0.0 else _INF
            truth[TR_IL, n] = -10.0 * math.log10(hi / pin) if (pin > 0.0 and hi > 0.0) else _INF
        truth[TR_CODE, n] = ring_int[RI_HE_REG, n]
        truth[TR_BIAS, n] = ring_float[RF_BI_VAVG, n]
        truth[TR_ORDER, n] = order_decl
        truth[TR_T_BASE, n] = t_base
        truth[TR_MON_CODE, n] = ring_int[RI_MO_LATEST, n]
        truth[TR_ORACLE, n] = ring_float[RF_ORACLE, n]
        truth[TR_DECL, n] = dl
        truth[TR_BER, n] = ring_float[
            RF_BER, n
        ]  # ber_from_oma of ring_float[RF_OMA], set with it (_world_loop)
    # wrong line against the declared assignment (metrics.allowed_assignments)
    for n in range(n_r):
        lo_ = ring_int[RI_LINE_ON, n]
        w = False
        if lo_ >= 0 and assign_mode == 0:
            w = lo_ != ring_int[RI_DECL, n]
        elif lo_ >= 0 and assign_mode == 1:
            off = (lo_ - ring_int[RI_DECL, n]) % n_l
            # the common (most frequent) offset of the rings that sit on a line - a barrel shift is allowed (PAT-1)
            best_c = -1
            best_o = 0
            for m in range(n_r):
                lm = ring_int[RI_LINE_ON, m]
                if lm < 0:
                    continue
                om = (lm - ring_int[RI_DECL, m]) % n_l
                c = 0
                for q in range(n_r):
                    lq = ring_int[RI_LINE_ON, q]
                    if lq >= 0 and (lq - ring_int[RI_DECL, q]) % n_l == om:
                        c += 1
                if c > best_c or (c == best_c and om < best_o):
                    best_c = c
                    best_o = om
            w = off != best_o
        ring_bool[RB_WRONG, n] = w
        truth[TR_LINE_ON, n] = lo_
    for l in range(n_l):
        truth_line[0, l] = line_float[LF_PCHIP, l]  # chip input power (W)
        truth_line[1, l] = out_l[optics.LASER_LINE_OUTPUT_ROW_BUS_OUTPUT_POWER, l]  # bus output power (W)
        truth_line[2, l] = line_float[LF_LAM, l]  # line wavelength (m)


# write world b's end-of-step truth through the tuple-based interface to `_truth_a`.
@njit(cache=True)
def truth_row(P, S, b):
    _truth_a(P.n_rings, P.n_lines, S.ring_float[b], S.ring_int[b], S.ring_bool[b], S.truth[b], S.line_float[b],
             S.truth_line[b], S.world_float[b, WF_T_BASE1], S.selfheat_float[b], P.selfheat_int[b], P.mo_pw[b],
             P.mo_pr[b], P.ph_ring[b], S.junction[b], P.fwhm_hz[b], P.wrong_window, P.assign_mode, True, False,
             np.empty((3, P.n_rings)))


# find each ring's best current relative OMA over a heater-detuning scan.
# scan the mean resonance over +-1.5 FWHM.
# maximize |T1 - T0| at the declared line's through
# port where static self-heating loop gain G dP_abs/dlambda_res < 1.
# G = s(T) Z_opt,self (m/W).
# only the declared line's absorption slope counts.
# other lines are assumed at least 2.29 nm away.
# RF_ORACLE_UNR stores the maximum without the stability limit.
# preserve the NRZ phase difference and use the plant's exact ring model at each scan point.
# P.lock_ref_mode = 1 writes the best stable detuning to S.m_ref (m).
# if no point is stable, use the unrestricted maximum.
# refine with a parabola through neighboring points and convert with `cold_coordinate`.
# this is the oracle lock reference in mrm.sim.metrics.
@njit(cache=True)
def _oracle(P, S, b):
    _oracle_a(P.n_rings, S.ring_float[b], S.ring_int[b], S.selfheat_float[b], P.selfheat_int[b], S.oracle_phi[b],
              S.oracle_k2t[b], S.oracle_k2d[b], S.oracle_amp[b], S.oracle_trt[b], S.oracle_psi[b], S.oracle_res0[b],
              S.oracle_res1[b], S.oracle_cw[b], S.oracle_fw[b], S.line_float[b], P.ph_ring[b], S.junction[b],
              P.fwhm_hz[b], P.z_opt_self[b], P.use_tcmt, P.m_orders, P.lock_ref_mode, S.m_ref[b])


# run `_oracle` on one world's arrays without the numba runtime.
# phi, rk2t, rk2d, ra, rtrt and rpsi (n_pts,) hold scan-point ring inputs.
# res0 and res1 hold RING_RESPONSE_* response rows at each NRZ level.
# cw and fw are workspaces.
# all are scratch arrays from S.oracle_*.
@njit(cache=True, _nrt=False)
def _oracle_a(
    n_r,
    ring_float,
    ring_int,
    packed_f,
    packed_i,
    phi,
    rk2t,
    rk2d,
    ra,
    rtrt,
    rpsi,
    res0,
    res1,
    cw,
    fw,
    line_float,
    ring_phase,
    junction,
    fwhm_b,
    z_opt_b,
    use_tcmt,
    m_orders,
    lock_ref_mode,
    m_ref,
):
    (
        _p_in,
        _bus_t2,
        _bus_t2_out,
        _p1,
        phi0r,
        phi1r,
        _phi0,
        _phi1,
        a0,
        a1,
        e0,
        e1,
        psi,
        k2t,
        k2d,
        trt,
        dpl,
        tref,
        s0v,
        betav,
        rbk,
        _p_cur,
        out_rl,
        _out_r,
        _out_l,
        _cw,
        _fw,
        _bus_order,
        _bus_pos,
    ) = optics.packing_view_self_heating_optical_state(packed_f, packed_i)
    npts = phi.shape[0]
    for n in range(n_r):
        dl = ring_int[RI_DECL, n]
        lam = line_float[LF_LAM, dl]
        fwhm = lam * lam * fwhm_b[n] / C0
        dphi = phi1r[n, dl] - phi0r[n, dl]
        mean = 0.5 * (phi0r[n, dl] + phi1r[n, dl])
        m = math.floor(mean / _TWO_PI + 0.5)
        temperature_change_k = ring_float[RF_T_RING, n] - tref[n]
        tuning_slope_m_per_k = s0v[n] * (1.0 + betav[n] * temperature_change_k)
        self_heating_gain_m_per_w = (
            z_opt_b[n] * tuning_slope_m_per_k
        )  # static resonance shift per absorbed power (m/W)
        pin = out_rl[optics.RING_LINE_OUTPUT_ROW_INPUT_POWER, n, dl]
        q1 = (
            ring_float[RF_RHO, n]
            if packed_i[optics.SELF_HEATING_HEADER_INDEX_TWO_DATA_LEVELS_FLAG] != 0
            else 0.0
        )
        for lvl in range(2):
            for i in range(npts):
                d = (-1.5 + 3.0 * i / (npts - 1)) * fwhm
                phi[i] = _TWO_PI * m + dpl[n, dl] * d + (-0.5 if lvl == 0 else 0.5) * dphi
                rk2t[i] = k2t[n, dl]
                rk2d[i] = k2d[n, dl]
                ra[i] = a0[n, dl] if lvl == 0 else a1[n, dl]
                rtrt[i] = trt[n, dl]
                rpsi[i] = psi[n, dl]
            optics.physics_evaluate_ring_response_per_input_watt(
                phi,
                rpsi,
                rk2t,
                rk2d,
                ra,
                rtrt,
                rbk[n],
                use_tcmt != 0,
                m_orders,
                True,
                cw,
                fw,
                res0 if lvl == 0 else res1,
            )
        best = 0.0
        best_u = 0.0
        i_best = -1
        i_best_u = 0
        for i in range(npts):
            rel = abs(
                res1[optics.RING_RESPONSE_ROW_THROUGH_POWER_FRACTION, i]
                - res0[optics.RING_RESPONSE_ROW_THROUGH_POWER_FRACTION, i]
            )
            d_absorbed_power_d_resonance_wavelength = (
                pin
                * (
                    (1.0 - q1)
                    * e0[n, dl]
                    * res0[
                        optics.RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION_ROUND_TRIP_PHASE_DERIVATIVE, i
                    ]
                    + q1
                    * e1[n, dl]
                    * res1[
                        optics.RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION_ROUND_TRIP_PHASE_DERIVATIVE, i
                    ]
                )
                * dpl[n, dl]
            )
            if rel > best_u:
                best_u = rel
                i_best_u = i
            if self_heating_gain_m_per_w * d_absorbed_power_d_resonance_wavelength < 1.0 and rel > best:
                best = rel
                i_best = i
        ring_float[RF_ORACLE, n] = best
        ring_float[RF_ORACLE_UNR, n] = best_u
        if lock_ref_mode == 1:
            ib = i_best if i_best >= 0 else i_best_u
            d_ib = (-1.5 + 3.0 * ib / (npts - 1)) * fwhm
            # the scan step is 0.02 FWHM (~7 pm in g26) - refine the maximum by the vertex of the parabola through ib and its neighbours when they lie on the same side of the stability limit (a lock reference must be finer than the 5 pm lock threshold)
            if ib > 0 and ib < npts - 1:
                ok = True
                if i_best >= 0:
                    for j in (ib - 1, ib + 1):
                        sl = (
                            pin
                            * (
                                (1.0 - q1)
                                * e0[n, dl]
                                * res0[
                                    optics.RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION_ROUND_TRIP_PHASE_DERIVATIVE,
                                    j,
                                ]
                                + q1
                                * e1[n, dl]
                                * res1[
                                    optics.RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION_ROUND_TRIP_PHASE_DERIVATIVE,
                                    j,
                                ]
                            )
                            * dpl[n, dl]
                        )
                        if not self_heating_gain_m_per_w * sl < 1.0:
                            ok = False
                if ok:
                    ym = abs(
                        res1[optics.RING_RESPONSE_ROW_THROUGH_POWER_FRACTION, ib - 1]
                        - res0[optics.RING_RESPONSE_ROW_THROUGH_POWER_FRACTION, ib - 1]
                    )
                    y0 = abs(
                        res1[optics.RING_RESPONSE_ROW_THROUGH_POWER_FRACTION, ib]
                        - res0[optics.RING_RESPONSE_ROW_THROUGH_POWER_FRACTION, ib]
                    )
                    yp = abs(
                        res1[optics.RING_RESPONSE_ROW_THROUGH_POWER_FRACTION, ib + 1]
                        - res0[optics.RING_RESPONSE_ROW_THROUGH_POWER_FRACTION, ib + 1]
                    )
                    den = ym - 2.0 * y0 + yp
                    if den < 0.0:
                        off = 0.5 * (ym - yp) / den
                        off = -0.5 if off < -0.5 else (0.5 if off > 0.5 else off)
                        d_ib = d_ib + off * 3.0 / (npts - 1) * fwhm
            # scan point d_ib has the mean phase 2 pi m + dpl d_ib at the line - its exact detuning is x_m - x(phase)
            x_now = lam - (
                0.5 * (junction[_JUNCTION_SHIFT, n, 0] + junction[_JUNCTION_SHIFT, n, 1])
                + s0v[n]
                * (temperature_change_k + 0.5 * betav[n] * temperature_change_k * temperature_change_k)
            )
            x_m = cold_coordinate(ring_phase[n], x_now, float(m))
            m_ref[n] = x_m - cold_coordinate(ring_phase[n], x_m, m + dpl[n, dl] * d_ib / _TWO_PI)


# auto substep policy
# return the largest allowed power-of-two step h (ticks) at tick k.
# stop at the next controller edge, command latch, record window, BER window, oracle tick or bias-noise redraw when its period exceeds one tick.
# force one tick during the laser ramp, with a fast kernel, dac_glitch offset, and when a latch changes a DAC register.
# both DAC paths must have no pending write and must have reached their targets.
# their FIFO entries must match the held registers.
# base temperature, XPU rise and aggressor power use a first-order hold and must stay linear.
# all other scenario signals must stay constant.
# scen_next_break_b bounds these intervals.
# the previous detuning rate times h must not exceed sim.max_detuning_step_pm.
# the previous absorbed-power change must be within au_pabs_tol relative tolerance.
# two forward guards limit the response to a new disturbance.
# a changed held signal or a first-order-hold slope change of more than half forces one tick.
# h can at most double from the previous step.
# after reset, start with one tick while the rate estimate develops.
@njit(cache=True)
def _auto_substep(P, S, b, k, k_end):
    bb = b if P.sc_comp_f.shape[0] > 1 else 0
    return _auto_substep_a(k, k_end, P.n_rings, P.fast_on, P.au_max_pow, P.reset_protocol, P.ramp_ticks, P.oracle_on,
                           P.bi_noise_per, _world_row(P.bi_noise, b), P.au_max_det, P.au_pabs_tol,
                           S.world_int[b], S.world_float[b], S.ring_int[b], S.ring_int8[b], S.ring_float[b],
                           S.ring_bool[b], S.pipe_meta[b], S.pipe_ticks[b], S.he_fifo[b], S.bi_fifo[b], P.sc_sig_i,
                           P.sc_sig_f, P.sc_def, P.sc_comp, P.sc_comp_i, P.sc_comp_f[bb], P.sc_tab[bb], P.sc_keys[b],
                           S.sc_cache[b], S.sc_vp[b], S.sc_v0[b], S.sc_v1[b], S.sc_va[b], P.rec_i, S.rec_idx[b],
                           S.rec_cnt[b], P.mp_i, S.m_ai[b])


# apply `_auto_substep` rules to one world's arrays in the same order.
# the held-signal check evaluates the scenario with generators.scen_eval_b, as `_scenario_eval` does.
# the array interface avoids copying KParams and KState descriptors each tick.
@njit(cache=True, _nrt=False)
def _auto_substep_a(k, k_end, n_rings, fast_on, au_max_pow, reset_protocol, ramp_ticks, oracle_on,
                    bi_noise_per, bi_noise, au_max_det, au_pabs_tol, world_int, world_float, ring_int, ring_int8,
                    ring_float, ring_bool, pipe_meta, pipe_ticks, he_fifo, bi_fifo, sc_sig_i, sc_sig_f, sc_def, sc_comp,
                    sc_comp_i, sc_comp_f, sc_tab, sc_keys, sc_cache, sc_vp, sc_v0, sc_v1, sc_va, rec_i, rec_idx,
                    rec_cnt, mp_i, m_ai):
    if fast_on != 0:
        return 1
    hmax = np.int64(1) << au_max_pow
    lim = k_end - k
    e = world_int[WI_EDGE_NEXT] - k
    if e > 0 and e < lim:
        lim = e
    meta = pipe_meta                       # [head, count] of the controller pipeline
    if meta[1] > 0:
        t = pipe_ticks[meta[0]] - k        # ticks until the next queued command latches
        if t <= 0:
            return 1
        if t < lim:
            lim = t
    if reset_protocol == 0 and ramp_ticks > 0 and k - world_int[WI_K_RESET] < ramp_ticks:
        return 1
    if world_int[WI_ORACLE_NEXT] - k > 0 and world_int[WI_ORACLE_NEXT] - k < lim and oracle_on != 0:
        lim = world_int[WI_ORACLE_NEXT] - k
    # allow at most twice the previous step length while the detuning rate estimate develops
    g2 = 2 * world_int[WI_LAST_H]
    if g2 < lim:
        lim = g2
    if lim < 2:
        return 1
    if not electrical.validation_actuator_at_rest(ring_int[RI_HE_REG], ring_int8[R8_HE_HAS], he_fifo, ring_float[RF_HE_YS],
                                             ring_float[RF_HE_YO], ring_float[RF_HE_UT], 1e-9):
        return 1
    if not electrical.validation_actuator_at_rest(ring_int[RI_BI_REG], ring_int8[R8_BI_HAS], bi_fifo, ring_float[RF_BI_YS],
                                             ring_float[RF_BI_YO], ring_float[RF_BI_VT], 1e-9):
        return 1
    for n in range(n_rings):
        if ring_int[RI_HE_ADD, n] != 0:
            return 1
        # a command latched at this tick changes the register - one tick first
        if ring_bool[RB_VAL_H, n] and ring_int[RI_HE_CMD, n] != ring_int[RI_HE_REG, n]:
            return 1
        if ring_bool[RB_VAL_B, n] and ring_int[RI_BI_CMD, n] != ring_int[RI_BI_REG, n]:
            return 1
    # bias-DAC noise - never across a redraw when it is redrawn less often than every tick (with a per-tick redraw the draw of the first tick is held over the substep, a stated approximation)
    if bi_noise_per > 1:
        nz = bi_noise
        on = False
        for n in range(nz.shape[0]):
            if nz[n] != 0.0:
                on = True
        if on:
            nxt = (k // bi_noise_per + 1) * bi_noise_per - k
            if nxt < lim:
                lim = nxt
    # start a new scenario event at k with one tick
    hp = world_int[WI_LAST_H]
    if hp < 1:
        hp = 1
    vp = sc_vp
    v0 = sc_v0
    v1 = sc_v1
    for s in range(sc_sig_i.shape[0]):
        if sc_sig_i[s, _SI_NC] == 0:
            continue
        off = sc_sig_i[s, _SI_OFF]
        foh = s == _SIG_T_BASE or s == _SIG_XPU_RISE or s == _SIG_AGGRESSOR
        for j in range(sc_sig_i[s, generators.SI_WIDTH]):
            a = vp[off + j]
            c = v0[off + j]
            if foh:
                # a kink - the slope per tick changed by more than half (a ramp starts, ends or reverses).
                # the smooth curvature of a sine or rect_sine between its scenario breaks does not count, and changes below 1e-12 of the value per tick (0.3 mK/s at 300 K) are float noise
                s_prev = (c - a) / hp
                s_now = v1[off + j] - c
                ds = abs(s_now - s_prev)
                if ds > 0.5 * max(abs(s_now), abs(s_prev)) and ds > 1e-12 * abs(c):
                    return 1
            elif not (a == c or (a != a and c != c)):
                return 1
    # scenario - FOH signals (base temperature, XPU rise, aggressor power) must stay linear.
    # every other active signal must stay constant (held over the substep)
    for s in range(sc_sig_i.shape[0]):
        if sc_sig_i[s, _SI_NC] == 0:
            continue
        kb = generators.scen_next_break_b(s, k, sc_comp, sc_sig_i, sc_comp_i, sc_comp_f, sc_tab)
        if kb - k < lim:
            lim = kb - k
        if lim < 2:
            return 1
    # detuning-rate and P_abs criteria from the previous substep
    rate = world_float[WF_RATE]
    if rate > 0.0:
        hr = au_max_det / rate
        if hr < lim:
            lim = np.int64(hr) if hr >= 1.0 else 1
    for n in range(n_rings):
        pa = ring_float[RF_P_ABS, n]
        pp_ = ring_float[RF_PABS_PREV, n]
        sc = max(abs(pa), abs(pp_))
        if sc > 0.0 and abs(pa - pp_) > au_pabs_tol * sc:
            return 1
    # record windows (while the record still records) and BER windows - a substep never straddles one
    for r in range(rec_i.shape[0]):
        if rec_idx[r] >= rec_i[r, _REC_SAMPLES]:
            continue
        dec = rec_i[r, _REC_DECIMATION]
        left = dec - rec_cnt[r]
        if left < lim:
            lim = left
    win = mp_i[MPI_BER_WIN]
    if win > 0:
        left = win - m_ai[0, AI_WIN_TICKS]
        if left > 0 and left < lim:
            lim = left
    if lim > hmax:
        lim = hmax
    h = np.int64(1)
    while h * 2 <= lim:
        h *= 2
    if h > 1:
        # held scenario signals must not change over [k, k + h] - compare the values at k + h with those at k
        va = sc_va
        for i in range(va.shape[0]):
            va[i] = sc_v1[i]
        generators.scen_eval_b(k + h, sc_comp, sc_sig_i, sc_sig_f, sc_def, sc_comp_i, sc_comp_f, sc_tab, sc_keys,
                               sc_cache, va)
        while h > 1:
            ok = True
            for s in range(sc_sig_i.shape[0]):
                if sc_sig_i[s, _SI_NC] == 0 or s == _SIG_T_BASE or s == _SIG_XPU_RISE or s == _SIG_AGGRESSOR:
                    continue
                off = sc_sig_i[s, _SI_OFF]
                for e in range(sc_sig_i[s, generators.SI_WIDTH]):
                    a = sc_v0[off + e]
                    c = va[off + e]
                    if not (a == c or (a != a and c != c)):
                        ok = False
            if ok:
                break
            h //= 2
            generators.scen_eval_b(k + h, sc_comp, sc_sig_i, sc_sig_f, sc_def, sc_comp_i, sc_comp_f, sc_tab, sc_keys,
                                   sc_cache, va)
    return h




# the world block
# passing KParams and KState copies about 270 array descriptors.
# take the tuples once in _world_block, which allocates views, tables and scratch arrays with the numba runtime.
# pass these arrays to _world_loop and its per-tick helpers.
# tuple wrappers remain for external callers and to document the array interfaces.
#
# _world_loop and its hot helpers use _nrt=False to avoid per-call array reference counting.
# follow these rules -
# allocate only in setup functions with the numba runtime.
# inline view-returning helpers so a runtime-free caller does not retain an unreleased array reference.
# a callee with the runtime must not make argument views.
# numba 0.68 leaks a reference per block in that case.
# pass views into the callee or compile it without the runtime.
# test_kernel_releases_every_array in tests/verification/test_kernel_parity.py checks array reference release.
# advance world b from k0 by up to n_ticks ticks and return the count advanced.
# prepare this world's array views, thermal tables and scratch arrays once per block.
# then call `_world_loop` for the plant event order.
@njit(cache=True)
def _world_block(step_fn, fast_fn, b, k0, n_ticks, mode, resume, P, S):
    n_r = P.n_rings
    n_l = P.n_lines
    # views of this world's arrays, taken once per block
    ring_float = S.ring_float[b]
    ring_int = S.ring_int[b]
    ring_int8 = S.ring_int8[b]
    ring_bool = S.ring_bool[b]
    line_float = S.line_float[b]
    world_int = S.world_int[b]
    world_float = S.world_float[b]
    truth = S.truth[b]
    packed_f = S.selfheat_float[b]
    packed_i = P.selfheat_int[b]
    ring_rows, line_rows = _input_row_views(packed_f, packed_i)
    o_pin = packed_i[optics.SELF_HEATING_HEADER_INDEX_BUS_INPUT_POWER_OFFSET]
    p_in = packed_f[o_pin : o_pin + n_l]
    p1 = ring_rows[optics.SELF_HEATING_RING_ROW_PROBABILITY_OF_ONE]
    tref = ring_rows[optics.SELF_HEATING_RING_ROW_REFERENCE_TEMPERATURE]
    s0v = ring_rows[optics.SELF_HEATING_RING_ROW_REFERENCE_THERMAL_TUNING_SLOPE]
    betav = ring_rows[optics.SELF_HEATING_RING_ROW_RELATIVE_THERMAL_TUNING_CURVATURE]
    phi0r = line_rows[optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ZERO_REFERENCE_ROUND_TRIP_PHASE]
    phi1r = line_rows[optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ONE_REFERENCE_ROUND_TRIP_PHASE]
    a0 = line_rows[optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ZERO_ROUND_TRIP_FIELD_TRANSMISSION]
    a1 = line_rows[optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ONE_ROUND_TRIP_FIELD_TRANSMISSION]
    e0 = line_rows[optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ZERO_ABSORBED_SHARE_OF_INTRINSIC_LOSS]
    e1 = line_rows[optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ONE_ABSORBED_SHARE_OF_INTRINSIC_LOSS]
    k2t = line_rows[optics.SELF_HEATING_RING_LINE_ROW_THROUGH_COUPLER_POWER_COUPLING]
    k2d = line_rows[optics.SELF_HEATING_RING_LINE_ROW_DROP_COUPLER_POWER_COUPLING]
    trt = line_rows[optics.SELF_HEATING_RING_LINE_ROW_ROUND_TRIP_GROUP_DELAY]
    dpl = line_rows[optics.SELF_HEATING_RING_LINE_ROW_PHASE_RESONANCE_WAVELENGTH_DERIVATIVE]
    out_rl, out_r, out_l = optics.packing_view_self_heating_optical_outputs(packed_f, packed_i)
    o_fwhm = _ext_offset(packed_i, E_FWHM)
    fwhm_b = P.fwhm_hz[b]
    v0 = S.sc_v0[b]
    v1 = S.sc_v1[b]
    vp = S.sc_vp[b]
    bsc = b if P.sc_comp_f.shape[0] > 1 else 0
    sc_comp_f = P.sc_comp_f[bsc]
    sc_tab = P.sc_tab[bsc]
    sc_keys = P.sc_keys[b]
    sc_cache = S.sc_cache[b]
    off_ctrl_reset = _signal_offset(P, _SIG_CONTROLLER_RESET)
    off_line_enable = _signal_offset(P, _SIG_LINE_ENABLE)
    off_laser_dfreq = _signal_offset(P, _SIG_LASER_DFREQ)
    off_power_db = _signal_offset(P, _SIG_LASER_POWER_DB)
    off_input_loss = _signal_offset(P, _SIG_INPUT_LOSS_DB)
    off_ones_density = _signal_offset(P, _SIG_ONES_DENSITY)
    off_trans_density = _signal_offset(P, _SIG_TRANSITION_DENSITY)
    off_swing_scale = _signal_offset(P, _SIG_SWING_SCALE)
    off_driver_enable = _signal_offset(P, _SIG_DRIVER_ENABLE)
    off_bias_offset = _signal_offset(P, _SIG_BIAS_OFFSET)
    off_bias_v = _signal_offset(P, _SIG_BIAS_V)
    off_fault_drop = _signal_offset(P, _SIG_FAULT_ADC_DROP)
    off_fault_stuck = _signal_offset(P, _SIG_FAULT_ADC_STUCK)
    off_fault_saturate = _signal_offset(P, _SIG_FAULT_ADC_SATURATE)
    off_fault_glitch = _signal_offset(P, _SIG_FAULT_DAC_GLITCH)
    off_aggressor = _signal_offset(P, _SIG_AGGRESSOR)
    off_t_base = _signal_offset(P, _SIG_T_BASE)
    off_xpu_rise = _signal_offset(P, _SIG_XPU_RISE)
    swing = _world_row(P.drv_swing, b)
    input_t = P.las_input_t[b]
    ring_phase = P.ph_ring[b]
    jt_dn = P.jt_dn[b]
    jt_al = P.jt_al[b]
    jt_c = P.jt_c[b]
    jt_rs = P.jt_rs[b]
    jt_cum = P.jt_cum[b]
    ring_fill = ring_phase[:, phase.RING_PARAMETER_COLUMN_JUNCTION_FILL_FRACTION]
    ring_len_m = ring_phase[:, phase.RING_PARAMETER_COLUMN_ROUND_TRIP_LENGTH]
    ph_ws = np.empty((6, n_r))  # scratch of the phase model (no allocation per tick)
    # thermal system
    junction = S.junction[b]
    u0 = S.th_u0[b]
    u1 = S.th_u1[b]
    x_th = S.th_x[b]
    t_obs = S.th_t_obs[b]
    th_g = S.th_g[b]
    th_a = _world_row(P.th_a, b)
    th_c0 = _world_row(P.th_c0, b)
    th_c1 = _world_row(P.th_c1, b)
    # lag-pass tables (see "thermal lag-pass tables" above) - the lag lists now, the gains of each substep length on first use (P may change between blocks - Plant.solver_settled_thermal_state swaps the coefficient tables).
    th_idx_exo, th_idx_cross, th_idx_ax, th_unit, th_hs_lo, th_hs_hi = _lag_lists(
        P.th_lag_src, P.th_lag_kind, P.th_obs_ptr, P.th_heater_obs, P.th_heater_src, P.th_src_scale
    )
    th_npow = th_a.shape[0]
    th_w = np.empty((th_npow, th_a.shape[1]))
    th_gobs = np.empty((th_npow, P.th_obs_ptr.shape[0] - 1))
    th_gsplit = np.empty((th_npow, n_r))
    th_ok = np.zeros(th_npow, np.bool_)
    th_pre = np.empty(n_r)
    th_sums = np.empty(n_r)
    th_pcross = np.empty(n_r)
    # sources without input whose lags are all +0.0 stay so.
    # they are skipped while that lasts (_find_dead_sources)
    th_dead = np.empty(P.th_src_scale.shape[0], np.bool_)
    th_ndead = _find_dead_sources(x_th, P.th_lag_src, P.th_lag_kind, P.th_src_scale.shape[0], th_dead)
    th_exo_buf = np.empty(_PAIR_STRIDE * th_idx_exo.shape[0], np.int64)
    th_obs_end = np.empty(P.th_obs_ptr.shape[0] - 1, np.int64)
    th_nexo = _live_lags(th_dead, P.th_lag_src, P.th_obs_ptr, th_idx_exo, th_exo_buf, th_obs_end)
    th_exo = th_exo_buf[: _PAIR_STRIDE * th_nexo]
    th_hs_max = 0
    for n in range(n_r):
        th_hs_max = max(th_hs_max, P.th_obs_ptr[P.th_heater_obs[n] + 1] - P.th_obs_ptr[P.th_heater_obs[n]])
    th_hs_tab = np.empty(_PAIR_STRIDE * th_hs_max * n_r, np.int64)
    th_hln = _heater_split_table(
        P.th_obs_ptr, th_obs_end, P.th_lag_src, P.th_heater_obs, P.th_heater_src, th_hs_tab
    )
    # per-lag coefficients (a, c0, c1, w) of each substep length, index pairs, source powers side by side
    th_coef = np.empty((th_npow, _COEF_STRIDE * th_a.shape[1]))
    th_ms_cross, th_opt_tab = _lag_pair_tables(
        th_idx_cross, P.th_opt_lags, P.th_lag_src, P.th_lag_obs, P.th_src_ring
    )
    th_uu = np.empty(_UU_STRIDE * u0.shape[0])
    fact = S.fact[b]  # fast-kernel action - [heater offset[N], bias offset[N]] (codes)
    # bias DAC
    bi_code_max = (1 << P.bi_bits) - 1
    bi_vmin = _world_row(P.bi_vmin, b)
    bi_vmax = _world_row(P.bi_vmax, b)
    bi_bit_err = _world_row(P.bi_bit_err, b)
    bi_bow = _world_row(P.bi_bow, b)
    bi_noise = _world_row(P.bi_noise, b)
    bi_key = P.bi_key[b]
    bi_lat = _world_row(P.bi_lat, b)
    bi_fifo = S.bi_fifo[b]
    bi_slew = _world_row(P.bi_slew, b)
    bi_settle = _world_row(P.bi_settle, b)
    # heater DAC
    he_full = (1 << P.he_bits) - 1
    he_law = _world_row(P.he_law, b)
    he_bit_err = _world_row(P.he_bit_err, b)
    he_bow = _world_row(P.he_bow, b)
    he_lat = _world_row(P.he_lat, b)
    he_fifo = S.he_fifo[b]
    he_slew = _world_row(P.he_slew, b)
    he_settle = _world_row(P.he_settle, b)
    # sensors
    assign = ring_int[RI_ASSIGN]
    ring_to_line = P.ring_to_line
    link_t = P.dp_link_t[b]
    oma_sens = P.dp_oma_sens[b]
    n_temp = S.ts_in.shape[1]
    ts_in = S.ts_in[b]
    mo_lat = _world_row(P.mo_lat, b)
    mo_pw = P.mo_pw[b]
    en_b = np.empty(n_l, np.bool_)  # laser line enable of the step (no allocation per tick)
    truth_ws = np.empty((3, n_r))  # scratch of _truth_a
    # controller edge - this world's controller parameters and state, observation and command vectors, pipeline
    ctrl_p_i64 = _world_row(S.ctrl_p_i64, b)
    ctrl_p_f64 = _world_row(S.ctrl_p_f64, b)
    ctrl_s_i64 = S.ctrl_s_i64[b]
    ctrl_s_f64 = S.ctrl_s_f64[b]
    obs_i64 = S.obs[b]
    act_i64 = S.act[b]
    sat_count = S.sat[b]
    pipe_vals = S.pipe_vals[b]
    pipe_ticks = S.pipe_ticks[b]
    pipe_meta = S.pipe_meta[b]
    key_sched = P.key_sched[b]
    rec_db = False  # a record reads er_db / il_db (else truth skips their log10)
    for r in range(P.rec_i.shape[0]):
        if P.rec_i[r, _REC_FIELD] == TR_ER or P.rec_i[r, _REC_FIELD] == TR_IL:
            rec_db = True
    return _world_loop(
        step_fn,
        fast_fn,
        b,
        k0,
        n_ticks,
        mode,
        resume,
        P,
        S,
        n_r,
        n_l,
        ring_float,
        ring_int,
        ring_int8,
        ring_bool,
        line_float,
        world_int,
        world_float,
        truth,
        packed_f,
        packed_i,
        p_in,
        p1,
        tref,
        s0v,
        betav,
        phi0r,
        phi1r,
        a0,
        a1,
        e0,
        e1,
        k2t,
        k2d,
        trt,
        dpl,
        out_rl,
        out_r,
        o_fwhm,
        fwhm_b,
        v0,
        v1,
        vp,
        sc_comp_f,
        sc_tab,
        sc_keys,
        sc_cache,
        off_ctrl_reset,
        off_line_enable,
        off_laser_dfreq,
        off_power_db,
        off_input_loss,
        off_ones_density,
        off_trans_density,
        off_swing_scale,
        off_driver_enable,
        off_bias_offset,
        off_bias_v,
        off_fault_drop,
        off_fault_stuck,
        off_fault_saturate,
        off_fault_glitch,
        off_aggressor,
        off_t_base,
        off_xpu_rise,
        swing,
        input_t,
        ring_phase,
        jt_dn,
        jt_al,
        jt_c,
        jt_rs,
        jt_cum,
        ring_fill,
        ring_len_m,
        ph_ws,
        junction,
        u0,
        u1,
        x_th,
        t_obs,
        th_g,
        th_a,
        th_c0,
        th_c1,
        th_idx_exo,
        th_idx_ax,
        th_unit,
        th_hs_lo,
        th_hs_hi,
        th_w,
        th_gobs,
        th_gsplit,
        th_ok,
        th_pre,
        th_sums,
        th_pcross,
        th_dead,
        th_ndead,
        th_exo_buf,
        th_obs_end,
        th_nexo,
        th_exo,
        th_hs_tab,
        th_hln,
        th_coef,
        th_ms_cross,
        th_opt_tab,
        th_uu,
        fact,
        bi_code_max,
        bi_vmin,
        bi_vmax,
        bi_bit_err,
        bi_bow,
        bi_noise,
        bi_key,
        bi_lat,
        bi_fifo,
        bi_slew,
        bi_settle,
        he_full,
        he_law,
        he_bit_err,
        he_bow,
        he_lat,
        he_fifo,
        he_slew,
        he_settle,
        assign,
        ring_to_line,
        link_t,
        oma_sens,
        n_temp,
        ts_in,
        mo_lat,
        mo_pw,
        en_b,
        truth_ws,
        ctrl_p_i64,
        ctrl_p_f64,
        ctrl_s_i64,
        ctrl_s_f64,
        obs_i64,
        act_i64,
        sat_count,
        pipe_vals,
        pipe_ticks,
        pipe_meta,
        key_sched,
        rec_db,
    )


# advance one world through steps [k, k + h) and return the ticks advanced.
# `_world_block` supplies views, tables and scratch arrays.
# this loop allocates nothing and runs without the numba runtime.
# h = 1 for the fixed policy.
# the auto policy permits larger
# powers of two through `_auto_substep_a`.
# tick k ends [k - 1, k).
# first run the fast kernel on samples released by k.
# at a controller edge, release sensor FIFOs, pack observations, run the controller and queue clipped commands for k + Controller.latency_ticks.
# the Python mode returns at the edge and resumes after its caller writes S.act.
# then advance the plant interval [k, k + h) in this order -
# 3. [latch] apply commands due at k to DAC command inputs and other registers.
# 4. [scenario] evaluate scenario endpoints.
# 5. [laser] advance laser lines and apply the reset ramp.
# 6. [data, fault] set data activity and fault masks.
# 7. [bias] advance the bias DAC through latch, offsets, FIFO, noise, slew and settle.
# 8. [nrz] form the two NRZ junction voltages.
# 9. [optics_in] prepare optics at the previous ring temperature and bound the solve.
# 10. [activity] compute junction and driver heat.
# 11. [thermal_in] prepare held and first-order-hold source powers.
# 12. [substep] select h.
# 13. [heater_split, heater] solve heater TCR and advance the heater DAC path.
# 14. [thermal] advance thermal lags and solve self-heating with the bus optics walk.
# 15. [sense_in, sensors] form inputs and run sensors for every tick of the step.
# 16. [truth, oracle, metrics] record the end state at k + h and update metrics.
# 17. [bookkeeping] update the detuning rate and step counters.
# bracketed keys and step numbers match state_spec.SECTIONS and docs/VARIABLES.md section 4.
# mrm/core/timing.py defines the timing rules.
# each DAC path moves its command input into its register at that path's latch, after the controller pipeline has delivered the command.
@njit(cache=True, _nrt=False)
def _world_loop(
    step_fn,
    fast_fn,
    b,
    k0,
    n_ticks,
    mode,
    resume,
    P,
    S,
    n_r,
    n_l,
    ring_float,
    ring_int,
    ring_int8,
    ring_bool,
    line_float,
    world_int,
    world_float,
    truth,
    packed_f,
    packed_i,
    p_in,
    p1,
    tref,
    s0v,
    betav,
    phi0r,
    phi1r,
    a0,
    a1,
    e0,
    e1,
    k2t,
    k2d,
    trt,
    dpl,
    out_rl,
    out_r,
    o_fwhm,
    fwhm_b,
    v0,
    v1,
    vp,
    sc_comp_f,
    sc_tab,
    sc_keys,
    sc_cache,
    off_ctrl_reset,
    off_line_enable,
    off_laser_dfreq,
    off_power_db,
    off_input_loss,
    off_ones_density,
    off_trans_density,
    off_swing_scale,
    off_driver_enable,
    off_bias_offset,
    off_bias_v,
    off_fault_drop,
    off_fault_stuck,
    off_fault_saturate,
    off_fault_glitch,
    off_aggressor,
    off_t_base,
    off_xpu_rise,
    swing,
    input_t,
    ring_phase,
    jt_dn,
    jt_al,
    jt_c,
    jt_rs,
    jt_cum,
    ring_fill,
    ring_len_m,
    ph_ws,
    junction,
    u0,
    u1,
    x_th,
    t_obs,
    th_g,
    th_a,
    th_c0,
    th_c1,
    th_idx_exo,
    th_idx_ax,
    th_unit,
    th_hs_lo,
    th_hs_hi,
    th_w,
    th_gobs,
    th_gsplit,
    th_ok,
    th_pre,
    th_sums,
    th_pcross,
    th_dead,
    th_ndead,
    th_exo_buf,
    th_obs_end,
    th_nexo,
    th_exo,
    th_hs_tab,
    th_hln,
    th_coef,
    th_ms_cross,
    th_opt_tab,
    th_uu,
    fact,
    bi_code_max,
    bi_vmin,
    bi_vmax,
    bi_bit_err,
    bi_bow,
    bi_noise,
    bi_key,
    bi_lat,
    bi_fifo,
    bi_slew,
    bi_settle,
    he_full,
    he_law,
    he_bit_err,
    he_bow,
    he_lat,
    he_fifo,
    he_slew,
    he_settle,
    assign,
    ring_to_line,
    link_t,
    oma_sens,
    n_temp,
    ts_in,
    mo_lat,
    mo_pw,
    en_b,
    truth_ws,
    ctrl_p_i64,
    ctrl_p_f64,
    ctrl_s_i64,
    ctrl_s_f64,
    obs_i64,
    act_i64,
    sat_count,
    pipe_vals,
    pipe_ticks,
    pipe_meta,
    key_sched,
    rec_db,
):
    k = k0
    k_end = k0 + n_ticks
    first = True
    while k < k_end:
        # 1-2. [edge] fast kernel, then the controller edge (once per controller period), on this world's arrays
        if first and resume != 0:
            # Python path - the previous call packed the observation of edge k, and the Python step wrote S.act
            if P.schedule != 0:
                _round_robin_apply_a(
                    act_i64, S.act_popped[b], P.act_map, _active_ring(world_int, P.schedule, n_r)
                )
            _push_act_a(
                act_i64, P.act_map, sat_count, pipe_vals, pipe_ticks, pipe_meta, world_int, k, P.ctrl_latency
            )
            _advance_edge_a(world_int, P.phase, P.period, P.jitter, key_sched)
        else:
            if P.fast_on != 0:
                _fast_tick_a(
                    fast_fn,
                    k,
                    n_r,
                    mo_lat,
                    S.fobs[b],
                    ring_int,
                    S.mo_fv[b],
                    S.mo_fr[b],
                    S.mo_fm[b],
                    ctrl_p_i64,
                    ctrl_p_f64,
                    ctrl_s_i64,
                    ctrl_s_f64,
                    fact,
                    world_int,
                )
            if k == world_int[WI_EDGE_NEXT]:
                _release_a(
                    k,
                    n_r,
                    mo_lat,
                    S.mo_fv[b],
                    S.mo_fr[b],
                    S.mo_fm[b],
                    S.mo_samples[b],
                    S.mo_ticks[b],
                    ring_float,
                    ring_int,
                    ring_bool,
                    world_int,
                    S.ts_fv[b],
                    S.ts_fr[b],
                    S.ts_fm[b],
                    S.ts_latest[b],
                    S.ts_new[b],
                    P.rb_on,
                    S.rb_fv[b],
                    S.rb_fr[b],
                    S.rb_fm[b],
                    S.dp_fv[b],
                    S.dp_fr[b],
                    S.dp_fm[b],
                    packed_f,
                    packed_i,
                    P.mo_pr[b],
                    mo_pw,
                    P.mo_pga,
                    P.mo_shot,
                    P.dp_bs_tau,
                    P.dp_bs_stia,
                    P.dp_rin[b],
                    P.dp_win_bits,
                    P.dp_mode,
                    P.dp_words,
                    P.dp_pre,
                    P.dp_period,
                    P.dp_key_dp[b],
                    obs_i64,
                    P.obs_map,
                    _active_ring(world_int, P.schedule, n_r),
                )
                if mode != MODE_OPEN and P.schedule != 0:
                    # round robin - the held command of the edge, before a controller reset or step changes it
                    _round_robin_save_a(act_i64, S.act_popped[b])
                if mode == MODE_PYTHON:
                    world_int[WI_PENDING_EDGE] = k
                    return k - k0
                if mode == MODE_COMPILED:
                    if (
                        world_int[WI_CTRL_RESET] != 0
                    ):  # scenario fault.controller_reset - back to the init state
                        for i in range(ctrl_s_i64.shape[0]):
                            ctrl_s_i64[i] = S.ctrl_s_i64_init[b, i]
                        for i in range(ctrl_s_f64.shape[0]):
                            ctrl_s_f64[i] = S.ctrl_s_f64_init[b, i]
                        _sync_act_a(act_i64, P.act_map, ring_int[RI_HE_REG], ring_int[RI_BI_REG])
                        world_int[WI_CTRL_RESET] = 0
                    step_fn(ctrl_p_i64, ctrl_p_f64, ctrl_s_i64, ctrl_s_f64, obs_i64, act_i64)
                    if P.schedule != 0:
                        _round_robin_apply_a(
                            act_i64, S.act_popped[b], P.act_map, _active_ring(world_int, P.schedule, n_r)
                        )
                    _push_act_a(
                        act_i64,
                        P.act_map,
                        sat_count,
                        pipe_vals,
                        pipe_ticks,
                        pipe_meta,
                        world_int,
                        k,
                        P.ctrl_latency,
                    )
                _advance_edge_a(world_int, P.phase, P.period, P.jitter, key_sched)
        first = False
        # 3. [latch] commands that latch at k reach the DAC command inputs and the other registers
        for n in range(n_r):
            ring_bool[RB_VAL_H, n] = False
            ring_bool[RB_VAL_B, n] = False
            ring_bool[RB_POPPED, n] = False
        if io_release_due_command_vector(S.pipe_vals[b], S.pipe_ticks[b], S.pipe_meta[b], k, S.act_popped[b]):
            io_latch_actuator_registers(
                S.act_popped[b],
                P.act_map,
                ring_int[RI_HE_CMD],
                ring_bool[RB_VAL_H],
                ring_int[RI_BI_CMD],
                ring_bool[RB_VAL_B],
                ring_int[RI_ASSIGN],
                ring_int[RI_BS_THR],
                ring_int[RI_PGA],
                S.tune[b],
            )
            for n in range(n_r):
                ring_bool[RB_POPPED, n] = ring_bool[RB_VAL_H, n]
        # 4. [scenario] scenario at k (v0, carried from the previous step) and k + 1 (v1). vp keeps the previous
        # step's v0 (the auto policy detects scenario events with it)
        for i in range(v0.shape[0]):
            vp[i] = v0[i]
            v0[i] = v1[i]
        generators.scen_eval_b(
            k + 1,
            P.sc_comp,
            P.sc_sig_i,
            P.sc_sig_f,
            P.sc_def,
            P.sc_comp_i,
            sc_comp_f,
            sc_tab,
            sc_keys,
            sc_cache,
            v1,
        )
        # controller reset fault (rising edge, latched until the next controller edge)
        cr = v0[off_ctrl_reset] >= 0.5
        if cr and world_int[WI_CTRL_RESET_PREV] == 0:
            world_int[WI_CTRL_RESET] = 1
        world_int[WI_CTRL_RESET_PREV] = 1 if cr else 0
        # 5. [laser] apply the scenario enable factor, frequency offset and power step, plus laser.tune
        for l in range(n_l):
            ef = v0[off_line_enable + l]
            ef = 0.0 if ef < 0.0 else (1.0 if ef > 1.0 else ef)
            line_float[LF_EN_B, l] = 1.0 if ef > 0.0 else 0.0
            line_float[LF_DF, l] = v0[off_laser_dfreq + l]
            pdb = v0[off_power_db + l]
            if not (
                line_float[LF_PDB_KEY, l] == pdb
            ):  # 10^(dB/10) only when the scenario value changes (exact)
                line_float[LF_PDB_KEY, l] = pdb
                line_float[LF_PDB_POW, l] = 10.0 ** (pdb / 10.0)
            line_float[LF_PS, l] = line_float[LF_PDB_POW, l] * ef
            line_float[LF_TUNE_HZ, l] = S.tune[b, l] * P.las_tune_lsb
        for l in range(n_l):
            en_b[l] = line_float[LF_EN_B, l] > 0.5
        physics_emit_laser_lines_for_world(
            k,
            P.dt,
            P.las_tcomp,
            P.las_grid_s,
            P.las_depth,
            P.las_f0[b],
            P.las_p0[b],
            P.las_frate[b],
            P.las_prate[b],
            P.las_frw[b],
            P.las_prw[b],
            P.las_rho_f[b],
            P.las_rho_p[b],
            P.las_module,
            P.las_nmod,
            P.las_rin[b],
            en_b,
            line_float[LF_DF],
            line_float[LF_PS],
            line_float[LF_TUNE_HZ],
            P.las_key_drift[b],
            P.las_key_rin[b],
            S.las_cache_j[b],
            S.las_wlo[b],
            S.las_whi[b],
            line_float[LF_F],
            line_float[LF_P],
        )
        ramp = 1.0  # turn-on ramp of the laser_ramp reset protocol (0 to 1)
        if P.reset_protocol == 0 and P.ramp_ticks > 0:
            xr = (k - world_int[WI_K_RESET] + 1) / P.ramp_ticks
            ramp = xr if xr < 1.0 else 1.0
            if ramp < 0.0:
                ramp = 0.0
        world_float[WF_RAMP] = ramp
        ldb = v0[off_input_loss]
        if not (world_float[WF_LOSS_KEY] == ldb):
            world_float[WF_LOSS_KEY] = ldb
            world_float[WF_LOSS_VAL] = 10.0 ** (-ldb / 10.0)
        loss = world_float[WF_LOSS_VAL]
        for l in range(n_l):
            line_float[LF_PCHIP, l] = line_float[LF_P, l] * input_t * loss * ramp
            line_float[LF_LAM, l] = C0 / line_float[LF_F, l]
        # 6. [data] data - ones density, driver enable, transition density, swing scale, bias offset
        for n in range(n_r):
            ring_float[RF_DENS, n] = v0[off_ones_density + n]
            ring_float[RF_TD, n] = v0[off_trans_density + n]
            ring_float[RF_SWING, n] = v0[off_swing_scale + n]
            on = v0[off_driver_enable + n] >= 0.5
            ring_bool[RB_DP_ON, n] = on
            ring_float[RF_EN, n] = 1.0 if on else 0.0
            ring_float[RF_BOFF, n] = v0[off_bias_offset + n]
            ring_float[RF_SWING_V, n] = swing[electrical.helper_shared_axis_index(swing, n)] * v0[off_swing_scale + n]
        physics_transmit_pattern_for_world(
            k,
            P.dp_mode,
            P.dp_bpt_i,
            P.dp_bpt_f,
            ring_float[RF_DENS],
            ring_bool[RB_DP_ON],
            P.dp_words,
            P.dp_pre,
            P.dp_period,
            P.dp_key_pat[b],
            ring_int[RI_DP_BITPOS],
            ring_int[RI_DP_N1],
            ring_int[RI_DP_NB],
            ring_float[RF_RHO],
        )
        for n in range(n_r):
            ring_int[RI_DP_ONES, n] += ring_int[RI_DP_N1, n]
            ring_int[RI_DP_BITS, n] += ring_int[RI_DP_NB, n]
        # 6. [fault] fault mask and the dac_glitch code offset
        packing_ring_fault_flags(
            v0[off_fault_drop : off_fault_drop + n_r],
            v0[off_fault_stuck : off_fault_stuck + n_r],
            v0[off_fault_saturate : off_fault_saturate + n_r],
            v0[off_fault_glitch : off_fault_glitch + n_r],
            ring_int8[R8_FAULT],
        )
        for n in range(n_r):
            ring_int[RI_HE_ADD, n] = (
                np.int64(np.rint(v0[off_fault_glitch + n]))
                if (ring_int8[R8_FAULT, n] & FAULT_DAC_GLITCH) != 0
                else 0
            )
        # 7. [bias] bias DAC path, as mrm.plant.electrical.physics_bias_tick_row - the command is the scenario's
        # absolute bias (when the scenario owns tx.bias) or the controller's.
        # the fast-kernel offset comes before the latency FIFO.
        # the DAC noise is the counter-RNG normal of stream dac_bias at (ring, tick k, slot 0), drawn on the redraw ticks only
        if P.bias_ctrl == 0:
            for n in range(n_r):
                lo = bi_vmin[electrical.helper_shared_axis_index(bi_vmin, n)]
                lsb = (bi_vmax[electrical.helper_shared_axis_index(bi_vmax, n)] - lo) / bi_code_max
                vs = v0[off_bias_v + n]
                if not math.isfinite(vs):
                    vs = lo
                cf = np.rint((vs - lo) / lsb)
                cf = 0.0 if cf < 0.0 else (float(bi_code_max) if cf > bi_code_max else cf)
                ring_int[RI_BI_CMD, n] = np.int64(cf)
                ring_bool[RB_VAL_B, n] = True
        electrical.physics_latch_command_row(
            ring_int[RI_BI_CMD],
            ring_bool[RB_VAL_B],
            ring_int[RI_BI_REG],
            ring_int[RI_BI_PEND],
            ring_int8[R8_BI_HAS],
            ring_int[RI_BI_LAST],
            k,
            P.bi_min_upd,
            0,
            bi_code_max,
        )
        for n in range(n_r):
            cb = ring_int[RI_BI_REG, n]
            if P.fast_on != 0:
                cb += fact[n_r + n]  # the fast kernel's bias offset (codes)
                if cb < 0:
                    cb = 0
                elif cb > bi_code_max:
                    cb = bi_code_max
            ring_int[RI_BI_EFF, n] = cb
        electrical.physics_delay_register_row(ring_int[RI_BI_EFF], bi_fifo, k, bi_lat, ring_int[RI_BI_CODE])
        for n in range(n_r):
            # the DAC transfer of a code is a constant - recomputed only when the code changes (exact)
            cb = ring_int[RI_BI_CODE, n]
            if cb != ring_int[RI_BI_TCODE, n]:
                ring_int[RI_BI_TCODE, n] = cb
                ring_float[RF_BI_VT0, n] = electrical.physics_bias_drive_target(
                    cb,
                    P.bi_bits,
                    bi_bit_err[electrical.helper_shared_axis_index(bi_bit_err, n)],
                    bi_bow[electrical.helper_shared_axis_index(bi_bow, n)],
                    bi_vmin[electrical.helper_shared_axis_index(bi_vmin, n)],
                    bi_vmax[electrical.helper_shared_axis_index(bi_vmax, n)],
                )
        if k % P.bi_noise_per == 0:
            for n in range(n_r):
                lsb = (
                    bi_vmax[electrical.helper_shared_axis_index(bi_vmax, n)] - bi_vmin[electrical.helper_shared_axis_index(bi_vmin, n)]
                ) / bi_code_max
                amp = bi_noise[electrical.helper_shared_axis_index(bi_noise, n)]
                ring_float[RF_BI_HOLD, n] = amp * lsb * rng.normal(bi_key, n, k, 0) if amp != 0.0 else 0.0
        for n in range(n_r):
            ring_float[RF_BI_VT, n] = ring_float[RF_BI_VT0, n] + ring_float[RF_BI_HOLD, n]
        electrical.physics_slew_and_settle_row(
            ring_float[RF_BI_VT],
            ring_float[RF_BI_YS],
            ring_float[RF_BI_YO],
            bi_slew,
            bi_settle,
            P.dt,
            ring_float[RF_BI_VAVG],
        )
        for n in range(n_r):
            off = ring_float[RF_BOFF, n]
            ring_float[RF_BI_VAVG, n] = ring_float[RF_BI_VAVG, n] + off
            ring_float[RF_BI_VEND, n] = ring_float[RF_BI_YO, n] + off
        # 8. [nrz] NRZ levels - level 1 is the higher reverse voltage (the integrator assumption)
        for n in range(n_r):
            ring_int8[R8_LFLAGS, n] = 0
        electrical.physics_binary_voltage_levels_row(
            ring_float[RF_BI_VAVG],
            ring_float[RF_SWING_V],
            _world_row(P.drv_level, b),
            electrical.JUNCTION_GRID_V_MIN,
            electrical.JUNCTION_GRID_V_MAX,
            ring_float[RF_V_LO],
            ring_float[RF_V_HI],
            ring_int8[R8_LFLAGS],
        )
        # 9. [optics_in] optics inputs at the previous ring temperature, written straight into the self-heating rows
        for n in range(n_r):
            ring_int8[R8_JFLAGS, n] = 0
        phase.physics_evaluate_binary_ring_optical_inputs_with_workspace(
            ring_phase,
            line_float[LF_LAM],
            ring_float[RF_T_RING],
            ring_float[RF_T_HEATER],
            ring_float[RF_V_LO],
            ring_float[RF_V_HI],
            P.jt_grid,
            jt_dn,
            jt_al,
            jt_c,
            jt_rs,
            phi0r,
            phi1r,
            a0,
            a1,
            e0,
            e1,
            trt,
            junction[_JUNCTION_SHIFT],
            junction[_JUNCTION_C],
            junction[_JUNCTION_RS],
            ring_int8[R8_JFLAGS],
            ph_ws,
        )
        # 9. [optics_in] optics inputs - K^2 at the lines (and the linewidth per line for truth) only when the line
        # wavelengths moved (exact - they are functions of lam and constants only).
        # the reference temperature and slope rows
        lines_new = cache_update_laser_wavelengths(packed_f, packed_i, line_float[LF_LAM])
        if lines_new:
            phase.physics_evaluate_coupler_power_fractions(ring_phase, line_float[LF_LAM], k2t, k2d)
            for n in range(n_r):
                for l in range(n_l):
                    packed_f[o_fwhm + n * n_l + l] = (
                        line_float[LF_LAM, l] * line_float[LF_LAM, l] * fwhm_b[n] / C0
                    )
        for l in range(n_l):
            p_in[l] = line_float[LF_PCHIP, l]
        for n in range(n_r):
            p1[n] = ring_float[RF_RHO, n]
            ring_float[RF_RS, n] = 0.5 * (junction[_JUNCTION_RS, n, 0] + junction[_JUNCTION_RS, n, 1])
            tref[n] = ring_float[RF_T_RING, n]
            s_l, b_l = phase.physics_rebase_thermal_tuning_coefficients(
                ring_float[RF_T_RING, n],
                ring_phase[n, phase.RING_PARAMETER_COLUMN_THERMAL_TUNING_SLOPE],
                ring_phase[n, phase.RING_PARAMETER_COLUMN_RELATIVE_THERMAL_TUNING_CURVATURE],
                ring_phase[n, phase.RING_PARAMETER_COLUMN_TUNING_EXPANSION_TEMPERATURE],
            )
            s0v[n] = s_l
            betav[n] = b_l
            for l in range(n_l):
                dpl[n, l] = dphi_dlamres(line_float[LF_LAM, l], junction[_JUNCTION_SHIFT, n, 0], trt[n, l])
        swing_capacitance_row(
            ring_float[RF_V_LO],
            ring_float[RF_V_HI],
            P.jt_grid,
            jt_c,
            jt_cum,
            ring_fill,
            ring_len_m,
            ring_float[RF_CJ],
        )
        # 9. [optics_in] optics inputs - the substep caches of the self-heating adapter
        # 9. [optics_in] optics inputs - the bounds of the self-heating solve
        optics.physics_bound_absorbed_power_temperature_response(
            packed_f, packed_i, P.dt_max_k, ring_float[RF_PMAX], ring_float[RF_D2P], ring_float[RF_DPDT]
        )
        # 10. [activity] data-activity heat of the junction and the driver
        for n in range(n_r):
            ring_float[RF_SWING_V, n] = ring_float[RF_V_HI, n] - ring_float[RF_V_LO, n]
        electrical.physics_switching_heat_row(
            ring_float[RF_CJ],
            ring_float[RF_SWING_V],
            P.dp_bitrate[b],
            ring_float[RF_TD],
            ring_float[RF_EN],
            ring_float[RF_RS],
            P.drv_r_out[b : b + 1],
            P.drv_p_static[b : b + 1],
            P.drv_e_tr[b : b + 1],
            0,
            ring_float[RF_PJ],
            ring_float[RF_PD],
        )
        # 11. [thermal_in] thermal inputs - held over the step (junction, driver, the previous heater power, the previous absorbed power) or with a first-order hold (the aggressor sites)
        for s in range(u0.shape[0]):
            u0[s] = 0.0
            u1[s] = 0.0
        for n in range(n_r):
            s_junction = P.th_junction_src[n]
            if s_junction >= 0:
                u0[s_junction] = ring_float[RF_PJ, n]
                u1[s_junction] = ring_float[RF_PJ, n]
            s_driver = P.th_driver_src[n]
            if s_driver >= 0:
                u0[s_driver] = ring_float[RF_PD, n]
                u1[s_driver] = ring_float[RF_PD, n]
            s_heater = P.th_heater_src[n]
            u0[s_heater] = ring_float[RF_HE_P, n]
            u1[s_heater] = ring_float[RF_HE_P, n]
            s_wg = P.th_wg_src[n]
            if s_wg >= 0:
                u0[s_wg] = ring_float[RF_P_PREV, n]
                u1[s_wg] = ring_float[RF_P_PREV, n]
        for i in range(P.th_agg_src.shape[0]):
            u0[P.th_agg_src[i]] = v0[off_aggressor + i]
        # 12. [substep] use h = 1 at the fixed policy, else apply the auto rules
        h = np.int64(1)
        if P.policy == POLICY_AUTO:
            h = _auto_substep_a(
                k,
                k_end,
                n_r,
                P.fast_on,
                P.au_max_pow,
                P.reset_protocol,
                P.ramp_ticks,
                P.oracle_on,
                P.bi_noise_per,
                bi_noise,
                P.au_max_det,
                P.au_pabs_tol,
                world_int,
                world_float,
                ring_int,
                ring_int8,
                ring_float,
                ring_bool,
                pipe_meta,
                pipe_ticks,
                he_fifo,
                bi_fifo,
                P.sc_sig_i,
                P.sc_sig_f,
                P.sc_def,
                P.sc_comp,
                P.sc_comp_i,
                sc_comp_f,
                sc_tab,
                sc_keys,
                sc_cache,
                vp,
                v0,
                v1,
                S.sc_va[b],
                P.rec_i,
                S.rec_idx[b],
                S.rec_cnt[b],
                P.mp_i,
                S.m_ai[b],
            )
        pw2 = 0
        n_outer = P.sh_n_outer
        if h > 1:
            # one multi-tick substep.
            # the interval inputs above were prepared at tick k, as at the fixed policy (the scenario's first-order-hold signals then span [k, k + h]).
            # the thermal step is exact for h (the coefficient table of that power of two).
            # held inputs keep their tick-k values.
            # the DAC paths are quiescent, so their per-tick steps reduce to the settle-filter advance.
            # the sensors run per tick, with the monitor input interpolated.
            while (np.int64(1) << pw2) < h:
                pw2 += 1
            generators.scen_eval_b(
                k + h,
                P.sc_comp,
                P.sc_sig_i,
                P.sc_sig_f,
                P.sc_def,
                P.sc_comp_i,
                sc_comp_f,
                sc_tab,
                sc_keys,
                sc_cache,
                v1,
            )
            n_outer = P.au_n_outer
        ta = th_a[pw2]
        tc0 = th_c0[pw2]
        tc1 = th_c1[pw2]
        if not th_ok[pw2]:
            _thermal_gains(
                tc0,
                tc1,
                P.th_lag_src,
                P.th_lag_kind,
                P.th_obs_ptr,
                P.th_heater_obs,
                P.th_heater_src,
                P.th_src_scale,
                th_w[pw2],
                th_gobs[pw2],
                th_gsplit[pw2],
            )
            _pack_lag_coefs(ta, tc0, tc1, th_w[pw2], th_coef[pw2])
            th_ok[pw2] = True
        tcoef = th_coef[pw2]
        for n in range(n_r):
            ring_float[RF_LAMRES_PREV, n] = truth[TR_LAM_RES, n]
            ring_float[RF_PABS_PREV, n] = ring_float[RF_P_ABS, n]
        for i in range(P.th_agg_src.shape[0]):
            u1[P.th_agg_src[i]] = v1[off_aggressor + i]
        t_base_end = v1[off_t_base] + v1[off_xpu_rise]
        world_float[WF_T_BASE1] = t_base_end
        # 13. [heater_split] split the heater observer's temperature before solving the heater DAC path
        # resistance depends on temperature, which depends on this step's heater power P_H (W).
        # T_H = he_tpre + he_g P_H.
        # he_tpre (K) excludes this step's own heater power.
        # he_g is its gain (K/W).
        # electrical.solver_heater_power_row solves this relation with the driver law.
        if th_ndead > 0 and _wake_dead_sources(th_dead, u0, u1):
            # a dead source received an input - its lags (still exactly +0.0) are live again from here on
            th_ndead = 0
            for s in range(th_dead.shape[0]):
                if th_dead[s]:
                    th_ndead += 1
            th_nexo = _live_lags(th_dead, P.th_lag_src, P.th_obs_ptr, th_idx_exo, th_exo_buf, th_obs_end)
            th_exo = th_exo_buf[: _PAIR_STRIDE * th_nexo]
            th_hln = _heater_split_table(
                P.th_obs_ptr, th_obs_end, P.th_lag_src, P.th_heater_obs, P.th_heater_src, th_hs_tab
            )
        _pack_source_inputs(u0, u1, th_uu)
        _heater_split_all(
            x_th,
            ta,
            tc0,
            tc1,
            P.th_lag_src,
            P.th_obs_ptr,
            th_obs_end,
            P.th_heater_obs,
            P.th_heater_src,
            th_hs_lo,
            th_hs_hi,
            th_unit,
            u0,
            u1,
            P.th_src_scale,
            th_hln,
            th_hs_tab,
            tcoef,
            th_uu,
            th_sums,
            th_pre,
        )
        for n in range(n_r):
            ring_float[RF_HE_TPRE, n] = t_base_end + th_pre[n]
            ring_float[RF_HE_G, n] = th_gsplit[pw2, n]
        # 13.
        # [heater] heater DAC path, as mrm.plant.electrical.physics_heater_tick_row - the fast-kernel offset is added to the latched register before the latency FIFO and clipped to [code_min, code_max].
        # the dac_glitch code offset comes after the FIFO
        electrical.physics_latch_command_row(
            ring_int[RI_HE_CMD],
            ring_bool[RB_VAL_H],
            ring_int[RI_HE_REG],
            ring_int[RI_HE_PEND],
            ring_int8[R8_HE_HAS],
            ring_int[RI_HE_LAST],
            k,
            P.he_min_upd,
            P.he_lo,
            P.he_hi,
        )
        for n in range(n_r):
            ch = ring_int[RI_HE_REG, n]
            if P.fast_on != 0:
                ch += fact[n]  # the fast kernel's heater offset (codes)
                if ch < P.he_lo:
                    ch = P.he_lo
                elif ch > P.he_hi:
                    ch = P.he_hi
            ring_int[RI_HE_EFF, n] = ch
        electrical.physics_delay_register_row(ring_int[RI_HE_EFF], he_fifo, k, he_lat, ring_int[RI_HE_CODE])
        for n in range(n_r):
            add = ring_int[RI_HE_ADD, n]
            if add != 0:
                ch = ring_int[RI_HE_CODE, n] + add
                ring_int[RI_HE_CODE, n] = 0 if ch < 0 else (he_full if ch > he_full else ch)
            # each DAC code has a fixed transfer for this ring.
            ch = ring_int[RI_HE_CODE, n]
            if ch != ring_int[RI_HE_TCODE, n]:
                ring_int[RI_HE_TCODE, n] = ch
                ut = electrical.physics_normalized_dac_drive(
                    ch,
                    P.he_bits,
                    he_bit_err[electrical.helper_shared_axis_index(he_bit_err, n)],
                    he_bow[electrical.helper_shared_axis_index(he_bow, n)],
                )
                ring_float[RF_HE_UT, n] = ut
        electrical.physics_slew_and_settle_row(
            ring_float[RF_HE_UT],
            ring_float[RF_HE_YS],
            ring_float[RF_HE_YO],
            he_slew,
            he_settle,
            P.dt,
            ring_float[RF_HE_UAVG],
        )
        for n in range(n_r):
            ring_int8[R8_HE_FLAGS, n] = 0
        # an unsolvable heater drive raises here, before its power can enter the thermal update.
        electrical.solver_heater_power_row(
            ring_float[RF_HE_UAVG],
            he_law,
            ring_float[RF_HE_TPRE],
            ring_float[RF_HE_G],
            _world_row(P.he_r0, b),
            _world_row(P.he_alpha, b),
            _world_row(P.he_t0, b),
            _world_row(P.he_vfs, b),
            _world_row(P.he_ifs, b),
            _world_row(P.he_pfs, b),
            _world_row(P.he_vcomp, b),
            ring_float[RF_HE_P],
            ring_float[RF_HE_V],
            ring_float[RF_HE_I],
            ring_float[RF_HE_R],
            ring_int8[R8_HE_FLAGS],
        )
        world_float[WF_HE_SCALE] = electrical.physics_apply_supply_limits(
            ring_float[RF_HE_P],
            ring_float[RF_HE_V],
            ring_float[RF_HE_I],
            _world_row(P.he_pmax, b),
            _world_row(P.he_imax, b),
            ring_int8[R8_HE_FLAGS],
        )
        for n in range(n_r):
            s_heater = P.th_heater_src[n]
            u0[s_heater] = ring_float[RF_HE_P, n]
            u1[s_heater] = ring_float[RF_HE_P, n]
        # commit every optics output before returning a block or stopping at a Python controller edge.
        # Plant.io_snapshot_physical_state and the parity test read all outputs then.
        # earlier steps need only tick-loop outputs.
        last_step = k + h >= k_end or (mode == MODE_PYTHON and k + h >= world_int[WI_EDGE_NEXT])
        # 14. [thermal] implicit thermal and self-heating step. the optics walk along the bus runs inside it (commit_fn)
        if th_ndead > 0 and _wake_dead_sources(th_dead, u0, u1):
            th_ndead = 0
            for s in range(th_dead.shape[0]):
                if th_dead[s]:
                    th_ndead += 1
            th_nexo = _live_lags(th_dead, P.th_lag_src, P.th_obs_ptr, th_idx_exo, th_exo_buf, th_obs_end)
            th_exo = th_exo_buf[: _PAIR_STRIDE * th_nexo]
            th_hln = _heater_split_table(
                P.th_obs_ptr, th_obs_end, P.th_lag_src, P.th_heater_obs, P.th_heater_src, th_hs_tab
            )
        _pack_source_inputs(u0, u1, th_uu)
        nf = _implicit_step_eng(
            x_th,
            tcoef,
            th_uu,
            th_exo,
            th_ms_cross,
            th_idx_ax,
            th_opt_tab,
            P.th_lag_obs,
            P.th_obs_ptr,
            th_obs_end,
            P.th_ring_obs,
            P.bus_order,
            P.th_src_scale,
            th_unit,
            t_base_end,
            ring_float[RF_P_PREV],
            ring_float[RF_T_BRANCH],
            packed_f,
            packed_i,
            ring_float[RF_PMAX],
            ring_float[RF_D2P],
            P.sh_max_iter,
            P.sh_tol,
            n_outer,
            th_g,
            t_obs,
            ring_float[RF_P_NEW],
            ring_float[RF_T_NEW],
            ring_int[RI_N_ITER],
            th_gobs[pw2],
            last_step,
            th_pcross,
        )
        world_int[WI_N_FAIL] += nf
        for n in range(n_r):
            world_int[WI_SH_ITER] += ring_int[RI_N_ITER, n]
            ring_float[RF_P_PREV, n] = ring_float[RF_P_NEW, n]
            ring_float[RF_T_BRANCH, n] = ring_float[RF_T_NEW, n]
            ring_float[RF_T_RING, n] = ring_float[RF_T_NEW, n]
        for n in range(n_r):
            ring_float[RF_T_HEATER, n] = t_obs[P.th_heater_obs[n]]
        # 15. [sense_in] form PD power, bus power, PD temperature, and the declared line's OMA and BER
        # compute BER once for the error counter and truth
        for n in range(n_r):
            ring_float[RF_P_PD, n] = out_r[optics.RING_OUTPUT_ROW_TOTAL_CLOCKWISE_DROP_POWER, n]
            pb = 0.0
            for l in range(n_l):
                pb += out_rl[optics.RING_LINE_OUTPUT_ROW_INPUT_POWER, n, l]
            ring_float[RF_P_BG, n] = pb
            po = P.th_pd_obs[n]
            ring_float[RF_T_PD, n] = t_obs[po] if po >= 0 else ring_float[RF_T_RING, n]
            # the ADC reference temperature (ring.monitor.adc_ref_site) - the package base at the end of the interval (a converter on its own die beside the PIC), or the ring's PD observer
            ring_float[RF_T_ADC, n] = (
                ring_float[RF_T_PD, n] if P.mo_adc_site == ADC_REF_MONITOR_PD else world_float[WF_T_BASE1]
            )
            # the PD dark current of the interval, once for the monitor and for truth (the same expression)
            ring_float[RF_I_DARK, n] = physics_photodiode_dark_current(
                mo_pw[PW_DARK_I0], ring_float[RF_T_PD, n], mo_pw[PW_DARK_T0], mo_pw[PW_DARK_EA]
            )
            dl = _declared_line_a(assign, ring_to_line, n_l, n)
            ring_int[RI_DECL, n] = dl
            oma = abs(
                out_rl[optics.RING_LINE_OUTPUT_ROW_LEVEL_ONE_BUS_OUTPUT_POWER, n, dl]
                - out_rl[optics.RING_LINE_OUTPUT_ROW_LEVEL_ZERO_BUS_OUTPUT_POWER, n, dl]
            )
            ring_float[RF_OMA, n] = oma
            ring_float[RF_BER, n] = physics_receiver_bit_error_probability(oma * link_t, oma_sens[n], P.dp_q_ref, P.dp_ber_floor)
        for i in range(n_temp):
            ts_in[i] = t_obs[P.th_temp_obs[i]]
        # 15. [sensors] sensors of each tick of the step - monitor, error counter, temperature sensors, heater
        # readback
        for j in range(h):
            kk = k + j
            if j > 0:
                # run per-tick data and sensors within a multi-tick step.
                # linearly interpolate monitor PD power between the previous and current step endpoints.
                # the auto guards bound detuning drift over h.
                fr_ = (j + 1.0) / h
                for n in range(n_r):
                    ring_float[RF_P_PD, n] = ring_float[RF_PPD_PREV, n] + fr_ * (
                        out_r[optics.RING_OUTPUT_ROW_TOTAL_CLOCKWISE_DROP_POWER, n]
                        - ring_float[RF_PPD_PREV, n]
                    )
                physics_transmit_pattern_for_world(
                    kk,
                    P.dp_mode,
                    P.dp_bpt_i,
                    P.dp_bpt_f,
                    ring_float[RF_DENS],
                    ring_bool[RB_DP_ON],
                    P.dp_words,
                    P.dp_pre,
                    P.dp_period,
                    P.dp_key_pat[b],
                    ring_int[RI_DP_BITPOS],
                    ring_int[RI_DP_N1],
                    ring_int[RI_DP_NB],
                    ring_float[RF_RHO],
                )
                for n in range(n_r):
                    ring_int[RI_DP_ONES, n] += ring_int[RI_DP_N1, n]
                    ring_int[RI_DP_BITS, n] += ring_int[RI_DP_NB, n]
            elif h > 1:
                fr_ = 1.0 / h
                for n in range(n_r):
                    ring_float[RF_P_PD, n] = ring_float[RF_PPD_PREV, n] + fr_ * (
                        out_r[optics.RING_OUTPUT_ROW_TOTAL_CLOCKWISE_DROP_POWER, n]
                        - ring_float[RF_PPD_PREV, n]
                    )
            physics_monitor_tick_row(
                kk,
                ring_float[RF_P_PD],
                ring_float[RF_P_BG],
                ring_float[RF_T_PD],
                ring_float[RF_T_ADC],
                ring_int[RI_PGA],
                ring_int8[R8_FAULT],
                P.mo_pr[b],
                P.mo_pw[b],
                mo_lat,
                P.mo_phase,
                P.mo_pga,
                P.mo_fl[b],
                P.mo_afe,
                P.mo_win,
                P.mo_period,
                P.mo_cmax,
                P.mo_shot,
                P.mo_stuck,
                P.mo_slot,
                P.mo_key_adc[b],
                P.mo_key_shot[b],
                P.mo_key_dnl[b],
                S.mo_sf[b],
                S.mo_si[b],
                S.mo_fx[b],
                S.mo_fc[b],
                S.mo_fv[b],
                S.mo_fr[b],
                S.mo_fm[b],
                ring_int8[R8_MO_SAMPLED],
                ring_float[RF_I_DARK],
            )
            for n in range(n_r):
                if ring_int8[R8_MO_SAMPLED, n] == 2:  # 2 - lost to a full FIFO
                    world_int[WI_MON_FIFO_LOST] += 1
            physics_accumulate_errors_from_ber_for_world(
                kk,
                ring_float[RF_BER],
                ring_int[RI_DP_NB],
                P.dp_err_period,
                P.dp_err_lat[b],
                P.dp_key_dp[b],
                ring_float[RF_DP_LAM],
                S.dp_fv[b],
                S.dp_fr[b],
                S.dp_fm[b],
                ring_bool[RB_ERR_NEW],
            )
            if n_temp > 0:
                physics_temperature_sensor_tick_row(
                    kk,
                    ts_in,
                    P.ts_tp[b],
                    P.ts_period,
                    P.ts_lat[b],
                    P.ts_cmax,
                    P.ts_fl[b],
                    P.ts_key[b],
                    S.ts_st[b],
                    S.ts_fx[b],
                    S.ts_fc[b],
                    S.ts_primed[b],
                    S.ts_fv[b],
                    S.ts_fr[b],
                    S.ts_fm[b],
                    S.ts_sampled[b],
                )
                for i in range(n_temp):
                    if S.ts_sampled[b, i] == 2:
                        world_int[WI_TEMP_LOST] += 1
            if P.rb_on != 0:
                physics_heater_readback_tick_row(
                    kk,
                    ring_float[RF_HE_V],
                    ring_float[RF_HE_I],
                    P.rb_lsb_v[b],
                    P.rb_lsb_i[b],
                    P.rb_noise[b],
                    P.rb_period,
                    P.rb_lat[b],
                    P.rb_cmax,
                    P.rb_avg,
                    P.rb_key[b],
                    S.rb_st[b],
                    S.rb_fv[b],
                    S.rb_fr[b],
                    S.rb_fm[b],
                    ring_int8[R8_RB_SAMPLED],
                )
                for n in range(n_r):
                    if ring_int8[R8_RB_SAMPLED, n] == 2:
                        world_int[WI_RB_LOST] += 1
            for n in range(n_r):
                ring_float[RF_BITS, n] += ring_int[RI_DP_NB, n]
        for n in range(n_r):
            ring_float[RF_PPD_PREV, n] = out_r[optics.RING_OUTPUT_ROW_TOTAL_CLOCKWISE_DROP_POWER, n]
        if h > 1:
            # DAC settle filters over the skipped ticks (quiescent - the targets are constant)
            electrical.physics_settling_over_idle_ticks(
                ring_float[RF_HE_UT], ring_float[RF_HE_YS], ring_float[RF_HE_YO], he_settle, P.dt, h - 1
            )
            electrical.physics_settling_over_idle_ticks(
                ring_float[RF_BI_VT], ring_float[RF_BI_YS], ring_float[RF_BI_YO], bi_settle, P.dt, h - 1
            )
        # 16. [truth] truth of the state at k + h
        _truth_a(
            n_r,
            n_l,
            ring_float,
            ring_int,
            ring_bool,
            truth,
            line_float,
            S.truth_line[b],
            t_base_end,
            packed_f,
            packed_i,
            P.mo_pw[b],
            P.mo_pr[b],
            ring_phase,
            junction,
            fwhm_b,
            P.wrong_window,
            P.assign_mode,
            rec_db or last_step,
            True,
            truth_ws,
        )
        # 16. [oracle] oracle (on its period)
        if P.oracle_on != 0 and k + h > world_int[WI_ORACLE_NEXT]:
            _oracle_a(
                n_r,
                ring_float,
                ring_int,
                packed_f,
                packed_i,
                S.oracle_phi[b],
                S.oracle_k2t[b],
                S.oracle_k2d[b],
                S.oracle_amp[b],
                S.oracle_trt[b],
                S.oracle_psi[b],
                S.oracle_res0[b],
                S.oracle_res1[b],
                S.oracle_cw[b],
                S.oracle_fw[b],
                line_float,
                ring_phase,
                junction,
                fwhm_b,
                P.z_opt_self[b],
                P.use_tcmt,
                P.m_orders,
                P.lock_ref_mode,
                S.m_ref[b],
            )
            world_int[WI_ORACLE_NEXT] = k + P.oracle_period
            for n in range(n_r):
                truth[TR_ORACLE, n] = ring_float[RF_ORACLE, n]
        # 16. [metrics] metrics and records
        metrics_tick_row(
            k,
            h,
            P.mp_f,
            P.mp_i,
            ring_float[RF_DET],
            S.m_ref[b],
            ring_int[RI_ORDER],
            ring_bool[RB_WRONG],
            truth[TR_RELOMA],
            ring_float[RF_ORACLE],
            ring_float[RF_ORACLE_UNR],
            ring_float[RF_HE_P],
            ring_float[RF_P_ABS],
            ring_int[RI_HE_REG],
            ring_bool[RB_POPPED],
            ring_float[RF_BER],
            ring_float[RF_BITS],
            S.m_af[b],
            S.m_ai[b],
            S.m_hist[b],
            S.m_runhist[b],
        )
        for n in range(n_r):
            ring_float[RF_BITS, n] = 0.0
        if P.rec_i.shape[0] > 0:
            record_tick_row(h, truth, P.rec_i, S.rec_acc[b], S.rec_cnt[b], S.rec_idx[b], S.trace[b])
        # 17. [bookkeeping] step bookkeeping (auto policy - the detuning rate of this step)
        if P.policy == POLICY_AUTO:
            rate = 0.0
            for n in range(n_r):
                d = abs(truth[TR_LAM_RES, n] - ring_float[RF_LAMRES_PREV, n]) / h
                if d > rate:
                    rate = d
            world_float[WF_RATE] = rate
            if h > 1 and h > world_int[WI_SUB_H_MAX]:
                world_int[WI_SUB_H_MAX] = h
        world_int[WI_N_SUBSTEPS] += 1
        world_int[WI_N_TICKS] += h
        world_int[WI_LAST_H] = h
        k += h
    return k - k0


# run complete blocks for worlds b0 <= b < b1.
# worlds share no tick barrier or reduction, so each can advance independently.
def _run_chunk_py(step_fn, fast_fn, P, S, k0, n_ticks, mode, resume, b0, b1, done):
    for b in range(b0, b1):
        done[b] = _world_block(step_fn, fast_fn, b, k0, n_ticks, mode, resume, P, S)


_RUN_CHUNKS: dict = {}
_POOL = None


def _threads() -> int:
    from numba import config as numba_config
    return max(1, int(getattr(numba_config, "NUMBA_NUM_THREADS", 1) or 1))


# return run_block(step_fn, fast_fn, P, S, k0, n_ticks, mode, resume, done, n_threads=None).
# split worlds into contiguous chunks on a thread pool.
# each chunk runs compiled nogil code with controller functions typed as STEP_FT.
# random draws depend only on (seed_b, stream, ring, tick, slot), so changing the thread count preserves the results.
# the thread pool avoids numba parallel-region tuple limits for the large KParams and KState arguments.
# cache each chunk function by argument types across processes.
# dtype or dimension changes need a new function, while size and value changes do not.
# NUMBA_DISABLE_JIT=1 runs the Python function sequentially.
def get_run_block(P, S):
    from numba.core.config import DISABLE_JIT
    if DISABLE_JIT:
        chunk = _run_chunk_py
    else:
        if _layout_sig() != _LAYOUT_SIG:
            raise RuntimeError("the numba cache of mrm/sim/kernel.py was compiled with another state layout "
                               "(mrm/sim/state_spec.py changed): run tools/clear_numba_cache.py")
        sig = types.void(STEP_FT, STEP_FT, nb.typeof(P), nb.typeof(S), types.int64, types.int64, types.int64,
                         types.int64, types.int64, types.int64, types.int64[::1])
        chunk = _RUN_CHUNKS.get(sig)
        if chunk is None:
            chunk = njit(sig, nogil=True, cache=True)(_run_chunk_py)
            _RUN_CHUNKS[sig] = chunk

    def run_block(step_fn, fast_fn, P, S, k0, n_ticks, mode, resume, done, n_threads=None):
        global _POOL
        n_worlds = done.shape[0]
        worker_count = min(n_worlds, _threads() if n_threads is None else max(1, int(n_threads)))
        if worker_count <= 1 or DISABLE_JIT:
            chunk(step_fn, fast_fn, P, S, np.int64(k0), np.int64(n_ticks), np.int64(mode), np.int64(resume),
                  np.int64(0), np.int64(n_worlds), done)
            return
        if _POOL is None or _POOL._max_workers < worker_count:
            from concurrent.futures import ThreadPoolExecutor
            _POOL = ThreadPoolExecutor(max_workers=max(worker_count, _threads()))
        chunk_edges = np.linspace(0, n_worlds, worker_count + 1).round().astype(np.int64)
        futures = [_POOL.submit(chunk, step_fn, fast_fn, P, S, np.int64(k0), np.int64(n_ticks), np.int64(mode),
                             np.int64(resume), np.int64(chunk_edges[i]), np.int64(chunk_edges[i + 1]), done)
                for i in range(worker_count) if chunk_edges[i + 1] > chunk_edges[i]]
        for future in futures:
            future.result()
    return run_block
