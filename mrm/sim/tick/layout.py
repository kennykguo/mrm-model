# Fixed array offsets, compiled record types and timing constants used inside a world.
from __future__ import annotations

import math
from collections import namedtuple

import numpy as np
from numba import njit, types
from numpy.typing import NDArray

from mrm.scenarios import generators
from mrm.sim import state_spec
from mrm.sim.metrics import TR

# constants
MODE_OPEN = 0            # open loop - sensors release at the edges, nothing is commanded
MODE_COMPILED = 1        # the compiled controller steps inside the kernel
MODE_PYTHON = 2          # the kernel stops at each controller edge for a Python controller
POLICY_FIXED = 0         # substep policy - every step is one tick
POLICY_AUTO = 1          # substep policy - a step may span a power of two ticks (_helper_auto_substep_a)
_TWO_PI = 2.0 * math.pi
_INF = math.inf

# unsigned indices avoid numba's negative-index wraparound checks.
# use this cast only when construction guarantees a nonnegative offset, as in mrm.plant.optics._as_unsigned_array_index.
_as_unsigned_array_index = np.uint64

# the per-lag thermal coefficients of one substep length, packed per lag (_packing_lag_coefs) - coef[4 m + _COEF_*].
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
# the source powers side by side (_packing_source_inputs) - uu[2 s + _UU_*].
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
# docs/reference/VARIABLES.md and docs/reference/variables/ are generated from it.
# change row names or order there, then run tools/clear_numba_cache.py for the new layout.
# each block below maps its row names to indices.
_RF_NAMES = state_spec.RF.helper_row_names
RF = state_spec.RF.helper_row_index          # per-ring floats S.ring_float (B, NRF, N)
_RI_NAMES = state_spec.RI.helper_row_names
RI = state_spec.RI.helper_row_index          # per-ring int64 S.ring_int (B, NRI, N)
_R8_NAMES = state_spec.R8.helper_row_names
R8 = state_spec.R8.helper_row_index          # per-ring int8 flags S.ring_int8 (B, NR8, N)
_RB_NAMES = state_spec.RB.helper_row_names
RB = state_spec.RB.helper_row_index          # per-ring booleans S.ring_bool (B, NRB, N)
_WI_NAMES = state_spec.WI.helper_row_names
WI = state_spec.WI.helper_row_index          # per-world int64 S.world_int (B, NWI)
_WF_NAMES = state_spec.WF.helper_row_names
WF = state_spec.WF.helper_row_index          # per-world floats S.world_float (B, NWF)
_LF_NAMES = state_spec.LF.helper_row_names
LF = state_spec.LF.helper_row_index          # per-line floats S.line_float (B, NLF, L)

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

# the compiled layout (state_spec.cache_registry_layout_signature).
# _cache_layout_signature returns its compiled value.
_LAYOUT_SIG = state_spec.cache_registry_layout_signature()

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
def helper_null_controller_step(
    p_i64: NDArray[np.int64],  # p_i64 = ctrl_p_i64 (1) - integer controller parameters of one world, read-only by contract - type int64 ndarray, variable length
    p_f64: NDArray[np.float64],  # p_f64 = ctrl_p_f64 (mixed units) - float controller parameters of one world, read-only by contract - type float64 ndarray, variable length
    s_i64: NDArray[np.int64],  # s_i64 = ctrl_s_i64 (1) - integer controller state of one world, left unchanged - type int64 ndarray, variable length
    s_f64: NDArray[np.float64],  # s_f64 = ctrl_s_f64 (mixed units) - float controller state of one world, left unchanged - type float64 ndarray, variable length
    obs_i64: NDArray[np.int64],  # obs_i64 = obs or fobs (codes) - observation vector of the controller edge or the fast-kernel samples - type int64 ndarray, variable length
    act_i64: NDArray[np.int64],  # act_i64 = act or fact (codes) - held command vector or fast-kernel code offsets, left unchanged - type int64 ndarray, variable length
) -> None:  # return = None - the controller writes no state and no command - type None
    return None


# return the state layout frozen into the compiled cache.
# numba keys its disk cache on kernel.py.
# changes to row names in mrm/sim/state_spec.py can leave cached index constants stale.
# `assembly_world_block_runner` checks this value before it uses cached code.
@njit(cache=True)
def _cache_layout_signature() -> int:  # return = signature (1) - state layout checksum frozen when this kernel was compiled - type int
    return _LAYOUT_SIG
