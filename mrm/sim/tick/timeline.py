# Advance a single world from its starting tick through commands, physics, sensors and scores.
from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numba import njit
from numpy.typing import NDArray

from mrm.scenarios import generators
from mrm.sim.tick.delivery import (
    _helper_active_ring,
    _helper_schedule_next_edge_a,
    _io_deliver_fast_samples_a,
    _io_push_held_command_a,
    _io_release_world_observation_a,
    _helper_round_robin_apply_a,
    _helper_round_robin_save_a,
    _io_sync_held_command_a,
)
from mrm.sim.tick.drive import (
    physics_prepare_ring_drive,
)
from mrm.sim.tick.endpoint import (
    io_record_world_endpoint,
)
from mrm.sim.tick.heat_paths import (
    _physics_heater_split_all,
    _assembly_heater_split_table,
    _helper_live_lags,
    _packing_lag_coefs,
    _packing_source_inputs,
    _physics_thermal_gains,
    _helper_wake_dead_sources,
)
from mrm.sim.tick.heat_step import (
    _solver_coupled_temperatures_for_tick,
)
from mrm.sim.tick.heaters import (
    physics_apply_heater_drive,
)
from mrm.sim.tick.inputs import (
    io_apply_world_inputs,
)
from mrm.sim.tick.layout import (
    KParams,
    KState,
    _PAIR_STRIDE,
    MODE_COMPILED,
    MODE_OPEN,
    MODE_PYTHON,
    POLICY_AUTO,
    RF_D2P,
    RF_HE_G,
    RF_HE_P,
    RF_HE_TPRE,
    RF_LAMRES_PREV,
    RF_P_ABS,
    RF_P_NEW,
    RF_P_PREV,
    RF_PABS_PREV,
    RF_PD,
    RF_PJ,
    RF_PMAX,
    RF_T_BRANCH,
    RF_T_HEATER,
    RF_T_NEW,
    RF_T_RING,
    RI_BI_REG,
    RI_HE_REG,
    RI_N_ITER,
    TR_LAM_RES,
    WF_RATE,
    WF_T_BASE1,
    WI_CTRL_RESET,
    WI_EDGE_NEXT,
    WI_LAST_H,
    WI_N_FAIL,
    WI_N_SUBSTEPS,
    WI_N_TICKS,
    WI_PENDING_EDGE,
    WI_SH_ITER,
    WI_SUB_H_MAX,
)
from mrm.sim.tick.sensors import (
    io_sample_world_sensors,
)
from mrm.sim.tick.step_length import (
    _helper_auto_substep_a,
)


# advance one world through steps [k, k + h) and return the ticks advanced.
# `_physics_advance_world_block` supplies views, tables and scratch arrays.
# this loop allocates nothing and runs without the numba runtime.
# h = 1 for the fixed policy.
# the auto policy permits larger
# powers of two through `_helper_auto_substep_a`.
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
# bracketed keys and step numbers match state_spec.SECTIONS and docs/reference/VARIABLES.md section 4.
# mrm/core/timing.py defines the timing rules.
# each DAC path moves its command input into its register at that path's latch, after the controller pipeline has delivered the command.
# axes - N = rings, L = laser lines, V = scenario outputs, Q = thermal sources, X = lag states, O = thermal observers, S = temperature sensors, D = FIFO depths, A = act_i64 size, G = junction table bias grid points.
# axes - NRF = ring_float rows, NRI = ring_int rows, NR8 = ring_int8 rows, NRB = ring_bool rows, NLF = line_float rows, NWI = world_int rows, NWF = world_float rows, N_TR = truth rows, NRP = ring phase columns, NPW = monitor world values.
# axes - n_pow = substep powers of two, n_f = packed optical floats, n_i = packed optical integers, n_comp = scenario components, n_tab = scenario table slots, n_cache = scenario cache slots, n_obs = observation size, bits = DAC bits.
@njit(cache=True, _nrt=False)
def _physics_advance_world_steps(
    step_fn: Callable,  # step_fn = step_fn (1) - compiled controller step with the STEP_FT signature, called at each controller edge in compiled mode - type Callable
    fast_fn: Callable,  # fast_fn = fast_fn (1) - compiled fast kernel with the STEP_FT signature, run on newly released monitor samples - type Callable
    b: int,  # b = b (1) - index of this simulated world - type int
    k0: int,  # k0 = k0 (ticks) - first plant tick of this block - type int
    n_ticks: int,  # n_ticks = n_ticks (ticks) - largest number of ticks to advance in this block - type int
    mode: int,  # mode = mode (1) - controller mode MODE_OPEN, MODE_COMPILED or MODE_PYTHON - type int
    resume: int,  # resume = resume (1) - nonzero when a Python controller wrote S.act for the edge at which the previous call stopped - type int
    P: KParams,  # P = P (mixed units) - packed plant parameters and scenario tables - type KParams
    S: KState,  # S = S (mixed units) - mutable state of the simulated worlds - type KState
    n_r: int,  # n_r = N (1) - number of rings in this world - type int
    n_l: int,  # n_l = n_l (1) - number of laser lines - type int
    ring_float: NDArray[np.float64],  # ring_float = ring_float (mixed units) - float values of each ring - type float64 ndarray, shape (NRF, N)
    ring_int: NDArray[np.int64],  # ring_int = ring_int (mixed units) - integer values of each ring - type int64 ndarray, shape (NRI, N)
    ring_int8: NDArray[np.int8],  # ring_int8 = ring_int8 (1) - small integer flags of each ring - type int8 ndarray, shape (NR8, N)
    ring_bool: NDArray[np.bool_],  # ring_bool = ring_bool (1) - boolean values of each ring - type bool ndarray, shape (NRB, N)
    line_float: NDArray[np.float64],  # line_float = line_float (mixed units) - float values of each laser line - type float64 ndarray, shape (NLF, L)
    world_int: NDArray[np.int64],  # world_int = world_int (mixed units) - integer values of this world - type int64 ndarray, shape (NWI,)
    world_float: NDArray[np.float64],  # world_float = world_float (mixed units) - float values of this world - type float64 ndarray, shape (NWF,)
    truth: NDArray[np.float64],  # truth = y (mixed units) - true endpoint values for recording and scoring - type float64 ndarray, shape (N_TR, N)
    packed_f: NDArray[np.float64],  # packed_f = theta_opt (mixed units) - floating optical parameters and callback workspace - type float64 ndarray, shape (n_f,)
    packed_i: NDArray[np.int64],  # packed_i = i_opt (1) - integer optical dimensions and offsets - type int64 ndarray, shape (n_i,)
    p_in: NDArray[np.float64],  # p_in = p_in (W) - input spectrum for the optical bus - type float64 ndarray, shape (L,)
    p1: NDArray[np.float64],  # p1 = p1 (1) - probability of data level one - type float64 ndarray, shape (N,)
    tref: NDArray[np.float64],  # tref = tref (K) - optical reference temperature at interval start - type float64 ndarray, shape (N,)
    s0v: NDArray[np.float64],  # s0v = s0v (m/K) - thermal tuning slope at reference temperature - type float64 ndarray, shape (N,)
    betav: NDArray[np.float64],  # betav = betav (1/K) - relative curvature at reference temperature - type float64 ndarray, shape (N,)
    phi0r: NDArray[np.float64],  # phi0r = phi0r (rad) - round-trip phase at data level zero - type float64 ndarray, shape (N, L)
    phi1r: NDArray[np.float64],  # phi1r = phi1r (rad) - round-trip phase at data level one - type float64 ndarray, shape (N, L)
    a0: NDArray[np.float64],  # a0 = a0 (1) - retained round-trip field amplitude at data level zero - type float64 ndarray, shape (N, L)
    a1: NDArray[np.float64],  # a1 = a1 (1) - retained round-trip field amplitude at data level one - type float64 ndarray, shape (N, L)
    e0: NDArray[np.float64],  # e0 = e0 (1) - absorbed share of intrinsic optical loss at data level zero - type float64 ndarray, shape (N, L)
    e1: NDArray[np.float64],  # e1 = e1 (1) - absorbed share of intrinsic optical loss at data level one - type float64 ndarray, shape (N, L)
    k2t: NDArray[np.float64],  # k2t = k2t (1) - through coupler power fractions - type float64 ndarray, shape (N, L)
    k2d: NDArray[np.float64],  # k2d = k2d (1) - drop coupler power fractions - type float64 ndarray, shape (N, L)
    trt: NDArray[np.float64],  # trt = trt (s) - round-trip group delay at data level zero - type float64 ndarray, shape (N, L)
    dpl: NDArray[np.float64],  # dpl = dpl (rad/m) - phase sensitivity to a rigid resonance shift - type float64 ndarray, shape (N, L)
    out_rl: NDArray[np.float64],  # out_rl = Y_ring,line (mixed units) - RING_LINE_OUTPUT_* powers (W), energies (J), and slope (W/rad) - type float64 ndarray, shape (16, N, L)
    out_r: NDArray[np.float64],  # out_r = Y_ring (mixed units) - RING_OUTPUT_* powers (W) and slope (W/m) - type float64 ndarray, shape (6, N)
    o_fwhm: int,  # o_fwhm = o_fwhm (1) - start of the packed per-ring wavelength-linewidth table - type int
    fwhm_b: NDArray[np.float64],  # fwhm_b = fwhm_b (Hz) - frequency linewidth for each ring - type float64 ndarray, shape (N,)
    v0: NDArray[np.float64],  # v0 = v0 (mixed units) - every scenario output signal at tick k, the start of the step - type float64 ndarray, shape (V,)
    v1: NDArray[np.float64],  # v1 = v1 (mixed units) - every scenario output signal at tick k + h, the end of the step - type float64 ndarray, shape (V,)
    vp: NDArray[np.float64],  # vp = vp (mixed units) - scenario values from the previous interval start - type float64 ndarray, shape (V,)
    sc_comp_f: NDArray[np.float64],  # sc_comp_f = sc_comp_f (mixed units) - disturbance gains, times and levels for this world - type float64 ndarray, shape (n_comp, 15)
    sc_tab: NDArray[np.float64],  # sc_tab = sc_tab (mixed units) - packed disturbance knots and sample values - type float64 ndarray, shape (n_tab,)
    sc_keys: NDArray[np.uint64],  # sc_keys = sc_keys (1) - random key per disturbance component - type uint64 ndarray, shape (n_comp,)
    sc_cache: NDArray[np.float64],  # sc_cache = sc_cache (mixed units) - mutable disturbance history for this world - type float64 ndarray, shape (n_cache,)
    off_ctrl_reset: int,  # off_ctrl_reset = off_ctrl_reset (1) - first controller reset slot in the scenario vector - type int
    off_line_enable: int,  # off_line_enable = off_line_enable (1) - first laser line enable slot in the scenario vector - type int
    off_laser_dfreq: int,  # off_laser_dfreq = off_laser_dfreq (1) - first laser frequency offset slot in the scenario vector - type int
    off_power_db: int,  # off_power_db = off_power_db (1) - first laser power offset in decibels slot in the scenario vector - type int
    off_input_loss: int,  # off_input_loss = off_input_loss (1) - first chip input loss change slot in the scenario vector - type int
    off_ones_density: int,  # off_ones_density = off_ones_density (1) - first one-bit density slot in the scenario vector - type int
    off_trans_density: int,  # off_trans_density = off_trans_density (1) - first data transition density slot in the scenario vector - type int
    off_swing_scale: int,  # off_swing_scale = off_swing_scale (1) - first drive swing scale slot in the scenario vector - type int
    off_driver_enable: int,  # off_driver_enable = off_driver_enable (1) - first driver enable slot in the scenario vector - type int
    off_bias_offset: int,  # off_bias_offset = off_bias_offset (1) - first bias offset slot in the scenario vector - type int
    off_bias_v: int,  # off_bias_v = off_bias_v (1) - first absolute bias voltage in the scenario vector - type int
    off_fault_drop: int,  # off_fault_drop = off_fault_drop (1) - first ADC dropout slot in the scenario vector - type int
    off_fault_stuck: int,  # off_fault_stuck = off_fault_stuck (1) - first ADC stuck code slot in the scenario vector - type int
    off_fault_saturate: int,  # off_fault_saturate = off_fault_saturate (1) - first ADC saturation slot in the scenario vector - type int
    off_fault_glitch: int,  # off_fault_glitch = off_fault_glitch (1) - first heater DAC glitch slot in the scenario vector - type int
    off_aggressor: int,  # off_aggressor = off_aggressor (1) - first aggressor heat-site power slot in the scenario vector - type int
    off_t_base: int,  # off_t_base = off_t_base (1) - package base temperature slot in the scenario vector - type int
    off_xpu_rise: int,  # off_xpu_rise = off_xpu_rise (1) - XPU temperature rise slot in the scenario vector - type int
    swing: NDArray[np.float64],  # swing = swing (V) - nominal drive swings before the scenario multiplier - type float64 ndarray, shape (N,)
    input_t: float,  # input_t = transmission (1) - fixed fraction of laser power reaching the chip - type float
    ring_phase: NDArray[np.float64],  # ring_phase = ring_phase (mixed units) - cold phase parameters for each ring - type float64 ndarray, shape (N, NRP)
    jt_dn: NDArray[np.float64],  # jt_dn = jt_dn (1) - effective index change over the reverse-bias grid - type float64 ndarray, shape (G,)
    jt_al: NDArray[np.float64],  # jt_al = jt_al (1/m) - junction power-loss coefficients on the bias grid - type float64 ndarray, shape (G,)
    jt_c: NDArray[np.float64],  # jt_c = jt_c (F/m) - capacitance per active length on the bias grid - type float64 ndarray, shape (G,)
    jt_rs: NDArray[np.float64],  # jt_rs = jt_rs (ohm*m) - series resistance times active length on the bias grid - type float64 ndarray, shape (G,)
    jt_cum: NDArray[np.float64],  # jt_cum = jt_cum (C/m) - charge per active length integrated over reverse bias - type float64 ndarray, shape (G,)
    ring_fill: NDArray[np.float64],  # ring_fill = ring_fill (1) - junction coverage fraction - type float64 ndarray, shape (N,)
    ring_len_m: NDArray[np.float64],  # ring_len_m = ring_len_m (m) - ring circumference - type float64 ndarray, shape (N,)
    ph_ws: NDArray[np.float64],  # ph_ws = ph_ws (mixed units) - temporary rows used to evaluate ring phase - type float64 ndarray, shape (6, N)
    junction: NDArray[np.float64],  # junction = junction (mixed units) - resonance shifts, capacitances and resistances for both voltage levels - type float64 ndarray, shape (3, N, 2)
    u0: NDArray[np.float64],  # u0 = u0 (W) - power of every thermal source at the start of the step - type float64 ndarray, shape (Q,)
    u1: NDArray[np.float64],  # u1 = u1 (W) - power of every thermal source at the end of the step - type float64 ndarray, shape (Q,)
    x_th: NDArray[np.float64],  # x_th = x (K) - temperature rise stored in each thermal lag, updated in place - type float64 ndarray, shape (X,)
    t_obs: NDArray[np.float64],  # t_obs = T_obs (K) - updated absolute temperature at each observer - type float64 ndarray, shape (O,)
    th_g: NDArray[np.float64],  # th_g = g_o (K/W) - scratch space for the local absorbed-power gain at each observer - type float64 ndarray, shape (O,)
    th_a: NDArray[np.float64],  # th_a = a (1) - lag decay factor exp(-h/tau) of every lag, per substep power of two - type float64 ndarray, shape (n_pow, X)
    th_c0: NDArray[np.float64],  # th_c0 = c0 (K/W) - first-order-hold input coefficient of the start-of-step power, per substep power and lag - type float64 ndarray, shape (n_pow, X)
    th_c1: NDArray[np.float64],  # th_c1 = c1 (K/W) - first-order-hold input coefficient of the end-of-step power, per substep power and lag - type float64 ndarray, shape (n_pow, X)
    th_idx_exo: NDArray[np.int64],  # th_idx_exo = prescribed (1) - indices of lags driven by prescribed source powers - type int64 ndarray, variable length
    th_idx_ax: NDArray[np.int64],  # th_idx_ax = idx_ax (1) - lags initially updated by decay alone - type int64 ndarray, variable length
    th_unit: bool,  # th_unit = unity (1) - whether every source has a thermal multiplier of exactly one - type bool
    th_hs_lo: NDArray[np.int64],  # th_hs_lo = first (1) - first own-heater lag or minus one when that ring has no contiguous run - type int64 ndarray, shape (N,)
    th_hs_hi: NDArray[np.int64],  # th_hs_hi = stop (1) - exclusive end of each ring’s own-heater lag range - type int64 ndarray, shape (N,)
    th_w: NDArray[np.float64],  # th_w = w (K/W) - gain of a power held over the step for each lag, filled per substep power on first use - type float64 ndarray, shape (n_pow, X)
    th_gobs: NDArray[np.float64],  # th_gobs = gobs (K/W) - same-ring absorbed-power gain per observer, for each substep power - type float64 ndarray, shape (n_pow, O)
    th_gsplit: NDArray[np.float64],  # th_gsplit = he_g (K/W) - heater-split gain of each ring, for each substep power - type float64 ndarray, shape (n_pow, N)
    th_ok: NDArray[np.bool_],  # th_ok = ok (1) - whether the gain and coefficient tables of each substep power are filled - type bool ndarray, shape (n_pow,)
    th_pre: NDArray[np.float64],  # th_pre = known (K) - rise of each heater resistor before adding its own power on this step - type float64 ndarray, shape (N,)
    th_sums: NDArray[np.float64],  # th_sums = partial (K) - scratch for each heater observer’s accumulated rise during the lag-by-lag summation - type float64 ndarray, shape (N,)
    th_pcross: NDArray[np.float64],  # th_pcross = p_cross (W) - absorbed powers currently used in cross-ring lag states - type float64 ndarray, shape (N,)
    th_dead: NDArray[np.bool_],  # th_dead = inactive (1) - candidate sources whose lag rises can be skipped while their input power remains zero - type bool ndarray, shape (Q,)
    th_ndead: int,  # th_ndead = count (sources) - number of prescribed sources whose lag states are all positive zero - type int
    th_exo_buf: NDArray[np.int64],  # th_exo_buf = pairs (1) - storage for active prescribed lag and source index pairs in original lag order - type int64 ndarray, length two slots per prescribed lag
    th_obs_end: NDArray[np.int64],  # th_obs_end = obs_end (1) - exclusive end of the active lag interval per observer - type int64 ndarray, shape (O,)
    th_nexo: int,  # th_nexo = count (lags) - number of active lag and source pairs written to th_exo_buf - type int
    th_exo: NDArray[np.int64],  # th_exo = ms_exo (1) - pairs of active prescribed-source lag and source indices - type int64 ndarray, length two slots per pair
    th_hs_tab: NDArray[np.int64],  # th_hs_tab = pairs (1) - lag and source index pairs in lag-position then ring order, with minus one marking own heat - type int64 ndarray, length two slots per pair
    th_hln: int,  # th_hln = count (lags) - common number of retained lags per heater observer or minus one for unequal counts - type int
    th_coef: NDArray[np.float64],  # th_coef = coef (mixed units) - packed decay a, endpoint gains c0 and c1 and held-power gain w of each lag, per substep power - type float64 ndarray, shape (n_pow, 4 X)
    th_ms_cross: NDArray[np.int64],  # th_ms_cross = cross_pairs (1) - cross-ring lag and source-ring indices - type int64 ndarray, length two slots per pair
    th_opt_tab: NDArray[np.int64],  # th_opt_tab = optical_triples (1) - optical lag, observer and source-ring indices - type int64 ndarray, length three slots per triple
    th_uu: NDArray[np.float64],  # th_uu = endpoints (W) - paired source powers at the beginning and end of this step - type float64 ndarray, length two slots per source
    fact: NDArray[np.int64],  # fact = fact (codes) - fast controller heater and bias offsets concatenated in ring order - type int64 ndarray, length twice N
    bi_code_max: int,  # bi_code_max = bi_code_max (codes) - largest unsigned bias code - type int
    bi_vmin: NDArray[np.float64],  # bi_vmin = bi_vmin (V) - minimum reverse voltage of the bias DAC - type float64 ndarray, shape (N,)
    bi_vmax: NDArray[np.float64],  # bi_vmax = bi_vmax (V) - maximum reverse voltage of the bias DAC - type float64 ndarray, shape (N,)
    bi_bit_err: NDArray[np.float64],  # bi_bit_err = bi_bit_err (LSB) - binary DAC bit-weight errors - type float64 ndarray, shape (N, bits)
    bi_bow: NDArray[np.float64],  # bi_bow = bi_bow (LSB) - DAC midscale nonlinearity - type float64 ndarray, shape (N,)
    bi_noise: NDArray[np.float64],  # bi_noise = bi_noise (codes) - rms bias noise in converter codes - type float64 ndarray, shape (N,)
    bi_key: np.uint64,  # bi_key = bi_key (1) - random key for this world’s bias noise - type uint64
    bi_lat: int,  # bi_lat = bi_lat (ticks) - register-to-converter latency - type int
    bi_fifo: NDArray[np.int64],  # bi_fifo = bi_fifo (codes) - ring buffers for delayed bias writes - type int64 ndarray, shape (N, D)
    bi_slew: NDArray[np.float64],  # bi_slew = bi_slew (V/s) - maximum voltage slew rates - type float64 ndarray, shape (N,)
    bi_settle: NDArray[np.float64],  # bi_settle = bi_settle (s) - settling time constants - type float64 ndarray, shape (N,)
    he_full: int,  # he_full = c_max (codes) - largest representable DAC code - type int
    he_law: int,  # he_law = law (1) - driver mode selecting voltage, current or power - type int
    he_bit_err: NDArray[np.float64],  # he_bit_err = epsilon (LSB) - heater DAC bit-weight errors - type float64 ndarray, shape (N, bits)
    he_bow: NDArray[np.float64],  # he_bow = bow (LSB) - heater DAC midscale nonlinearity - type float64 ndarray, shape (N,)
    he_lat: int,  # he_lat = d (ticks) - heater latency including thermal transport - type int
    he_fifo: NDArray[np.int64],  # he_fifo = q (codes) - delayed heater register writes - type int64 ndarray, shape (N, D)
    he_slew: NDArray[np.float64],  # he_slew = s_max (1/s) - maximum normalized-drive slew rate - type float64 ndarray, shape (N,)
    he_settle: NDArray[np.float64],  # he_settle = tau (s) - settling time constants - type float64 ndarray, shape (N,)
    assign: NDArray[np.int64],  # assign = assign (1) - live transmitter laser assignment for each ring - type int64 ndarray, shape (N,)
    ring_to_line: NDArray[np.int64],  # ring_to_line = ring_to_line (1) - configured fallback laser assignment for each ring - type int64 ndarray, shape (N,)
    link_t: float,  # link_t = link_t (1) - power transmission from chip output to receiver - type float
    oma_sens: NDArray[np.float64],  # oma_sens = oma_sens (W) - receiver modulation sensitivity at reference bit-error rate - type float64 ndarray, shape (N,)
    n_temp: int,  # n_temp = n_temp (1) - number of temperature sensors - type int
    ts_in: NDArray[np.float64],  # ts_in = ts_in (K) - scratch temperatures at sensor sites - type float64 ndarray, shape (S,)
    mo_lat: int,  # mo_lat = mo_lat (ticks) - monitor ADC pipeline latency - type int
    mo_pw: NDArray[np.float64],  # mo_pw = mo_pw (mixed units) - monitor parameters including dark-current law - type float64 ndarray, shape (NPW,)
    en_b: NDArray[np.bool_],  # en_b = en_b (1) - laser enable mask passed to the source - type bool ndarray, shape (L,)
    truth_ws: NDArray[np.float64],  # truth_ws = work (mixed units) - temporary rows for batched resonance inversion - type float64 ndarray, shape (3, N)
    ctrl_p_i64: NDArray[np.int64],  # ctrl_p_i64 = ctrl_p_i64 (1) - integer parameters of the compiled controller for this world - type int64 ndarray, variable length
    ctrl_p_f64: NDArray[np.float64],  # ctrl_p_f64 = ctrl_p_f64 (mixed units) - float parameters of the compiled controller for this world - type float64 ndarray, variable length
    ctrl_s_i64: NDArray[np.int64],  # ctrl_s_i64 = ctrl_s_i64 (1) - integer state of the compiled controller for this world - type int64 ndarray, variable length
    ctrl_s_f64: NDArray[np.float64],  # ctrl_s_f64 = ctrl_s_f64 (mixed units) - float state of the compiled controller for this world - type float64 ndarray, variable length
    obs_i64: NDArray[np.int64],  # obs_i64 = obs (codes) - observation vector packed at the edge, every sensor channel and its new flag - type int64 ndarray, shape (n_obs,)
    act_i64: NDArray[np.int64],  # act_i64 = act (codes) - held command vector clipped to the channel ranges - type int64 ndarray, shape (A,)
    sat_count: NDArray[np.int64],  # sat_count = n_sat (events) - per-actuator saturation counters incremented in place - type int64 ndarray, shape (A,)
    pipe_vals: NDArray[np.int64],  # pipe_vals = u_fifo (codes) - queued command vectors indexed by circular slot - type int64 ndarray, shape (D, A)
    pipe_ticks: NDArray[np.int64],  # pipe_ticks = k_due (ticks) - time at which each queued vector can latch - type int64 ndarray, shape (D,)
    pipe_meta: NDArray[np.int64],  # pipe_meta = q (1) - circular queue head and occupied slot count - type int64 ndarray, shape (2,)
    key_sched: np.uint64,  # key_sched = key (1) - random stream assigned to this world’s schedule - type uint64 scalar
    rec_db: bool,  # rec_db = record_db (1) - whether trace selection needs decibel-valued optical outputs - type bool
) -> int:  # return = ticks (ticks) - number of ticks advanced, fewer than n_ticks when a Python controller edge stops the block - type int
    # k is the current plant tick, starting at the first tick k0 of this block.
    k = k0
    # k_end is the exclusive end tick of this block.
    k_end = k0 + n_ticks
    first = True
    while k < k_end:
        # 1-2. [edge] fast kernel, then the controller edge (once per controller period), on this world's arrays
        if first and resume != 0:
            # Python path - the previous call packed the observation of edge k, and the Python step wrote S.act
            if P.schedule != 0:
                _helper_round_robin_apply_a(
                    act_i64, S.act_popped[b], P.act_map, _helper_active_ring(world_int, P.schedule, n_r)
                )
            _io_push_held_command_a(
                act_i64, P.act_map, sat_count, pipe_vals, pipe_ticks, pipe_meta, world_int, k, P.ctrl_latency
            )
            _helper_schedule_next_edge_a(world_int, P.phase, P.period, P.jitter, key_sched)
        else:
            # a normal tick first runs an enabled fast kernel on the samples released by k.
            if P.fast_on != 0:
                _io_deliver_fast_samples_a(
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
            # at a controller edge, release the sensor FIFOs and pack the observation.
            if k == world_int[WI_EDGE_NEXT]:
                _io_release_world_observation_a(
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
                    _helper_active_ring(world_int, P.schedule, n_r),
                )
                if mode != MODE_OPEN and P.schedule != 0:
                    # round robin - the held command of the edge, before a controller reset or step changes it
                    _helper_round_robin_save_a(act_i64, S.act_popped[b])
                # the Python mode returns at the edge and resumes after its caller writes S.act.
                if mode == MODE_PYTHON:
                    world_int[WI_PENDING_EDGE] = k
                    # report the ticks advanced before this edge.
                    return k - k0
                # the compiled controller steps inside the kernel at this edge.
                if mode == MODE_COMPILED:
                    if (
                        world_int[WI_CTRL_RESET] != 0
                    ):  # scenario fault.controller_reset - back to the init state
                        for i in range(ctrl_s_i64.shape[0]):
                            ctrl_s_i64[i] = S.ctrl_s_i64_init[b, i]
                        # restore the float controller state from its init copy as well.
                        for i in range(ctrl_s_f64.shape[0]):
                            ctrl_s_f64[i] = S.ctrl_s_f64_init[b, i]
                        _io_sync_held_command_a(act_i64, P.act_map, ring_int[RI_HE_REG], ring_int[RI_BI_REG])
                        world_int[WI_CTRL_RESET] = 0
                    step_fn(ctrl_p_i64, ctrl_p_f64, ctrl_s_i64, ctrl_s_f64, obs_i64, act_i64)
                    # under round robin, keep only the active ring's changes in per-ring channels.
                    if P.schedule != 0:
                        _helper_round_robin_apply_a(
                            act_i64, S.act_popped[b], P.act_map, _helper_active_ring(world_int, P.schedule, n_r)
                        )
                    _io_push_held_command_a(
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
                _helper_schedule_next_edge_a(world_int, P.phase, P.period, P.jitter, key_sched)
        first = False
        io_apply_world_inputs(
            n_r, ring_bool, S, b, k, P, ring_int, v0, vp, v1, sc_comp_f, sc_tab, sc_keys, sc_cache,
            off_ctrl_reset, world_int, n_l, off_line_enable, line_float, off_laser_dfreq, off_power_db,
            en_b, world_float, off_input_loss, input_t, ring_float, off_ones_density, off_trans_density,
            off_swing_scale, off_driver_enable, off_bias_offset, swing, off_fault_drop, off_fault_stuck,
            off_fault_saturate, off_fault_glitch, ring_int8,
        )
        physics_prepare_ring_drive(
            P, n_r, bi_vmin, bi_vmax, bi_code_max, v0, off_bias_v, ring_int, ring_bool, ring_int8, k,
            fact, bi_fifo, bi_lat, ring_float, bi_bit_err, bi_bow, bi_noise, bi_key, bi_slew, bi_settle,
            b, ring_phase, line_float, jt_dn, jt_al, jt_c, jt_rs, phi0r, phi1r, a0, a1, e0, e1, trt,
            junction, ph_ws, packed_f, packed_i, k2t, k2d, n_l, o_fwhm, fwhm_b, p_in, p1, tref, s0v,
            betav, dpl, jt_cum, ring_fill, ring_len_m,
        )
        # 11. [thermal_in] thermal inputs - held over the step (junction, driver, the previous heater power, the previous absorbed power) or with a first-order hold (the aggressor sites)
        for s in range(u0.shape[0]):
            u0[s] = 0.0
            u1[s] = 0.0
        # each ring's junction, driver, heater and waveguide sources hold their tick-k powers over the step.
        for n in range(n_r):
            s_junction = P.th_junction_src[n]
            # a junction source index of -1 means the ring has no junction heat source.
            if s_junction >= 0:
                u0[s_junction] = ring_float[RF_PJ, n]
                u1[s_junction] = ring_float[RF_PJ, n]
            s_driver = P.th_driver_src[n]
            # a driver source index of -1 means the ring has no driver heat source.
            if s_driver >= 0:
                u0[s_driver] = ring_float[RF_PD, n]
                u1[s_driver] = ring_float[RF_PD, n]
            # every ring has a heater source, held at the previous heater power.
            s_heater = P.th_heater_src[n]
            u0[s_heater] = ring_float[RF_HE_P, n]
            u1[s_heater] = ring_float[RF_HE_P, n]
            s_wg = P.th_wg_src[n]
            # a ring with a waveguide source holds its previous absorbed power.
            if s_wg >= 0:
                u0[s_wg] = ring_float[RF_P_PREV, n]
                u1[s_wg] = ring_float[RF_P_PREV, n]
        # aggressor sites start their first-order hold at the scenario power of tick k.
        for i in range(P.th_agg_src.shape[0]):
            # aggressor i occupies slot off_aggressor + i of the scenario vector.
            u0[P.th_agg_src[i]] = v0[off_aggressor + i]
        # 12. [substep] use h = 1 at the fixed policy, else apply the auto rules
        h = np.int64(1)
        # the auto policy may replace the one-tick step with a larger power of two.
        if P.policy == POLICY_AUTO:
            h = _helper_auto_substep_a(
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
                # pw2 becomes log2 of h, which selects the coefficient table of this step length.
                pw2 += 1
            # re-evaluate the scenario outputs at the step end k + h.
            generators.assembly_world_disturbances(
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
        # build the gain and coefficient tables of this step length on first use.
        if not th_ok[pw2]:
            _physics_thermal_gains(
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
            _packing_lag_coefs(ta, tc0, tc1, th_w[pw2], th_coef[pw2])
            th_ok[pw2] = True
        tcoef = th_coef[pw2]
        # keep the previous-step resonance and absorbed power for the auto-policy rate and P_abs rules.
        for n in range(n_r):
            ring_float[RF_LAMRES_PREV, n] = truth[TR_LAM_RES, n]
            ring_float[RF_PABS_PREV, n] = ring_float[RF_P_ABS, n]
        # aggressor sites end their first-order hold at the scenario power of tick k + h.
        for i in range(P.th_agg_src.shape[0]):
            # aggressor i occupies slot off_aggressor + i of the scenario vector.
            u1[P.th_agg_src[i]] = v1[off_aggressor + i]
        # the end-of-step base temperature is the package base temperature plus the XPU rise.
        t_base_end = v1[off_t_base] + v1[off_xpu_rise]
        world_float[WF_T_BASE1] = t_base_end
        # 13. [heater_split] split the heater observer's temperature before solving the heater DAC path
        # resistance depends on temperature, which depends on this step's heater power P_H (W).
        # T_H = he_tpre + he_g P_H.
        # he_tpre (K) excludes this step's own heater power.
        # he_g is its gain (K/W).
        # electrical.solver_heater_power_row solves this relation with the driver law.
        if th_ndead > 0 and _helper_wake_dead_sources(th_dead, u0, u1):
            # a dead source received an input - its lags (still exactly +0.0) are live again from here on
            th_ndead = 0
            # recount the sources that are still dead.
            for s in range(th_dead.shape[0]):
                # count each source that is still marked dead.
                if th_dead[s]:
                    # add this source to the dead count.
                    th_ndead += 1
            th_nexo = _helper_live_lags(th_dead, P.th_lag_src, P.th_obs_ptr, th_idx_exo, th_exo_buf, th_obs_end)
            # view only the live (lag, source) pairs written to th_exo_buf.
            th_exo = th_exo_buf[: _PAIR_STRIDE * th_nexo]
            th_hln = _assembly_heater_split_table(
                P.th_obs_ptr, th_obs_end, P.th_lag_src, P.th_heater_obs, P.th_heater_src, th_hs_tab
            )
        _packing_source_inputs(u0, u1, th_uu)
        _physics_heater_split_all(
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
        # store each heater's known temperature and self gain for the heater DAC solve.
        for n in range(n_r):
            # he_tpre is the base temperature plus the heater rise without this step's own heater power.
            ring_float[RF_HE_TPRE, n] = t_base_end + th_pre[n]
            ring_float[RF_HE_G, n] = th_gsplit[pw2, n]
        physics_apply_heater_drive(
            ring_int, ring_bool, ring_int8, k, P, n_r, fact, he_fifo, he_lat, he_full, he_bit_err,
            he_bow, ring_float, he_slew, he_settle, he_law, b, world_float, u0, u1,
        )
        # commit every optics output before returning a block or stopping at a Python controller edge.
        # Plant.io_snapshot_physical_state and the parity test read all outputs then.
        # earlier steps need only tick-loop outputs.
        last_step = k + h >= k_end or (mode == MODE_PYTHON and k + h >= world_int[WI_EDGE_NEXT])
        # 14. [thermal] implicit thermal and self-heating step. the optics walk along the bus runs inside it (commit_fn)
        if th_ndead > 0 and _helper_wake_dead_sources(th_dead, u0, u1):
            # a dead source received an input, so rebuild the live-lag tables before the thermal step.
            th_ndead = 0
            # recount the sources that are still dead.
            for s in range(th_dead.shape[0]):
                # count each source that is still marked dead.
                if th_dead[s]:
                    # add this source to the dead count.
                    th_ndead += 1
            th_nexo = _helper_live_lags(th_dead, P.th_lag_src, P.th_obs_ptr, th_idx_exo, th_exo_buf, th_obs_end)
            # view only the live (lag, source) pairs written to th_exo_buf.
            th_exo = th_exo_buf[: _PAIR_STRIDE * th_nexo]
            th_hln = _assembly_heater_split_table(
                P.th_obs_ptr, th_obs_end, P.th_lag_src, P.th_heater_obs, P.th_heater_src, th_hs_tab
            )
        _packing_source_inputs(u0, u1, th_uu)
        nf = _solver_coupled_temperatures_for_tick(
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
        # count self-heating solves that did not converge.
        world_int[WI_N_FAIL] += nf
        # accumulate solver work and accept each ring's new absorbed power and temperature.
        for n in range(n_r):
            # add this ring's self-heating evaluations to the run total.
            world_int[WI_SH_ITER] += ring_int[RI_N_ITER, n]
            # the accepted power and temperature become the start values of the next step.
            ring_float[RF_P_PREV, n] = ring_float[RF_P_NEW, n]
            ring_float[RF_T_BRANCH, n] = ring_float[RF_T_NEW, n]
            ring_float[RF_T_RING, n] = ring_float[RF_T_NEW, n]
        # read each heater resistor temperature from its thermal observer at the step end.
        for n in range(n_r):
            ring_float[RF_T_HEATER, n] = t_obs[P.th_heater_obs[n]]
        # 15. [sense_in, sensors] form sensor inputs and run the sensors for every tick of the step.
        io_sample_world_sensors(
            n_r, ring_float, out_r, n_l, out_rl, P, t_obs, world_float, mo_pw, assign, ring_to_line,
            ring_int, link_t, oma_sens, n_temp, ts_in, h, k, ring_bool, b, ring_int8, mo_lat, S,
            world_int, he_settle, bi_settle,
        )
        # 16. [truth, oracle, metrics] record the end state at k + h and update metrics.
        io_record_world_endpoint(
            n_r, n_l, ring_float, ring_int, ring_bool, truth, line_float, S, b, t_base_end, packed_f,
            packed_i, P, ring_phase, junction, fwhm_b, rec_db, last_step, truth_ws, k, h, world_int,
        )
        # 17. [bookkeeping] step bookkeeping (auto policy - the detuning rate of this step)
        if P.policy == POLICY_AUTO:
            rate = 0.0
            # the detuning rate is the largest resonance change per tick over the rings.
            for n in range(n_r):
                # d is the resonance wavelength change of ring n per tick over this step (m per tick).
                d = abs(truth[TR_LAM_RES, n] - ring_float[RF_LAMRES_PREV, n]) / h
                # keep the largest rate over the rings.
                if d > rate:
                    rate = d
            world_float[WF_RATE] = rate
            # track the largest multi-tick substep of the run.
            if h > 1 and h > world_int[WI_SUB_H_MAX]:
                world_int[WI_SUB_H_MAX] = h
        # count this step once.
        world_int[WI_N_SUBSTEPS] += 1
        # add the h ticks of this step to the tick count.
        world_int[WI_N_TICKS] += h
        world_int[WI_LAST_H] = h
        # advance the plant tick to the end of this step.
        k += h
    # report the number of ticks advanced in this block.
    return k - k0
