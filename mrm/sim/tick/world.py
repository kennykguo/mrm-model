# Bind array views and prepare coefficients once for this world and block of time.
from __future__ import annotations

import numpy as np
from numba import njit

from mrm.plant import optics, phase
from mrm.sim.tick.heat_paths import (
    _helper_find_dead_sources,
    _assembly_heater_split_table,
    _assembly_lag_lists,
    _assembly_lag_pair_tables,
    _helper_live_lags,
)
from mrm.sim.tick.layout import (
    _COEF_STRIDE,
    _PAIR_STRIDE,
    _REC_FIELD,
    _SIG_AGGRESSOR,
    _SIG_BIAS_OFFSET,
    _SIG_BIAS_V,
    _SIG_CONTROLLER_RESET,
    _SIG_DRIVER_ENABLE,
    _SIG_FAULT_ADC_DROP,
    _SIG_FAULT_ADC_SATURATE,
    _SIG_FAULT_ADC_STUCK,
    _SIG_FAULT_DAC_GLITCH,
    _SIG_INPUT_LOSS_DB,
    _SIG_LASER_DFREQ,
    _SIG_LASER_POWER_DB,
    _SIG_LINE_ENABLE,
    _SIG_ONES_DENSITY,
    _SIG_SWING_SCALE,
    _SIG_T_BASE,
    _SIG_TRANSITION_DENSITY,
    _SIG_XPU_RISE,
    _UU_STRIDE,
    RI_ASSIGN,
    TR_ER,
    TR_IL,
)
from mrm.sim.tick.optical_state import (
    E_FWHM,
    _packing_extension_offset,
)
from mrm.sim.tick.timeline import (
    _physics_advance_world_steps,
)
from mrm.sim.tick.views import (
    _packing_optical_input_views,
    _packing_signal_offset,
    _helper_world_row,
)


# the world block
# passing KParams and KState copies about 270 array descriptors.
# take the tuples once in _physics_advance_world_block, which allocates views, tables and scratch arrays with the numba runtime.
# pass these arrays to _physics_advance_world_steps and its per-tick helpers.
# tuple wrappers remain for external callers and to document the array interfaces.
#
# _physics_advance_world_steps and its hot helpers use _nrt=False to avoid per-call array reference counting.
# follow these rules -
# allocate only in setup functions with the numba runtime.
# inline view-returning helpers so a runtime-free caller does not retain an unreleased array reference.
# a callee with the runtime must not make argument views.
# numba 0.68 leaks a reference per block in that case.
# pass views into the callee or compile it without the runtime.
# test_kernel_releases_every_array in tests/verification/test_kernel_parity.py checks array reference release.
# advance world b from k0 by up to n_ticks ticks and return the count advanced.
# prepare this world's array views, thermal tables and scratch arrays once per block.
# then call `_physics_advance_world_steps` for the plant event order.
@njit(cache=True)
def _physics_advance_world_block(
    step_fn,
    fast_fn,
    b,
    k0,
    n_ticks,
    mode,
    resume,
    P,
    S,
):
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
    ring_rows, line_rows = _packing_optical_input_views(packed_f, packed_i)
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
    o_fwhm = _packing_extension_offset(packed_i, E_FWHM)
    fwhm_b = P.fwhm_hz[b]
    v0 = S.sc_v0[b]
    v1 = S.sc_v1[b]
    vp = S.sc_vp[b]
    bsc = b if P.sc_comp_f.shape[0] > 1 else 0
    sc_comp_f = P.sc_comp_f[bsc]
    sc_tab = P.sc_tab[bsc]
    sc_keys = P.sc_keys[b]
    sc_cache = S.sc_cache[b]
    off_ctrl_reset = _packing_signal_offset(P, _SIG_CONTROLLER_RESET)
    off_line_enable = _packing_signal_offset(P, _SIG_LINE_ENABLE)
    off_laser_dfreq = _packing_signal_offset(P, _SIG_LASER_DFREQ)
    off_power_db = _packing_signal_offset(P, _SIG_LASER_POWER_DB)
    off_input_loss = _packing_signal_offset(P, _SIG_INPUT_LOSS_DB)
    off_ones_density = _packing_signal_offset(P, _SIG_ONES_DENSITY)
    off_trans_density = _packing_signal_offset(P, _SIG_TRANSITION_DENSITY)
    off_swing_scale = _packing_signal_offset(P, _SIG_SWING_SCALE)
    off_driver_enable = _packing_signal_offset(P, _SIG_DRIVER_ENABLE)
    off_bias_offset = _packing_signal_offset(P, _SIG_BIAS_OFFSET)
    off_bias_v = _packing_signal_offset(P, _SIG_BIAS_V)
    off_fault_drop = _packing_signal_offset(P, _SIG_FAULT_ADC_DROP)
    off_fault_stuck = _packing_signal_offset(P, _SIG_FAULT_ADC_STUCK)
    off_fault_saturate = _packing_signal_offset(P, _SIG_FAULT_ADC_SATURATE)
    off_fault_glitch = _packing_signal_offset(P, _SIG_FAULT_DAC_GLITCH)
    off_aggressor = _packing_signal_offset(P, _SIG_AGGRESSOR)
    off_t_base = _packing_signal_offset(P, _SIG_T_BASE)
    off_xpu_rise = _packing_signal_offset(P, _SIG_XPU_RISE)
    swing = _helper_world_row(P.drv_swing, b)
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
    th_a = _helper_world_row(P.th_a, b)
    th_c0 = _helper_world_row(P.th_c0, b)
    th_c1 = _helper_world_row(P.th_c1, b)
    # lag-pass tables (see "thermal lag-pass tables" above) - the lag lists now, the gains of each substep length on first use (P may change between blocks - Plant.solver_settled_thermal_state swaps the coefficient tables).
    th_idx_exo, th_idx_cross, th_idx_ax, th_unit, th_hs_lo, th_hs_hi = _assembly_lag_lists(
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
    # they are skipped while that lasts (_helper_find_dead_sources)
    th_dead = np.empty(P.th_src_scale.shape[0], np.bool_)
    th_ndead = _helper_find_dead_sources(x_th, P.th_lag_src, P.th_lag_kind, P.th_src_scale.shape[0], th_dead)
    th_exo_buf = np.empty(_PAIR_STRIDE * th_idx_exo.shape[0], np.int64)
    th_obs_end = np.empty(P.th_obs_ptr.shape[0] - 1, np.int64)
    th_nexo = _helper_live_lags(th_dead, P.th_lag_src, P.th_obs_ptr, th_idx_exo, th_exo_buf, th_obs_end)
    th_exo = th_exo_buf[: _PAIR_STRIDE * th_nexo]
    th_hs_max = 0
    for n in range(n_r):
        th_hs_max = max(th_hs_max, P.th_obs_ptr[P.th_heater_obs[n] + 1] - P.th_obs_ptr[P.th_heater_obs[n]])
    th_hs_tab = np.empty(_PAIR_STRIDE * th_hs_max * n_r, np.int64)
    th_hln = _assembly_heater_split_table(
        P.th_obs_ptr, th_obs_end, P.th_lag_src, P.th_heater_obs, P.th_heater_src, th_hs_tab
    )
    # per-lag coefficients (a, c0, c1, w) of each substep length, index pairs, source powers side by side
    th_coef = np.empty((th_npow, _COEF_STRIDE * th_a.shape[1]))
    th_ms_cross, th_opt_tab = _assembly_lag_pair_tables(
        th_idx_cross, P.th_opt_lags, P.th_lag_src, P.th_lag_obs, P.th_src_ring
    )
    th_uu = np.empty(_UU_STRIDE * u0.shape[0])
    fact = S.fact[b]  # fast-kernel action - [heater offset[N], bias offset[N]] (codes)
    # bias DAC
    bi_code_max = (1 << P.bi_bits) - 1
    bi_vmin = _helper_world_row(P.bi_vmin, b)
    bi_vmax = _helper_world_row(P.bi_vmax, b)
    bi_bit_err = _helper_world_row(P.bi_bit_err, b)
    bi_bow = _helper_world_row(P.bi_bow, b)
    bi_noise = _helper_world_row(P.bi_noise, b)
    bi_key = P.bi_key[b]
    bi_lat = _helper_world_row(P.bi_lat, b)
    bi_fifo = S.bi_fifo[b]
    bi_slew = _helper_world_row(P.bi_slew, b)
    bi_settle = _helper_world_row(P.bi_settle, b)
    # heater DAC
    he_full = (1 << P.he_bits) - 1
    he_law = _helper_world_row(P.he_law, b)
    he_bit_err = _helper_world_row(P.he_bit_err, b)
    he_bow = _helper_world_row(P.he_bow, b)
    he_lat = _helper_world_row(P.he_lat, b)
    he_fifo = S.he_fifo[b]
    he_slew = _helper_world_row(P.he_slew, b)
    he_settle = _helper_world_row(P.he_settle, b)
    # sensors
    assign = ring_int[RI_ASSIGN]
    ring_to_line = P.ring_to_line
    link_t = P.dp_link_t[b]
    oma_sens = P.dp_oma_sens[b]
    n_temp = S.ts_in.shape[1]
    ts_in = S.ts_in[b]
    mo_lat = _helper_world_row(P.mo_lat, b)
    mo_pw = P.mo_pw[b]
    en_b = np.empty(n_l, np.bool_)  # laser line enable of the step (no allocation per tick)
    truth_ws = np.empty((3, n_r))  # scratch of _physics_evaluate_world_truth
    # controller edge - this world's controller parameters and state, observation and command vectors, pipeline
    ctrl_p_i64 = _helper_world_row(S.ctrl_p_i64, b)
    ctrl_p_f64 = _helper_world_row(S.ctrl_p_f64, b)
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
    return _physics_advance_world_steps(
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
