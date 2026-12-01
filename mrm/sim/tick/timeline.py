# Advance a single world from its starting tick through commands, physics, sensors and scores.
from __future__ import annotations

import numpy as np
from numba import njit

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
# bracketed keys and step numbers match state_spec.SECTIONS and docs/VARIABLES.md section 4.
# mrm/core/timing.py defines the timing rules.
# each DAC path moves its command input into its register at that path's latch, after the controller pipeline has delivered the command.
@njit(cache=True, _nrt=False)
def _physics_advance_world_steps(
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
                _helper_round_robin_apply_a(
                    act_i64, S.act_popped[b], P.act_map, _helper_active_ring(world_int, P.schedule, n_r)
                )
            _io_push_held_command_a(
                act_i64, P.act_map, sat_count, pipe_vals, pipe_ticks, pipe_meta, world_int, k, P.ctrl_latency
            )
            _helper_schedule_next_edge_a(world_int, P.phase, P.period, P.jitter, key_sched)
        else:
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
                        _io_sync_held_command_a(act_i64, P.act_map, ring_int[RI_HE_REG], ring_int[RI_BI_REG])
                        world_int[WI_CTRL_RESET] = 0
                    step_fn(ctrl_p_i64, ctrl_p_f64, ctrl_s_i64, ctrl_s_f64, obs_i64, act_i64)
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
                pw2 += 1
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
        if th_ndead > 0 and _helper_wake_dead_sources(th_dead, u0, u1):
            # a dead source received an input - its lags (still exactly +0.0) are live again from here on
            th_ndead = 0
            for s in range(th_dead.shape[0]):
                if th_dead[s]:
                    th_ndead += 1
            th_nexo = _helper_live_lags(th_dead, P.th_lag_src, P.th_obs_ptr, th_idx_exo, th_exo_buf, th_obs_end)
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
        for n in range(n_r):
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
            th_ndead = 0
            for s in range(th_dead.shape[0]):
                if th_dead[s]:
                    th_ndead += 1
            th_nexo = _helper_live_lags(th_dead, P.th_lag_src, P.th_obs_ptr, th_idx_exo, th_exo_buf, th_obs_end)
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
        world_int[WI_N_FAIL] += nf
        for n in range(n_r):
            world_int[WI_SH_ITER] += ring_int[RI_N_ITER, n]
            ring_float[RF_P_PREV, n] = ring_float[RF_P_NEW, n]
            ring_float[RF_T_BRANCH, n] = ring_float[RF_T_NEW, n]
            ring_float[RF_T_RING, n] = ring_float[RF_T_NEW, n]
        for n in range(n_r):
            ring_float[RF_T_HEATER, n] = t_obs[P.th_heater_obs[n]]
        io_sample_world_sensors(
            n_r, ring_float, out_r, n_l, out_rl, P, t_obs, world_float, mo_pw, assign, ring_to_line,
            ring_int, link_t, oma_sens, n_temp, ts_in, h, k, ring_bool, b, ring_int8, mo_lat, S,
            world_int, he_settle, bi_settle,
        )
        io_record_world_endpoint(
            n_r, n_l, ring_float, ring_int, ring_bool, truth, line_float, S, b, t_base_end, packed_f,
            packed_i, P, ring_phase, junction, fwhm_b, rec_db, last_step, truth_ws, k, h, world_int,
        )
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
