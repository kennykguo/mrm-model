# Deliver queued sensor measurements and controller commands at their scheduled ticks.
from __future__ import annotations

import numpy as np
from numba import njit

from mrm.control.api import FO_HEADER, FO_N, FO_TICK
from mrm.core.timing import helper_schedule_edge_delay
from mrm.plant import optics
from mrm.plant.datapath import (
    io_release_error_counts_for_world,
    physics_monitor_bit_window_for_world,
)
from mrm.plant.io import (
    AM_DST,
    AM_MAX,
    AM_MIN,
    AM_OFFSET,
    AM_PER_RING,
    AM_SIZE,
    DST_BIAS,
    DST_HEATER,
    io_enqueue_command_vector,
    packing_released_observation,
    validation_clip_actuator_codes,
)
from mrm.plant.sensing import (
    SAMPLE_CODE_MASK,
    SAMPLE_DROPPED,
    SAMPLE_FLAG_SHIFT,
    io_release_heater_readback_row,
    io_release_monitor_row,
    io_release_temperature_row,
    physics_monitor_level_statistics_row,
)
from mrm.sim.tick.layout import (
    RB_ERR_VALID,
    RB_MO_NEW,
    RB_MO_OVER,
    RB_MO_VALID,
    RB_RB_NEW,
    RF_DENS,
    RF_MU0,
    RF_MU1,
    RF_P_BG,
    RF_SIG0,
    RF_SIG1,
    RF_T_ADC,
    RF_T_PD,
    RI_BI_REG,
    RI_BS_A0,
    RI_BS_A1,
    RI_BS_ABOVE,
    RI_BS_N1,
    RI_BS_THR,
    RI_DP_BITPOS,
    RI_DP_BITS,
    RI_DP_ERR,
    RI_DP_ONES,
    RI_FAST_SEEN,
    RI_HE_REG,
    RI_MO_COUNT,
    RI_MO_LATEST,
    RI_PGA,
    RI_RB_I,
    RI_RB_V,
    WI_EDGE_IDX,
    WI_EDGE_NEXT,
    WI_FAST_CALLS,
    WI_MON_LOST,
    WI_PIPE_OVER,
    WI_SAT_FIRST_ELEM,
    WI_SAT_FIRST_TICK,
    WI_SAT_FIRST_VAL,
    WI_SAT_TOTAL,
)
from mrm.sim.tick.views import (
    _helper_world_row,
)


# controller edge and sensors
# release world b's sensor FIFOs at controller edge k and pack obs_i64.
# release monitor, temperature, heater-readback and error-counter data, then run the bit-statistics window.
# `_io_release_world_observation_a` supplies the array-based implementation.
# `_helper_active_ring` selects the ring written to the observation header at this edge.
@njit(cache=True)
def io_release_world_observation(
    P,
    S,
    b,
    k,
) -> None:
    _io_release_world_observation_a(k, P.n_rings, _helper_world_row(P.mo_lat, b), S.mo_fv[b], S.mo_fr[b], S.mo_fm[b], S.mo_samples[b],
               S.mo_ticks[b], S.ring_float[b], S.ring_int[b], S.ring_bool[b], S.world_int[b], S.ts_fv[b], S.ts_fr[b],
               S.ts_fm[b], S.ts_latest[b], S.ts_new[b], P.rb_on, S.rb_fv[b], S.rb_fr[b], S.rb_fm[b], S.dp_fv[b],
               S.dp_fr[b], S.dp_fm[b], S.selfheat_float[b], P.selfheat_int[b], P.mo_pr[b], P.mo_pw[b], P.mo_pga,
               P.mo_shot, P.dp_bs_tau, P.dp_bs_stia, P.dp_rin[b], P.dp_win_bits, P.dp_mode, P.dp_words, P.dp_pre,
               P.dp_period, P.dp_key_dp[b], S.obs[b], P.obs_map, _helper_active_ring(S.world_int[b], P.schedule, P.n_rings))


# release sensors and pack the observation for one world's arrays.
# preserve `io_release_world_observation` call order.
# active selects the updated ring under round_robin, or -1 for all rings.
# pack it into observation-header field OBS_ACTIVE_RING.
@njit(cache=True, _nrt=False)
def _io_release_world_observation_a(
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
) -> None:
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
def _io_deliver_fast_samples(
    fast_fn,
    P,
    S,
    b,
    k,
) -> None:
    _io_deliver_fast_samples_a(fast_fn, k, P.n_rings, _helper_world_row(P.mo_lat, b), S.fobs[b], S.ring_int[b], S.mo_fv[b], S.mo_fr[b],
                 S.mo_fm[b], _helper_world_row(S.ctrl_p_i64, b), _helper_world_row(S.ctrl_p_f64, b), S.ctrl_s_i64[b], S.ctrl_s_f64[b],
                 S.fact[b], S.world_int[b])


# run `_io_deliver_fast_samples` on one world's arrays without the numba runtime.
# fv, fr and fm hold FIFO values, release ticks and [head, count].
# fo is the fast observation.
@njit(cache=True, _nrt=False)
def _io_deliver_fast_samples_a(
    fast_fn,
    k,
    n_r,
    lat,
    fo,
    ring_int,
    fv,
    fr,
    fm,
    ctrl_p_i64,
    ctrl_p_f64,
    ctrl_s_i64,
    ctrl_s_f64,
    fact,
    world_int,
) -> None:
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
def _io_sync_held_command_a(
    act,
    act_map,
    he_reg,
    bi_reg,
) -> None:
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
def _validation_record_first_out_of_range_a(
    act,
    act_map,
    world_int,
    k,
) -> None:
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
def _io_push_held_command_a(
    act,
    act_map,
    sat,
    pipe_vals,
    pipe_ticks,
    pipe_meta,
    world_int,
    k,
    latency,
) -> None:
    if world_int[WI_SAT_FIRST_TICK] < 0:
        _validation_record_first_out_of_range_a(act, act_map, world_int, k)
    world_int[WI_SAT_TOTAL] += validation_clip_actuator_codes(act, act_map, sat)
    if not io_enqueue_command_vector(pipe_vals, pipe_ticks, pipe_meta, act, k + latency):
        world_int[WI_PIPE_OVER] += 1


# return the ring updated at this controller edge, or -1 for all rings.
# under round_robin, use j % N with j = world_int[WI_EDGE_IDX], counted from controller phase.
# simultaneous scheduling updates all rings.
# controller_interface.schedule selects the mode.
@njit(cache=True, _nrt=False)
def _helper_active_ring(
    world_int,
    schedule,
    n_r,
):
    if schedule != 0 and n_r > 0:
        return world_int[WI_EDGE_IDX] % n_r
    return np.int64(-1)


# save the held command before a round-robin controller edge writes it.
# save is S.act_popped[b].
# its pipeline-pop use comes after the edge, so this storage is free.
@njit(cache=True, _nrt=False)
def _helper_round_robin_save_a(
    act,
    save,
) -> None:
    for i in range(act.shape[0]):
        save[i] = act[i]


# keep only the active ring's changes in each per-ring command channel.
# AM_PER_RING marks these channels in act_map.
# restore every other ring's saved command.
# apply line and global channels in full, as mrm.control.api.CompositeController does.
@njit(cache=True, _nrt=False)
def _helper_round_robin_apply_a(
    act,
    save,
    act_map,
    active,
) -> None:
    for i in range(act_map.shape[0]):
        if act_map[i, AM_PER_RING] == 0:
            continue
        o = act_map[i, AM_OFFSET]
        for j in range(act_map[i, AM_SIZE]):
            if j != active:
                act[o + j] = save[o + j]


# set the next controller edge at phase_tick + j period + jitter (ticks).
# increment edge index j first.
# mrm.core.timing.helper_schedule_edge_delay supplies the keyed jitter.
@njit(cache=True, _nrt=False)
def _helper_schedule_next_edge_a(
    world_int,
    phase_tick,
    period,
    jitter,
    key_sched,
) -> None:
    j = world_int[WI_EDGE_IDX] + 1
    world_int[WI_EDGE_IDX] = j
    e = phase_tick + j * period
    if jitter > 0:
        e += helper_schedule_edge_delay(key_sched, j, jitter)
    world_int[WI_EDGE_NEXT] = e
