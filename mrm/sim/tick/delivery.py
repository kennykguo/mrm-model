# Deliver queued sensor measurements and controller commands at their scheduled ticks.
from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numba import njit
from numpy.typing import NDArray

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
    KParams,
    KState,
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
    P: KParams,  # P = P (mixed units) - packed plant parameters and scenario tables - type KParams
    S: KState,  # S = S (mixed units) - mutable state of the simulated worlds - type KState
    b: int,  # b = b (1) - index of this simulated world - type int
    k: int,  # k = k (ticks) - controller edge tick - type int
) -> None:  # return = None - sensor FIFOs, ring rows and S.obs[b] are updated in place - type None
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
# axes - N = rings, D = FIFO depths, M = ADC samples per controller step, S = temperature sensors, G = PGA gains.
# axes - NRF = ring_float rows, NRI = ring_int rows, NRB = ring_bool rows, NWI = world_int rows, NPR = monitor ring values, NPW = monitor world values, n_f = packed optical floats, n_i = packed optical integers, n_w = PRBS words, n_obs = observation size, n_ch = sensor channels.
@njit(cache=True, _nrt=False)
def _io_release_world_observation_a(
    k: int,  # k = k_now (ticks) - controller edge at which samples become visible - type int
    n_r: int,  # n_r = N (1) - number of rings in this world - type int
    mo_lat: int,  # mo_lat = d_ADC (ticks) - conversion-to-release delay - type int
    mo_fv: NDArray[np.int64],  # mo_fv = c_fifo (codes) - pending packed monitor conversions by ring and queue slot - type int64 ndarray, shape (N, D)
    mo_fr: NDArray[np.int64],  # mo_fr = k_due (ticks) - release edge for each queued conversion - type int64 ndarray, shape (N, D)
    mo_fm: NDArray[np.int64],  # mo_fm = q (1) - queue head and count for each ring - type int64 ndarray, shape (N, 2)
    mo_samples: NDArray[np.int64],  # mo_samples = c (codes) - newly released monitor conversion values - type int64 ndarray, shape (N, M)
    mo_ticks: NDArray[np.int64],  # mo_ticks = k_sample (ticks) - acquisition timestamps of released codes - type int64 ndarray, shape (N, M)
    ring_float: NDArray[np.float64],  # ring_float = ring_float (mixed units) - float values of each ring - type float64 ndarray, shape (NRF, N)
    ring_int: NDArray[np.int64],  # ring_int = ring_int (mixed units) - integer values of each ring - type int64 ndarray, shape (NRI, N)
    ring_bool: NDArray[np.bool_],  # ring_bool = ring_bool (1) - boolean values of each ring - type bool ndarray, shape (NRB, N)
    world_int: NDArray[np.int64],  # world_int = world_int (mixed units) - integer values of this world - type int64 ndarray, shape (NWI,)
    ts_fv: NDArray[np.int64],  # ts_fv = c_fifo (codes) - pending packed temperature conversions by sensor and queue slot - type int64 ndarray, shape (S, D)
    ts_fr: NDArray[np.int64],  # ts_fr = k_due (ticks) - release edge for each queued conversion - type int64 ndarray, shape (S, D)
    ts_fm: NDArray[np.int64],  # ts_fm = q (1) - queue head and count for each sensor - type int64 ndarray, shape (S, 2)
    ts_latest: NDArray[np.int64],  # ts_latest = c_latest (codes) - most recently released converter code - type int64 ndarray, shape (S,)
    ts_new: NDArray[np.bool_],  # ts_new = new (1) - a new code is available this edge - type bool ndarray, shape (S,)
    rb_on: int,  # rb_on = rb_on (1) - 1 when the heater V/I readback exists - type int
    rb_fv: NDArray[np.int64],  # rb_fv = c_fifo (codes) - pending packed readback conversions by ring and queue slot - type int64 ndarray, shape (N, D)
    rb_fr: NDArray[np.int64],  # rb_fr = k_due (ticks) - release edge for each queued conversion - type int64 ndarray, shape (N, D)
    rb_fm: NDArray[np.int64],  # rb_fm = q (1) - queue head and count for each ring - type int64 ndarray, shape (N, 2)
    dp_fv: NDArray[np.int64],  # dp_fv = q_val (errors) - queued error-count measurements - type int64 ndarray, shape (N, D)
    dp_fr: NDArray[np.int64],  # dp_fr = q_tick (ticks) - release tick of each queued error count - type int64 ndarray, shape (N, D)
    dp_fm: NDArray[np.int64],  # dp_fm = q_state (1) - queue head and occupied slot count per lane - type int64 ndarray, shape (N, 2)
    packed_f: NDArray[np.float64],  # packed_f = theta_opt (mixed units) - floating optical parameters and callback workspace - type float64 ndarray, shape (n_f,)
    packed_i: NDArray[np.int64],  # packed_i = i_opt (1) - integer optical dimensions and offsets - type int64 ndarray, shape (n_i,)
    mo_pr: NDArray[np.float64],  # mo_pr = p_ring (mixed units) - ring parameters for responsivity, background, baseline, gain, offset, bow and converter index - type float64 ndarray, shape (N, NPR)
    mo_pw: NDArray[np.float64],  # mo_pw = p_world (mixed units) - shared detector, noise, transfer and timing parameters - type float64 ndarray, shape (NPW,)
    mo_pga: NDArray[np.float64],  # mo_pga = G (1) - available programmable analog gains - type float64 ndarray, shape (G,)
    mo_shot: int,  # mo_shot = enable_shot (1) - include detector shot noise - type int
    dp_bs_tau: float,  # dp_bs_tau = tau (s) - first-order analog front-end time constant - type float
    dp_bs_stia: float,  # dp_bs_stia = S_TIA (A^2/Hz) - one-sided amplifier noise density or negative hardware-default selector - type float
    dp_rin: float,  # dp_rin = S_RIN (1/Hz) - relative laser intensity noise density - type float
    dp_win_bits: int,  # dp_win_bits = n_win (bits) - length of the monitor bit-statistics window - type int
    dp_mode: int,  # dp_mode = mode (1) - deterministic, binomial or PRBS pattern selector - type int
    dp_words: NDArray[np.int64],  # dp_words = w (bits) - sequence packed into 32-bit groups - type int64 ndarray, shape (n_w,)
    dp_pre: NDArray[np.int64],  # dp_pre = n_pre (bits) - ones before each word including the terminal total - type int64 ndarray, shape (n_w + 1,)
    dp_period: int,  # dp_period = P (bits) - period of the packed sequence, zero when absent - type int
    dp_key: np.uint64,  # dp_key = key (1) - counter random stream key - type uint64 scalar
    obs: NDArray[np.int64],  # obs = y (channel units) - output values and freshness flags in controller layout order - type int64 ndarray, shape (n_obs,)
    obs_map: NDArray[np.int64],  # obs_map = M_y (1) - source, value offset and size, flag offset and size, auxiliary index - type int64 ndarray, shape (n_ch, 6)
    active: int,  # active = k_active (1) - ring index exposed to the controller, or -1 for all rings - type int
) -> None:  # return = None - sensor FIFOs, ring rows and obs are updated in place - type None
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
    # release temperature codes only when this world has temperature sensors.
    if ts_latest.shape[0] > 0:
        io_release_temperature_row(k, ts_fv, ts_fr, ts_fm, ts_latest, ts_new)
    # release heater V/I readback codes only when the readback exists.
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
    # the ones and bits channels count since the last controller edge, so reset them after the observation.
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
    fast_fn: Callable,  # fast_fn = fast_fn (1) - compiled fast kernel with the STEP_FT signature, run on newly released monitor samples - type Callable
    P: KParams,  # P = P (mixed units) - packed plant parameters and scenario tables - type KParams
    S: KState,  # S = S (mixed units) - mutable state of the simulated worlds - type KState
    b: int,  # b = b (1) - index of this simulated world - type int
    k: int,  # k = k (ticks) - current plant tick - type int
) -> None:  # return = None - S.fobs[b], fast_seen marks, controller state and S.fact[b] are updated in place - type None
    _io_deliver_fast_samples_a(fast_fn, k, P.n_rings, _helper_world_row(P.mo_lat, b), S.fobs[b], S.ring_int[b], S.mo_fv[b], S.mo_fr[b],
                 S.mo_fm[b], _helper_world_row(S.ctrl_p_i64, b), _helper_world_row(S.ctrl_p_f64, b), S.ctrl_s_i64[b], S.ctrl_s_f64[b],
                 S.fact[b], S.world_int[b])


# run `_io_deliver_fast_samples` on one world's arrays without the numba runtime.
# fv, fr and fm hold FIFO values, release ticks and [head, count].
# fo is the fast observation.
# axes - N = rings, D = FIFO depths, NRI = ring_int rows, NWI = world_int rows.
@njit(cache=True, _nrt=False)
def _io_deliver_fast_samples_a(
    fast_fn: Callable,  # fast_fn = fast_fn (1) - compiled fast kernel with the STEP_FT signature, run on newly released monitor samples - type Callable
    k: int,  # k = k (ticks) - current plant tick - type int
    n_r: int,  # n_r = N (1) - number of rings in this world - type int
    lat: int,  # lat = d_ADC (ticks) - monitor conversion-to-release delay - type int
    fo: NDArray[np.int64],  # fo = fobs (codes) - fast-kernel observation [tick, N, new, code, sample tick] of the samples released now - type int64 ndarray, shape (2 + 3N,)
    ring_int: NDArray[np.int64],  # ring_int = ring_int (mixed units) - integer values of each ring - type int64 ndarray, shape (NRI, N)
    fv: NDArray[np.int64],  # fv = c_fifo (codes) - pending packed monitor conversions by ring and queue slot - type int64 ndarray, shape (N, D)
    fr: NDArray[np.int64],  # fr = k_due (ticks) - release edge for each queued conversion - type int64 ndarray, shape (N, D)
    fm: NDArray[np.int64],  # fm = q (1) - queue head and count for each ring - type int64 ndarray, shape (N, 2)
    ctrl_p_i64: NDArray[np.int64],  # ctrl_p_i64 = ctrl_p_i64 (1) - integer parameters of the compiled controller for this world - type int64 ndarray, variable length
    ctrl_p_f64: NDArray[np.float64],  # ctrl_p_f64 = ctrl_p_f64 (mixed units) - float parameters of the compiled controller for this world - type float64 ndarray, variable length
    ctrl_s_i64: NDArray[np.int64],  # ctrl_s_i64 = ctrl_s_i64 (1) - integer state of the compiled controller for this world - type int64 ndarray, variable length
    ctrl_s_f64: NDArray[np.float64],  # ctrl_s_f64 = ctrl_s_f64 (mixed units) - float state of the compiled controller for this world - type float64 ndarray, variable length
    fact: NDArray[np.int64],  # fact = fact (codes) - fast-kernel heater and bias code offsets, held until the next call - type int64 ndarray, length twice N
    world_int: NDArray[np.int64],  # world_int = world_int (mixed units) - integer values of this world - type int64 ndarray, shape (NWI,)
) -> None:  # return = None - fo, fast_seen marks, controller state and fact are updated in place - type None
    cap = fv.shape[1]
    # call the fast kernel again while any ring still has an unseen released sample.
    while True:
        any_new = False
        fo[FO_TICK] = k
        fo[FO_N] = n_r
        # look for the oldest unseen released sample of each ring.
        for n in range(n_r):
            fo[FO_HEADER + n] = 0                    # new-sample flag of ring n
            fo[FO_HEADER + n_r + n] = 0              # its ADC code
            fo[FO_HEADER + 2 * n_r + n] = 0          # its sample tick
            # read the FIFO head and the number of queued samples of ring n.
            h = fm[n, 0]
            cnt = fm[n, 1]
            # walk the queued samples from the FIFO head.
            for i in range(cnt):
                # the FIFO is circular, so the slot index wraps at its capacity.
                idx = (h + i) % cap
                rel = fr[n, idx]
                # Samples enter this ring’s FIFO in time order with the same ADC latency. If this release is in the future, so are all later ones.
                if rel > k:
                    break
                # a sample released at or before fast_seen was already delivered to the fast kernel.
                if rel <= ring_int[RI_FAST_SEEN, n]:
                    continue
                # mark this sample seen before checking its flags.
                val = fv[n, idx]
                ring_int[RI_FAST_SEEN, n] = rel
                # a dropped sample stays marked as seen and is skipped.
                if ((val >> SAMPLE_FLAG_SHIFT) & SAMPLE_DROPPED) != 0:
                    continue
                # publish the new flag, the code without flag bits and the sample tick, which is the release tick minus latency.
                fo[FO_HEADER + n] = 1
                fo[FO_HEADER + n_r + n] = val & SAMPLE_CODE_MASK
                fo[FO_HEADER + 2 * n_r + n] = rel - lat
                any_new = True
                # deliver at most one sample per ring in each fast-kernel call.
                break
        # stop once no ring has another released, unseen sample.
        if not any_new:
            break
        # run the fast kernel on this batch of samples and count the call.
        fast_fn(ctrl_p_i64, ctrl_p_f64, ctrl_s_i64, ctrl_s_f64, fo, fact)
        world_int[WI_FAST_CALLS] += 1


# copy latched heater and bias registers (codes) into held command act after a controller reset.
# mrm.control.api requires the held command to match these registers before the next step.
# axes - A = act_i64 size, N = rings, n_ch = actuator channels.
@njit(cache=True, _nrt=False)
def _io_sync_held_command_a(
    act: NDArray[np.int64],  # act = act (codes) - held command vector act_i64, overwritten at heater and bias channels - type int64 ndarray, shape (A,)
    act_map: NDArray[np.int64],  # act_map = M_u (1) - destination, offset, width, lower and upper code limits, per-ring flag - type int64 ndarray, shape (n_ch, 6)
    he_reg: NDArray[np.int64],  # he_reg = he_reg (codes) - latched heater DAC register of each ring - type int64 ndarray, shape (N,)
    bi_reg: NDArray[np.int64],  # bi_reg = bi_reg (codes) - latched bias DAC register of each ring - type int64 ndarray, shape (N,)
) -> None:  # return = None - act is updated in place - type None
    # visit every actuator channel of the command layout.
    for i in range(act_map.shape[0]):
        o = act_map[i, AM_OFFSET]
        # overwrite each element of a heater or bias channel from its latched register.
        for j in range(act_map[i, AM_SIZE]):
            # heater channels take the latched heater register.
            if act_map[i, AM_DST] == DST_HEATER:
                # element j of the heater channel belongs to ring j.
                act[o + j] = he_reg[j]
            # bias channels take the latched bias register, while other channels keep the held command.
            elif act_map[i, AM_DST] == DST_BIAS:
                # element j of the bias channel belongs to ring j.
                act[o + j] = bi_reg[j]


# record the world's first out-of-range command before clipping.
# write its tick, act_i64 index and value to world_int[WI_SAT_FIRST_*].
# the runner uses them to raise ActionRangeError when the experiment sets `on_out_of_range: error`.
# axes - A = act_i64 size, n_ch = actuator channels, NWI = world_int rows.
@njit(cache=True, _nrt=False)
def _validation_record_first_out_of_range_a(
    act: NDArray[np.int64],  # act = u (codes) - complete flattened actuator command vector before clipping - type int64 ndarray, shape (A,)
    act_map: NDArray[np.int64],  # act_map = M_u (1) - destination, offset, width, lower and upper code limits, per-ring flag - type int64 ndarray, shape (n_ch, 6)
    world_int: NDArray[np.int64],  # world_int = world_int (mixed units) - integer values of this world - type int64 ndarray, shape (NWI,)
    k: int,  # k = k (ticks) - controller edge tick of the command - type int
) -> None:  # return = None - the first out-of-range command is written to world_int - type None
    # scan channels in layout order so the first out-of-range element is found first.
    for i in range(act_map.shape[0]):
        o = act_map[i, AM_OFFSET]
        lo = act_map[i, AM_MIN]
        hi = act_map[i, AM_MAX]
        # check each element of the channel against the channel code range.
        for j in range(act_map[i, AM_SIZE]):
            # element j of the channel starts at offset o in act.
            v = act[o + j]
            # only the first out-of-range element is reported, so record it and stop.
            if v < lo or v > hi:
                # store its tick, flat act_i64 index and code.
                world_int[WI_SAT_FIRST_TICK] = k
                world_int[WI_SAT_FIRST_ELEM] = o + j
                world_int[WI_SAT_FIRST_VAL] = v
                # the first out-of-range element is stored, so later elements need no check.
                return


# clip held commands, count clipped elements and queue the command for tick k + latency.
# clip act itself so the next controller call sees its clipped command.
# also record the first out-of-range element in world_int[WI_SAT_FIRST_*].
# a full pipeline increments WI_PIPE_OVER.
# axes - A = act_i64 size, D = pipeline depth, n_ch = actuator channels, NWI = world_int rows.
@njit(cache=True, _nrt=False)
def _io_push_held_command_a(
    act: NDArray[np.int64],  # act = u (codes) - complete flattened actuator command vector, clipped in place - type int64 ndarray, shape (A,)
    act_map: NDArray[np.int64],  # act_map = M_u (1) - destination, offset, width, lower and upper code limits, per-ring flag - type int64 ndarray, shape (n_ch, 6)
    sat: NDArray[np.int64],  # sat = n_sat (events) - per-actuator saturation counters incremented in place - type int64 ndarray, shape (A,)
    pipe_vals: NDArray[np.int64],  # pipe_vals = u_fifo (codes) - queued command vectors indexed by circular slot - type int64 ndarray, shape (D, A)
    pipe_ticks: NDArray[np.int64],  # pipe_ticks = k_due (ticks) - time at which each queued vector can latch - type int64 ndarray, shape (D,)
    pipe_meta: NDArray[np.int64],  # pipe_meta = q (1) - circular queue head and occupied slot count - type int64 ndarray, shape (2,)
    world_int: NDArray[np.int64],  # world_int = world_int (mixed units) - integer values of this world - type int64 ndarray, shape (NWI,)
    k: int,  # k = k (ticks) - controller edge tick of the command - type int
    latency: int,  # latency = latency (ticks) - controller latency Controller.latency_ticks - type int
) -> None:  # return = None - act, sat, the pipeline and world_int counters are updated in place - type None
    # a negative first tick means that no out-of-range command has been recorded yet.
    if world_int[WI_SAT_FIRST_TICK] < 0:
        _validation_record_first_out_of_range_a(act, act_map, world_int, k)
    world_int[WI_SAT_TOTAL] += validation_clip_actuator_codes(act, act_map, sat)
    # a full pipeline rejects the command, which counts as a lost command.
    if not io_enqueue_command_vector(pipe_vals, pipe_ticks, pipe_meta, act, k + latency):
        world_int[WI_PIPE_OVER] += 1


# return the ring updated at this controller edge, or -1 for all rings.
# under round_robin, use j % N with j = world_int[WI_EDGE_IDX], counted from controller phase.
# simultaneous scheduling updates all rings.
# controller_interface.schedule selects the mode.
# axes - NWI = world_int rows.
@njit(cache=True, _nrt=False)
def _helper_active_ring(
    world_int: NDArray[np.int64],  # world_int = world_int (mixed units) - integer values of this world - type int64 ndarray, shape (NWI,)
    schedule: int,  # schedule = schedule (1) - controller schedule, 0 simultaneous and 1 round robin - type int
    n_r: int,  # n_r = N (1) - number of rings in this world - type int
) -> int:  # return = active (1) - ring updated at this controller edge, or -1 for all rings - type int
    # round robin over at least one ring updates a single ring at each edge.
    if schedule != 0 and n_r > 0:
        # the edge index counts from the controller phase, so successive edges cycle through the rings.
        return world_int[WI_EDGE_IDX] % n_r
    return np.int64(-1)


# save the held command before a round-robin controller edge writes it.
# save is S.act_popped[b].
# its pipeline-pop use comes after the edge, so this storage is free.
# axes - A = act_i64 size.
@njit(cache=True, _nrt=False)
def _helper_round_robin_save_a(
    act: NDArray[np.int64],  # act = act (codes) - held command vector at the edge - type int64 ndarray, shape (A,)
    save: NDArray[np.int64],  # save = act_popped (codes) - S.act_popped row reused to store the held command - type int64 ndarray, shape (A,)
) -> None:  # return = None - save is overwritten in place - type None
    # copy every command element into the save row.
    for i in range(act.shape[0]):
        save[i] = act[i]


# keep only the active ring's changes in each per-ring command channel.
# AM_PER_RING marks these channels in act_map.
# restore every other ring's saved command.
# apply line and global channels in full, as mrm.control.api.CompositeController does.
# axes - A = act_i64 size, n_ch = actuator channels.
@njit(cache=True, _nrt=False)
def _helper_round_robin_apply_a(
    act: NDArray[np.int64],  # act = act (codes) - held command vector written by the controller - type int64 ndarray, shape (A,)
    save: NDArray[np.int64],  # save = act_popped (codes) - held command saved before the controller edge - type int64 ndarray, shape (A,)
    act_map: NDArray[np.int64],  # act_map = M_u (1) - destination, offset, width, lower and upper code limits, per-ring flag - type int64 ndarray, shape (n_ch, 6)
    active: int,  # active = k_active (1) - ring updated at this edge - type int
) -> None:  # return = None - act is updated in place - type None
    # visit every actuator channel of the command layout.
    for i in range(act_map.shape[0]):
        # line and global channels keep the controller's command in full.
        if act_map[i, AM_PER_RING] == 0:
            continue
        o = act_map[i, AM_OFFSET]
        # restore the saved command of every ring except the active one.
        for j in range(act_map[i, AM_SIZE]):
            # only the active ring keeps the command written by the controller.
            if j != active:
                # element j of a per-ring channel belongs to ring j.
                act[o + j] = save[o + j]


# set the next controller edge at phase_tick + j period + jitter (ticks).
# increment edge index j first.
# mrm.core.timing.helper_schedule_edge_delay supplies the keyed jitter.
# axes - NWI = world_int rows.
@njit(cache=True, _nrt=False)
def _helper_schedule_next_edge_a(
    world_int: NDArray[np.int64],  # world_int = world_int (mixed units) - integer values of this world - type int64 ndarray, shape (NWI,)
    phase_tick: int,  # phase_tick = phase (ticks) - tick of controller edge 0 - type int
    period: int,  # period = period (ticks) - controller period - type int
    jitter: int,  # jitter = J (ticks) - largest allowed edge delay - type int
    key_sched: np.uint64,  # key_sched = key (1) - random stream assigned to this world’s schedule - type uint64 scalar
) -> None:  # return = None - the edge index and next edge tick are written to world_int - type None
    # count this edge before computing the tick of the next one.
    j = world_int[WI_EDGE_IDX] + 1
    world_int[WI_EDGE_IDX] = j
    e = phase_tick + j * period
    # a positive jitter bound adds the keyed edge delay.
    if jitter > 0:
        e += helper_schedule_edge_delay(key_sched, j, jitter)
    world_int[WI_EDGE_NEXT] = e
