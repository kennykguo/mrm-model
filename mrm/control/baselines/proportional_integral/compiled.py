# Apply the same tracking decisions to the flat arrays of a compiled controller.
from __future__ import annotations

import math

import numba as nb
import numpy as np

from mrm.control import api
from mrm.control.baselines.proportional_integral.design import (
    ST_CAPTURE,
    ST_DECLIP,
    ST_FAULT,
    ST_HOLD,
    ST_LOCK,
    ST_MAP,
    ST_RECAPTURE,
    ST_RETURN,
    helper_gain_schedule,
)
from mrm.core.channels import OBS_ACTIVE_RING, ActId, ObsId

# p_i64, int parameters - the fixed slots, then the per-ring hand-off codes (N), then off_overrange, ADC full scale
_IP_N_RINGS = 0          # N
_IP_M = 1                # most monitor samples per step (row length of tx.monitor.samples)
_IP_OFF_SAMPLES = 2      # offset of tx.monitor.samples in obs_i64
_IP_OFF_COUNT = 3        # offset of tx.monitor.count
_IP_OFF_VALID = 4        # offset of monitor_valid (-1 - not exposed)
_IP_OFF_APPLIED = 5      # offset of tx.heater.applied (-1 - not exposed)
_IP_OFF_HEATER = 6       # offset of the tx.heater command in act_i64
_IP_START = 7            # start state (ST_MAP, ST_LOCK or ST_CAPTURE) - the first of the user int parameters
_IP_LAW = 8              # gain-schedule law (LAW_*)
_IP_J = 9                # J - length of the jump-detection history (jump_steps)
_IP_H = 10               # H - length of the MAP / DECLIP record (map_buffer)
_IP_K = 11               # K - points on each side of the f-crossing in the slope fit (fit_half_width)
_IP_HAS_INIT = 12        # 1 - the hand-off codes are given (init_codes) - 0 - read tx.heater.applied
_IP_LOCK_STEPS = 13      # lock_steps (telemetry only)
_IP_SETTLE = 14          # map_settle_steps
_IP_W = 15               # W - the MAP slope window (slope_window)
_IP_N_REF = 16           # n_ref - MAP steps averaged into the flank slope reference (ref_steps)
_IP_DELAY = 17           # start delay, controller steps
_IP_INIT_CODES = 18      # the per-ring hand-off codes start here - then off_overrange (-1 - absent), ADC full scale
_N_USER_I = 11           # user int parameters before the hand-off codes (start .. delay)

# p_f64, float parameters - the user floats (same order as PiLock._packing_ring_step_settings), the code range, span, then per-ring tables
_FP_FRACTION = 0         # f, set-point fraction of the peak
_FP_K_C = 1              # k_c, PI gain
_FP_T_RATIO = 2          # T / T_i
_FP_K2 = 3               # type-2 gain per step
_FP_SIGMA_MIN = 4        # clip of the gain schedule
_FP_SIGMA_MAX = 5
_FP_MAP_STEP = 6         # MAP down-step, codes
_FP_RAMP_STEP = 7        # RETURN / CAPTURE / DECLIP up-step, codes
_FP_RECAP_STEP = 8       # RECAPTURE up-step, codes
_FP_FALL_FRAC = 9
_FP_RESERVED = 10        # not used
_FP_CAP_RATIO = 11
_FP_CAP_MIN = 12
_FP_LOCK_TOL = 13
_FP_FINE_STEP = 14
_FP_NEAR_RATIO = 15
_FP_DROP_FRAC = 16       # peak_drop_frac
_FP_GUARD_FRAC = 17
_FP_GUARD_CODES = 18     # the default guard (no MAP)
_FP_FALL_LEVEL = 19
_FP_REC_LEVEL = 20
_FP_REC_DROP = 21
_FP_CODE_LO = 22         # heater code range, from the spec
_FP_CODE_HI = 23
_FP_SPAN = 24            # recapture_span_codes
_FP_TABLES = 25          # the per-ring factory tables start here - peak (N), then slope (N)
_N_USER_F = 22           # user float parameters before the code range (f .. rec_drop)

# s_i64, int state - [0 first] + one block of _IS_PER_RING slots per ring n at 1 + _IS_PER_RING n
_IS_STATE = 0            # st (ST_*)
_IS_HIST_N = 1           # filled entries of the jump-detection history
_IS_LOCK_CNT = 2         # steps within lock_tol in LOCK - the step counter in HOLD
_IS_MAP_N = 3            # points in the MAP / DECLIP record
_IS_N_FALL = 4           # fall-offs seen
_IS_FRESH = 5            # 1 - the PI starts fresh at its next step (bumpless)
_IS_FINE_SEEN = 6        # 1 - MAP is near the top (fine steps, peak test armed)
_IS_PER_RING = 7

# s_f64, float state - one block of R = _FS_HIST + J + 2 H slots per ring n at n R
_FS_U = 0                # heater code (float)
_FS_Y = 1                # block mean of this step
_FS_E_PREV = 2           # previous PI error
_FS_V = 3                # type-2 velocity
_FS_PEAK = 4             # M_pk (factory table or 0 at init)
_FS_SLOPE = 5            # s = dy/dcode at the set-point (factory table or NaN at init)
_FS_U_REF = 6            # code where s was measured (gain-schedule reference)
_FS_Y_MAX = 7            # largest y of the running search
_FS_U_MAX = 8            # code at y_max
_FS_Y_LO = 9             # CAPTURE - smallest y
_FS_U_START = 10         # code at the start of MAP / CAPTURE
_FS_GUARD = 11           # guard width, codes
_FS_U_GUARD = 12         # guard code of RETURN / RECAPTURE
_FS_RISE_MAX = 13        # MAP flank slope reference
_FS_STEP_PREV = 14       # running sum of the flank slopes
_FS_HIST = 15            # then the history (J), the MAP record codes buf_u (H) and levels buf_y (H)

_SAMPLES, _COUNT = int(ObsId.TX_MONITOR_SAMPLES), int(ObsId.TX_MONITOR_COUNT)
_VALID, _APPLIED, _HEATER = int(ObsId.MONITOR_VALID), int(ObsId.TX_HEATER_APPLIED), int(ActId.TX_HEATER)
_OVER = int(ObsId.ADC_OVERRANGE)


# compiled init - the parameter arrays from the spec arrays and PiLockCompiled's user parameters, and the state.
@nb.njit(cache=True)
def packing_pi_lock_initial_arrays(
    spec_i64: np.ndarray,  # spec_i64 = spec_i (mixed units) - packed integer interface header, channel offsets and user integers - type int64 ndarray, length of the packed integer spec
    spec_f64: np.ndarray,  # spec_f64 = spec_f (mixed units) - packed float interface header followed by the user floats and tables - type float64 ndarray, length of the packed float spec
) -> tuple[
    np.ndarray,  # return[0] = p_i64 (mixed units) - fixed slots, user integers, per-ring hand-off codes, over-range offset and ADC full scale - type int64 ndarray, length _IP_INIT_CODES + N + 2
    np.ndarray,  # return[1] = p_f64 (mixed units) - user floats, code range, span, then peak and slope tables - type float64 ndarray, length _FP_TABLES + 2*N
    np.ndarray,  # return[2] = s_i64 (1) - first flag followed by _IS_PER_RING integer slots per ring - type int64 ndarray, length 1 + _IS_PER_RING*N
    np.ndarray,  # return[3] = s_f64 (mixed units) - R float slots per ring, R = _FS_HIST + J + 2*H - type float64 ndarray, length R*N
]:
    # fixed integer slots - ring count, samples per step, over-range offset and ADC full scale after the hand-off codes.
    n = spec_i64[api.SPEC_I_N_RINGS]
    p = np.zeros(_IP_INIT_CODES + n + 2, dtype=np.int64)
    p[_IP_N_RINGS] = n
    p[_IP_M] = spec_i64[api.SPEC_I_M]
    p[_IP_INIT_CODES + n] = api.helper_sensor_channel_offset(spec_i64, _OVER)
    # ADC full scale = 2^bits - 1.
    p[_IP_INIT_CODES + n + 1] = (1 << spec_i64[api.SPEC_I_ADC_BITS]) - 1
    # channel offsets in the observation and command arrays, -1 for an optional channel not exposed.
    p[_IP_OFF_SAMPLES] = api.helper_sensor_channel_offset(spec_i64, _SAMPLES)
    p[_IP_OFF_COUNT] = api.helper_sensor_channel_offset(spec_i64, _COUNT)
    p[_IP_OFF_VALID] = api.helper_sensor_channel_offset(spec_i64, _VALID)
    p[_IP_OFF_APPLIED] = api.helper_sensor_channel_offset(spec_i64, _APPLIED)
    p[_IP_OFF_HEATER] = api.helper_actuator_channel_offset(spec_i64, _HEATER)
    # copy the user integers in their packed order.
    for k in range(_N_USER_I):
        p[_IP_START + k] = api.helper_integer_controller_parameter(spec_i64, k)          # start law J H K has_init lock_steps settle W ref delay
    # the per-ring hand-off codes follow the user integers.
    for i in range(n):
        # ring i's hand-off code, read as its first heater code u0 when has_init is set.
        p[_IP_INIT_CODES + i] = api.helper_integer_controller_parameter(spec_i64, _N_USER_I + i)
    # float parameters - user floats, code range and span, then 2N table entries.
    pf = np.zeros(_FP_TABLES + 2 * n)
    # copy the user floats in the order of PiLock._packing_ring_step_settings.
    for k in range(_N_USER_F):
        pf[k] = api.helper_float_controller_parameter(spec_f64, k)
    # heater code range from the spec, and the recapture span after the user floats.
    pf[_FP_CODE_LO] = spec_i64[api.SPEC_I_HEATER_MIN]
    pf[_FP_CODE_HI] = spec_i64[api.SPEC_I_HEATER_MAX]
    pf[_FP_SPAN] = api.helper_float_controller_parameter(spec_f64, _N_USER_F)
    # the peak and slope tables follow the span.
    for i in range(2 * n):
        # entry i of the peak table then the slope table, which seed each ring's peak and slope below.
        pf[_FP_TABLES + i] = api.helper_float_controller_parameter(spec_f64, _N_USER_F + 1 + i)
    # state starts with the first flag set and R = _FS_HIST + J + 2*H float slots per ring.
    J = p[_IP_J]
    H = p[_IP_H]
    s_i = np.zeros(1 + _IS_PER_RING * n, dtype=np.int64)
    s_i[0] = 1
    R = _FS_HIST + J + 2 * H
    s_f = np.zeros(R * n)
    # each ring starts from its factory peak and slope with a fresh PI.
    for i in range(n):
        s_f[i * R + _FS_PEAK] = pf[_FP_TABLES + i]            # peak (factory table or 0)
        s_f[i * R + _FS_SLOPE] = pf[_FP_TABLES + n + i]       # slope (factory table or nan)
        s_i[1 + _IS_PER_RING * i + _IS_FRESH] = 1
    return (
        p,
        pf,
        s_i,
        s_f,
    )


# compiled twin of _helper_pi_error.
@nb.njit(cache=True)
def _helper_pi_error_compiled(
    y: float,  # y = y (ADC codes) - monitor block mean - type float
    u: float,  # u = u (codes) - current heater code - type float
    u_ref: float,  # u_ref = u_ref (codes) - gain-schedule reference code - type float
    peak: float,  # peak = M_pk (ADC codes) - measured peak - type float
    slope: float,  # slope = dy/du (ADC codes per heater code) - set-point slope - type float
    f: float,  # f = f (1) - target fraction of the peak - type float
    law: int,  # law = law (1) - gain-schedule law, LAW_NONE, LAW_QUADRATIC or LAW_LINEAR - type int
    smin: float,  # smin = sigma_min (1) - lower clip of the gain schedule - type float
    smax: float,  # smax = sigma_max (1) - upper clip of the gain schedule - type float
) -> float:  # return = e (heater codes) - monitor error converted to heater-code error - type float
    # use slope magnitude one when the slope is unknown, zero or infinite.
    s = abs(slope)
    # a zero, NaN or infinite slope magnitude is replaced by one.
    if not (s > 0.0) or math.isinf(s):
        s = 1.0
    # e = (y - f*peak)/abs(slope)*sigma.
    return (y - f * peak) / s * helper_gain_schedule(law, u, u_ref, smin, smax)


# compiled twin of _helper_fit_slope (same operations, same order) - bu, by - offsets of the record in sf.
@nb.njit(cache=True)
def _helper_fit_slope_compiled(
    sf: np.ndarray,  # sf = s_f64 (mixed units) - float state of one world holding the MAP record - type float64 ndarray, length R*N
    bu: int,  # bu = code_buffer (1) - offset of the record's heater codes in sf - type int
    by: int,  # by = monitor_buffer (1) - offset of the record's monitor block means in sf - type int
    j_end: int,  # j_end = j_end (1) - number of recorded points to use - type int
    f: float,  # f = f (1) - target fraction of the peak - type float
    peak: float,  # peak = M (ADC codes) - measured peak - type float
    K: int,  # K = K (points) - points on each side of the crossing in the fit - type int
) -> tuple[
    float,  # return[0] = dy/du (ADC codes per heater code) - negative slope at the set-point, or NaN - type float
    float,  # return[1] = u_ref (codes) - heater code at the crossing, or at the record start - type float
]:
    # fewer than two points cannot give a slope.
    if j_end < 2:
        return (
            math.nan,
            sf[bu],
        )
    peak_index = 0
    # find the index of the record's maximum.
    for j in range(1, j_end):
        # a higher reading moves the maximum.
        if sf[by + j] > sf[by + peak_index]:
            peak_index = j
    # target = f*peak, and the crossing is the last point at or below it before the maximum.
    target = f * peak
    crossing_index = -1
    # search backward from the maximum.
    for j in range(peak_index, -1, -1):
        # a point at or below the target is the crossing.
        if sf[by + j] <= target:
            crossing_index = j
            # the backward search stops at the first crossing.
            break
    # without a crossing the record started above the set-point, so fit at its start.
    crossing_found = crossing_index >= 0
    # fit at the record start when no crossing exists.
    if not crossing_found:
        crossing_index = 0
    # fit window - K points before and K after the crossing, within [0, peak_index].
    lo = crossing_index - K if crossing_index - K > 0 else 0
    # the window ends at the maximum.
    hi = crossing_index + K + 1 if crossing_index + K + 1 < peak_index + 1 else peak_index + 1
    n = hi - lo
    d_monitor_d_heater_code = math.nan
    # a least-squares slope needs at least two points.
    if n >= 2:
        code_sum = 0.0
        monitor_sum = 0.0
        # sum codes and readings over the window.
        for j in range(lo, hi):
            # point j of the record sits at offset bu + j for its code and by + j for its reading.
            code_sum += sf[bu + j]
            monitor_sum += sf[by + j]
        # window means of code and reading.
        mean_code = code_sum / n
        mean_monitor = monitor_sum / n
        cross_sum = 0.0
        code_square_sum = 0.0
        # accumulate the centred cross and square sums.
        for j in range(lo, hi):
            # deviation of the code from its window mean.
            du = sf[bu + j] - mean_code
            cross_sum += du * (sf[by + j] - mean_monitor)
            code_square_sum += du * du
        # the codes must vary for a slope.
        if code_square_sum > 0.0:
            # least-squares slope = sum(du*dy)/sum(du^2).
            d_monitor_d_heater_code = cross_sum / code_square_sum
    # a missing or non-negative fit falls back to the chord from the first point to the maximum.
    if not (d_monitor_d_heater_code < 0.0):
        # the chord needs a maximum after the first point at a different code.
        if peak_index > 0 and sf[bu + peak_index] != sf[bu]:
            # chord slope from the first point to the maximum.
            d_monitor_d_heater_code = (sf[by + peak_index] - sf[by]) / (sf[bu + peak_index] - sf[bu])
        # a non-negative chord is not a stable-flank slope.
        if not (d_monitor_d_heater_code < 0.0):
            d_monitor_d_heater_code = math.nan
    # a slope fitted at a start above the set-point is scaled to the set-point with the Lorentzian law.
    if not crossing_found and d_monitor_d_heater_code < 0.0 and peak > 0.0:
        # y0 is the reading at the record start, where the slope was fitted.
        y0 = sf[by + crossing_index]
        # the law applies between zero and the peak.
        if 0.0 < y0 < peak:
            # |dy/dx| is proportional to 2 sqrt(M/y - 1) y^2 at y0 and at the target.
            g0 = 2.0 * math.sqrt(peak / y0 - 1.0) * y0 * y0
            gf = 2.0 * math.sqrt(1.0 / f - 1.0) * target * target
            d_monitor_d_heater_code = d_monitor_d_heater_code * gf / g0
    # the code at the fit point becomes u_ref, the gain-schedule reference for LOCK.
    return (
        d_monitor_d_heater_code,
        sf[bu + crossing_index],
    )


# compiled twin of _helper_fit_tail (same operations, same order).
@nb.njit(cache=True)
def _helper_fit_tail_compiled(
    sf: np.ndarray,  # sf = s_f64 (mixed units) - float state of one world holding the DECLIP record - type float64 ndarray, length R*N
    bu: int,  # bu = code_buffer (1) - offset of the record's heater codes in sf - type int
    by: int,  # by = monitor_buffer (1) - offset of the record's monitor block means in sf - type int
    n: int,  # n = n (1) - number of recorded points - type int
    K: int,  # K = K (points) - half-width of the tail window, which holds 2K + 1 points - type int
    y_clip: float,  # y_clip = y_clip (ADC codes) - readings at or above this level count as clipped - type float
) -> tuple[
    float,  # return[0] = dy/du (ADC codes per heater code) - least-squares slope of the unclipped tail, or NaN - type float
    float,  # return[1] = u_ref (codes) - heater code of the last point, or 0.0 for an empty record - type float
]:
    # the tail window holds the last 2K + 1 points, starting no earlier than zero.
    lo = n - 2 * K - 1 if n - 2 * K - 1 > 0 else 0
    valid_count = 0
    code_sum = 0.0
    monitor_sum = 0.0
    # sum the unclipped points of the tail.
    for j in range(lo, n):
        # clipped points are left out.
        if sf[by + j] < y_clip:
            # point j of the record sits at offset bu + j for its code and by + j for its reading.
            code_sum += sf[bu + j]
            monitor_sum += sf[by + j]
            valid_count += 1
    # fewer than two unclipped points cannot give a slope.
    if valid_count < 2:
        # the last code is 0.0 for an empty record.
        return (
            math.nan,
            sf[bu + n - 1] if n > 0 else 0.0,
        )
    # means of code and reading over the unclipped points.
    mean_code = code_sum / valid_count
    mean_monitor = monitor_sum / valid_count
    cross_sum = 0.0
    code_square_sum = 0.0
    # accumulate the centred cross and square sums.
    for j in range(lo, n):
        # clipped points are left out.
        if sf[by + j] < y_clip:
            # deviation of the code from its mean.
            du = sf[bu + j] - mean_code
            cross_sum += du * (sf[by + j] - mean_monitor)
            code_square_sum += du * du
    # slope = cross sum over square sum, or NaN when the codes do not vary.
    d_monitor_d_heater_code = cross_sum / code_square_sum if code_square_sum > 0.0 else math.nan
    return (
        d_monitor_d_heater_code,
        sf[bu + n - 1],
    )


# run the compiled twin of _helper_pi_ring_step with the same operations and ordering.
# integer_base selects a ring's state block in s.
# float_base selects its block in sf.
# code_buffer/monitor_buffer select MAP arrays within that block.
# constants below define the ABI.
# shared _helper_fit_slope_compiled/_helper_fit_tail_compiled mirror the Python fits without creating array views.
@nb.njit(cache=True)
def helper_pi_lock_compiled_step(
    p: np.ndarray,  # p = p_i64 (mixed units) - fixed slots, user integers, hand-off codes, over-range offset and ADC full scale of one world - type int64 ndarray, length _IP_INIT_CODES + N + 2
    pf: np.ndarray,  # pf = p_f64 (mixed units) - user floats, code range, span and per-ring tables of one world - type float64 ndarray, length _FP_TABLES + 2*N
    s: np.ndarray,  # s = s_i64 (1) - first flag and per-ring integer state, updated in place - type int64 ndarray, length 1 + _IS_PER_RING*N
    sf: np.ndarray,  # sf = s_f64 (mixed units) - per-ring float state, history and records, updated in place - type float64 ndarray, length R*N
    obs: np.ndarray,  # obs = obs_i64 (channel units) - packed observation of one world - type int64 ndarray, length of the observation layout
    act: np.ndarray,  # act = act_i64 (codes) - packed commands of one world, heater codes written in place - type int64 ndarray, length of the command layout
) -> None:  # return = None - updates the state and writes every ring's heater code - type None
    # unpack the integer settings.
    n_r = p[_IP_N_RINGS]
    m_max = p[_IP_M]
    start = p[_IP_START]
    law = p[_IP_LAW]
    J = p[_IP_J]
    H = p[_IP_H]
    # unpack the float settings in the order of PiLock._packing_ring_step_settings.
    K = p[_IP_K]
    target_fraction = pf[_FP_FRACTION]
    k_c = pf[_FP_K_C]
    t_ratio = pf[_FP_T_RATIO]
    k2 = pf[_FP_K2]
    # clip range of the gain schedule.
    smin = pf[_FP_SIGMA_MIN]
    smax = pf[_FP_SIGMA_MAX]
    # step sizes and fall, capture and lock thresholds.
    map_step = pf[_FP_MAP_STEP]
    ramp_step = pf[_FP_RAMP_STEP]
    recap_step = pf[_FP_RECAP_STEP]
    fall_frac = pf[_FP_FALL_FRAC]
    cap_ratio = pf[_FP_CAP_RATIO]
    cap_min = pf[_FP_CAP_MIN]
    # MAP fine-step, peak and guard settings.
    lock_tol = pf[_FP_LOCK_TOL]
    fine_step = pf[_FP_FINE_STEP]
    near_ratio = pf[_FP_NEAR_RATIO]
    drop_frac = pf[_FP_DROP_FRAC]
    guard_frac = pf[_FP_GUARD_FRAC]
    guard_def = pf[_FP_GUARD_CODES]
    # recovery thresholds and the heater code range.
    fall_level = pf[_FP_FALL_LEVEL]
    rec_level = pf[_FP_REC_LEVEL]
    rec_drop = pf[_FP_REC_DROP]
    lo = pf[_FP_CODE_LO]
    hi = pf[_FP_CODE_HI]
    # R float slots per ring, the first-step flag, and the active ring of a round-robin edge.
    R = _FS_HIST + J + 2 * H
    first = s[0] == 1
    active_ring = obs[OBS_ACTIVE_RING]
    # each ring runs its own state machine from its state blocks.
    for i in range(n_r):
        # ring i's integer block follows the first flag, and its float block starts at i*R.
        integer_base = 1 + _IS_PER_RING * i
        float_base = i * R
        # the first step starts from u0, which is also the gain-schedule reference and the start code.
        if first:
            # configured hand-off codes take precedence.
            if p[_IP_HAS_INIT] == 1:
                # u0 is ring i's packed hand-off code.
                u0 = float(p[_IP_INIT_CODES + i])
            # otherwise read the applied heater register when exposed.
            elif p[_IP_OFF_APPLIED] >= 0:
                # u0 is ring i's entry in the applied heater register.
                u0 = float(obs[p[_IP_OFF_APPLIED] + i])
            else:
                # without either, start from code zero.
                u0 = 0.0
            # store u0 as the heater code, the gain-schedule reference and the start code.
            sf[float_base + _FS_U] = u0
            sf[float_base + _FS_U_REF] = u0
            sf[float_base + _FS_U_START] = u0
            # a configured start delay holds the code before the start state.
            s[integer_base + _IS_STATE] = start if p[_IP_DELAY] <= 0 else ST_HOLD
            # a fresh PI start, the default guard and no lock count.
            s[integer_base + _IS_FRESH] = 1
            sf[float_base + _FS_GUARD] = guard_def
            s[integer_base + _IS_LOCK_CNT] = 0
        # released samples for ring i, and validity from the count, monitor_valid and the active ring.
        sample_count = obs[p[_IP_OFF_COUNT] + i]
        ok = sample_count > 0
        # an exposed monitor_valid flag of zero invalidates the sample.
        if p[_IP_OFF_VALID] >= 0 and obs[p[_IP_OFF_VALID] + i] == 0:
            ok = False
        # on a round-robin edge only the active ring updates.
        if active_ring >= 0 and active_ring != i:
            ok = False
        # without a new valid sample, preserve the state and output.
        if ok:
            acc = 0.0
            # sum the released samples of ring i.
            for m in range(sample_count):
                # ring i's samples start at i*m_max in the sample channel.
                acc += float(obs[p[_IP_OFF_SAMPLES] + i * m_max + m])
            # block mean of the released samples.
            y = acc / sample_count
            sf[float_base + _FS_Y] = y
            # hmax and hmin span the recent readings in the history.
            history_base = float_base + _FS_HIST
            history_count = s[integer_base + _IS_HIST_N]
            hmax = y
            hmin = y
            # an empty history leaves both extremes at this reading.
            if history_count > 0:
                hmax = sf[history_base]
                hmin = sf[history_base]
                # scan the filled part of the history.
                for j in range(1, history_count):
                    # a higher reading raises the maximum.
                    if sf[history_base + j] > hmax:
                        # history entry j becomes the maximum that LOCK compares for a fall.
                        hmax = sf[history_base + j]
                    # a lower reading lowers the minimum.
                    if sf[history_base + j] < hmin:
                        # history entry j becomes the minimum.
                        hmin = sf[history_base + j]
            # the ring's state selects this step's branch, starting from its stored heater code.
            st = s[integer_base + _IS_STATE]
            u = sf[float_base + _FS_U]
            # p[_IP_INIT_CODES + n_r] is the offset of adc_overrange (-1 - absent)
            clip = p[_IP_INIT_CODES + n_r] >= 0 and obs[p[_IP_INIT_CODES + n_r] + i] != 0
            # HOLD waits the configured start delay.
            if st == ST_HOLD:
                # the lock counter doubles as the HOLD step counter toward the start delay.
                s[integer_base + _IS_LOCK_CNT] += 1
                # after delay valid steps, enter the start state from the held code.
                if s[integer_base + _IS_LOCK_CNT] >= p[_IP_DELAY]:
                    # the cleared counter is free for LOCK, and u_start anchors the MAP guard span and the CAPTURE fault return.
                    s[integer_base + _IS_STATE] = start
                    s[integer_base + _IS_LOCK_CNT] = 0
                    sf[float_base + _FS_U_START] = u
            # CAPTURE ramps up until a resonance was seen and the monitor fell back, then MAP.
            elif st == ST_CAPTURE:
                # track the minimum since the start, taking the first reading when none is stored.
                if y < sf[float_base + _FS_Y_LO] or sf[float_base + _FS_Y_LO] <= 0.0:
                    # y becomes the minimum that the resonance test compares against.
                    sf[float_base + _FS_Y_LO] = y
                # track the maximum since the start.
                if y > sf[float_base + _FS_Y_MAX]:
                    # y becomes the maximum that the resonance and decline tests use.
                    sf[float_base + _FS_Y_MAX] = y
                # a seen resonance, max > cap_ratio*min + cap_min, followed by a rec_drop decline starts MAP with a fresh record.
                if (
                    sf[float_base + _FS_Y_MAX] > cap_ratio * sf[float_base + _FS_Y_LO] + cap_min
                    and y < (1.0 - rec_drop) * sf[float_base + _FS_Y_MAX]
                ):
                    # MAP needs an empty record, a new maximum search, flank steps, and this code as the start of its guard span.
                    s[integer_base + _IS_STATE] = ST_MAP
                    s[integer_base + _IS_MAP_N] = 0
                    sf[float_base + _FS_Y_MAX] = 0.0
                    sf[float_base + _FS_U_START] = u
                    s[integer_base + _IS_FINE_SEEN] = 0
                    # MAP starts with no slope reference.
                    sf[float_base + _FS_RISE_MAX] = 0.0
                    sf[float_base + _FS_STEP_PREV] = 0.0
                # at full scale without a crossing, give up and return to the start code.
                elif u >= hi:
                    # FAULT parks the heater at the start code rather than loading the shared supply at full scale.
                    s[integer_base + _IS_STATE] = ST_FAULT
                    sf[float_base + _FS_U] = sf[float_base + _FS_U_START]
                else:
                    # otherwise ramp up by ramp_step, at most to the highest code.
                    sf[float_base + _FS_U] = u + ramp_step if u + ramp_step < hi else hi
            # MAP lowers the heater code and records (code, monitor) pairs.
            elif st == ST_MAP:
                # the record codes follow the history, and the record readings follow the codes.
                code_buffer = float_base + _FS_HIST + J
                monitor_buffer = code_buffer + H
                map_count = s[integer_base + _IS_MAP_N]
                # record this point while the buffer has room.
                if map_count < H:
                    # append (u, y) at slot map_count of the record that the slope fit reads.
                    sf[code_buffer + map_count] = u
                    sf[monitor_buffer + map_count] = y
                    map_count += 1
                    s[integer_base + _IS_MAP_N] = map_count
                # track the maximum and its code.
                if y > sf[float_base + _FS_Y_MAX]:
                    # the maximum becomes the peak at hand-off, and its code ends the guard span.
                    sf[float_base + _FS_Y_MAX] = y
                    sf[float_base + _FS_U_MAX] = u
                # the running maximum after this reading.
                ymax = sf[float_base + _FS_Y_MAX]
                # a clipped monitor cannot measure the peak, so the ADC full scale stands in for it.
                if clip:
                    pk = float(p[_IP_INIT_CODES + n_r + 1])  # the ADC full scale
                    sf[float_base + _FS_PEAK] = pk
                    monitor_response_per_heater_code, reference_code = _helper_fit_slope_compiled(
                        sf, code_buffer, monitor_buffer, map_count, target_fraction, pk, K
                    )
                    sf[float_base + _FS_SLOPE] = monitor_response_per_heater_code
                    sf[float_base + _FS_U_REF] = reference_code
                    # d is the code span mapped from the start.
                    d = sf[float_base + _FS_U_START] - u
                    # the guard is guard_frac of that span, or the default guard without a span.
                    sf[float_base + _FS_GUARD] = guard_frac * d if d > 0.0 else guard_def
                    # a negative fitted slope can lock directly.
                    if monitor_response_per_heater_code < 0.0:
                        # LOCK runs from the fitted slope and reference code stored above.
                        s[integer_base + _IS_STATE] = ST_LOCK
                    else:
                        # clipped from the hand-off on, so ramp red in DECLIP with a new record.
                        s[integer_base + _IS_STATE] = ST_DECLIP
                        s[integer_base + _IS_MAP_N] = 0
                    # either way the next PI start is fresh.
                    s[integer_base + _IS_FRESH] = 1
                    s[integer_base + _IS_LOCK_CNT] = 0
                # a drop larger than fall_frac of the maximum signals a fold crossing before the peak.
                elif ymax > 0.0 and (ymax - y) > fall_frac * ymax:
                    # the fold was crossed before the peak was detected, so the maximum so far is the peak.
                    sf[float_base + _FS_PEAK] = ymax
                    monitor_response_per_heater_code, reference_code = _helper_fit_slope_compiled(
                        sf, code_buffer, monitor_buffer, map_count - 1, target_fraction, ymax, K
                    )
                    sf[float_base + _FS_SLOPE] = monitor_response_per_heater_code
                    sf[float_base + _FS_U_REF] = reference_code
                    # d is the code span from the start to the maximum.
                    d = sf[float_base + _FS_U_START] - sf[float_base + _FS_U_MAX]
                    # the guard is guard_frac of that span, or zero without a span.
                    sf[float_base + _FS_GUARD] = guard_frac * d if d > 0.0 else 0.0
                    sf[float_base + _FS_U_GUARD] = sf[float_base + _FS_U_MAX] + sf[float_base + _FS_GUARD]
                    sf[float_base + _FS_Y_MAX] = 0.0
                    # RETURN needs a negative fitted slope, otherwise the ring faults.
                    s[integer_base + _IS_STATE] = (
                        ST_RETURN if monitor_response_per_heater_code < 0.0 else ST_FAULT
                    )
                # after fine steps begin, a decline of peak_drop_frac past the maximum marks the peak.
                elif s[integer_base + _IS_FINE_SEEN] == 1 and (ymax - y) > drop_frac * ymax:
                    # the peak was passed on the stable branch, so the maximum is the peak for the LOCK error.
                    sf[float_base + _FS_PEAK] = ymax
                    monitor_response_per_heater_code, reference_code = _helper_fit_slope_compiled(
                        sf, code_buffer, monitor_buffer, map_count, target_fraction, ymax, K
                    )
                    sf[float_base + _FS_SLOPE] = monitor_response_per_heater_code
                    sf[float_base + _FS_U_REF] = reference_code
                    # d is the code span from the start to the maximum.
                    d = sf[float_base + _FS_U_START] - sf[float_base + _FS_U_MAX]
                    # the guard is guard_frac of that span, or zero without a span.
                    sf[float_base + _FS_GUARD] = guard_frac * d if d > 0.0 else 0.0
                    # LOCK needs a negative fitted slope, otherwise the ring faults.
                    s[integer_base + _IS_STATE] = (
                        ST_LOCK if monitor_response_per_heater_code < 0.0 else ST_FAULT
                    )
                    s[integer_base + _IS_FRESH] = 1
                    s[integer_base + _IS_LOCK_CNT] = 0
                # a full record or the lowest code ends MAP in FAULT.
                elif map_count >= H or u <= lo:
                    # FAULT keeps the current heater code, since no state branch changes it.
                    s[integer_base + _IS_STATE] = ST_FAULT
                else:
                    # compare the slope over the last W steps with the mean of the first n_ref slopes after settling.
                    W = p[_IP_W]
                    n_ref = p[_IP_N_REF]
                    j = map_count - 1
                    j0 = p[_IP_SETTLE] + W
                    # the comparison starts once settle_n + W points exist and stops once fine steps are armed.
                    if s[integer_base + _IS_FINE_SEEN] == 0 and j >= j0 and j < H:
                        # monitor rise per code over the last W steps, zero without a code change.
                        du = sf[code_buffer + j - W] - sf[code_buffer + j]
                        # a zero code change gives zero rise.
                        monitor_response_per_heater_code = (
                            (sf[monitor_buffer + j] - sf[monitor_buffer + j - W]) / du if du > 0.0 else 0.0
                        )
                        # the first n_ref slopes form the flank reference.
                        if j < j0 + n_ref:
                            # add this slope to the running sum that becomes the flank reference.
                            sf[float_base + _FS_STEP_PREV] += monitor_response_per_heater_code
                            # the last reference point sets the mean flank slope.
                            if j == j0 + n_ref - 1:
                                # mean of the n_ref reference slopes.
                                sf[float_base + _FS_RISE_MAX] = sf[float_base + _FS_STEP_PREV] / n_ref
                        # a slope below near_ratio of the reference arms fine steps and the peak test.
                        elif monitor_response_per_heater_code < near_ratio * sf[float_base + _FS_RISE_MAX]:
                            # later MAP steps use fine_step and test for the peak drop.
                            s[integer_base + _IS_FINE_SEEN] = 1
                    # fine steps near the top, map steps on the flank.
                    step = fine_step if s[integer_base + _IS_FINE_SEEN] == 1 else map_step
                    # lower the code by one step, not below the lowest code.
                    sf[float_base + _FS_U] = u - step if u - step > lo else lo
            # DECLIP ramps red, recording, until the monitor reads below f x full scale.
            elif st == ST_DECLIP:
                # the record codes follow the history, and the record readings follow the codes.
                code_buffer = float_base + _FS_HIST + J
                monitor_buffer = code_buffer + H
                map_count = s[integer_base + _IS_MAP_N]
                # record this point while the buffer has room.
                if map_count < H:
                    # append (u, y) at slot map_count of the record that the slope fit reads.
                    sf[code_buffer + map_count] = u
                    sf[monitor_buffer + map_count] = y
                    map_count += 1
                    s[integer_base + _IS_MAP_N] = map_count
                # an unclipped reading below f*peak ends DECLIP with a fit over the unclipped tail.
                if (not clip) and y < target_fraction * sf[float_base + _FS_PEAK]:
                    # points within 0.1 % of full scale count as clipped.
                    monitor_response_per_heater_code, reference_code = _helper_fit_tail_compiled(
                        sf,
                        code_buffer,
                        monitor_buffer,
                        map_count,
                        K,
                        0.999 * float(p[_IP_INIT_CODES + n_r + 1]),
                    )
                    sf[float_base + _FS_SLOPE] = monitor_response_per_heater_code
                    sf[float_base + _FS_U_REF] = reference_code
                    # LOCK needs a negative fitted slope, otherwise the ring faults.
                    s[integer_base + _IS_STATE] = (
                        ST_LOCK if monitor_response_per_heater_code < 0.0 else ST_FAULT
                    )
                    s[integer_base + _IS_FRESH] = 1
                    s[integer_base + _IS_LOCK_CNT] = 0
                # the highest code or a full record ends DECLIP in FAULT.
                elif u >= hi or map_count >= H:
                    # FAULT keeps the current heater code, since no state branch changes it.
                    s[integer_base + _IS_STATE] = ST_FAULT
                else:
                    # otherwise ramp red by ramp_step, at most to the highest code.
                    sf[float_base + _FS_U] = u + ramp_step if u + ramp_step < hi else hi
            # RETURN and RECAPTURE ramp up past the guard until the monitor has peaked and turned down.
            elif st == ST_RETURN or st == ST_RECAPTURE:
                # RETURN uses ramp_step and RECAPTURE uses recap_step.
                step_codes = ramp_step if st == ST_RETURN else recap_step
                # only readings above the guard count toward the new maximum.
                if u >= sf[float_base + _FS_U_GUARD] and y > sf[float_base + _FS_Y_MAX]:
                    # y becomes the maximum that the stable-side test compares against.
                    sf[float_base + _FS_Y_MAX] = y
                # a rise above rec_level*peak followed by a rec_drop decline is the stable side, so resume PI.
                if (
                    sf[float_base + _FS_Y_MAX] > rec_level * sf[float_base + _FS_PEAK]
                    and y < (1.0 - rec_drop) * sf[float_base + _FS_Y_MAX]
                ):
                    # LOCK resumes with a fresh PI start for a bumpless handoff and a cleared lock count.
                    s[integer_base + _IS_STATE] = ST_LOCK
                    s[integer_base + _IS_FRESH] = 1
                    s[integer_base + _IS_LOCK_CNT] = 0
                # beyond the guard span or the code range, give up and return to the code at the fall.
                elif u >= hi or u >= sf[float_base + _FS_U_GUARD] + pf[_FP_SPAN]:
                    # FAULT parks the heater at the fall code, u_guard minus the guard, never at full scale.
                    s[integer_base + _IS_STATE] = ST_FAULT
                    sf[float_base + _FS_U] = sf[float_base + _FS_U_GUARD] - sf[float_base + _FS_GUARD]
                else:
                    # otherwise ramp up by the state's step, at most to the highest code.
                    sf[float_base + _FS_U] = u + step_codes if u + step_codes < hi else hi
            # LOCK runs the velocity PI and watches for a fall.
            elif st == ST_LOCK:
                # the measured peak sets the fall thresholds and the monitor error.
                peak = sf[float_base + _FS_PEAK]
                # a fall larger than fall_frac*peak within jump_steps and below fall_level*peak starts RECAPTURE above a guard.
                if history_count >= 1 and (hmax - y) > fall_frac * peak and y < fall_level * peak:
                    # RECAPTURE ramps up from here, after counting the fall and clearing the lock count.
                    s[integer_base + _IS_STATE] = ST_RECAPTURE
                    s[integer_base + _IS_N_FALL] += 1
                    s[integer_base + _IS_LOCK_CNT] = 0
                    # the recapture guard lies the guard span above the code at the fall.
                    sf[float_base + _FS_U_GUARD] = u + sf[float_base + _FS_GUARD]
                    sf[float_base + _FS_Y_MAX] = 0.0
                else:
                    # e = (y - f*peak)/abs(slope)*sigma(u).
                    e = _helper_pi_error_compiled(
                        y,
                        u,
                        sf[float_base + _FS_U_REF],
                        peak,
                        sf[float_base + _FS_SLOPE],
                        target_fraction,
                        law,
                        smin,
                        smax,
                    )
                    # a fresh lock initializes the previous error and velocity for a bumpless handoff.
                    if s[integer_base + _IS_FRESH] == 1:
                        # the next increment starts from this error with zero velocity, and later steps are not fresh.
                        sf[float_base + _FS_E_PREV] = e
                        sf[float_base + _FS_V] = 0.0
                        s[integer_base + _IS_FRESH] = 0
                    else:
                        # v[k] = v[k-1] + k2*e[k] and du = k_c*((e[k] - e[k-1]) + (T/T_i)*e[k]) + v[k].
                        v = sf[float_base + _FS_V] + k2 * e
                        sf[float_base + _FS_V] = v
                        du = k_c * ((e - sf[float_base + _FS_E_PREV]) + t_ratio * e) + v
                        candidate_code = u + du
                        # clamp at the lowest code and stop velocity pushing further down.
                        if candidate_code < lo:
                            # the stored code is the clamped output that the next increment builds on.
                            sf[float_base + _FS_U] = lo
                            # reset a velocity that pushes into the lower clamp.
                            if v < 0.0:
                                # anti-windup - the type-2 velocity stops accumulating into the active clamp.
                                sf[float_base + _FS_V] = 0.0
                        # clamp at the highest code and stop velocity pushing further up.
                        elif candidate_code > hi:
                            # the stored code is the clamped output that the next increment builds on.
                            sf[float_base + _FS_U] = hi
                            # reset a velocity that pushes into the upper clamp.
                            if v > 0.0:
                                # anti-windup - the type-2 velocity stops accumulating into the active clamp.
                                sf[float_base + _FS_V] = 0.0
                        else:
                            # inside the code range the candidate is applied unchanged.
                            sf[float_base + _FS_U] = candidate_code
                        # store the error for the next increment.
                        sf[float_base + _FS_E_PREV] = e
                    # count consecutive readings within lock_tol of the target fraction for the locked telemetry.
                    if peak > 0.0 and abs(y / peak - target_fraction) < lock_tol:
                        # one more consecutive reading within lock_tol.
                        s[integer_base + _IS_LOCK_CNT] += 1
                    else:
                        # a reading outside lock_tol restarts the count.
                        s[integer_base + _IS_LOCK_CNT] = 0
            # jump-detection history - the last J block means, newest first.
            for j in range(J - 1, 0, -1):
                # shift each entry one place older.
                sf[history_base + j] = sf[history_base + j - 1]
            sf[history_base] = y
            # the history fills up to J entries.
            if history_count < J:
                # one more filled entry.
                s[integer_base + _IS_HIST_N] = history_count + 1
        # write every ring's rounded heater code, held or updated.
        act[p[_IP_OFF_HEATER] + i] = np.int64(np.rint(sf[float_base + _FS_U]))
    s[0] = 0
