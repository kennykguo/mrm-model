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
    spec_i64,
    spec_f64,
):
    n = spec_i64[api.SPEC_I_N_RINGS]
    p = np.zeros(_IP_INIT_CODES + n + 2, dtype=np.int64)
    p[_IP_N_RINGS] = n
    p[_IP_M] = spec_i64[api.SPEC_I_M]
    p[_IP_INIT_CODES + n] = api.helper_sensor_channel_offset(spec_i64, _OVER)
    p[_IP_INIT_CODES + n + 1] = (1 << spec_i64[api.SPEC_I_ADC_BITS]) - 1
    p[_IP_OFF_SAMPLES] = api.helper_sensor_channel_offset(spec_i64, _SAMPLES)
    p[_IP_OFF_COUNT] = api.helper_sensor_channel_offset(spec_i64, _COUNT)
    p[_IP_OFF_VALID] = api.helper_sensor_channel_offset(spec_i64, _VALID)
    p[_IP_OFF_APPLIED] = api.helper_sensor_channel_offset(spec_i64, _APPLIED)
    p[_IP_OFF_HEATER] = api.helper_actuator_channel_offset(spec_i64, _HEATER)
    for k in range(_N_USER_I):
        p[_IP_START + k] = api.helper_integer_controller_parameter(spec_i64, k)          # start law J H K has_init lock_steps settle W ref delay
    for i in range(n):
        p[_IP_INIT_CODES + i] = api.helper_integer_controller_parameter(spec_i64, _N_USER_I + i)
    pf = np.zeros(_FP_TABLES + 2 * n)
    for k in range(_N_USER_F):
        pf[k] = api.helper_float_controller_parameter(spec_f64, k)
    pf[_FP_CODE_LO] = spec_i64[api.SPEC_I_HEATER_MIN]
    pf[_FP_CODE_HI] = spec_i64[api.SPEC_I_HEATER_MAX]
    pf[_FP_SPAN] = api.helper_float_controller_parameter(spec_f64, _N_USER_F)
    for i in range(2 * n):
        pf[_FP_TABLES + i] = api.helper_float_controller_parameter(spec_f64, _N_USER_F + 1 + i)
    J = p[_IP_J]
    H = p[_IP_H]
    s_i = np.zeros(1 + _IS_PER_RING * n, dtype=np.int64)
    s_i[0] = 1
    R = _FS_HIST + J + 2 * H
    s_f = np.zeros(R * n)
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
    y,
    u,
    u_ref,
    peak,
    slope,
    f,
    law,
    smin,
    smax,
):
    s = abs(slope)
    if not (s > 0.0) or math.isinf(s):
        s = 1.0
    return (y - f * peak) / s * helper_gain_schedule(law, u, u_ref, smin, smax)


# compiled twin of _helper_fit_slope (same operations, same order) - bu, by - offsets of the record in sf.
@nb.njit(cache=True)
def _helper_fit_slope_compiled(
    sf,
    bu,
    by,
    j_end,
    f,
    peak,
    K,
):
    if j_end < 2:
        return (
            math.nan,
            sf[bu],
        )
    peak_index = 0
    for j in range(1, j_end):
        if sf[by + j] > sf[by + peak_index]:
            peak_index = j
    target = f * peak
    crossing_index = -1
    for j in range(peak_index, -1, -1):
        if sf[by + j] <= target:
            crossing_index = j
            break
    crossing_found = crossing_index >= 0
    if not crossing_found:
        crossing_index = 0
    lo = crossing_index - K if crossing_index - K > 0 else 0
    hi = crossing_index + K + 1 if crossing_index + K + 1 < peak_index + 1 else peak_index + 1
    n = hi - lo
    d_monitor_d_heater_code = math.nan
    if n >= 2:
        code_sum = 0.0
        monitor_sum = 0.0
        for j in range(lo, hi):
            code_sum += sf[bu + j]
            monitor_sum += sf[by + j]
        mean_code = code_sum / n
        mean_monitor = monitor_sum / n
        cross_sum = 0.0
        code_square_sum = 0.0
        for j in range(lo, hi):
            du = sf[bu + j] - mean_code
            cross_sum += du * (sf[by + j] - mean_monitor)
            code_square_sum += du * du
        if code_square_sum > 0.0:
            d_monitor_d_heater_code = cross_sum / code_square_sum
    if not (d_monitor_d_heater_code < 0.0):
        if peak_index > 0 and sf[bu + peak_index] != sf[bu]:
            d_monitor_d_heater_code = (sf[by + peak_index] - sf[by]) / (sf[bu + peak_index] - sf[bu])
        if not (d_monitor_d_heater_code < 0.0):
            d_monitor_d_heater_code = math.nan
    if not crossing_found and d_monitor_d_heater_code < 0.0 and peak > 0.0:
        y0 = sf[by + crossing_index]
        if 0.0 < y0 < peak:
            g0 = 2.0 * math.sqrt(peak / y0 - 1.0) * y0 * y0
            gf = 2.0 * math.sqrt(1.0 / f - 1.0) * target * target
            d_monitor_d_heater_code = d_monitor_d_heater_code * gf / g0
    return (
        d_monitor_d_heater_code,
        sf[bu + crossing_index],
    )


# compiled twin of _helper_fit_tail (same operations, same order).
@nb.njit(cache=True)
def _helper_fit_tail_compiled(
    sf,
    bu,
    by,
    n,
    K,
    y_clip,
):
    lo = n - 2 * K - 1 if n - 2 * K - 1 > 0 else 0
    valid_count = 0
    code_sum = 0.0
    monitor_sum = 0.0
    for j in range(lo, n):
        if sf[by + j] < y_clip:
            code_sum += sf[bu + j]
            monitor_sum += sf[by + j]
            valid_count += 1
    if valid_count < 2:
        return (
            math.nan,
            sf[bu + n - 1] if n > 0 else 0.0,
        )
    mean_code = code_sum / valid_count
    mean_monitor = monitor_sum / valid_count
    cross_sum = 0.0
    code_square_sum = 0.0
    for j in range(lo, n):
        if sf[by + j] < y_clip:
            du = sf[bu + j] - mean_code
            cross_sum += du * (sf[by + j] - mean_monitor)
            code_square_sum += du * du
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
    p,
    pf,
    s,
    sf,
    obs,
    act,
) -> None:
    n_r = p[_IP_N_RINGS]
    m_max = p[_IP_M]
    start = p[_IP_START]
    law = p[_IP_LAW]
    J = p[_IP_J]
    H = p[_IP_H]
    K = p[_IP_K]
    target_fraction = pf[_FP_FRACTION]
    k_c = pf[_FP_K_C]
    t_ratio = pf[_FP_T_RATIO]
    k2 = pf[_FP_K2]
    smin = pf[_FP_SIGMA_MIN]
    smax = pf[_FP_SIGMA_MAX]
    map_step = pf[_FP_MAP_STEP]
    ramp_step = pf[_FP_RAMP_STEP]
    recap_step = pf[_FP_RECAP_STEP]
    fall_frac = pf[_FP_FALL_FRAC]
    cap_ratio = pf[_FP_CAP_RATIO]
    cap_min = pf[_FP_CAP_MIN]
    lock_tol = pf[_FP_LOCK_TOL]
    fine_step = pf[_FP_FINE_STEP]
    near_ratio = pf[_FP_NEAR_RATIO]
    drop_frac = pf[_FP_DROP_FRAC]
    guard_frac = pf[_FP_GUARD_FRAC]
    guard_def = pf[_FP_GUARD_CODES]
    fall_level = pf[_FP_FALL_LEVEL]
    rec_level = pf[_FP_REC_LEVEL]
    rec_drop = pf[_FP_REC_DROP]
    lo = pf[_FP_CODE_LO]
    hi = pf[_FP_CODE_HI]
    R = _FS_HIST + J + 2 * H
    first = s[0] == 1
    active_ring = obs[OBS_ACTIVE_RING]
    for i in range(n_r):
        integer_base = 1 + _IS_PER_RING * i
        float_base = i * R
        if first:
            if p[_IP_HAS_INIT] == 1:
                u0 = float(p[_IP_INIT_CODES + i])
            elif p[_IP_OFF_APPLIED] >= 0:
                u0 = float(obs[p[_IP_OFF_APPLIED] + i])
            else:
                u0 = 0.0
            sf[float_base + _FS_U] = u0
            sf[float_base + _FS_U_REF] = u0
            sf[float_base + _FS_U_START] = u0
            s[integer_base + _IS_STATE] = start if p[_IP_DELAY] <= 0 else ST_HOLD
            s[integer_base + _IS_FRESH] = 1
            sf[float_base + _FS_GUARD] = guard_def
            s[integer_base + _IS_LOCK_CNT] = 0
        sample_count = obs[p[_IP_OFF_COUNT] + i]
        ok = sample_count > 0
        if p[_IP_OFF_VALID] >= 0 and obs[p[_IP_OFF_VALID] + i] == 0:
            ok = False
        if active_ring >= 0 and active_ring != i:
            ok = False
        if ok:
            acc = 0.0
            for m in range(sample_count):
                acc += float(obs[p[_IP_OFF_SAMPLES] + i * m_max + m])
            y = acc / sample_count
            sf[float_base + _FS_Y] = y
            history_base = float_base + _FS_HIST
            history_count = s[integer_base + _IS_HIST_N]
            hmax = y
            hmin = y
            if history_count > 0:
                hmax = sf[history_base]
                hmin = sf[history_base]
                for j in range(1, history_count):
                    if sf[history_base + j] > hmax:
                        hmax = sf[history_base + j]
                    if sf[history_base + j] < hmin:
                        hmin = sf[history_base + j]
            st = s[integer_base + _IS_STATE]
            u = sf[float_base + _FS_U]
            # p[_IP_INIT_CODES + n_r] is the offset of adc_overrange (-1 - absent)
            clip = p[_IP_INIT_CODES + n_r] >= 0 and obs[p[_IP_INIT_CODES + n_r] + i] != 0
            if st == ST_HOLD:
                s[integer_base + _IS_LOCK_CNT] += 1
                if s[integer_base + _IS_LOCK_CNT] >= p[_IP_DELAY]:
                    s[integer_base + _IS_STATE] = start
                    s[integer_base + _IS_LOCK_CNT] = 0
                    sf[float_base + _FS_U_START] = u
            elif st == ST_CAPTURE:
                if y < sf[float_base + _FS_Y_LO] or sf[float_base + _FS_Y_LO] <= 0.0:
                    sf[float_base + _FS_Y_LO] = y
                if y > sf[float_base + _FS_Y_MAX]:
                    sf[float_base + _FS_Y_MAX] = y
                if (
                    sf[float_base + _FS_Y_MAX] > cap_ratio * sf[float_base + _FS_Y_LO] + cap_min
                    and y < (1.0 - rec_drop) * sf[float_base + _FS_Y_MAX]
                ):
                    s[integer_base + _IS_STATE] = ST_MAP
                    s[integer_base + _IS_MAP_N] = 0
                    sf[float_base + _FS_Y_MAX] = 0.0
                    sf[float_base + _FS_U_START] = u
                    s[integer_base + _IS_FINE_SEEN] = 0
                    sf[float_base + _FS_RISE_MAX] = 0.0
                    sf[float_base + _FS_STEP_PREV] = 0.0
                elif u >= hi:
                    s[integer_base + _IS_STATE] = ST_FAULT
                    sf[float_base + _FS_U] = sf[float_base + _FS_U_START]
                else:
                    sf[float_base + _FS_U] = u + ramp_step if u + ramp_step < hi else hi
            elif st == ST_MAP:
                code_buffer = float_base + _FS_HIST + J
                monitor_buffer = code_buffer + H
                map_count = s[integer_base + _IS_MAP_N]
                if map_count < H:
                    sf[code_buffer + map_count] = u
                    sf[monitor_buffer + map_count] = y
                    map_count += 1
                    s[integer_base + _IS_MAP_N] = map_count
                if y > sf[float_base + _FS_Y_MAX]:
                    sf[float_base + _FS_Y_MAX] = y
                    sf[float_base + _FS_U_MAX] = u
                ymax = sf[float_base + _FS_Y_MAX]
                if clip:
                    pk = float(p[_IP_INIT_CODES + n_r + 1])  # the ADC full scale
                    sf[float_base + _FS_PEAK] = pk
                    monitor_response_per_heater_code, reference_code = _helper_fit_slope_compiled(
                        sf, code_buffer, monitor_buffer, map_count, target_fraction, pk, K
                    )
                    sf[float_base + _FS_SLOPE] = monitor_response_per_heater_code
                    sf[float_base + _FS_U_REF] = reference_code
                    d = sf[float_base + _FS_U_START] - u
                    sf[float_base + _FS_GUARD] = guard_frac * d if d > 0.0 else guard_def
                    if monitor_response_per_heater_code < 0.0:
                        s[integer_base + _IS_STATE] = ST_LOCK
                    else:
                        s[integer_base + _IS_STATE] = ST_DECLIP
                        s[integer_base + _IS_MAP_N] = 0
                    s[integer_base + _IS_FRESH] = 1
                    s[integer_base + _IS_LOCK_CNT] = 0
                elif ymax > 0.0 and (ymax - y) > fall_frac * ymax:
                    sf[float_base + _FS_PEAK] = ymax
                    monitor_response_per_heater_code, reference_code = _helper_fit_slope_compiled(
                        sf, code_buffer, monitor_buffer, map_count - 1, target_fraction, ymax, K
                    )
                    sf[float_base + _FS_SLOPE] = monitor_response_per_heater_code
                    sf[float_base + _FS_U_REF] = reference_code
                    d = sf[float_base + _FS_U_START] - sf[float_base + _FS_U_MAX]
                    sf[float_base + _FS_GUARD] = guard_frac * d if d > 0.0 else 0.0
                    sf[float_base + _FS_U_GUARD] = sf[float_base + _FS_U_MAX] + sf[float_base + _FS_GUARD]
                    sf[float_base + _FS_Y_MAX] = 0.0
                    s[integer_base + _IS_STATE] = (
                        ST_RETURN if monitor_response_per_heater_code < 0.0 else ST_FAULT
                    )
                elif s[integer_base + _IS_FINE_SEEN] == 1 and (ymax - y) > drop_frac * ymax:
                    sf[float_base + _FS_PEAK] = ymax
                    monitor_response_per_heater_code, reference_code = _helper_fit_slope_compiled(
                        sf, code_buffer, monitor_buffer, map_count, target_fraction, ymax, K
                    )
                    sf[float_base + _FS_SLOPE] = monitor_response_per_heater_code
                    sf[float_base + _FS_U_REF] = reference_code
                    d = sf[float_base + _FS_U_START] - sf[float_base + _FS_U_MAX]
                    sf[float_base + _FS_GUARD] = guard_frac * d if d > 0.0 else 0.0
                    s[integer_base + _IS_STATE] = (
                        ST_LOCK if monitor_response_per_heater_code < 0.0 else ST_FAULT
                    )
                    s[integer_base + _IS_FRESH] = 1
                    s[integer_base + _IS_LOCK_CNT] = 0
                elif map_count >= H or u <= lo:
                    s[integer_base + _IS_STATE] = ST_FAULT
                else:
                    W = p[_IP_W]
                    n_ref = p[_IP_N_REF]
                    j = map_count - 1
                    j0 = p[_IP_SETTLE] + W
                    if s[integer_base + _IS_FINE_SEEN] == 0 and j >= j0 and j < H:
                        du = sf[code_buffer + j - W] - sf[code_buffer + j]
                        monitor_response_per_heater_code = (
                            (sf[monitor_buffer + j] - sf[monitor_buffer + j - W]) / du if du > 0.0 else 0.0
                        )
                        if j < j0 + n_ref:
                            sf[float_base + _FS_STEP_PREV] += monitor_response_per_heater_code
                            if j == j0 + n_ref - 1:
                                sf[float_base + _FS_RISE_MAX] = sf[float_base + _FS_STEP_PREV] / n_ref
                        elif monitor_response_per_heater_code < near_ratio * sf[float_base + _FS_RISE_MAX]:
                            s[integer_base + _IS_FINE_SEEN] = 1
                    step = fine_step if s[integer_base + _IS_FINE_SEEN] == 1 else map_step
                    sf[float_base + _FS_U] = u - step if u - step > lo else lo
            elif st == ST_DECLIP:
                code_buffer = float_base + _FS_HIST + J
                monitor_buffer = code_buffer + H
                map_count = s[integer_base + _IS_MAP_N]
                if map_count < H:
                    sf[code_buffer + map_count] = u
                    sf[monitor_buffer + map_count] = y
                    map_count += 1
                    s[integer_base + _IS_MAP_N] = map_count
                if (not clip) and y < target_fraction * sf[float_base + _FS_PEAK]:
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
                    s[integer_base + _IS_STATE] = (
                        ST_LOCK if monitor_response_per_heater_code < 0.0 else ST_FAULT
                    )
                    s[integer_base + _IS_FRESH] = 1
                    s[integer_base + _IS_LOCK_CNT] = 0
                elif u >= hi or map_count >= H:
                    s[integer_base + _IS_STATE] = ST_FAULT
                else:
                    sf[float_base + _FS_U] = u + ramp_step if u + ramp_step < hi else hi
            elif st == ST_RETURN or st == ST_RECAPTURE:
                step_codes = ramp_step if st == ST_RETURN else recap_step
                if u >= sf[float_base + _FS_U_GUARD] and y > sf[float_base + _FS_Y_MAX]:
                    sf[float_base + _FS_Y_MAX] = y
                if (
                    sf[float_base + _FS_Y_MAX] > rec_level * sf[float_base + _FS_PEAK]
                    and y < (1.0 - rec_drop) * sf[float_base + _FS_Y_MAX]
                ):
                    s[integer_base + _IS_STATE] = ST_LOCK
                    s[integer_base + _IS_FRESH] = 1
                    s[integer_base + _IS_LOCK_CNT] = 0
                elif u >= hi or u >= sf[float_base + _FS_U_GUARD] + pf[_FP_SPAN]:
                    s[integer_base + _IS_STATE] = ST_FAULT
                    sf[float_base + _FS_U] = sf[float_base + _FS_U_GUARD] - sf[float_base + _FS_GUARD]
                else:
                    sf[float_base + _FS_U] = u + step_codes if u + step_codes < hi else hi
            elif st == ST_LOCK:
                peak = sf[float_base + _FS_PEAK]
                if history_count >= 1 and (hmax - y) > fall_frac * peak and y < fall_level * peak:
                    s[integer_base + _IS_STATE] = ST_RECAPTURE
                    s[integer_base + _IS_N_FALL] += 1
                    s[integer_base + _IS_LOCK_CNT] = 0
                    sf[float_base + _FS_U_GUARD] = u + sf[float_base + _FS_GUARD]
                    sf[float_base + _FS_Y_MAX] = 0.0
                else:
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
                    if s[integer_base + _IS_FRESH] == 1:
                        sf[float_base + _FS_E_PREV] = e
                        sf[float_base + _FS_V] = 0.0
                        s[integer_base + _IS_FRESH] = 0
                    else:
                        v = sf[float_base + _FS_V] + k2 * e
                        sf[float_base + _FS_V] = v
                        du = k_c * ((e - sf[float_base + _FS_E_PREV]) + t_ratio * e) + v
                        candidate_code = u + du
                        if candidate_code < lo:
                            sf[float_base + _FS_U] = lo
                            if v < 0.0:
                                sf[float_base + _FS_V] = 0.0
                        elif candidate_code > hi:
                            sf[float_base + _FS_U] = hi
                            if v > 0.0:
                                sf[float_base + _FS_V] = 0.0
                        else:
                            sf[float_base + _FS_U] = candidate_code
                        sf[float_base + _FS_E_PREV] = e
                    if peak > 0.0 and abs(y / peak - target_fraction) < lock_tol:
                        s[integer_base + _IS_LOCK_CNT] += 1
                    else:
                        s[integer_base + _IS_LOCK_CNT] = 0
            for j in range(J - 1, 0, -1):
                sf[history_base + j] = sf[history_base + j - 1]
            sf[history_base] = y
            if history_count < J:
                s[integer_base + _IS_HIST_N] = history_count + 1
        act[p[_IP_OFF_HEATER] + i] = np.int64(np.rint(sf[float_base + _FS_U]))
    s[0] = 0
