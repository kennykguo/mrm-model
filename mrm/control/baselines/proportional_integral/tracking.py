# Update the PI tracking state of one ring from its last reading.
from __future__ import annotations

import math

import numpy as np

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


# State of one ring, in plain Python floats.
# the compiled port (`helper_pi_lock_compiled_step`) repeats every operation in the same order on the same values, so both return the same codes (tests/verification/test_ctrl_a_pi.py).
class _PiRing:

    __slots__ = ("st", "u", "y", "e_prev", "v", "peak", "slope", "u_ref", "y_max", "u_max", "y_lo", "u_start",
                 "guard", "u_guard", "rise_max", "step_prev", "hist", "hist_n", "lock_cnt", "map_n", "n_fall", "fresh",
                 "fine_seen", "buf_u", "buf_y")

    # start a ring in HOLD with zero codes, an unknown slope, an empty fall history and an empty MAP record.
    def __init__(
        self: _PiRing,  # self = ring (mixed units) - acquisition and feedback state for one ring - type _PiRing
        J: int,  # J = J (steps) - length of the fall-off history, jump_steps - type int
        H: int,  # H = H (steps) - capacity of the MAP record, map_buffer - type int
    ) -> None:  # return = None - stores the initial state on self - type None
        self.st = ST_HOLD
        self.u = self.y = self.e_prev = self.v = self.peak = self.u_ref = 0.0
        self.y_max = self.u_max = self.y_lo = self.u_start = self.guard = self.u_guard = self.rise_max = 0.0
        self.step_prev = 0.0
        self.slope = math.nan
        # J recent block means for fall detection, newest first.
        self.hist = [0.0] * J
        self.hist_n = self.lock_cnt = self.map_n = self.n_fall = self.fine_seen = 0
        # fresh = 1 initializes the PI error and velocity at the next LOCK step.
        self.fresh = 1
        self.buf_u = np.zeros(H)
        self.buf_y = np.zeros(H)


# convert monitor error to heater-code error using the measured slope and gain schedule.
# return (y-f*measured_peak)/abs(slope)*sigma.
# use slope magnitude one if unknown or infinite.
# f is a configurable target fraction, not a physical constant.
# delta=lambda_res-lambda_laser.
# heating raises delta.
# on the self-locking flank delta>0, so the resonance is red of the fixed laser and warming reduces absorption.
# y also decreases with heater code.
# a positive monitor error therefore asks for more heater.
# a negative error asks for less.
# with heater-only detuning u and optical heating G*P_abs(delta), delta=u+G*P_abs(delta).
# the local sensitivity is ddelta/du=1/(1-G*P_abs').
# for P_abs'<0 this is negative feedback, giving
# about 3–7 times less sensitivity in nominal lightmatter_2026_eight_ring_transmitter.
# the blue flank is unstable where G*P_abs'>1.
# for a pure Lorentzian with HWHM w, fraction f corresponds to delta=w*sqrt(1/f-1).
# this relation is an intuition/telemetry approximation for NRZ-broadened optics.
# in nominal lightmatter_2026_eight_ring_transmitter, bistability ratio r is about six and the fold is only w/(3*r), about 9 pm, blue of the peak.
# approaching the peak too far can end this stable branch.
# see selfheat.physics_lorentzian_bistability_ratio and docs/research/01_LIGHTMATTER_PUBLIC.md for the GF/LIGHTMATTER_2026 lock-side convention.
def _helper_pi_error(
    r: _PiRing,  # r = ring (mixed units) - state of the ring, with its reading y, peak, slope and codes - type _PiRing
    f: float,  # f = f (1) - target fraction of the measured peak - type float
    law: int,  # law = law (1) - gain-schedule law, LAW_NONE, LAW_QUADRATIC or LAW_LINEAR - type int
    smin: float,  # smin = sigma_min (1) - lower clip of the gain schedule - type float
    smax: float,  # smax = sigma_max (1) - upper clip of the gain schedule - type float
) -> float:  # return = e (heater codes) - monitor error converted to heater-code error - type float
    # use slope magnitude one when the slope is unknown, zero or infinite.
    abs_monitor_per_heater_code = abs(r.slope)
    # a zero, NaN or infinite slope magnitude is replaced by one.
    if not (abs_monitor_per_heater_code > 0.0) or math.isinf(abs_monitor_per_heater_code):
        abs_monitor_per_heater_code = 1.0
    # e = (y - f*peak)/abs(slope)*sigma.
    return (r.y - f * r.peak) / abs_monitor_per_heater_code * helper_gain_schedule(law, r.u, r.u_ref, smin, smax)


# (dy/du at the set-point, u there) from the MAP record [0, j_end).
# a least-squares fit over the points around the last sample at or below f*peak before the maximum.
# when the record starts above the set-point (a hand-off closer to the peak than f), the slope fitted at the start is scaled to the set-point with the Lorentzian law |dy/dx| = 2 sqrt(M/y - 1) y^2 / M (relief ignored - a documented approximation).
# Falls back to the chord from the first point to the maximum.
# axes - H = MAP record capacity.
def _helper_fit_slope(
    buf_u: np.ndarray,  # buf_u = u (codes) - heater codes of the MAP record - type float64 ndarray, shape (H,)
    buf_y: np.ndarray,  # buf_y = y (ADC codes) - monitor block means of the MAP record - type float64 ndarray, shape (H,)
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
            buf_u[0],
        )
    peak_index = 0
    # find the index of the record's maximum.
    for j in range(1, j_end):
        # a higher reading moves the maximum.
        if buf_y[j] > buf_y[peak_index]:
            peak_index = j
    # target = f*peak, and the crossing is the last point at or below it before the maximum.
    target = f * peak
    crossing_index = -1
    # search backward from the maximum.
    for j in range(peak_index, -1, -1):
        # a point at or below the target is the crossing.
        if buf_y[j] <= target:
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
            code_sum += buf_u[j]
            monitor_sum += buf_y[j]
        # window means of code and reading.
        mean_code = code_sum / n
        mean_monitor = monitor_sum / n
        cross_sum = 0.0
        code_square_sum = 0.0
        # accumulate the centred cross and square sums.
        for j in range(lo, hi):
            # deviation of the code from its window mean.
            du = buf_u[j] - mean_code
            cross_sum += du * (buf_y[j] - mean_monitor)
            code_square_sum += du * du
        # the codes must vary for a slope.
        if code_square_sum > 0.0:
            # least-squares slope = sum(du*dy)/sum(du^2).
            d_monitor_d_heater_code = cross_sum / code_square_sum
    # a missing or non-negative fit falls back to the chord from the first point to the maximum.
    if not (d_monitor_d_heater_code < 0.0):
        # the chord needs a maximum after the first point at a different code.
        if peak_index > 0 and buf_u[peak_index] != buf_u[0]:
            # chord slope from the first point to the maximum.
            d_monitor_d_heater_code = (buf_y[peak_index] - buf_y[0]) / (buf_u[peak_index] - buf_u[0])
        # a non-negative chord is not a stable-flank slope.
        if not (d_monitor_d_heater_code < 0.0):
            d_monitor_d_heater_code = math.nan
    # a slope fitted at a start above the set-point is scaled to the set-point with the Lorentzian law.
    if not crossing_found and d_monitor_d_heater_code < 0.0 and peak > 0.0:
        y0 = buf_y[crossing_index]
        # the law applies between zero and the peak.
        if 0.0 < y0 < peak:
            # |dy/dx| is proportional to 2 sqrt(M/y - 1) y^2 at y0 and at the target.
            g0 = 2.0 * math.sqrt(peak / y0 - 1.0) * y0 * y0
            gf = 2.0 * math.sqrt(1.0 / f - 1.0) * target * target
            d_monitor_d_heater_code = d_monitor_d_heater_code * gf / g0
    return (
        d_monitor_d_heater_code,
        buf_u[crossing_index],
    )


# (dy/du, u at the last point) from the last 2 K + 1 points of a DECLIP record [0, n).
# Clipped points (y >= y_clip) are left out - the slope is NaN with fewer than 2 points.
# axes - H = DECLIP record capacity.
def _helper_fit_tail(
    buf_u: np.ndarray,  # buf_u = u (codes) - heater codes of the DECLIP record - type float64 ndarray, shape (H,)
    buf_y: np.ndarray,  # buf_y = y (ADC codes) - monitor block means of the DECLIP record - type float64 ndarray, shape (H,)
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
        if buf_y[j] < y_clip:
            code_sum += buf_u[j]
            monitor_sum += buf_y[j]
            valid_count += 1
    # fewer than two unclipped points cannot give a slope.
    if valid_count < 2:
        # the last code is 0.0 for an empty record.
        return (
            math.nan,
            buf_u[n - 1] if n > 0 else 0.0,
        )
    # means of code and reading over the unclipped points.
    mean_code = code_sum / valid_count
    mean_monitor = monitor_sum / valid_count
    cross_sum = 0.0
    code_square_sum = 0.0
    # accumulate the centred cross and square sums.
    for j in range(lo, n):
        # clipped points are left out.
        if buf_y[j] < y_clip:
            # deviation of the code from its mean.
            du = buf_u[j] - mean_code
            cross_sum += du * (buf_y[j] - mean_monitor)
            code_square_sum += du * du
    # slope = cross sum over square sum, or NaN when the codes do not vary.
    d_monitor_d_heater_code = cross_sum / code_square_sum if code_square_sum > 0.0 else math.nan
    return (
        d_monitor_d_heater_code,
        buf_u[n - 1],
    )


# advance one ring's controller state and return the rounded heater code.
# MAP and LOCK assume the ring starts on the hot stable branch of its assigned line.
# u0 comes from init_codes or the applied heater register.
# CAPTURE can establish the branch first.
# without a new valid sample, preserve the state.
# HOLD waits the configured start delay.
# lower heater code and record code/monitor pairs.
# use map_step on the flank, then fine_step when the recent slope falls below near_ratio times its flank reference.
# self-heating keeps flank slope nearly constant.
# peak_drop_frac detects a small decline past the maximum.
# fit the negative slope around f*peak and hand off to LOCK.
# the fit includes actual heater law, TCR, and self-heating relief.
# an upward sweep alone typically captures near half the peak in a bistable ring and cannot measure it.
# a drop larger than fall_frac signals a fold crossing.
# RETURN ramps up past a guard, then waits for a monitor rise above rec_level*peak followed by a rec_drop decline before locking.
# use the same approach direction to control hysteresis.
# guards reject foreign lines or orders.
# in lightmatter_2026_eight_ring_transmitter, a fold can jump about 1.5 nm blue.
# rings 4–7 can then meet line n-4 at their next order, only 3.4 FWHM away.
# see adjacent-order check BND-1.
# if ADC clipping hides the peak, use ADC full scale as peak.
# this puts the target farther from resonance than f of the true peak.
# if no unclipped slope is available, DECLIP increases heater until y<f*full_scale, then fits the last 2*K+1 unclipped samples.
# gain_scale about two can clip nominal lightmatter_2026_eight_ring_transmitter.
# the hot-selfheat corner at +8 dBm has about 2.5 full-scale peak.
# these are reasons to inspect overrange and peak telemetry.
# e = (y-f*peak)/abs(slope)*sigma(u)
# v[k] = v[k-1] + k2*e[k]
# du = k_c*((e[k]-e[k-1]) + (T/T_i)*e[k]) + v[k]
# u[k] = clip(u[k-1]+du, code_min, code_max)
# velocity PI uses the clamped previous output.
# optional type-two velocity v has its own anti-windup — reset v when it pushes into an active clamp.
# omitting that reset held a toy ring at full scale about 0.9 ms too long for k2=0.002.
# initialize previous error and velocity for a bumpless lock handoff.
# LOCK detects a fall larger than fall_frac*peak within jump_steps and below fall_level*peak.
# RECAPTURE ramps up like RETURN, using recap_step.
# stop at a new stable-side passage, then resume PI.
# give up beyond the guard span or code range.
# FAULT returns to the fall/start code where specified, rather than loading the shared supply indefinitely at full scale.
# CAPTURE tracks min/max monitor readings, requires max>cap_ratio*min+cap_min, then a rec_drop decline.
# this handles jumps and smooth non-bistable peaks.
# at full scale without a crossing, return to start.
# CAPTURE then maps.
# a map starting above target uses _helper_fit_slope's Lorentzian scaling approximation.
def _helper_pi_ring_step(
    r: _PiRing,  # r = ring (mixed units) - state of one ring, updated in place - type _PiRing
    y_blk: float,  # y_blk = y (ADC codes) - monitor block mean of this step - type float
    ok: bool,  # ok = ok (1) - the reading is new, valid and from an active ring - type bool
    first: bool,  # first = first (1) - first controller step after reset - type bool
    u0: float,  # u0 = u_0 (codes) - starting heater code, read only when first is True - type float
    start: int,  # start = state (1) - ST_MAP, ST_LOCK or ST_CAPTURE entered after the start delay - type int
    cfg: tuple,  # cfg = settings (mixed units) - 32 per-step settings in the order unpacked below - type tuple of float and int
    clip: bool = False,  # clip = clip (1) - the ADC reported over-range for this reading - type bool
) -> float:  # return = u (codes) - heater code rounded to a whole code - type float
    # _reserved - a spare slot that keeps this tuple in the order of the compiled p_f64 layout (_FP_RESERVED = 10)
    (
        target_fraction,
        k_c,
        t_ratio,
        k2,
        smin,
        smax,
        map_step,
        ramp_step,
        recap_step,
        fall_frac,
        _reserved,
        cap_ratio,
        cap_min,
        lock_tol,
        fine_step,
        near_ratio,
        drop_frac,
        guard_frac,
        guard_def,
        fall_level,
        rec_level,
        rec_drop,
        law,
        K,
        settle_n,
        W,
        n_ref,
        delay,
        lo,
        hi,
        adc_fs,
        span,
    ) = cfg
    # the first step starts from u0, which is also the gain-schedule reference and the start code.
    if first:
        r.u = u0
        r.u_ref = u0
        r.u_start = u0
        # a configured start delay holds the code before the start state.
        r.st = start if delay <= 0 else ST_HOLD
        # a fresh PI start, the default guard and no lock count.
        r.fresh = 1
        r.guard = guard_def
        r.lock_cnt = 0
    # without a new valid sample, preserve the state and output.
    if not ok:
        return float(np.rint(r.u))
    y = y_blk
    r.y = y
    # J is the history length, and hmax and hmin span the recent readings.
    J = len(r.hist)
    hmax = y
    hmin = y
    # an empty history leaves both extremes at this reading.
    if r.hist_n > 0:
        hmax = r.hist[0]
        hmin = r.hist[0]
        # scan the filled part of the history.
        for j in range(1, r.hist_n):
            # a higher reading raises the maximum.
            if r.hist[j] > hmax:
                hmax = r.hist[j]
            # a lower reading lowers the minimum.
            if r.hist[j] < hmin:
                hmin = r.hist[j]
    state = r.st
    if state == ST_HOLD:  # start delay - let the thermal state settle, then go to the start state
        r.lock_cnt += 1
        # after delay valid steps, enter the start state from the held code.
        if r.lock_cnt >= delay:
            r.st = start
            r.lock_cnt = 0
            r.u_start = r.u
    elif state == ST_CAPTURE:
        # ramp up until a resonance was seen and the monitor fell back by rec_drop of its maximum - red of the peak (after a capture jump or a smooth passage over the peak), then MAP
        if y < r.y_lo or r.y_lo <= 0.0:
            r.y_lo = y
        # track the maximum since the start.
        if y > r.y_max:
            r.y_max = y
        # a seen resonance, max > cap_ratio*min + cap_min, followed by a rec_drop decline starts MAP with a fresh record.
        if r.y_max > cap_ratio * r.y_lo + cap_min and y < (1.0 - rec_drop) * r.y_max:
            r.st = ST_MAP
            r.map_n = 0
            r.y_max = 0.0
            r.u_start = r.u
            r.fine_seen = 0
            # MAP starts with no slope reference.
            r.rise_max = 0.0
            r.step_prev = 0.0
        # at full scale without a crossing, give up and return to the start code.
        elif r.u >= hi:
            r.st = ST_FAULT  # no resonance in the heater range - back to the start code
            r.u = r.u_start
        else:
            # otherwise ramp up by ramp_step, at most to the highest code.
            r.u = r.u + ramp_step if r.u + ramp_step < hi else hi
    # MAP lowers the heater code and records (code, monitor) pairs.
    elif state == ST_MAP:
        H = r.buf_u.shape[0]
        # record this point while the buffer has room.
        if r.map_n < H:
            r.buf_u[r.map_n] = r.u
            r.buf_y[r.map_n] = y
            r.map_n += 1
        # track the maximum and its code.
        if y > r.y_max:
            r.y_max = y
            r.u_max = r.u
        if clip:
            # the monitor clipped at the ADC full scale - the peak cannot be measured - take the full scale as M_pk (the set-point then lies further red than f of the true peak - telemetry peak_codes shows it)
            r.peak = adc_fs
            r.slope, r.u_ref = _helper_fit_slope(r.buf_u, r.buf_y, r.map_n, target_fraction, r.peak, K)
            map_span_codes = r.u_start - r.u
            # the guard is guard_frac of the code span mapped, or the default guard without a span.
            r.guard = guard_frac * map_span_codes if map_span_codes > 0.0 else guard_def
            # a negative fitted slope can lock directly.
            if r.slope < 0.0:
                r.st = ST_LOCK
            else:
                # clipped from the hand-off on (no record below the full scale to fit) - DECLIP
                r.st = ST_DECLIP
                r.map_n = 0
            # either way the next PI start is fresh.
            r.fresh = 1
            r.lock_cnt = 0
        # a drop larger than fall_frac of the maximum signals a fold crossing.
        elif r.y_max > 0.0 and (r.y_max - y) > fall_frac * r.y_max:
            # fell off - the fold was crossed before the peak was detected
            r.peak = r.y_max
            r.slope, r.u_ref = _helper_fit_slope(r.buf_u, r.buf_y, r.map_n - 1, target_fraction, r.peak, K)
            map_span_codes = r.u_start - r.u_max
            # the guard is guard_frac of the code span from the start to the maximum, or zero without a span.
            r.guard = guard_frac * map_span_codes if map_span_codes > 0.0 else 0.0
            r.u_guard = r.u_max + r.guard
            r.y_max = 0.0
            # RETURN needs a negative fitted slope, otherwise the ring faults.
            r.st = ST_RETURN if r.slope < 0.0 else ST_FAULT
        # after fine steps begin, a decline of peak_drop_frac past the maximum marks the peak.
        elif r.fine_seen == 1 and (r.y_max - y) > drop_frac * r.y_max:
            # the peak has been passed while still on the stable branch - hand over to the PI
            r.peak = r.y_max
            r.slope, r.u_ref = _helper_fit_slope(r.buf_u, r.buf_y, r.map_n, target_fraction, r.peak, K)
            map_span_codes = r.u_start - r.u_max
            # the guard is guard_frac of the code span from the start to the maximum, or zero without a span.
            r.guard = guard_frac * map_span_codes if map_span_codes > 0.0 else 0.0
            # LOCK needs a negative fitted slope, otherwise the ring faults.
            r.st = ST_LOCK if r.slope < 0.0 else ST_FAULT
            r.fresh = 1
            r.lock_cnt = 0
        # a full record or the lowest code ends MAP in FAULT.
        elif r.map_n >= H or r.u <= lo:
            r.st = ST_FAULT
        else:
            # near the top - the local slope dy/du collapses only there (the self-heating relief keeps it nearly constant on the flank).
            # Compare the slope over the last W steps with its mean over the first n_ref steps after the settle steps - below near_ratio of it - fine steps, and the peak test is armed.
            j = r.map_n - 1
            j0 = settle_n + W
            # the comparison starts once settle_n + W points exist and stops once fine steps are armed.
            if r.fine_seen == 0 and j >= j0 and j < H:
                # monitor rise per code over the last W steps, zero without a code change.
                du = r.buf_u[j - W] - r.buf_u[j]
                # a zero code change gives zero rise.
                monitor_rise_per_probe_code = (r.buf_y[j] - r.buf_y[j - W]) / du if du > 0.0 else 0.0
                # the first n_ref slopes form the flank reference.
                if j < j0 + n_ref:
                    r.step_prev += monitor_rise_per_probe_code
                    # the last reference point sets the mean flank slope.
                    if j == j0 + n_ref - 1:
                        # mean of the n_ref reference slopes.
                        r.rise_max = r.step_prev / n_ref
                # a slope below near_ratio of the reference arms fine steps and the peak test.
                elif monitor_rise_per_probe_code < near_ratio * r.rise_max:
                    r.fine_seen = 1
            # fine steps near the top, map steps on the flank.
            step = fine_step if r.fine_seen == 1 else map_step
            # lower the code by one step, not below the lowest code.
            r.u = r.u - step if r.u - step > lo else lo
    elif state == ST_DECLIP:
        # the monitor was clipped at the ADC full scale from the hand-off on - ramp red by ramp_step, recording, until the monitor reads below the set-point level f x full scale, then fit the slope over the last points and lock
        H = r.buf_u.shape[0]
        # record this point while the buffer has room.
        if r.map_n < H:
            r.buf_u[r.map_n] = r.u
            r.buf_y[r.map_n] = y
            r.map_n += 1
        # an unclipped reading below f*peak ends DECLIP with a fit over the unclipped tail.
        if (not clip) and y < target_fraction * r.peak:
            # points within 0.1 % of full scale count as clipped.
            r.slope, r.u_ref = _helper_fit_tail(r.buf_u, r.buf_y, r.map_n, K, 0.999 * adc_fs)
            # LOCK needs a negative fitted slope, otherwise the ring faults.
            r.st = ST_LOCK if r.slope < 0.0 else ST_FAULT
            r.fresh = 1
            r.lock_cnt = 0
        # the highest code or a full record ends DECLIP in FAULT.
        elif r.u >= hi or r.map_n >= H:
            r.st = ST_FAULT
        else:
            # otherwise ramp red by ramp_step, at most to the highest code.
            r.u = r.u + ramp_step if r.u + ramp_step < hi else hi
    elif state == ST_RETURN or state == ST_RECAPTURE:
        # ramp up past the guard until the monitor has peaked and turned down - after a capture jump (bistable) or a smooth passage over the peak (no bistability) the ring is then on the red, stable side
        step_codes = ramp_step if state == ST_RETURN else recap_step
        # only readings above the guard count toward the new maximum.
        if r.u >= r.u_guard and y > r.y_max:
            r.y_max = y
        # a rise above rec_level*peak followed by a rec_drop decline is the stable side, so resume PI.
        if r.y_max > rec_level * r.peak and y < (1.0 - rec_drop) * r.y_max:
            r.st = ST_LOCK
            r.fresh = 1
            r.lock_cnt = 0
        elif r.u >= hi or r.u >= r.u_guard + span:
            # give up (the line is gone or out of reach) - back to the code at the fall, never park at full scale (in a bank a full-scale heater loads the shared heater supply)
            r.st = ST_FAULT
            r.u = r.u_guard - r.guard
        else:
            # otherwise ramp up by the state's step, at most to the highest code.
            r.u = r.u + step_codes if r.u + step_codes < hi else hi
    # LOCK runs the velocity PI and watches for a fall.
    elif state == ST_LOCK:
        # a fall larger than fall_frac*peak within jump_steps and below fall_level*peak starts RECAPTURE above a guard.
        if r.hist_n >= 1 and (hmax - y) > fall_frac * r.peak and y < fall_level * r.peak:
            r.st = ST_RECAPTURE
            r.n_fall += 1
            r.lock_cnt = 0
            # the recapture guard lies the guard span above the code at the fall.
            r.u_guard = r.u + r.guard
            r.y_max = 0.0
        else:
            # e = (y - f*peak)/abs(slope)*sigma(u).
            e = _helper_pi_error(r, target_fraction, law, smin, smax)
            # a fresh lock initializes the previous error and velocity for a bumpless handoff.
            if r.fresh == 1:
                r.e_prev = e
                r.v = 0.0
                r.fresh = 0
            else:
                # v[k] = v[k-1] + k2*e[k] and du = k_c*((e[k] - e[k-1]) + (T/T_i)*e[k]) + v[k].
                r.v = r.v + k2 * e
                du = k_c * ((e - r.e_prev) + t_ratio * e) + r.v
                candidate_code = r.u + du
                # clamp at the lowest code and stop velocity pushing further down.
                if candidate_code < lo:
                    r.u = lo
                    if r.v < 0.0:  # anti-windup of the type-2 velocity (module comments)
                        r.v = 0.0
                # clamp at the highest code and stop velocity pushing further up.
                elif candidate_code > hi:
                    r.u = hi
                    # reset a velocity that pushes into the upper clamp.
                    if r.v > 0.0:
                        r.v = 0.0
                else:
                    # inside the code range the candidate is applied unchanged.
                    r.u = candidate_code
                r.e_prev = e
            # count consecutive readings within lock_tol of the target fraction for the locked telemetry.
            if r.peak > 0.0 and abs(y / r.peak - target_fraction) < lock_tol:
                r.lock_cnt += 1
            else:
                # a reading outside lock_tol restarts the count.
                r.lock_cnt = 0
    # jump-detection history - the last J block means, newest first
    for j in range(J - 1, 0, -1):
        # shift each entry one place older.
        r.hist[j] = r.hist[j - 1]
    r.hist[0] = y
    # the history fills up to J entries.
    if r.hist_n < J:
        r.hist_n += 1
    return float(np.rint(r.u))
