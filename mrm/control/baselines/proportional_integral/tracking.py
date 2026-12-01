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

    def __init__(
        self: _PiRing,  # self = ring (mixed units) - acquisition and feedback state for one ring - type _PiRing
        J: int,
        H: int,
    ) -> None:
        self.st = ST_HOLD
        self.u = self.y = self.e_prev = self.v = self.peak = self.u_ref = 0.0
        self.y_max = self.u_max = self.y_lo = self.u_start = self.guard = self.u_guard = self.rise_max = 0.0
        self.step_prev = 0.0
        self.slope = math.nan
        self.hist = [0.0] * J
        self.hist_n = self.lock_cnt = self.map_n = self.n_fall = self.fine_seen = 0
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
# about 3–7 times less sensitivity in nominal g26.
# the blue flank is unstable where G*P_abs'>1.
# for a pure Lorentzian with HWHM w, fraction f corresponds to delta=w*sqrt(1/f-1).
# this relation is an intuition/telemetry approximation for NRZ-broadened optics.
# in nominal g26, bistability ratio r is about six and the fold is only w/(3*r), about 9 pm, blue of the peak.
# approaching the peak too far can end this stable branch.
# see selfheat.physics_lorentzian_bistability_ratio and docs/research/01_lightmatter_public.md for the GF/G26 lock-side convention.
def _helper_pi_error(
    r: _PiRing,
    f: float,
    law: int,
    smin: float,
    smax: float,
) -> float:
    abs_monitor_per_heater_code = abs(r.slope)
    if not (abs_monitor_per_heater_code > 0.0) or math.isinf(abs_monitor_per_heater_code):
        abs_monitor_per_heater_code = 1.0
    return (r.y - f * r.peak) / abs_monitor_per_heater_code * helper_gain_schedule(law, r.u, r.u_ref, smin, smax)


# (dy/du at the set-point, u there) from the MAP record [0, j_end).
# a least-squares fit over the points around the last sample at or below f*peak before the maximum.
# when the record starts above the set-point (a hand-off closer to the peak than f), the slope fitted at the start is scaled to the set-point with the Lorentzian law |dy/dx| = 2 sqrt(M/y - 1) y^2 / M (relief ignored - a documented approximation).
# Falls back to the chord from the first point to the maximum.
def _helper_fit_slope(
    buf_u,
    buf_y,
    j_end: int,
    f: float,
    peak: float,
    K: int,
) -> tuple[
    float,
    float,
]:
    if j_end < 2:
        return (
            math.nan,
            buf_u[0],
        )
    peak_index = 0
    for j in range(1, j_end):
        if buf_y[j] > buf_y[peak_index]:
            peak_index = j
    target = f * peak
    crossing_index = -1
    for j in range(peak_index, -1, -1):
        if buf_y[j] <= target:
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
            code_sum += buf_u[j]
            monitor_sum += buf_y[j]
        mean_code = code_sum / n
        mean_monitor = monitor_sum / n
        cross_sum = 0.0
        code_square_sum = 0.0
        for j in range(lo, hi):
            du = buf_u[j] - mean_code
            cross_sum += du * (buf_y[j] - mean_monitor)
            code_square_sum += du * du
        if code_square_sum > 0.0:
            d_monitor_d_heater_code = cross_sum / code_square_sum
    if not (d_monitor_d_heater_code < 0.0):
        if peak_index > 0 and buf_u[peak_index] != buf_u[0]:
            d_monitor_d_heater_code = (buf_y[peak_index] - buf_y[0]) / (buf_u[peak_index] - buf_u[0])
        if not (d_monitor_d_heater_code < 0.0):
            d_monitor_d_heater_code = math.nan
    if not crossing_found and d_monitor_d_heater_code < 0.0 and peak > 0.0:
        y0 = buf_y[crossing_index]
        if 0.0 < y0 < peak:
            g0 = 2.0 * math.sqrt(peak / y0 - 1.0) * y0 * y0
            gf = 2.0 * math.sqrt(1.0 / f - 1.0) * target * target
            d_monitor_d_heater_code = d_monitor_d_heater_code * gf / g0
    return (
        d_monitor_d_heater_code,
        buf_u[crossing_index],
    )


# (dy/du, u at the last point) from the last 2 K + 1 points of a DECLIP record [0, n).
# Clipped points (y >= y_clip) are left out - the slope is NaN with fewer than 2 points.
def _helper_fit_tail(
    buf_u,
    buf_y,
    n: int,
    K: int,
    y_clip: float,
) -> tuple[
    float,
    float,
]:
    lo = n - 2 * K - 1 if n - 2 * K - 1 > 0 else 0
    valid_count = 0
    code_sum = 0.0
    monitor_sum = 0.0
    for j in range(lo, n):
        if buf_y[j] < y_clip:
            code_sum += buf_u[j]
            monitor_sum += buf_y[j]
            valid_count += 1
    if valid_count < 2:
        return (
            math.nan,
            buf_u[n - 1] if n > 0 else 0.0,
        )
    mean_code = code_sum / valid_count
    mean_monitor = monitor_sum / valid_count
    cross_sum = 0.0
    code_square_sum = 0.0
    for j in range(lo, n):
        if buf_y[j] < y_clip:
            du = buf_u[j] - mean_code
            cross_sum += du * (buf_y[j] - mean_monitor)
            code_square_sum += du * du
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
# in g26, a fold can jump about 1.5 nm blue.
# rings 4–7 can then meet line n-4 at their next order, only 3.4 FWHM away.
# see adjacent-order check BND-1.
# if ADC clipping hides the peak, use ADC full scale as peak.
# this puts the target farther from resonance than f of the true peak.
# if no unclipped slope is available, DECLIP increases heater until y<f*full_scale, then fits the last 2*K+1 unclipped samples.
# gain_scale about two can clip nominal g26.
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
    r: _PiRing,
    y_blk: float,
    ok: bool,
    first: bool,
    u0: float,
    start: int,
    cfg: tuple,
    clip: bool = False,
) -> float:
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
    if first:
        r.u = u0
        r.u_ref = u0
        r.u_start = u0
        r.st = start if delay <= 0 else ST_HOLD
        r.fresh = 1
        r.guard = guard_def
        r.lock_cnt = 0
    if not ok:
        return float(np.rint(r.u))
    y = y_blk
    r.y = y
    J = len(r.hist)
    hmax = y
    hmin = y
    if r.hist_n > 0:
        hmax = r.hist[0]
        hmin = r.hist[0]
        for j in range(1, r.hist_n):
            if r.hist[j] > hmax:
                hmax = r.hist[j]
            if r.hist[j] < hmin:
                hmin = r.hist[j]
    state = r.st
    if state == ST_HOLD:  # start delay - let the thermal state settle, then go to the start state
        r.lock_cnt += 1
        if r.lock_cnt >= delay:
            r.st = start
            r.lock_cnt = 0
            r.u_start = r.u
    elif state == ST_CAPTURE:
        # ramp up until a resonance was seen and the monitor fell back by rec_drop of its maximum - red of the peak (after a capture jump or a smooth passage over the peak), then MAP
        if y < r.y_lo or r.y_lo <= 0.0:
            r.y_lo = y
        if y > r.y_max:
            r.y_max = y
        if r.y_max > cap_ratio * r.y_lo + cap_min and y < (1.0 - rec_drop) * r.y_max:
            r.st = ST_MAP
            r.map_n = 0
            r.y_max = 0.0
            r.u_start = r.u
            r.fine_seen = 0
            r.rise_max = 0.0
            r.step_prev = 0.0
        elif r.u >= hi:
            r.st = ST_FAULT  # no resonance in the heater range - back to the start code
            r.u = r.u_start
        else:
            r.u = r.u + ramp_step if r.u + ramp_step < hi else hi
    elif state == ST_MAP:
        H = r.buf_u.shape[0]
        if r.map_n < H:
            r.buf_u[r.map_n] = r.u
            r.buf_y[r.map_n] = y
            r.map_n += 1
        if y > r.y_max:
            r.y_max = y
            r.u_max = r.u
        if clip:
            # the monitor clipped at the ADC full scale - the peak cannot be measured - take the full scale as M_pk (the set-point then lies further red than f of the true peak - telemetry peak_codes shows it)
            r.peak = adc_fs
            r.slope, r.u_ref = _helper_fit_slope(r.buf_u, r.buf_y, r.map_n, target_fraction, r.peak, K)
            map_span_codes = r.u_start - r.u
            r.guard = guard_frac * map_span_codes if map_span_codes > 0.0 else guard_def
            if r.slope < 0.0:
                r.st = ST_LOCK
            else:
                # clipped from the hand-off on (no record below the full scale to fit) - DECLIP
                r.st = ST_DECLIP
                r.map_n = 0
            r.fresh = 1
            r.lock_cnt = 0
        elif r.y_max > 0.0 and (r.y_max - y) > fall_frac * r.y_max:
            # fell off - the fold was crossed before the peak was detected
            r.peak = r.y_max
            r.slope, r.u_ref = _helper_fit_slope(r.buf_u, r.buf_y, r.map_n - 1, target_fraction, r.peak, K)
            map_span_codes = r.u_start - r.u_max
            r.guard = guard_frac * map_span_codes if map_span_codes > 0.0 else 0.0
            r.u_guard = r.u_max + r.guard
            r.y_max = 0.0
            r.st = ST_RETURN if r.slope < 0.0 else ST_FAULT
        elif r.fine_seen == 1 and (r.y_max - y) > drop_frac * r.y_max:
            # the peak has been passed while still on the stable branch - hand over to the PI
            r.peak = r.y_max
            r.slope, r.u_ref = _helper_fit_slope(r.buf_u, r.buf_y, r.map_n, target_fraction, r.peak, K)
            map_span_codes = r.u_start - r.u_max
            r.guard = guard_frac * map_span_codes if map_span_codes > 0.0 else 0.0
            r.st = ST_LOCK if r.slope < 0.0 else ST_FAULT
            r.fresh = 1
            r.lock_cnt = 0
        elif r.map_n >= H or r.u <= lo:
            r.st = ST_FAULT
        else:
            # near the top - the local slope dy/du collapses only there (the self-heating relief keeps it nearly constant on the flank).
            # Compare the slope over the last W steps with its mean over the first n_ref steps after the settle steps - below near_ratio of it - fine steps, and the peak test is armed.
            j = r.map_n - 1
            j0 = settle_n + W
            if r.fine_seen == 0 and j >= j0 and j < H:
                du = r.buf_u[j - W] - r.buf_u[j]
                monitor_rise_per_probe_code = (r.buf_y[j] - r.buf_y[j - W]) / du if du > 0.0 else 0.0
                if j < j0 + n_ref:
                    r.step_prev += monitor_rise_per_probe_code
                    if j == j0 + n_ref - 1:
                        r.rise_max = r.step_prev / n_ref
                elif monitor_rise_per_probe_code < near_ratio * r.rise_max:
                    r.fine_seen = 1
            step = fine_step if r.fine_seen == 1 else map_step
            r.u = r.u - step if r.u - step > lo else lo
    elif state == ST_DECLIP:
        # the monitor was clipped at the ADC full scale from the hand-off on - ramp red by ramp_step, recording, until the monitor reads below the set-point level f x full scale, then fit the slope over the last points and lock
        H = r.buf_u.shape[0]
        if r.map_n < H:
            r.buf_u[r.map_n] = r.u
            r.buf_y[r.map_n] = y
            r.map_n += 1
        if (not clip) and y < target_fraction * r.peak:
            r.slope, r.u_ref = _helper_fit_tail(r.buf_u, r.buf_y, r.map_n, K, 0.999 * adc_fs)
            r.st = ST_LOCK if r.slope < 0.0 else ST_FAULT
            r.fresh = 1
            r.lock_cnt = 0
        elif r.u >= hi or r.map_n >= H:
            r.st = ST_FAULT
        else:
            r.u = r.u + ramp_step if r.u + ramp_step < hi else hi
    elif state == ST_RETURN or state == ST_RECAPTURE:
        # ramp up past the guard until the monitor has peaked and turned down - after a capture jump (bistable) or a smooth passage over the peak (no bistability) the ring is then on the red, stable side
        step_codes = ramp_step if state == ST_RETURN else recap_step
        if r.u >= r.u_guard and y > r.y_max:
            r.y_max = y
        if r.y_max > rec_level * r.peak and y < (1.0 - rec_drop) * r.y_max:
            r.st = ST_LOCK
            r.fresh = 1
            r.lock_cnt = 0
        elif r.u >= hi or r.u >= r.u_guard + span:
            # give up (the line is gone or out of reach) - back to the code at the fall, never park at full scale (in a bank a full-scale heater loads the shared heater supply)
            r.st = ST_FAULT
            r.u = r.u_guard - r.guard
        else:
            r.u = r.u + step_codes if r.u + step_codes < hi else hi
    elif state == ST_LOCK:
        if r.hist_n >= 1 and (hmax - y) > fall_frac * r.peak and y < fall_level * r.peak:
            r.st = ST_RECAPTURE
            r.n_fall += 1
            r.lock_cnt = 0
            r.u_guard = r.u + r.guard
            r.y_max = 0.0
        else:
            e = _helper_pi_error(r, target_fraction, law, smin, smax)
            if r.fresh == 1:
                r.e_prev = e
                r.v = 0.0
                r.fresh = 0
            else:
                r.v = r.v + k2 * e
                du = k_c * ((e - r.e_prev) + t_ratio * e) + r.v
                candidate_code = r.u + du
                if candidate_code < lo:
                    r.u = lo
                    if r.v < 0.0:  # anti-windup of the type-2 velocity (module comments)
                        r.v = 0.0
                elif candidate_code > hi:
                    r.u = hi
                    if r.v > 0.0:
                        r.v = 0.0
                else:
                    r.u = candidate_code
                r.e_prev = e
            if r.peak > 0.0 and abs(y / r.peak - target_fraction) < lock_tol:
                r.lock_cnt += 1
            else:
                r.lock_cnt = 0
    # jump-detection history - the last J block means, newest first
    for j in range(J - 1, 0, -1):
        r.hist[j] = r.hist[j - 1]
    r.hist[0] = y
    if r.hist_n < J:
        r.hist_n += 1
    return float(np.rint(r.u))
