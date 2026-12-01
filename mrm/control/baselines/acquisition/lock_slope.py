# fit the red-side lock slope of one ring from its DOWN-scan points.
from __future__ import annotations

import numpy as np


# dy/dcode at the set-point from one ring's DOWN scan points on the red side (before the maximum).
# axes - P = recorded DOWN-scan points.
def helper_measure_lock_slope_code(
    w: np.ndarray,  # w = w (normalized drive) - DOWN-scan drives of one ring in scan order - type float64 ndarray, shape (P,)
    y: np.ndarray,  # y = y (ADC codes) - DOWN-scan monitor block means of one ring in scan order - type float64 ndarray, shape (P,)
    point_count: int,  # point_count = P (1) - number of recorded DOWN-scan points - type int scalar
    target_code: float,  # target_code = setpoint (ADC codes) - lock set-point of the ring, NaN when unset - type float
    w_event: float,  # w_event = w_event (normalized drive) - drive of the up-sweep event - type float
    w_max: float,  # w_max = w_max (normalized drive) - drive of the DOWN-scan maximum - type float
    y_max: float,  # y_max = y_max (ADC codes) - DOWN-scan maximum - type float
    y_bg: float,  # y_bg = y_bg (ADC codes) - background level before the resonance - type float
    q: int,  # q = drive exponent (1) - exponent of the drive coordinate w = (code / code_max)^q - type int scalar
    code_max: int,  # code_max = c_max (codes) - heater command at the upper end of the drive coordinate - type int scalar
    dw_down: float,  # dw_down = dw_down (normalized drive) - DOWN-scan step per controller period - type float
) -> float:  # return = s_code (ADC codes per code) - dy/dcode at the set-point, negative on the red side - type float
    s_code = np.nan
    # fewer than three points or no set-point leave s_code NaN for the fallback below.
    if point_count >= 3 and np.isfinite(target_code):
        peak_index = int(np.argmax(y))
        red_drive, red_monitor = w[:peak_index + 1], y[:peak_index + 1]          # red branch - w decreasing, y increasing
        crossing_indices = np.flatnonzero((red_monitor[:-1] <= target_code) & (red_monitor[1:] > target_code))
        # use the points around the last upward crossing of the set-point on the red branch.
        if crossing_indices.size:
            i = int(crossing_indices[-1])
            # take up to two points before and three after the crossing, within the red branch.
            lo, hi = max(i - 2, 0), min(i + 3, red_drive.size - 1)
            dw = red_drive[hi] - red_drive[lo]
            # the red branch is recorded with decreasing drive, so only a negative span gives a slope.
            if dw < 0:
                s_w = (red_monitor[hi] - red_monitor[lo]) / dw              # dy/dw < 0 on the red side
                # w = (code/code_max)^q, so x = code/code_max and dw/dcode = q*x^(q-1)/code_max at the midpoint drive.
                wc = 0.5 * (red_drive[hi] + red_drive[lo])
                x = max(wc, 1e-9) ** (1.0 / q)
                dwdc = q * x ** (q - 1) / code_max
                # chain rule through drive w - dy/dcode = (dy/dw)*(dw/dcode).
                s_code = s_w * dwdc
        elif peak_index >= 2:
            # the scan started nearer the peak than the set-point - use the mean slope of the red branch
            dw = red_drive[peak_index] - red_drive[0]
            # the red branch is recorded with decreasing drive, so only a negative span gives a slope.
            if dw < 0:
                # mean dy/dw over the branch, converted to codes with dw/dcode at the midpoint drive.
                s_w = (red_monitor[peak_index] - red_monitor[0]) / dw
                x = max(0.5 * (red_drive[0] + red_drive[peak_index]), 1e-9) ** (1.0 / q)
                s_code = s_w * q * x ** (q - 1) / code_max
    if not (np.isfinite(s_code) and s_code < 0):
        # fallback - Lorentzian slope at x = 1 over the measured half-width of the red branch in codes
        half_width_drive = max(abs(w_event - w_max), 4 * dw_down)
        x = max(w_max, 1e-9) ** (1.0 / q)
        half_width_codes = half_width_drive / (q * x ** (q - 1) / code_max)
        s_code = -0.5 * (y_max - y_bg) / max(half_width_codes, 1.0)
    return s_code
