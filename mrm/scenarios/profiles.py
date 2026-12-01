# Reference waveforms used to compare the compiled signal with known shapes.
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

# NumPy reference shapes (used by calibrate.py, the library and the tests)

# NumPy version of the trapezoid raw value (0 -> 1 -> 0) at local times x (array - all times in the same unit).
def helper_trapezoid_profile(
    x: ArrayLike,  # x = time (s) - evaluation times, scalar or array of any shape - type ArrayLike
    period: float | None,  # period = period (s) - cycle length or None for a single rise and fall - type float | None
    rise: float,  # rise = rise (s) - duration of the increasing segment - type float scalar
    high: float,  # high = plateau (s) - time spent at the peak - type float scalar
    fall: float,  # fall = fall (s) - duration of the decreasing segment - type float scalar
) -> (
    np.ndarray | np.float64  # return = profile (1) - normalized waveform value at each input time, with the shape of x - type np.ndarray | np.float64
):
    time = np.asarray(x, dtype=np.float64)
    # Preserve elapsed time for a single pulse and reduce a repeated input to its phase in one cycle.
    xm = time if period is None else np.mod(time, period)
    out = np.zeros_like(xm)
    # A zero rise time creates an instantaneous edge and needs no sloped samples.
    if rise > 0:
        # A one-shot waveform stays at zero before onset. The positive rise occupies the first segment.
        m = (xm >= 0.0) & (xm < rise)
        # Elapsed rise time divided by the rise duration gives the fraction of full amplitude.
        out[m] = xm[m] / rise
    # The plateau starts at the end of the rise and lasts for the requested high duration.
    m = (xm >= rise) & (xm < rise + high)
    out[m] = 1.0
    # A positive fall gives a decreasing segment before the low part of the cycle.
    if fall > 0:
        # The falling segment begins at the plateau end and stops one fall duration later.
        m = (xm >= rise + high) & (xm < rise + high + fall)
        # Subtracting the elapsed fall fraction from one takes the profile from full amplitude back to zero.
        out[m] = 1.0 - (xm[m] - rise - high) / fall
    return out


# NumPy version of the rect_sine raw value |sin(pi x / P)|, P = `period`.
def helper_rectified_sine_profile(
    x: ArrayLike,  # x = time (s) - evaluation times, scalar or array of any shape - type ArrayLike
    period: float,  # period = period (s) - duration of one full waveform cycle - type float scalar
) -> (
    np.ndarray | np.float64  # return = profile (1) - normalized waveform value at each input time, with the shape of x - type np.ndarray | np.float64
):
    # Half a sine cycle spans one repeat period. The absolute value retains the positive lobe at every repeat.
    return np.abs(np.sin(np.pi * np.mod(np.asarray(x, dtype=np.float64), period) / period))


# NumPy version of the smooth_step raw value - a raised-cosine step, 0 before x = 0 and 1 after `duration`.
def helper_smooth_step_profile(
    x: ArrayLike,  # x = time (s) - evaluation times, scalar or array of any shape - type ArrayLike
    duration: float,  # duration = duration (s) - time needed for the step to reach its final level - type float scalar
) -> (
    np.ndarray | np.float64  # return = profile (1) - normalized waveform value at each input time, with the shape of x - type np.ndarray | np.float64
):
    x = np.asarray(x, dtype=np.float64)
    # Clamping the phase at the endpoints holds the step at zero before onset and at one after the half cosine.
    return np.where(x <= 0, 0.0, np.where(x >= duration, 1.0, 0.5 * (1.0 - np.cos(np.pi * np.clip(x, 0, duration)
                                                                                    / duration))))
