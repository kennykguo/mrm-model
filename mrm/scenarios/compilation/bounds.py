# Bound waveform excursions and curvature before choosing how many plant ticks can share a straight-line approximation.
from __future__ import annotations

import dataclasses
import math

import numpy as np

from mrm.units import C0

from ..components import Component
from ..compression import helper_component_ramp_rate
from ..wavelength import physics_frequency_shift_hz


# Upper bound of |d2 value / dx2| of a curved component (signal units per s^2 on its time axis) - 0 if straight.
# bounds of the raw value r (time axis in s) -
# rect_sine - |r'| <= pi/P, |r''| <= (pi/P)^2, r in [0, 1]
# sine - |r'| <= 2 pi/P, |r''| <= (2 pi/P)^2, r in [-1, 1]
# smooth_step - |r'| <= pi/(2D), |r''| <= (pi/D)^2 / 2, r in [0, 1]
# with the bernoulli_td map m(r) = 2 r (1 - r) - m'' = 2 r'' (1 - 2 r) - 4 r'^2, so
# |m''| <= 2 |r''| max|1 - 2 r| + 4 r'^2.
# The map factor bounds |1 - 2r| across each waveform.
def helper_curvature_bound(
    component: Component,  # component = waveform (signal units) - shape, physical signal, samples and timing of this disturbance - type Component
    amp_max: float,  # amp_max = gain (signal units) - maximum absolute scale of the waveform across the simulated devices - type float scalar
) -> (
    float  # return = curvature (signal units/s²) - upper bound on magnitude of the second time derivative between waveform edges - type float scalar
):
    # A scan linear in wavelength is curved when expressed as optical frequency.
    if component.kind == "wavelength_sweep":
        rise, _, fall, start, change = component.params
        # The largest curvature occurs at the smaller wavelength because the reciprocal is steepest there.
        shortest = min(start, start + change)
        # The fastest ramp has the largest curvature of c/lambda, attained at the shortest wavelength.
        speed = abs(change) / min(t for t in (rise, fall) if t > 0)
        # Between scan corners, the second time derivative of c/lambda is 2c times speed squared divided by wavelength cubed.
        return amp_max * 2.0 * C0 * speed ** 2 / shortest ** 3
    # The rectified sine traverses one half-cycle of the underlying sine per waveform period.
    if component.kind == "rect_sine":
        # Its angular rate is pi/period. Squaring it bounds curvature, and the raw value stays between zero and one.
        max_slope, max_curvature, map_factor = math.pi / component.period_s, (math.pi / component.period_s) ** 2, 1.0
    # A signed sine executes a full oscillation in one period.
    elif component.kind == "sine":
        # Its angular rate is twice pi/period, and |1-2r| can reach three because r can reach minus one.
        max_slope, max_curvature, map_factor = 2.0 * math.pi / component.period_s, (2.0 * math.pi / component.period_s) ** 2, 3.0
    # A smooth step follows a half-cosine scaled from zero to one.
    elif component.kind == "smooth_step":
        # The amplitude factor of one half appears in both the slope and curvature bounds for this ramp.
        max_slope, max_curvature, map_factor = math.pi / (2.0 * component.params[0]), 0.5 * (math.pi / component.params[0]) ** 2, 1.0
    elif component.map == "bernoulli_td" and (component.kind in ("trapezoid", "pwl") or (component.kind == "sampled" and component.linear)):
        # linear segments (r'' = 0) become parabolas under the map - |m''| = 4 r'^2 with r' the steepest segment
        max_slope = helper_component_ramp_rate(dataclasses.replace(component, amp=1.0, map="identity"))
        # On a segment with constant slope, the second derivative of 2r(1-r) has magnitude four times the squared slope.
        return amp_max * 4.0 * max_slope * max_slope
    else:
        # The remaining shapes change only at known edges or are straight within each interval.
        return 0.0
    # Mapping a raw bit probability to transition density adds a second derivative even on parts of a linear ramp.
    if component.map == "bernoulli_td":
        # The chain rule bounds |2(1-2r)r'' - 4(r')²| by the sum of the two absolute bounds.
        return amp_max * (2.0 * max_curvature * map_factor + 4.0 * max_slope * max_slope)
    # With the identity map only the amplitude scales raw curvature.
    return amp_max * max_curvature


# Range of the raw generator value after the map (before amp and offset) while the component is active.
def _helper_generator_range(
    component: Component,  # component = waveform (signal units) - shape, physical signal, samples and timing of this disturbance - type Component
) -> tuple[
    float,  # return[0] = low (raw units) - lowest mapped waveform level during active time - type float scalar
    float,  # return[1] = high (raw units) - highest mapped waveform level during active time - type float scalar
]:
    kind = component.kind
    parameters = component.params
    # The constant generator uses raw value one before applying its amplitude and offset.
    if kind == "const":
        lo, hi = 1.0, 1.0
    # A monotone laser scan reaches its extreme frequency offsets at the two endpoint wavelengths.
    elif kind == "wavelength_sweep":
        end = physics_frequency_shift_hz(parameters[3], parameters[4])
        lo, hi = min(0.0, end), max(0.0, end)
    # These three normalized profiles remain between zero and one.
    elif kind in ("trapezoid", "rect_sine", "smooth_step"):
        lo, hi = 0.0, 1.0
    # A signed sinusoid reaches both minus one and plus one.
    elif kind == "sine":
        lo, hi = -1.0, 1.0
    # The extrema of held or linearly interpolated samples occur at stored values.
    elif kind in ("pwl", "sampled"):
        values = np.asarray(component.table_v, dtype=np.float64)
        # Ignore absent bias commands marked NaN. An entirely absent table adds no finite excursion to the clipping estimate.
        lo, hi = (float(np.nanmin(values)), float(np.nanmax(values))) if values.size and np.any(~np.isnan(values)) else (0.0, 0.0)
    # A walk can accumulate both random increments and deterministic drift.
    elif kind == "random_walk":
        # Only a walk with zero noise and zero drift stays fixed at its initial zero.
        lo, hi = (0.0, 0.0) if (parameters[1] == 0.0 and parameters[2] == 0.0) else (-math.inf, math.inf)
    # The raw range of a random level depends on the distribution driving it.
    elif kind == "random_levels":
        # A uniform distribution cannot leave its two specified endpoints.
        if component.dist == "uniform":
            lo, hi = min(parameters[1], parameters[2]), max(parameters[1], parameters[2])
        # A Gaussian has unbounded tails unless its standard deviation is zero.
        elif component.dist == "normal":
            # With zero standard deviation the distribution collapses to its mean.
            lo, hi = (parameters[1], parameters[1]) if parameters[2] == 0.0 else (-math.inf, math.inf)
        else:
            # A discrete draw can take only the listed values. The clip bounds then apply to both ends of its range.
            values = np.asarray(component.table_v, dtype=np.float64)
            lo, hi = float(np.min(values)), float(np.max(values))
        lo, hi = np.clip([lo, hi], parameters[3], parameters[4])
    else:
        # An unknown range must conservatively allow excursions in either direction.
        lo, hi = -math.inf, math.inf
    if component.map == "bernoulli_td":                              # m(r) = 2 r (1 - r) - concave, peak 0.5 at r = 0.5
        if math.isfinite(lo) and math.isfinite(hi):
            # Compute transition density at both endpoints of the raw probability interval.
            left = 2.0 * lo * (1.0 - lo)
            right = 2.0 * hi * (1.0 - hi)
            # The parabola reaches its maximum at one half if the interval includes that probability.
            peak = 0.5 if lo <= 0.5 <= hi else max(left, right)
            lo, hi = min(left, right), peak
        else:
            # With an unbounded interval the parabola has no finite lower bound, but its maximum remains one half.
            lo, hi = -math.inf, 0.5
    return (
        lo,
        hi,
    )


# [min, max] of a component's contribution over all worlds, 0 included (inactive outside its window or in a burst gap).
# a superset of the reachable values - used only to decide SI_CLIP.
def helper_contribution_range(
    component: Component,  # component = waveform (signal units) - shape, physical signal, samples and timing of this disturbance - type Component
    amp: np.ndarray,  # amp = scales (signal units) - scale factors of shape (worlds,) where worlds counts device rows - type np.ndarray
    off: np.ndarray,  # off = offsets (signal units) - additive levels of shape (worlds,) where worlds counts device rows - type np.ndarray
) -> tuple[
    float,  # return[0] = low (signal units) - conservative lower bound across time and world rows - type float scalar
    float,  # return[1] = high (signal units) - conservative upper bound across time and world rows - type float scalar
]:
    raw_low, raw_high = _helper_generator_range(component)
    candidates = [0.0]
    # Evaluate the two endpoints for each world's particular gain and offset.
    for gain, offset in zip(np.atleast_1d(amp), np.atleast_1d(off)):
        # An affine scaling takes its extrema at the raw endpoints, even when the gain reverses their order.
        for endpoint in (raw_low, raw_high):
            # Zero gain removes the waveform, including any unbounded raw values.
            if gain == 0.0:
                candidates.append(float(offset))
            # Finite endpoints can be scaled and shifted directly.
            elif math.isfinite(endpoint):
                # This is the value contributed to the signal before other components and clipping.
                candidates.append(float(offset + gain * endpoint))
            else:
                # Infinite raw bounds keep their sign or reverse it according to the gain.
                candidates.append(math.copysign(math.inf, gain * endpoint))
    return (
        min(candidates),
        max(candidates),
    )
