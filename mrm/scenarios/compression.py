"""Check how fast an external disturbance changes when its clock is accelerated."""
from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np

from mrm.units import C0

from .components import Component, _packing_world_values
from .definition import COMPRESSION_RATE_FRACTION, Scenario
from .signals import CompressionError


# Find the steepest continuous ramp on the physical clock before applying a value map, gain or offset.
def _helper_raw_ramp_rate(
    component: Component,  # component = waveform (signal units) - one physical disturbance with its gain, value map and timing - type Component
) -> (
    float  # return = rate (raw units/s) - largest continuous slope before scaling, or a four-sigma estimate for a random walk - type float scalar
):
    parameters = component.params
    # Between table knots the waveform follows straight line segments.
    if component.kind == "pwl":
        times_s = np.asarray(component.table_t, dtype=np.float64)
        levels = np.asarray(component.table_v, dtype=np.float64)
        # Subtract each pair of timestamps to get the duration of its ramp in seconds.
        intervals_s = np.diff(times_s)
        finite_ramps = intervals_s > 0
        # Repeated times encode instantaneous jumps, which have no finite ramp interval.
        if not np.any(finite_ramps):
            # A table consisting only of such events contributes no continuous ramp.
            return 0.0
        # Adjacent stored levels give the excursion during each nonzero interval.
        changes = np.abs(np.diff(levels, axis=-1))
        # The steepest interval across all elements sets the rate used for the component.
        return float(np.max(changes[..., finite_ramps] / intervals_s[finite_ramps]))
    # The commanded wavelength varies linearly on the rising and falling parts of the scan.
    if component.kind == "wavelength_sweep":
        rise_s, _, fall_s, start_m, change_m = parameters
        # The reciprocal wavelength changes fastest at the shorter endpoint of the scan.
        shortest_m = min(start_m, start_m + change_m)
        # For frequency f = c / wavelength, the largest |df/dt| is bounded by the fastest wavelength ramp times c / shortest_wavelength².
        return C0 * abs(change_m) / (min(rise_s, fall_s) * shortest_m ** 2)
    # A unit-height trapezoid changes level only on its two edges.
    if component.kind == "trapezoid":
        # Each positive edge takes its duration to cross one unit. A zero-length edge counts as a jump.
        return max((1.0 / duration_s for duration_s in (parameters[0], parameters[2]) if duration_s > 0), default=0.0)
    # A rectified sine repeats after half an underlying sine cycle.
    if component.kind == "rect_sine":
        # Its steepest edge has slope magnitude pi divided by the rectified period.
        return math.pi / component.period_s
    # The signed sine traverses a full cycle in one period.
    if component.kind == "sine":
        # Its largest absolute slope is its angular frequency.
        return 2.0 * math.pi / component.period_s
    # The smooth step is half a cosine shifted to rise from zero to one.
    if component.kind == "smooth_step":
        # Its steepest point lies halfway through the rise, where its derivative reaches pi / (2 times the rise duration).
        return math.pi / (2.0 * parameters[0])
    # A walk has deterministic drift plus Gaussian increments defined per square root second.
    if component.kind == "random_walk":
        # Four standard deviations over one knot give a rate of four times the noise scale divided by the square root of the knot duration.
        return abs(parameters[2]) + 4.0 * parameters[1] / math.sqrt(parameters[0])
    # An interpolated sample table is a sequence of equal-duration ramps.
    if component.kind == "sampled" and component.linear:
        levels = np.asarray(component.table_v, dtype=np.float64)
        # A single stored level has no adjacent pair defining a slope.
        if levels.shape[-1] < 2:
            # Holding one sample gives a zero continuous rate.
            return 0.0
        # Repetition also interpolates across the boundary from the last sample back to the first.
        if component.periodic:
            levels = np.concatenate((levels, levels[..., :1]), axis=-1)
        # Divide the largest level difference by the duration of one sample.
        return float(np.max(np.abs(np.diff(levels, axis=-1)))) / parameters[0]
    # Constant and held profiles have zero slope between their explicit jumps.
    return 0.0


# Estimate the largest continuous change per physical second, including the selected mapping and world gains.
def helper_component_ramp_rate(
    component: Component,  # component = waveform (signal units) - one physical disturbance with its gain, value map and timing - type Component
) -> (
    float  # return = rate (signal units/s) - maximum mapped ramp rate across device gains, estimated at four sigma for a random walk - type float scalar
):
    raw_rate = _helper_raw_ramp_rate(component)
    # An inverted amplitude changes the sign of the slope while preserving its magnitude.
    gain = float(np.max(np.abs(_packing_world_values(component.amp, "amp"))))
    # A constant contribution has zero slope. A waveform with the identity map needs only its amplitude gain.
    if raw_rate == 0.0 or gain == 0.0 or component.map == "identity":
        # Multiplying by the largest absolute world gain covers every device in the batch.
        return gain * raw_rate
    # A piecewise linear waveform reaches both extremes at stored levels.
    if component.kind in ("sampled", "pwl"):
        levels = np.asarray(component.table_v, dtype=np.float64)
        endpoints = (float(np.min(levels)), float(np.max(levels)))
    # A full sine spans negative and positive raw values before mapping.
    elif component.kind == "sine":
        # Both ends matter because the transition-density derivative changes with the raw value.
        endpoints = (-1.0, 1.0)
    else:
        # The other continuously varying profiles with this map lie between zero and one.
        endpoints = (0.0, 1.0)
    # For raw level p, the derivative of 2p(1-p) is 2-4p. Its absolute maximum occurs at an interval endpoint.
    map_slope = max(abs(2.0 - 4.0 * endpoint) for endpoint in endpoints)
    # Multiply the maximum map derivative by the raw slope and the absolute signal gain to bound the mapped slope.
    return gain * map_slope * raw_rate


# Compare each accelerated ramp with a fraction of the measured fast thermal transient, in K/s where available.
def validation_compression_rates(
    sc: Scenario,  # sc = scenario (mixed units) - disturbance definitions, clock speed and physical cycle length - type Scenario
    *,
    fraction: float = COMPRESSION_RATE_FRACTION,  # fraction = fraction (1) - maximum slow ramp rate divided by the reference fast thermal rate - type float scalar
) -> (
    dict  # return = report (K/s or signal units/s) - speed, allowable thermal rate and ramp results by component label - type dict
):
    factor = sc.time_compression
    # The allowed fraction compares two rates of the same sign and must yield a meaningful positive limit.
    if not math.isfinite(fraction) or fraction <= 0:
        # A nonfinite or nonpositive fraction cannot define that check.
        raise CompressionError("the slow rate fraction must be finite and positive")
    # The reference records the fast transient in K/s. Multiplying by a fraction gives the slow ramp ceiling.
    limit = fraction * sc.fast_rate_ref_k_per_s
    entries: dict[str, Any] = {}
    errors = []
    # Assess each disturbance marked for acceleration on its own signal.
    for component in sc.helper_all_disturbances:
        # Components running on the plant clock keep their authored rates.
        if not component.slow:
            # Their rates do not change when the scenario speed changes.
            continue
        rate = helper_component_ramp_rate(component)
        signal = component.helper_signal_spec
        label = component.label or component.kind
        # Some signal units, such as optical power change in dB, have no specified equivalent in K/s.
        if signal.rate_to_k_per_s is None:
            # Preserve the actual rate in its own units so a reader can see which input escaped the thermal check.
            entries[label] = {"rate_per_s": rate * factor, "unit": signal.unit, "checked": False}
            # Speeding up a changing signal with an unknown conversion requires an explicit note in the run.
            if factor > 1.0 and rate > 0.0:
                warnings.warn(f"{label} on {component.signal} is time-compressed but its unit ({signal.unit}) has no "
                              "K/s equivalent. The ramp-rate check cannot assess it.", RuntimeWarning, stacklevel=3)
            # An unchecked entry cannot contribute a quantified thermal-rate violation.
            continue
        # Convert the unaccelerated signal slope to K/s using the transducer sensitivity assigned to this signal.
        real_rate = rate * signal.rate_to_k_per_s
        # Dividing the ceiling by the real-time rate gives the largest speed. A constant adds no ramp constraint.
        maximum = limit / real_rate if real_rate > 0 else math.inf
        entries[label] = {"rate_k_per_s": real_rate * factor, "limit_k_per_s": limit,
                          "max_compression": maximum, "checked": True}
        # Allow floating-point rounding at the chosen ceiling when comparing the accelerated ramp.
        if real_rate * factor > limit * (1 + 1e-12):
            # Record enough information to reconstruct the exceedance and choose a speed that respects the bound.
            errors.append(f"{label} on {component.signal}: {real_rate:.4g} K/s-equivalent x compression {factor:g} = "
                          f"{real_rate * factor:.4g} K/s exceeds {fraction:.0%} of the fast-transient rate "
                          f"{sc.fast_rate_ref_k_per_s:.4g} K/s (largest allowed compression {maximum:.4g})")
    # Show all components above the limit together so an author can identify the governing disturbance.
    if errors:
        # A violation invalidates this acceleration even if other signals remain slow.
        raise CompressionError("time_compression rule (compressed ramps must stay slow): " + "; ".join(errors))
    return {"time_compression": factor, "limit_k_per_s": limit, "components": entries}
