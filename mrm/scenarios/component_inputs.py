# Check disturbance times, shapes and units before an experiment compiles its signal arrays.
from __future__ import annotations

import math
import operator
from typing import Any
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from .signals import SIGNALS, ScenarioError, helper_signal_index


ElementDefaults = tuple[float, ...]
ElementIndices = tuple[int, ...]
ProfileParameters = tuple[float, ...]


# Read an exact device, ring or line index, rejecting fractional positions.
def validation_scenario_index(
    value: Any,  # value = index (1) - proposed discrete world, ring or laser selection - type Any
    name: str,  # name = field (1) - input to identify if conversion fails - type str scalar
) -> (
    int  # return = index (1) - exact integer position or count - type int scalar
):
    # Booleans can convert to integers in Python, but cannot identify a physical ring or a world count.
    if isinstance(value, (bool, np.bool_)):
        # Reject the flag before it silently selects element zero or one.
        raise ScenarioError(f"{name} needs an integer index, got a flag")
    # Use the exact index protocol that NumPy and Python integers share.
    try:
        # Returning an index preserves the requested element without truncating a fractional value.
        return operator.index(value)
    except TypeError:
        # An input that would need rounding cannot select a physical element.
        raise ScenarioError(f"{name} needs an integer index, got {value!r}") from None


# A scalar selects one element, a sequence selects several and None selects the whole signal.
def validation_element_indices(
    values: int | Sequence[int] | None,  # values = selection (1) - one or more zero-based signal element indices, or None to select all - type int | Sequence[int] | None
) -> (
    ElementIndices | None  # return = selection (1) - indices in the order requested or None for the entire signal - type ElementIndices | None
):
    # An absent selector lets the compiler expand the component across the complete signal.
    if values is None:
        # Preserve the distinction between all elements and an explicit empty selection.
        return None
    # A scalar index selects one element. A list retains its order for per-element value tables.
    entries = (values,) if np.isscalar(values) else values
    # Convert every supplied position with the same integer requirement.
    return tuple(validation_scenario_index(value, "scenario element") for value in entries)


# Freeze numerical values so changing the caller's array cannot alter a previously defined experiment.
def _packing_profile_value(
    value: ArrayLike,  # value = input (signal units) - scalar or array with the shape of the supplied disturbance values - type ArrayLike
    name: str,  # name = field (1) - input to identify if conversion fails - type str scalar
    allow_missing: bool,  # allow_missing = missing (1) - permit NaN as the recorded absence of an absolute bias command - type bool scalar
) -> (
    float | np.ndarray  # return = data (signal units) - scalar value or owned read-only numerical array with the shape of the input - type float | np.ndarray
):
    array = np.array(value, dtype=np.float64, copy=True)
    # A recorded bias can contain NaN to release that command. Other numerical profile data must be finite.
    invalid = np.isinf(array) if allow_missing else ~np.isfinite(array)
    # The evaluator needs at least one representable input value.
    if not array.size or np.any(invalid):
        # A missing or infinite drive would contaminate the plant and its metrics.
        raise ScenarioError(f"{name}: empty or non-finite disturbance value")
    # A scalar setting is shared by every world and has no row axis.
    if array.ndim == 0:
        # Retain its scalar representation in the reproducibility record.
        return float(array)
    array.setflags(write=False)
    return array


# Check the shape-specific parameters in seconds and signal units, then fill the five kernel slots.
def validation_profile_parameters(
    kind: str,  # kind = shape (1) - registered generator name determining how the field is interpreted - type str scalar
    dist: str,  # dist = distribution (1) - uniform, normal or discrete choice for random levels - type str scalar
    values: Sequence[float],  # values = parameters (kind units) - ordered numerical settings for this generator - type Sequence[float]
    period: float,  # period = period (s) - duration of one repeated cycle - type float scalar
    periodic: bool,  # periodic = repeat (1) - wrap the table at the end of a cycle - type bool scalar
) -> (
    ProfileParameters  # return = parameters (kind units) - generator settings padded with zero to the five compiled positions - type ProfileParameters
):
    # The numerical kernel reserves five slots for each component.
    if len(values) > 5:
        # Silently truncating parameters could change which disturbance the user requested.
        raise ScenarioError(f"{kind}: at most five generator parameters are supported")
    # Zero-fill unused columns to obtain the fixed-size record expected by the evaluator.
    params = tuple(map(float, values)) + (0.0,) * (5 - len(values))
    # Sines, trapezoids and repeating knot tables need a cycle duration. A sampled series has its own sample interval.
    if kind in ("trapezoid", "rect_sine", "sine", "wavelength_sweep") or (periodic and kind == "pwl"):
        # Wrapping time requires a finite positive cycle length.
        if not math.isfinite(period) or period <= 0:
            # A zero or infinite cycle does not repeat on the experiment clock.
            raise ScenarioError(f"{kind}: period_s must be positive and finite")
    # The trapezoid divides one cycle into rise, high, fall and the remaining low phase.
    if kind in ("trapezoid", "wavelength_sweep"):
        durations = params[:3]
        # The three specified durations must fit in the cycle, allowing only floating-point round-off.
        if not all(math.isfinite(t) and t >= 0 for t in durations) or sum(durations) > period * (1 + 1e-12):
            # Overlapping segments would no longer describe the requested trapezoid.
            raise ScenarioError(f"trapezoid rise/high/fall {durations} must fit in period {period}")
    # A wavelength scan changes frequency throughout each linear ramp while its transit time stays finite.
    if kind == "wavelength_sweep":
        rise, _, fall, start, change = params
        # Positive endpoints keep the reciprocal frequency finite. Each ramp needs positive duration and finite speed.
        if not (rise > 0 and fall > 0 and math.isfinite(start) and math.isfinite(change) and min(start, start + change) > 0):
            raise ScenarioError("laser sweep requires positive endpoint wavelengths and positive ramp times")
    # Step duration and sample or walk knot spacings set the denominator of an interpolation fraction.
    if kind in ("smooth_step", "random_walk", "sampled") and not (math.isfinite(params[0]) and params[0] > 0):
        # A positive finite spacing is needed to place successive points in time.
        raise ScenarioError(f"{kind} needs a positive finite duration or knot interval")
    # Brownian increments use the specified drift and standard deviation per square root second.
    if kind == "random_walk" and not (math.isfinite(params[1]) and params[1] >= 0 and math.isfinite(params[2])):
        # A negative or non-finite spread cannot describe those increments.
        raise ScenarioError("random walk needs a nonnegative finite standard deviation and a finite drift")
    # A level generator takes one draw per interval, then clips that draw to its output range.
    if kind == "random_levels":
        interval, first, second, low, high = params
        # An infinite interval means one draw for the run. The clipping interval must contain a finite value.
        if not interval > 0 or not low <= high or low == math.inf or high == -math.inf:
            # Without an ordered, reachable range there is no physical level to apply.
            raise ScenarioError("random levels need a positive interval and ordered clipping limits")
        # A discrete distribution uses its list of choices. Continuous laws read the two numerical parameters.
        if dist != "choice" and not (math.isfinite(first) and math.isfinite(second)):
            # Non-finite distribution parameters cannot produce finite physical draws.
            raise ScenarioError("random level distribution parameters must be finite")
        # Uniform draws are specified by their lower and upper support endpoints.
        if dist == "uniform" and first > second:
            # Reversed endpoints disagree with the stated sampling range.
            raise ScenarioError("lower uniform endpoint must be at most the upper endpoint")
        # For normally distributed levels the second parameter is a standard deviation.
        if dist == "normal" and second < 0:
            # Standard deviation is the nonnegative square root of variance.
            raise ScenarioError("normal level standard deviation must be nonnegative")
    return params


# Validate a table at the point it becomes part of the scenario. Duplicate PWL times describe vertical edges.
def validation_profile_table(
    kind: str,  # kind = shape (1) - registered generator name determining how the field is interpreted - type str scalar
    dist: str,  # dist = distribution (1) - uniform, normal or discrete choice for random levels - type str scalar
    signal: str,  # signal = signal (1) - physical disturbance name, used to identify its units and missing-value convention - type str scalar
    times: ArrayLike | None,  # times = knots (s) - local break times, shape (samples,) where samples counts interpolation points - type ArrayLike | None
    values: ArrayLike | None,  # values = values (signal units) - table with shape (samples,), (worlds, samples), or (worlds, elements, samples) where worlds counts devices and elements counts independent signal values - type ArrayLike | None
    period: float,  # period = period (s) - duration of one repeated cycle - type float scalar
    periodic: bool,  # periodic = repeat (1) - wrap the table at the end of a cycle - type bool scalar
) -> tuple[
    np.ndarray | None,  # return[0] = time (s) - frozen break times, shape (samples,) where samples counts knots, or None for other generators - type np.ndarray | None
    np.ndarray | None,  # return[1] = values (signal units) - frozen samples or choices with the shape of the input, or None for analytic generators - type np.ndarray | None
]:
    knots = None
    table = None
    # Piecewise linear interpolation needs knot times. Uniform samples instead carry one spacing.
    if kind == "pwl":
        knots = np.array(times, dtype=np.float64, copy=True)
        # Repeated times are allowed for jumps, and decreasing or non-finite times cannot define the interpolation order.
        if knots.ndim != 1 or knots.size == 0 or not np.all(np.isfinite(knots)) or np.any(np.diff(knots) < 0):
            # Every time coordinate must be comparable on the same one-dimensional experiment clock.
            raise ScenarioError("pwl table_t must be a nonempty, non-decreasing finite 1-D array")
        # A repeated table wraps at the stated period and starts a new cycle at zero.
        if periodic and (knots[0] != 0 or knots[-1] > period * (1 + 1e-12)):
            # A knot outside that interval would be unreachable in every repeat.
            raise ScenarioError("a periodic pwl table must start at zero and end within its period")
        knots.setflags(write=False)
    # Only a recorded waveform or a random draw from a list reads a value table.
    if kind in ("pwl", "sampled") or (kind == "random_levels" and dist == "choice"):
        # Each of these generators requires at least one numerical value.
        if values is None:
            # An absent table leaves the evaluator with no sample or choice.
            raise ScenarioError(f"{kind} needs table_v")
        table = _packing_profile_value(values, f"{signal} values", allow_missing=signal == "tx.bias_v")
        # A table may be shared, specified per world, or specified per world and physical element.
        if not isinstance(table, np.ndarray) or table.ndim not in (1, 2, 3):
            # Other shapes cannot map their last axis to time or choices.
            raise ScenarioError(f"{kind}: table values need time, world-by-time or world-by-element-by-time axes")
        # Each piecewise-linear knot needs one corresponding value in every row.
        if knots is not None and table.shape[-1] != len(knots):
            # Different counts leave a time or a value unpaired.
            raise ScenarioError(f"pwl: table_v has {table.shape[-1]} points, table_t {len(knots)}")
        # A random-level choice is one draw from a flat list of possible values.
        if kind == "random_levels" and table.ndim != 1:
            # A second axis would make the sampling probabilities ambiguous.
            raise ScenarioError("random level choices must be a one-dimensional list")
    return (
        knots,
        table,
    )


# Copy the starting value of a disturbance and check it against the bounds declared in the signal table.
def packing_signal_default(
    signal: str,  # signal = name (1) - registered disturbance name that supplies units and allowable range - type str scalar
    value: ArrayLike,  # value = setting (signal units) - shared scalar or array of shape (elements,) where elements counts rings, lines or heater sites - type ArrayLike
) -> (
    float | ElementDefaults  # return = setting (signal units) - owned scalar or immutable sequence of element defaults in the original order - type float | ElementDefaults
):
    spec = SIGNALS[helper_signal_index(signal)]
    array = np.asarray(value, dtype=np.float64)
    # Scalars apply to all elements. A vector supplies one value to each element after the device layout is known.
    if array.ndim > 1:
        # A default has no time or world axis. Those axes belong to waveform components.
        raise ScenarioError(f"default of {signal} must be a scalar or a vector of element values")
    # An uncommanded absolute bias is the only allowed missing signal value.
    if np.any(np.isinf(array)) or (signal != "tx.bias_v" and np.any(np.isnan(array))):
        # A missing or infinite initial input would propagate into the first simulated tick.
        raise ScenarioError(f"default of {signal} contains an invalid non-finite value")
    # Component sums can encounter a clip limit later. The initial physical value must already be in range.
    if np.any((array < spec.lo) | (array > spec.hi)):
        # For example, the fraction of transmitted ones must lie between zero and one.
        raise ScenarioError(f"default of {signal} outside [{spec.lo}, {spec.hi}] {spec.unit}")
    # A scalar remains a scalar in the run fingerprint. A copied tuple keeps external edits from changing the experiment.
    return float(array) if array.ndim == 0 else tuple(map(float, array))
