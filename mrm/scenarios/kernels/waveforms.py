# Evaluate a compiled waveform at its local time, before the signal gain and offset.
from __future__ import annotations

import math

import numpy as np
from numba import njit

from ..wavelength import physics_frequency_shift_hz
from .clock import helper_cycle_position, helper_knot_interval
from .random_values import cache_random_walk_level, cache_interval_level
from ..signals import (
    FL_LINEAR,
    FL_PERIODIC,
    FL_PER_ELEMENT,
    K_CONST,
    K_PWL,
    K_RANDOM_LEVELS,
    K_RANDOM_WALK,
    K_RECT_SINE,
    K_SAMPLED,
    K_SINE,
    K_SMOOTH_STEP,
    K_TRAPEZOID,
    K_WAVELENGTH_SWEEP,
)


# Return the fraction of full amplitude during one rise, plateau, fall and low interval.
@njit(cache=True, inline="always")
def helper_trapezoid_level(
    x: float,  # x = time (ticks) - local waveform time measured from the component origin including its phase - type float scalar
    period: float,  # period = period (ticks) - cycle duration of this waveform, used only by repeating shapes - type float scalar
    rise: float,  # rise = rise (ticks) - duration from the low level to the high level - type float scalar
    high: float,  # high = plateau (ticks) - duration at the high level after the rise - type float scalar
    fall: float,  # fall = fall (ticks) - duration from the high level back to zero - type float scalar
) -> (
    float  # return = fraction (1) - normalized waveform level between zero and one at this phase - type float scalar
):
    # Locate the sample within one cycle before considering its ramp and plateau segments.
    position = helper_cycle_position(x, period)
    # During a positive-length rise, the elapsed fraction of rise time equals the normalized level.
    if position < rise:
        # Division occurs only inside the rising interval, so an instantaneous rise needs no division.
        return position / rise
    # After the rise, elapsed time is measured from the start of the plateau.
    position -= rise
    # The profile stays high while the plateau interval is open.
    if position < high:
        # Every plateau sample has full amplitude.
        return 1.0
    # Move the local origin to the start of the falling segment.
    position -= high
    # The fall runs only for the specified positive duration.
    if position < fall:
        # Subtract the elapsed fraction of the fall from full amplitude.
        return 1.0 - position / fall
    # The remainder of the period is the low interval.
    return 0.0


# Interpolate a table of knots at uneven times, holding either endpoint outside its domain.
@njit(cache=True, inline="always")
def helper_knot_table_value(
    x: float,  # x = time (ticks) - local waveform time measured from the component origin including its phase - type float scalar
    period: float,  # period = period (ticks) - cycle duration of this waveform, used only by repeating shapes - type float scalar
    flags: int,  # flags = flags (1) - packed settings for repetition, interpolation, address sharing and window behavior - type int scalar
    tab: np.ndarray,  # tab = table (shape units) - shape (slots,) where slots counts time knots and raw values stored for this device - type np.ndarray
    tab_off: int,  # tab_off = offset (entries) - first slot of this waveform in the packed table row - type int scalar
    tab_len: int,  # tab_len = count (entries) - number of time samples or discrete choices per addressed element - type int scalar
    e_rel: int,  # e_rel = offset (elements) - selected element relative to the first addressed physical element - type int scalar
) -> (
    float  # return = level (raw units) - stored endpoint or interpolated reading for this element and time - type float scalar
):
    # table layout - n times (ticks), then n values (or n values per element when FL_PER_ELEMENT is set)
    n = tab_len
    # Knot times come first, followed by one shared value row or one row per addressed element.
    val_off = tab_off + n + (e_rel * n if (flags & FL_PER_ELEMENT) != 0 else 0)
    # Wrap only a repeating table. A single trace holds its end values outside the tabulated interval.
    x_tab = helper_cycle_position(x, period) if (flags & FL_PERIODIC) != 0 else x
    i = helper_knot_interval(tab, tab_off, n, x_tab)
    # A negative index means the query precedes the first stored time.
    if i < 0:
        # The requested level is held at the first endpoint until the trace begins.
        return tab[val_off]
    # At or after the last knot there is no next sample to interpolate toward.
    if i >= n - 1:
        # Hold the final stored value after the recorded interval.
        return tab[val_off + n - 1]
    # These two adjacent times bound the interior query.
    ta = tab[tab_off + i]
    tb = tab[tab_off + i + 1]
    # A bias sample can be followed by an absent command. At the knot its own value is exact even when the next value is NaN.
    if x_tab == ta:
        # Reading the left endpoint directly preserves a finite command beside a missing bias sample.
        return tab[val_off + i]
    # Express the elapsed time since the left knot as a fraction of this one interval.
    fr = (x_tab - ta) / (tb - ta)
    # Linear interpolation weights the difference between the two endpoint levels by that fraction.
    return tab[val_off + i] + fr * (tab[val_off + i + 1] - tab[val_off + i])


# Read a regularly sampled trace, with optional interpolation and optional repetition.
@njit(cache=True, inline="always")
def helper_sample_table_value(
    x: float,  # x = time (ticks) - local waveform time measured from the component origin including its phase - type float scalar
    interval: float,  # interval = spacing (ticks) - time separating successive samples or random levels - type float scalar
    flags: int,  # flags = flags (1) - packed settings for repetition, interpolation, address sharing and window behavior - type int scalar
    tab: np.ndarray,  # tab = table (shape units) - shape (slots,) where slots counts time knots and raw values stored for this device - type np.ndarray
    tab_off: int,  # tab_off = offset (entries) - first slot of this waveform in the packed table row - type int scalar
    tab_len: int,  # tab_len = count (entries) - number of time samples or discrete choices per addressed element - type int scalar
    e_rel: int,  # e_rel = offset (elements) - selected element relative to the first addressed physical element - type int scalar
) -> (
    float  # return = level (raw units) - held or interpolated trace sample at this element and time - type float scalar
):
    n = tab_len
    # A per-element table selects its own sample row. Other elements share the first row.
    base = tab_off + (e_rel * n if (flags & FL_PER_ELEMENT) != 0 else 0)
    # Dividing local ticks by the spacing gives the position in sample units.
    u = x / interval
    # A repeating table joins its final sample back to its first.
    if (flags & FL_PERIODIC) != 0:
        u = helper_cycle_position(u, float(n))
        # The lower integer selects the sample immediately preceding the query.
        i0 = np.int64(math.floor(u))
        # The index must stay within the stored row even at the wrap point.
        if i0 > n - 1:
            # The final valid sample index is one below the stored count.
            i0 = n - 1
        # The fractional sample position is the interpolation weight on the following level.
        fr = u - i0
        i1 = i0 + 1
        # The sample after the last slot of a periodic table is its first slot.
        if i1 >= n:
            i1 = 0
    else:
        # A finite recording holds its first level before the first sample.
        if u <= 0.0:
            # The first sample is the only available endpoint at this time.
            return tab[base]
        # After the last recorded sample the level remains fixed.
        if u >= n - 1:
            # Hold that final reading without accessing a nonexistent successor.
            return tab[base + n - 1]
        # Inside the trace, successive sample indices bracket the query.
        i0 = np.int64(math.floor(u))
        fr = u - i0
        i1 = i0 + 1
    # Interpolate only between distinct sample times when the author chose linear replay.
    if (flags & FL_LINEAR) != 0 and fr != 0.0:
        # Weight the adjacent level difference by the fraction of the sample interval that has elapsed.
        return tab[base + i0] + fr * (tab[base + i1] - tab[base + i0])
    # A held sample or an exact knot uses its stored value, including any explicit absent-bias marker.
    return tab[base + i0]


# evaluate a generator at local time x in ticks, before map, amp and offset.
# p0..p4 are the kind-specific CF_P0..CF_P4 values.
# e_rel selects a table row relative to the component's first element.
# rng_elem selects the element in the random counter, or 0 for a common draw.
# const returns 1.
# pwl interpolates between table knots and holds its ends.
# trapezoid rises from 0 to 1, holds, falls to 0 and stays low for the rest of the period.
# zero rise and fall times give a square wave.
# zero high time and equal rise and fall times give a symmetric triangle.
# rect_sine returns |sin(pi x / P)|.
# sine returns sin(2 pi x / P), where P is the period in ticks.
# smooth_step is a raised cosine from 0 to 1 over p0 ticks.
# random_walk is linear between knots.
# random_levels holds each draw for one interval.
# sampled uses zero-order hold or linear interpolation on a uniform grid.
# pwl and sampled can repeat.
@njit(cache=True, inline="always")
def helper_raw_waveform_value(
    kind: int,  # kind = shape (1) - registered numerical identifier for the waveform generator - type int scalar
    x: float,  # x = time (ticks) - local waveform time measured from the component origin including its phase - type float scalar
    period: float,  # period = period (ticks) - cycle duration of this waveform, used only by repeating shapes - type float scalar
    p0: float,  # p0 = first (ticks) - rise duration, smooth-step duration, sample spacing or random knot period, according to the shape - type float scalar
    p1: float,  # p1 = second (shape units) - high time in ticks, walk increment deviation or first random-level parameter - type float scalar
    p2: float,  # p2 = third (shape units) - fall time in ticks, walk drift per knot or second random-level parameter - type float scalar
    p3: float,  # p3 = fourth (shape units) - starting wavelength in metres or lower bound on a random level - type float scalar
    p4: float,  # p4 = fifth (shape units) - wavelength change in metres or upper bound on a random level - type float scalar
    flags: int,  # flags = flags (1) - packed settings for repetition, interpolation, address sharing and window behavior - type int scalar
    dist: int,  # dist = distribution (1) - packed identifier of the normal, uniform or discrete draw - type int scalar
    tab: np.ndarray,  # tab = table (shape units) - shape (slots,) where slots counts time knots and raw values stored for this device - type np.ndarray
    tab_off: int,  # tab_off = offset (entries) - first slot of this waveform in the packed table row - type int scalar
    tab_len: int,  # tab_len = count (entries) - number of time samples or discrete choices per addressed element - type int scalar
    e_rel: int,  # e_rel = offset (elements) - selected element relative to the first addressed physical element - type int scalar
    key: np.uint64,  # key = key (1) - device-specific random seed combined with the named disturbance stream - type np.uint64
    rng_elem: int,  # rng_elem = index (1) - physical element in the random counter or zero for a common draw - type int scalar
    slot: int,  # slot = slot (1) - stream coordinate separating disturbances with the same waveform type - type int scalar
    cache: np.ndarray,  # cache = cache (mixed units) - writable shape (slots,) where slots counts knot indices and cached random levels for this world - type np.ndarray
    cache_off: int,  # cache_off = offset (entries) - beginning of this element’s reserved slots in the world cache - type int scalar
) -> (
    float  # return = level (shape units) - raw waveform before applying the component mapping, gain and offset - type float scalar
):
    # A constant profile uses the component amplitude directly.
    if kind == K_CONST:
        # Raw level one leaves the later gain and offset untouched.
        return 1.0
    # The electrical trapezoid and the optical wavelength scan follow the same normalized rise and fall.
    if kind == K_TRAPEZOID or kind == K_WAVELENGTH_SWEEP:
        fraction = helper_trapezoid_level(x, period, p0, p1, p2)
        # The published optical scan is linear in wavelength. Convert the instantaneous wavelength at each evaluation.
        if kind == K_WAVELENGTH_SWEEP:
            # Converting the instantaneous wavelength gives the correct nonlinear variation in optical frequency.
            return physics_frequency_shift_hz(p3, fraction * p4)
        # For an ordinary trapezoid the normalized level is already the requested raw quantity.
        return fraction
    # A rectified sine goes through one positive half-wave per period.
    if kind == K_RECT_SINE:
        # The absolute value repeats that half-wave with nonnegative amplitude.
        return abs(math.sin(math.pi * (helper_cycle_position(x, period) / period)))
    # A signed sine traverses one full cycle per period.
    if kind == K_SINE:
        # Multiplying the local cycle fraction by two pi gives its phase in radians.
        return math.sin(2.0 * math.pi * (helper_cycle_position(x, period) / period))
    # The raised cosine moves smoothly between two held endpoints.
    if kind == K_SMOOTH_STEP:
        # Before the ramp starts the step has its initial low value.
        if x <= 0.0:
            # The driver has yet to move from its low endpoint.
            return 0.0
        # Once the rise duration has elapsed the step holds at its high value.
        if x >= p0:
            # No further increase occurs after the single transition.
            return 1.0
        # A half cosine shifted and scaled from zero to one gives zero slope at both endpoints.
        return 0.5 * (1.0 - math.cos(math.pi * x / p0))
    # Irregularly spaced knots store both their times and their values.
    if kind == K_PWL:
        # The knot search selects the correct branch at repeated timestamps and interpolates interior samples.
        return helper_knot_table_value(x, period, flags, tab, tab_off, tab_len, e_rel)
    # A uniformly sampled waveform locates its neighbors from the sample interval alone.
    if kind == K_SAMPLED:
        # The sample reader also applies this table's hold or linear interpolation setting.
        return helper_sample_table_value(x, p0, flags, tab, tab_off, tab_len, e_rel)
    # A random walk depends on all previous increments in its named stream.
    if kind == K_RANDOM_WALK:
        # Restoring or rebuilding the cached knots reproduces that same path for any query order.
        return cache_random_walk_level(x, p0, p1, p2, key, rng_elem, slot, cache, cache_off)
    # Random levels redraw once per hold interval.
    if kind == K_RANDOM_LEVELS:
        # The interval cache preserves the same clipped draw until the interval changes.
        return cache_interval_level(x, p0, dist, p1, p2, p3, p4, key, rng_elem, slot, tab, tab_off, tab_len, cache,
                                   cache_off)
    return 0.0
