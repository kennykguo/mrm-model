# Place recorded disturbance samples on the same integer clock as the experiment.
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from mrm.core.timing import MAX_TICKS

from .component_inputs import validation_scenario_index
from .signals import ScenarioError


# Validate a single position on the plant clock before a conversion to a machine integer.
def validation_sample_tick(
    tick: int,  # tick = k (ticks) - proposed nonnegative plant clock position - type int scalar
) -> (
    int  # return = k (ticks) - exact position within the supported run horizon - type int scalar
):
    position = validation_scenario_index(tick, "sample tick")
    # The run clock reserves the upper signed bits so adding a device latency cannot overflow.
    if not 0 <= position <= MAX_TICKS:
        # A negative or overflowing position cannot refer to a supported plant tick.
        raise ScenarioError(f"sample ticks must be >= 0 and <= {MAX_TICKS}, got {position}")
    return position


# Read explicit tick positions without rounding fractional samples or losing their requested order.
def packing_recorded_ticks(
    ticks: Sequence[int] | np.ndarray,  # ticks = positions (ticks) - positions of shape (samples,) where samples counts requested times, in the caller's order - type Sequence[int] | np.ndarray
) -> (
    np.ndarray  # return = positions (ticks) - int64 vector of shape (samples,) where samples counts recorded times - type np.ndarray
):
    # Integer arrays already preserve the type of every position. A Python list may mix booleans or floats with integers.
    if isinstance(ticks, np.ndarray):
        # Validate before casting so an unsigned position cannot wrap and a fractional timestamp cannot be truncated.
        if ticks.ndim != 1 or (ticks.size and ticks.dtype.kind not in "iu"):
            # The rendering kernel reads one integral position per sample.
            raise ScenarioError("sample ticks need a one-dimensional array of integers")
        # Use the same horizon as scalar tick selection.
        if ticks.size and (int(ticks.min()) < 0 or int(ticks.max()) > MAX_TICKS):
            # Out-of-range times cannot identify a position on the supported plant clock.
            raise ScenarioError(f"sample ticks must be >= 0 and <= {MAX_TICKS}")
        # Copy the clock so later edits to the input cannot move a recorded sample.
        return np.array(ticks, dtype=np.int64, copy=True)
    return np.fromiter((validation_sample_tick(tick) for tick in ticks), dtype=np.int64)


# Check the first tick, spacing and count without allocating the whole time axis.
def validation_sample_grid(
    tick0: int,  # tick0 = first (ticks) - plant tick at the first sample - type int scalar
    stride_ticks: int,  # stride_ticks = spacing (ticks) - positive spacing between successive samples - type int scalar
    n_ticks: int,  # n_ticks = count (samples) - number of sample positions to construct - type int scalar
) -> tuple[
    int,  # return[0] = first (ticks) - first selected plant tick - type int scalar
    int,  # return[1] = spacing (ticks) - positive interval between samples - type int scalar
    int,  # return[2] = count (samples) - number of positions on this grid - type int scalar
]:
    first = validation_sample_tick(tick0)
    stride = validation_scenario_index(stride_ticks, "sample stride")
    count = validation_scenario_index(n_ticks, "sample count")
    # A regular grid advances in time and can contain zero samples.
    if not 0 < stride <= MAX_TICKS or count < 0:
        # Zero spacing repeats a timestamp. A negative count or spacing cannot describe this sequence.
        raise ScenarioError("a regular frame needs a positive tick stride within the clock horizon and a nonnegative sample count")
    # Python integer arithmetic keeps the end check exact even when the product would overflow NumPy int64.
    if count:
        # The last sample is count minus one intervals beyond the first.
        validation_sample_tick(first + (count - 1) * stride)
    return (
        first,
        stride,
        count,
    )


# Place samples at regular intervals on the plant clock.
def assembly_sample_grid(
    tick0: int,  # tick0 = first (ticks) - plant tick at the first sample - type int scalar
    stride_ticks: int,  # stride_ticks = spacing (ticks) - positive spacing between successive samples - type int scalar
    n_ticks: int,  # n_ticks = count (samples) - number of positions to construct - type int scalar
) -> (
    np.ndarray  # return = grid (ticks) - int64 positions of shape (samples,) in order of increasing time - type np.ndarray
):
    first, stride, count = validation_sample_grid(tick0, stride_ticks, n_ticks)
    # Sample j occurs at the first tick plus j complete stride intervals.
    return first + stride * np.arange(count, dtype=np.int64)
