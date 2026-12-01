# Locate times within repeating waveforms and sorted tables.
from __future__ import annotations

import numpy as np
from numba import njit


# Locate the point inside a repeating waveform, including negative phases and large tick counts.
@njit(cache=True, inline="always")
def helper_cycle_position(
    x: float,  # x = time (ticks) - local waveform time measured from the component origin including its phase - type float scalar
    p: float,  # p = period (ticks) - positive length of one repeat cycle - type float scalar
) -> (
    float  # return = phase (ticks) - time inside the cycle in the half-open interval from zero to its duration - type float scalar
):
    # Taking the floating-point remainder avoids subtracting two nearly equal large tick counts after a long run.
    remainder = np.fmod(x, p)
    # A negative phase belongs near the end of the preceding cycle.
    if remainder < 0:
        # Adding one positive period maps a negative remainder to the preceding cycle’s phase.
        positive = remainder + p
        # Adding a tiny negative remainder can round up to the period. Keep that phase on the left of the wrap.
        return min(positive, np.nextafter(p, 0.0))
    return remainder


# index i with t_i <= x < t_{i+1} in the sorted times tab[tab_off:tab_off+n], by binary search.
# returns -1 before t_0, and n-1 at or after t_{n-1}.
@njit(cache=True, inline="always")
def helper_knot_interval(
    tab: np.ndarray,  # tab = table (shape units) - shape (slots,) where slots counts time knots and raw values stored for this device - type np.ndarray
    tab_off: int,  # tab_off = offset (entries) - first slot of this waveform in the packed table row - type int scalar
    n: int,  # n = count (1) - number of stored knots or discrete levels in the selected table - type int scalar
    x: float,  # x = time (ticks) - local waveform time measured from the component origin including its phase - type float scalar
) -> (
    int  # return = index (1) - last knot at or before local time, or minus one before the first knot - type int scalar
):
    # Before the first knot there is no lower endpoint to interpolate from.
    if x < tab[tab_off]:
        # The caller interprets minus one as holding the first level.
        return -1
    # At or after the last knot, the table has no later endpoint.
    if x >= tab[tab_off + n - 1]:
        # The caller can hold the last sample without reading outside the table.
        return n - 1
    lo = 0
    # The first and last indices bracket the time to be located.
    hi = n - 1
    # Stop when no other stored time lies between the two endpoints.
    while hi - lo > 1:
        # The middle knot divides the remaining search interval in half.
        mid = (lo + hi) // 2
        # Equality selects the later side of a repeated timestamp, applying the last change at that time.
        if tab[tab_off + mid] <= x:
            lo = mid
        else:
            # An endpoint after the query can only bound it from above.
            hi = mid
    return lo
