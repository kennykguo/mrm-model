# Reproduce random disturbance levels for one physical element and simulated world.
from __future__ import annotations

import math

import numpy as np
from numba import njit

from mrm.core import rng
from ..signals import (
    DIST_CHOICE,
    DIST_NORMAL,
)


# evaluate a random walk at x ticks, with linear interpolation between knots.
# knot is the knot spacing in ticks.
# W_0 = 0 and W_{j+1} = W_j + mu + sd z_j.
# mu and sd are the mean and standard
# deviation of one increment, in raw-value units.
# z_j is a standard normal draw at counter (j, rng_elem, slot).
# cache[cache_off:cache_off+3] holds the last (j, W_j, W_{j+1}).
# it saves work without changing the result for a different evaluation order.
@njit(cache=True, inline="always")
def cache_random_walk_level(
    x: float,  # x = time (ticks) - local waveform time measured from the component origin including its phase - type float scalar
    knot: float,  # knot = spacing (ticks) - time between consecutive random walk increments - type float scalar
    sd: float,  # sd = sigma (raw units) - standard deviation of one Gaussian knot increment - type float scalar
    mu: float,  # mu = drift (raw units) - deterministic increase per knot of the random walk - type float scalar
    key: np.uint64,  # key = key (1) - device-specific random seed combined with the named disturbance stream - type np.uint64
    rng_elem: int,  # rng_elem = index (1) - physical element in the random counter or zero for a common draw - type int scalar
    slot: int,  # slot = slot (1) - stream coordinate separating disturbances with the same waveform type - type int scalar
    cache: np.ndarray,  # cache = cache (mixed units) - writable shape (slots,) where slots counts knot indices and cached random levels for this world - type np.ndarray
    cache_off: int,  # cache_off = offset (entries) - beginning of this element’s reserved slots in the world cache - type int scalar
) -> (
    float  # return = level (raw units) - interpolated walk value at this time using the cached or reconstructed knot endpoints - type float scalar
):
    # The walk starts at zero at local time zero and holds there before its first knot.
    if not (x > 0.0):
        # No increment has occurred before the origin.
        return 0.0
    # Express the elapsed time in knot intervals so its fractional part can interpolate between adjacent draws.
    u = x / knot
    jf = math.floor(u)
    f = u - jf                                               # fraction of the way from knot j to knot j+1
    j = np.int64(jf)
    cached_j = cache[cache_off]
    # A cached knot at or before the query supplies both ends of the next increment.
    if cached_j >= 0.0 and np.int64(cached_j) <= j:
        k0 = np.int64(cached_j)
        # Restore the walk values exactly as accumulated in the earlier evaluation.
        v0 = cache[cache_off + 1]
        v1 = cache[cache_off + 2]
    else:                                                    # start again from W_0 = 0
        # An empty cache or a backward query requires replaying the same increments from the origin.
        k0 = np.int64(0)
        v0 = 0.0
        # The first endpoint advances from zero by the mean drift plus one scaled Gaussian draw.
        v1 = mu + sd * rng.helper_normal_draw(key, rng_elem, np.int64(0), slot)
    # Each intervening knot contributes a new increment with its own stable random counter.
    while k0 < j:
        k0 += 1
        v0 = v1
        # Use the physical element and knot number so querying in a different order gives the same trajectory.
        v1 = v0 + mu + sd * rng.helper_normal_draw(key, rng_elem, k0, slot)
    # Save both endpoints because the next query may lie inside this same interval.
    cache[cache_off] = float(k0)
    cache[cache_off + 1] = v0
    cache[cache_off + 2] = v1
    # The fractional distance through the knot interval weights its change in raw level.
    return v0 + f * (v1 - v0)


# draw the level for interval j = floor(x / interval), then clip it to [lo, hi].
# interval is in ticks.
# j is 0 for x < 0 or an infinite interval.
# DIST_UNIFORM uses [a, b].
# DIST_NORMAL uses mean a and standard deviation b.
# DIST_CHOICE selects one of tab[tab_off:tab_off+n] with equal probability.
# cache[cache_off:cache_off+2] holds (j, level).
# it avoids a repeated Philox draw within the same interval.
@njit(cache=True, inline="always")
def cache_interval_level(
    x: float,  # x = time (ticks) - local waveform time measured from the component origin including its phase - type float scalar
    interval: float,  # interval = spacing (ticks) - time separating successive samples or random levels - type float scalar
    dist: int,  # dist = distribution (1) - packed identifier of the normal, uniform or discrete draw - type int scalar
    a: float,  # a = first (raw units) - lower uniform endpoint or mean of the normal draw - type float scalar
    b: float,  # b = second (raw units) - upper uniform endpoint or standard deviation of the normal draw - type float scalar
    lo: float,  # lo = minimum (raw units) - lowest permitted random level - type float scalar
    hi: float,  # hi = maximum (raw units) - highest permitted random level - type float scalar
    key: np.uint64,  # key = key (1) - device-specific random seed combined with the named disturbance stream - type np.uint64
    rng_elem: int,  # rng_elem = index (1) - physical element in the random counter or zero for a common draw - type int scalar
    slot: int,  # slot = slot (1) - stream coordinate separating disturbances with the same waveform type - type int scalar
    tab: np.ndarray,  # tab = table (shape units) - shape (slots,) where slots counts time knots and raw values stored for this device - type np.ndarray
    tab_off: int,  # tab_off = offset (entries) - first slot of this waveform in the packed table row - type int scalar
    n: int,  # n = count (1) - number of stored knots or discrete levels in the selected table - type int scalar
    cache: np.ndarray,  # cache = cache (mixed units) - writable shape (slots,) where slots counts knot indices and cached random levels for this world - type np.ndarray
    cache_off: int,  # cache_off = offset (entries) - beginning of this element’s reserved slots in the world cache - type int scalar
) -> (
    float  # return = level (raw units) - clipped random draw held for the interval containing the requested time - type float scalar
):
    j = np.int64(0)
    # A finite hold interval advances the draw counter only after its boundary. A run-long hold uses interval zero.
    if interval > 0.0 and interval < math.inf and x > 0.0:
        # Taking the floor keeps every time in this interval on the same random draw.
        j = np.int64(math.floor(x / interval))
    # A matching cache index identifies the exact stored draw for this world and element.
    if cache[cache_off] == float(j):
        # Returning that stored level preserves the hold between adjacent plant ticks.
        return cache[cache_off + 1]
    # A normal law specifies a mean and a standard deviation in signal units.
    if dist == DIST_NORMAL:
        # Scale the standard-normal sample and shift it to the requested mean.
        v = a + b * rng.helper_normal_draw(key, rng_elem, j, slot)
    # A discrete-choice law gives equal probability to each listed level.
    elif dist == DIST_CHOICE:
        u = rng.helper_uniform_draw(key, rng_elem, j, slot)
        # Divide the unit interval into as many equal bins as there are choices.
        i = np.int64(math.floor(u * n))
        # Guard the upper table endpoint if the floating-point index reaches the number of choices.
        if i > n - 1:
            # Keep a rounded upper endpoint in the final discrete bin.
            i = n - 1
        # The sampled index selects the corresponding physical level from this waveform's table.
        v = tab[tab_off + i]
    else:
        # The remaining distribution is uniform between the two supplied physical endpoints.
        u = rng.helper_uniform_draw(key, rng_elem, j, slot)
        # Stretch the unit-interval draw onto that physical interval.
        v = a + (b - a) * u
    # The lower bound clips a draw before it is held or cached.
    if v < lo:
        v = lo
    # The upper bound applies to Gaussian, uniform and discrete draws in the same way.
    if v > hi:
        v = hi
    # Store both the interval index and the already-clipped value for repeated queries.
    cache[cache_off] = float(j)
    cache[cache_off + 1] = v
    return v
