# Evaluate a repeatable Brownian drift path at a given scenario time.
from __future__ import annotations

from numpy.typing import NDArray
import math
from numba import njit
import numpy as np
from mrm.core import rng


# kernels
# Standard Brownian motion W(j) (unit variance per unit time) at integer j in [0, 2^depth].
# Levy midpoint construction - W(2^depth) = sqrt(2^depth) z_0, and the midpoint m of a dyadic interval [a, b] (heap id h, root 1) is (W(a) + W(b))/2 + sqrt((b - a)/4) z_h.
# z are counter-RNG normals keyed by (ring, tick = node id, slot).
# so W(j) is a pure function of j - the same path whatever order or step it is evaluated in.
# Cost - up to depth + 1 normals (the endpoint, then one per level of the binary search for j).
@njit(cache=True)
def physics_brownian_path_at_node(
    key: np.uint64,  # key = key (1) - stream-specific counter random key - type uint64 scalar
    ring: int,  # ring = path (1) - counter index of a line or common laser module - type int scalar
    slot: int,  # slot = s (1) - random draw slot identifying frequency or power - type int scalar
    j: int,  # j = j (1) - Brownian grid node index - type int scalar
    depth: int,  # depth = d (1) - number of dyadic levels in the Brownian construction - type int scalar
) -> (
    float  # return = W_j (sqrt(grid intervals)) - Brownian path value at the selected node - type float scalar
):
    # a depth-d binary tree spans two to the power d grid intervals.
    top = np.int64(1) << depth
    # the Brownian path starts at zero.
    if j <= 0:
        return 0.0
    # times beyond the constructed interval use its final node.
    if j > top:
        j = top
    # a is the left grid index of the current bridge interval.
    a = np.int64(0)
    # b is the right grid index of the current bridge interval.
    b = top
    wa = 0.0
    # a walk across this many unit intervals has variance equal to the interval count.
    wb = math.sqrt(float(top)) * rng.helper_normal_draw(key, ring, 0, slot)
    # h is the binary tree node used to reproduce the midpoint noise draw.
    h = np.int64(1)
    # descend only the half-interval containing the requested node.
    while b - a > 1:
        # conditioning on both endpoints gives midpoint mean equal to their average and variance one quarter of the interval.
        # m is the midpoint grid index of the current interval.
        m = (a + b) >> 1
        # the Brownian bridge midpoint has mean (wa + wb)/2 and conditional variance (b - a)/4.
        wm = 0.5 * (wa + wb) + math.sqrt((b - a) / 4.0) * rng.helper_normal_draw(key, ring, h, slot)
        # a midpoint draw is the requested value when the node indices agree.
        if j == m:
            return wm
        # retain the left interval for an earlier grid node.
        if j < m:
            b = m
            wb = wm
            # the binary child index uniquely keys this midpoint’s descendants.
            h = 2 * h
        else:
            # a later node requires the right interval with the midpoint as its new left endpoint.
            a = m
            wa = wm
            # the odd child key distinguishes the right subtree from the left.
            h = 2 * h + 1
    # neighboring endpoints leave only the matching endpoint to return.
    return wa if j == a else wb


# out[s, i] = W at grid node j for slot s (_SLOT_FREQ, _SLOT_POWER) and index i.
# i = 0..L-1 are the lines, i = L..L+M-1 the modules (the common part of their lines).
# axes - L = laser lines, R = source lasers.
@njit(cache=True)
def cache_brownian_grid_endpoint(
    key: np.uint64,  # key = key (1) - stream-specific counter random key - type uint64 scalar
    j: int,  # j = j (1) - Brownian grid node index - type int scalar
    depth: int,  # depth = d (1) - number of dyadic levels in the Brownian construction - type int scalar
    n_lines: int,  # n_lines = n_lines (1) - number of optical lines - type int scalar
    n_mod: int,  # n_mod = n_mod (1) - number of independent laser modules - type int scalar
    out: NDArray[np.float64],  # out = W (sqrt(grid intervals)) - Brownian values for frequency and power at one grid endpoint - type float64 ndarray, shape (2,L+R)
) -> (
    None  # return = None - write independently keyed frequency and power path endpoints - type None
):
    # frequency and relative power have independently keyed random walks.
    for s in range(2):
        # each module needs a common walk in addition to each line’s independent walk.
        for i in range(n_lines + n_mod):
            out[s, i] = physics_brownian_path_at_node(key, i, s, j, depth)
