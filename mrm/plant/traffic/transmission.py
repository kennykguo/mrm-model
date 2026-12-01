# Count the transmitted bits and marks of each active lane.
from __future__ import annotations

from numpy.typing import NDArray
import math
from numba import njit
import numpy as np
from mrm.core import rng
from mrm.plant.traffic.constants import (
    PATTERN_OFF, PATTERN_PRBS, _SLOT_PATTERN,
)
from mrm.plant.traffic.patterns import (
    helper_count_prbs_window_ones,
)


# Bits sent in interval [k, k+1).
# bpt_i is the number of bits per tick when that is a whole number, else -1.
# then the count is floor((k+1) bpt_f) - floor(k bpt_f), with bpt_f = bitrate * dt.
@njit(cache=True)
def helper_bits_transmitted_this_tick(
    k: int,  # k = k (ticks) - index of the transmitted bit interval - type int scalar
    bpt_i: int,  # bpt_i = b_i (bits/tick) - integer bits per interval or minus one for fractional timing - type int scalar
    bpt_f: float,  # bpt_f = b_f (bits/tick) - exact bit rate times tick duration - type float scalar
) -> (
    int  # return = n_bits (bits) - number of transmitted bits - type int scalar
):
    # an integral bit rate per tick produces the same count every tick.
    if bpt_i >= 0:
        return np.int64(bpt_i)
    # subtract completed-bit totals at the endpoints to preserve fractional bits across tick boundaries.
    return np.int64(math.floor((k + 1) * bpt_f)) - np.int64(math.floor(k * bpt_f))


# count ones in n bits under the requested pattern mode and density rho.
# zero and one density give exact idle/training patterns.
# the ideal mode rounds rho*n.
# use a tabulated PRBS only for normal traffic density 0.5.
# otherwise use the binomial approximation.
# pattern assumptions off - n1 = round(rho n) and the optics sees rho exactly.
# binomial - n1 ~ Binomial(n, rho) per tick.
# prbs<k> - the ITU-T O.150 sequence (x^k + x^t + 1 - k/t = 7/6, 9/5, 15/14, 23/18, 31/28 - a Fibonacci register with feedback from stages t and k, all-ones seed).
# it is counted exactly from a packed table for k <= 23 while the scenario density is 0.5 (normal traffic), both per tick and in the bit-statistics window.
# the window takes the scenario density, not a tick's realized n1/nb, which is never exactly 0.5 for an m-sequence.
# prbs31 (period 2^31 - 1 bits = 256 MB packed) and any other density fall back to Binomial(n, rho) - for windows far shorter than the period, an m-sequence's ones count is close to binomial (stated approximation).
# Densities 0 and 1 (idle, training) are exact in every mode.
# axes - W = packed words.
@njit(cache=True, _nrt=False)
def physics_transmitted_ones_in_window(
    mode: int,  # mode = mode (1) - deterministic, binomial or PRBS pattern selector - type int scalar
    n: int,  # n = n (bits) - size of the bit window - type int scalar
    rho: float,  # rho = rho (1) - requested fraction of level-one bits - type float scalar
    words: NDArray[np.int64],  # words = w (bits) - sequence packed into 32-bit groups - type int64 ndarray, shape (W,)
    pre: NDArray[np.int64],  # pre = n_pre (bits) - ones before each word including the terminal total - type int64 ndarray, shape (W+1,)
    period: int,  # period = P (bits) - period of the packed sequence, zero when absent - type int scalar
    start: int,  # start = j_0 (bits) - first bit position of the requested window - type int scalar
    key: np.uint64,  # key = key (1) - counter random stream key - type uint64 scalar
    ring: int,  # ring = k_ring (1) - lane used to key the random draw - type int scalar
    tick: int,  # tick = k (ticks) - measurement or transmission event tick - type int scalar
    slot: int,  # slot = slot (1) - random draw index within a lane event - type int scalar
) -> (
    int  # return = n_1 (bits) - number of ones in the selected bits - type int scalar
):
    # an interval containing no transmitted bits contributes no ones.
    if n <= 0:
        return np.int64(0)
    # zero density is the deterministic all-zero pattern.
    if rho <= 0.0:
        return np.int64(0)
    # unit density makes every transmitted bit a one.
    if rho >= 1.0:
        return np.int64(n)
    # the ideal mode rounds the expected number of ones without drawing noise.
    if mode == PATTERN_OFF:
        # round rho times the window size to the nearest integer count of ones.
        return np.int64(math.floor(rho * n + 0.5))
    # use the exact sequence only when a table exists and the traffic requests normal PRBS density.
    if mode == PATTERN_PRBS and period > 0 and abs(rho - 0.5) < 1e-12:
        return helper_count_prbs_window_ones(words, pre, period, start, n)
    return rng.helper_binomial_count(key, ring, tick, slot, n, rho)


# tick kernels
# Ones count and ones density of interval [k, k+1) for the N lanes of one world.
# density (N,) - the scenario's ones density (0.5 normal traffic - 0, 1 idle/training - Sun et al. steps) - traffic_on (N,) bool - data is being sent and counted (False - no bits counted, the optics sees `density`).
# mode - PATTERN_* - bpt_i - bits per tick if integral (else -1) and bpt_f the float value - words/pre/period - PRBS
# table (period 0 = none) - bitpos (N,) int64 position in the PRBS (state).
# outputs (N,) - out_n1, out_nb (int64), out_rho = n1/n (or `density` in mode off or without bits), the density the optics should average with.
# axes - N = rings or lanes, W = packed words.
@njit(cache=True, _nrt=False, inline="always")
def physics_transmit_pattern_for_world(
    k: int,  # k = k (ticks) - index of the transmitted bit interval - type int scalar
    mode: int,  # mode = mode (1) - deterministic, binomial or PRBS pattern selector - type int scalar
    bpt_i: int,  # bpt_i = b_i (bits/tick) - integer bits per interval or minus one for fractional timing - type int scalar
    bpt_f: float,  # bpt_f = b_f (bits/tick) - exact bit rate times tick duration - type float scalar
    density: NDArray[np.float64],  # density = rho (1) - requested fraction of level-one bits - type float64 ndarray, shape (N,)
    traffic_on: NDArray[np.bool_],  # traffic_on = enabled (1) - lane enable mask - type bool ndarray, shape (N,)
    words: NDArray[np.int64],  # words = w (bits) - sequence packed into 32-bit groups - type int64 ndarray, shape (W,)
    pre: NDArray[np.int64],  # pre = n_pre (bits) - ones before each word including the terminal total - type int64 ndarray, shape (W+1,)
    period: int,  # period = P (bits) - period of the packed sequence, zero when absent - type int scalar
    key: np.uint64,  # key = key (1) - counter random stream key - type uint64 scalar
    bitpos: NDArray[np.int64],  # bitpos = j (bits) - current sequence position per lane - type int64 ndarray, shape (N,)
    out_n1: NDArray[np.int64],  # out_n1 = n_1 (bits) - number of ones written per lane - type int64 ndarray, shape (N,)
    out_nb: NDArray[np.int64],  # out_nb = n_bits (bits) - total transmitted bits written per lane - type int64 ndarray, shape (N,)
    out_rho: NDArray[np.float64],  # out_rho = rho_eff (1) - ones density presented to the optical model - type float64 ndarray, shape (N,)
) -> (
    None  # return = None - write bit counts and the realized optical density - type None
):
    # each lane has its own traffic state and sequence phase.
    for n in range(density.shape[0]):
        ones_density = density[n]
        # the requested probability cannot fall below zero.
        if ones_density < 0.0:
            ones_density = 0.0
        elif ones_density > 1.0:
            # saturate over-range density at the all-ones pattern.
            ones_density = 1.0
        # disabled traffic transmits no counted bits but still supplies the optical model its configured density.
        if not traffic_on[n]:
            out_n1[n] = 0
            out_nb[n] = 0
            out_rho[n] = ones_density
            # skip the phase advance because no bits left this lane.
            continue
        bit_count = helper_bits_transmitted_this_tick(k, bpt_i, bpt_f)
        ones_count = physics_transmitted_ones_in_window(mode, bit_count, ones_density, words, pre, period, bitpos[n], key, n, k,
            _SLOT_PATTERN)
        out_n1[n] = ones_count
        # save the denominator as well as ones for the next counter release.
        out_nb[n] = bit_count
        # ideal or empty ticks use the specified optical density because they have no sampled fraction to apply.
        out_rho[n] = ones_density if (mode == PATTERN_OFF or bit_count == 0) else ones_count / bit_count
        if period > 0:
            # wrap the advanced bit position at the finite table period.
            bitpos[n] = (bitpos[n] + bit_count) % period
        else:
            # without a table the unwrapped position records progress through the transmitted bit stream.
            bitpos[n] += bit_count


# Batched `physics_transmit_pattern_for_world` ((B, N) arrays, key (B,) uint64).
# axes - B = simulated worlds, N = rings or lanes, W = packed words.
@njit(cache=True)
def physics_transmit_patterns(
    k: int,  # k = k (ticks) - index of the transmitted bit interval - type int scalar
    mode: int,  # mode = mode (1) - deterministic, binomial or PRBS pattern selector - type int scalar
    bpt_i: int,  # bpt_i = b_i (bits/tick) - integer bits per interval or minus one for fractional timing - type int scalar
    bpt_f: float,  # bpt_f = b_f (bits/tick) - exact bit rate times tick duration - type float scalar
    density: NDArray[np.float64],  # density = rho (1) - requested fraction of level-one bits - type float64 ndarray, shape (B,N)
    traffic_on: NDArray[np.bool_],  # traffic_on = enabled (1) - lane enable mask - type bool ndarray, shape (B,N)
    words: NDArray[np.int64],  # words = w (bits) - sequence packed into 32-bit groups - type int64 ndarray, shape (W,)
    pre: NDArray[np.int64],  # pre = n_pre (bits) - ones before each word including the terminal total - type int64 ndarray, shape (W+1,)
    period: int,  # period = P (bits) - period of the packed sequence, zero when absent - type int scalar
    key: NDArray[np.uint64],  # key = key (1) - counter random stream key - type uint64 ndarray, shape (B,)
    bitpos: NDArray[np.int64],  # bitpos = j (bits) - current sequence position per lane - type int64 ndarray, shape (B,N)
    out_n1: NDArray[np.int64],  # out_n1 = n_1 (bits) - number of ones written per lane - type int64 ndarray, shape (B,N)
    out_nb: NDArray[np.int64],  # out_nb = n_bits (bits) - total transmitted bits written per lane - type int64 ndarray, shape (B,N)
    out_rho: NDArray[np.float64],  # out_rho = rho_eff (1) - ones density presented to the optical model - type float64 ndarray, shape (B,N)
) -> (
    None  # return = None - write bit counts and the realized optical density - type None
):
    # device-specific streams keep one world’s pattern independent of another’s.
    for b in range(density.shape[0]):
        physics_transmit_pattern_for_world(k, mode, bpt_i, bpt_f, density[b], traffic_on[b], words, pre, period, key[b], bitpos[b],
                         out_n1[b], out_nb[b], out_rho[b])
