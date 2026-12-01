# `helper_prbs_bits` and `helper_markov_bits` generate cyclic patterns.
# PRBS uses the same recurrence as the control data path.
# Markov patterns set
# P(1->0) = td/(2 p1) and P(0->1) = td/(2 (1 - p1)), so transition density
# must satisfy td <= 2 min(p1, 1 - p1).
# statistics include the cyclic boundary.
from __future__ import annotations

import numpy as np
from numba import njit
from numpy.typing import ArrayLike

__all__ = [
    "PRBS_TAPS", "helper_prbs_bits", "helper_markov_bits", "helper_pattern_densities",
]

# ITU-T O.150 PRBS polynomials x^k + x^t + 1 - k -> t (the same table as mrm.plant.datapath.PRBS_TAPS)
PRBS_TAPS = {7: 6, 9: 5, 15: 14, 23: 18, 31: 28}


# patterns
# pRBS-`order` bits (uint8) — a_m = a_{m-t} XOR a_{m-k} from the all-ones seed (ITU-T O.150 taps).
# n_bits defaults to one period 2^k - 1 (allowed for k <= 23).
# PRBS31 needs an explicit n_bits (a segment).
def helper_prbs_bits(
    order: int,  # order = k (1) - PRBS polynomial order, a key of PRBS_TAPS - type int scalar
    n_bits: int | None = None,  # n_bits = n (1) - pattern length, or None for one period 2^k - 1 - type int scalar or None
) -> np.ndarray:  # return = a_m (1) - PRBS bits from the all-ones seed - type uint8 array of length n_bits
    # only the orders in PRBS_TAPS have known taps.
    if order not in PRBS_TAPS:
        raise ValueError(f"unknown PRBS order {order}; known {sorted(PRBS_TAPS)}")
    # one period of the sequence is 2^k - 1 bits.
    period = (1 << order) - 1
    # without a length, generate one period.
    if n_bits is None:
        # a full period is allowed only for k <= 23, so PRBS31 needs an explicit segment.
        if order > 23:
            raise ValueError("give n_bits for PRBS31 (period 2^31 - 1 bits)")
        n_bits = period
    # a pattern needs at least one bit.
    if n_bits < 1:
        raise ValueError("n_bits must be >= 1")
    # generate the bits with this order's tap.
    return _helper_prbs_recurrence(order, PRBS_TAPS[order], int(n_bits))


# (mark density, cyclic transition density) of a bit pattern.
def helper_pattern_densities(
    bits: ArrayLike,  # bits = b_k (1) - cyclic bit pattern of zeros and ones - type ArrayLike of length n_bits
) -> tuple[
    float,  # return[0] = p1 (1) - mark density, the fraction of ones - type float scalar
    float,  # return[1] = td (1) - fraction of bits that differ from their cyclic predecessor - type float scalar
]:
    pattern = np.asarray(bits, dtype=np.int64)
    # an empty pattern has no densities.
    if pattern.size == 0:
        raise ValueError("empty pattern")
    # the roll compares bit 0 with the last bit, so transitions include the cyclic boundary.
    return (
        float(pattern.mean()),
        float(np.mean(pattern != np.roll(pattern, 1))),
    )


# select a finite Markov pattern close to requested mark and transition densities.
# try `n_tries` seeds in order and minimize the sum of absolute density errors.
# measure transitions cyclically.
# finite-pattern statistics can differ from the request.
# require positive transition density and both bit levels.
def helper_markov_bits(
    n_bits: int,  # n_bits = n (1) - pattern length - type int scalar
    mark_density: float,  # mark_density = p1 (1) - requested fraction of ones - type float scalar
    transition_density: float,  # transition_density = td (1) - requested cyclic transition density - type float scalar
    seed: int = 0,  # seed = seed (1) - first random generator seed tried - type int scalar
    n_tries: int = 64,  # n_tries = n_tries (1) - number of consecutive seeds tried - type int scalar
) -> np.ndarray:  # return = b_k (1) - pattern with the smallest density error - type uint8 array of length n_bits
    p1 = float(mark_density)
    td = float(transition_density)
    # both bit levels must occur.
    if not 0.0 < p1 < 1.0:
        raise ValueError("mark_density must be in (0, 1)")
    # transition density must be positive and obey td <= 2 min(p1, 1 - p1).
    if not 0.0 < td <= 2.0 * min(p1, 1.0 - p1) + 1e-12:
        raise ValueError("transition_density must be in (0, 2 min(p1, 1 - p1)] (a cyclic pattern without "
                         "transitions is constant, so its mark density is 0 or 1)")
    # Markov patterns set P(1->0) = td/(2 p1) and P(0->1) = td/(2 (1 - p1)).
    p10 = td / (2.0 * p1)              # P(1 -> 0)
    p01 = td / (2.0 * (1.0 - p1))      # P(0 -> 1)
    best, best_err = None, np.inf
    # try n_tries seeds in order and keep the pattern with the smallest density error.
    for trial_seed in range(int(seed), int(seed) + int(n_tries)):
        uniforms = np.random.default_rng(trial_seed).random(int(n_bits))
        pattern = _helper_markov_chain_bits(uniforms, p1, p10, p01)
        actual_marks, actual_transitions = helper_pattern_densities(pattern)
        # the error is the sum of absolute mark and transition density errors.
        error = abs(actual_marks - p1) + abs(actual_transitions - td)
        # a strictly smaller error replaces the best pattern.
        if error < best_err:
            best, best_err = pattern, error
    return best


# n PRBS bits of the polynomial x^k + x^t + 1 from the all-ones seed.
@njit(cache=True)
def _helper_prbs_recurrence(
    k: int,  # k = k (1) - polynomial order and seed length - type int scalar
    t: int,  # t = t (1) - feedback tap - type int scalar
    n: int,  # n = n (1) - number of returned bits - type int scalar
) -> np.ndarray:  # return = a_m (1) - first n bits of the sequence - type uint8 array of length n
    # a holds the seed and the generated bits.
    a = np.empty(n + k, np.uint8)
    # the seed is all ones.
    for i in range(k):
        a[i] = 1
    # each new bit follows the recurrence of the polynomial.
    for m in range(k, n + k):
        a[m] = a[m - t] ^ a[m - k]  # a_m = a_{m-t} XOR a_{m-k}
    # the pattern is the first n bits, beginning with the seed.
    return a[:n].copy()


# two-state Markov chain driven by the uniforms u — start 1 with probability p1, then flip 1 -> 0 with p10 and 0 -> 1 with p01.
@njit(cache=True)
def _helper_markov_chain_bits(
    u: np.ndarray,  # u = u_i (1) - uniform random numbers in [0, 1), one per bit - type float array of length n
    p1: float,  # p1 = p1 (1) - probability that the first bit is one - type float scalar
    p10: float,  # p10 = P(1->0) (1) - probability that a one is followed by a zero - type float scalar
    p01: float,  # p01 = P(0->1) (1) - probability that a zero is followed by a one - type float scalar
) -> np.ndarray:  # return = b_i (1) - Markov bit pattern - type uint8 array of length n
    n = u.shape[0]
    b = np.empty(n, np.uint8)
    # start in state 1 with probability p1.
    b[0] = 1 if u[0] < p1 else 0
    # each uniform decides whether the chain leaves its previous state.
    for i in range(1, n):
        # the previous bit selects which flip probability applies.
        if b[i - 1]:
            # a one flips to zero when u_i < p10.
            b[i] = 0 if u[i] < p10 else 1
        else:
            # a zero flips to one when u_i < p01.
            b[i] = 1 if u[i] < p01 else 0
    return b
