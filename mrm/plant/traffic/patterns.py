# Build repeatable bit sequences and count marks over an interval.
from __future__ import annotations

from typing import Any
from numpy.typing import NDArray
from numba import njit
import numpy as np
from mrm.plant.traffic.constants import (
    PATTERN_BINOMIAL, PATTERN_NAMES, PATTERN_OFF, PATTERN_PRBS, PRBS_TABLE_MAX_K, PRBS_TAPS,
)


# use a preset setting only when every supplied value is finite.
# the DatapathParams field as an array, or None when it is absent or not finite everywhere.
def helper_finite_datapath_setting(
    d: Any,  # d = datapath (mixed units) - realized receiver and traffic settings - type Any
    name: str,  # name = name (1) - pattern mode or parameter identifier - type str scalar
) -> (
    np.ndarray | None  # return = setting (field units) - finite configured field with its original shape or None - type np.ndarray | None
):
    v = getattr(d, name, None)
    # an absent optional parameter leaves the hardware default in effect.
    if v is None:
        return None
    v = np.asarray(v, dtype=float)
    # a nonfinite entry marks this parameter as unspecified for the shared builder.
    return v if np.all(np.isfinite(v)) else None


# (mode, k) for a fidelity.pattern_noise name - off -> (PATTERN_OFF, 0), binomial -> (PATTERN_BINOMIAL, 0), prbs<k> -> (PATTERN_PRBS, k).
def helper_pattern_mode_and_order(
    name: str,  # name = name (1) - pattern mode or parameter identifier - type str scalar
) -> tuple[
    int,  # return[0] = mode (1) - deterministic, binomial or PRBS pattern selector - type int scalar
    int,  # return[1] = k (1) - PRBS order or zero for other modes - type int scalar
]:
    # disabling pattern noise leaves the configured density deterministic.
    if name == "off":
        return (
            PATTERN_OFF,
            0,
        )
    # binomial counts need a probability and no shift-register order.
    if name == "binomial":
        return (
            PATTERN_BINOMIAL,
            0,
        )
    # the suffix selects the feedback polynomial and its period.
    if name.startswith("prbs"):
        k = int(name[4:])
        # every supported sequence needs a known feedback tap.
        if k not in PRBS_TAPS:
            raise ValueError(f"unknown PRBS order {k}; known {sorted(PRBS_TAPS)}")
        # keep the requested order so long sequences can select the counting approximation.
        return (
            PATTERN_PRBS,
            k,
        )
    raise ValueError(f"unknown pattern_noise {name!r}; known {PATTERN_NAMES}")


# PRBS tables
# one period (2^k - 1 bits, uint8) of the PRBS a_m = a_{m-t} XOR a_{m-k} from the all-ones seed.
# axes - P = bits per sequence period.
@njit(cache=True)
def assembly_prbs_cycle(
    k: int,  # k = k (1) - order of the PRBS feedback polynomial - type int scalar
    t: int,  # t = t (1) - feedback tap of the PRBS polynomial - type int scalar
) -> (
    NDArray[np.uint8]  # return = b (bits) - one period of serial data bits - type uint8 ndarray, shape (P,)
):
    # a maximal register visits every nonzero k-bit state once per period.
    n = (1 << k) - 1
    a = np.empty(n + k, np.uint8)
    # seed all stages high to avoid the absorbing all-zero register state.
    for i in range(k):
        a[i] = 1
    for m in range(k, n + k):
        # XOR the two polynomial taps to generate the next bit of the cycle.
        a[m] = a[m - t] ^ a[m - k]
    return a[:n].copy()


# Number of set bits of a non-negative int64 below 2^32 (SWAR).
@njit(cache=True)
def helper_count_set_bits(
    x: int,  # x = x (1) - nonnegative integer whose low 32 bits are counted - type int scalar
) -> (
    int  # return = n_1 (bits) - number of ones in the selected bits - type int scalar
):
    # count set bits in pairs, then nibbles and bytes before summing the byte counts.
    x = x - ((x >> 1) & 0x55555555)
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F
    return ((x * 0x01010101) & 0xFFFFFFFF) >> 24


# pack a 0/1 sequence into int64 words of 32 bits (bit i -> bit i & 31 of word i >> 5) and their prefix ones
# counts (pre[w] = ones in words[:w]).
# axes - P = bits per sequence period, W = packed words.
@njit(cache=True)
def packing_prbs_words_and_prefix_counts(
    bits: NDArray[np.uint8],  # bits = b (bits) - one period of serial data bits - type uint8 ndarray, shape (P,)
) -> tuple[
    NDArray[np.int64],  # return[0] = w (bits) - sequence packed into 32-bit groups - type int64 ndarray, shape (W,)
    NDArray[np.int64],  # return[1] = n_pre (bits) - ones before each word including the terminal total - type int64 ndarray, shape (W+1,)
]:
    n_bits = bits.shape[0]
    # round up to include the final partially occupied 32-bit word.
    n_words = (n_bits + 31) // 32
    words = np.zeros(n_words, np.int64)
    prefix_counts = np.zeros(n_words + 1, np.int64)
    # preserve sequence order in increasing bit positions within each word.
    for i in range(n_bits):
        if bits[i]:
            # set only the bit corresponding to a transmitted one.
            words[i >> 5] |= np.int64(1) << (i & 31)
    for w in range(n_words):
        # prefix totals let a later query count whole words by subtraction.
        prefix_counts[w + 1] = prefix_counts[w] + helper_count_set_bits(words[w])
    # return the packed sequence and its cumulative word counts together.
    return (
        words,
        prefix_counts,
    )


_PRBS_TABLES: dict[int, tuple[np.ndarray, np.ndarray, int]] = {}   # k -> (words, prefix, period), per process


# (words, prefix, period) of PRBS-k (k <= PRBS_TABLE_MAX_K) - bit i of the sequence is bit (i & 31) of words[i >> 5] (32 bits per int64 word), prefix[w] = ones in words[:w].
# cached per process.
# axes - W = packed words.
def cache_prbs_count_table(
    k: int,  # k = k (1) - order of the PRBS feedback polynomial - type int scalar
) -> tuple[
    NDArray[np.int64],  # return[0] = w (bits) - sequence packed into 32-bit groups - type int64 ndarray, shape (W,)
    NDArray[np.int64],  # return[1] = n_pre (bits) - ones before each word including the terminal total - type int64 ndarray, shape (W+1,)
    int,  # return[2] = P (bits) - period of the packed sequence, zero when absent - type int scalar
]:
    # generation requires a feedback polynomial for this order.
    if k not in PRBS_TAPS:
        raise ValueError(f"unknown PRBS order {k}")
    # a full table above the supported order exceeds the intended storage budget.
    if k > PRBS_TABLE_MAX_K:
        raise ValueError(f"PRBS{k} is not tabulated (period 2^{k} - 1 bits); it falls back to the binomial model")
    # generate each polynomial’s deterministic cycle only on the first request.
    if k not in _PRBS_TABLES:
        words, pre = packing_prbs_words_and_prefix_counts(assembly_prbs_cycle(k, PRBS_TAPS[k]))
        # keep the period in bits because the last packed word may contain padding.
        _PRBS_TABLES[k] = (words, pre, (1 << k) - 1)
    return _PRBS_TABLES[k]


# Ones among the first x bits (0 <= x <= period) of the tabulated sequence.
# axes - W = packed words.
@njit(cache=True)
def helper_count_prbs_prefix_ones(
    words: NDArray[np.int64],  # words = w (bits) - sequence packed into 32-bit groups - type int64 ndarray, shape (W,)
    pre: NDArray[np.int64],  # pre = n_pre (bits) - ones before each word including the terminal total - type int64 ndarray, shape (W+1,)
    x: int,  # x = x (bits) - length of the prefix counted from the sequence origin - type int scalar
) -> (
    int  # return = n_1 (bits) - number of ones in the selected bits - type int scalar
):
    # dividing by 32 gives the last full word and the low bits give the partial width.
    word_index = x >> 5
    remaining_bits = x & 31
    # a word boundary needs only its cumulative total and may be the end of the table.
    if remaining_bits == 0:
        return pre[word_index]
    # mask the partial word before adding its set bits to the full-word total.
    return pre[word_index] + helper_count_set_bits(words[word_index] & ((np.int64(1) << remaining_bits) - 1))


# count ones in nbits consecutive bits of a periodic PRBS sequence.
# start is a non-negative sequence position.
# use complete-period counts plus at most one wrapped remainder.
# return int64 zero for a non-positive window length.
# axes - W = packed words.
@njit(cache=True)
def helper_count_prbs_window_ones(
    words: NDArray[np.int64],  # words = w (bits) - sequence packed into 32-bit groups - type int64 ndarray, shape (W,)
    pre: NDArray[np.int64],  # pre = n_pre (bits) - ones before each word including the terminal total - type int64 ndarray, shape (W+1,)
    period: int,  # period = P (bits) - period of the packed sequence, zero when absent - type int scalar
    start: int,  # start = j_0 (bits) - first bit position of the requested window - type int scalar
    nbits: int,  # nbits = n_bits (bits) - number of transmitted bits - type int scalar
) -> (
    int  # return = n_1 (bits) - number of ones in the selected bits - type int scalar
):
    # an empty window contains no ones for any starting phase.
    if nbits <= 0:
        return np.int64(0)
    # every complete cycle has the same number of ones regardless of starting phase.
    total_ones = pre[pre.shape[0] - 1]
    full_periods = nbits // period
    remaining_bits = nbits - full_periods * period
    start_in_period = start % period
    end_in_period = start_in_period + remaining_bits
    # count full cycles first so only one partial period remains.
    ones_count = full_periods * total_ones
    if end_in_period <= period:
        # subtract the two prefix counts when both endpoints are in the same period.
        ones_count += helper_count_prbs_prefix_ones(words, pre, end_in_period) - helper_count_prbs_prefix_ones(words, pre, start_in_period)
    else:
        # a wrapped remainder contains the end of one period and the beginning of the next.
        ones_count += (total_ones - helper_count_prbs_prefix_ones(words, pre, start_in_period)) + helper_count_prbs_prefix_ones(words, pre,
            end_in_period - period)
    return ones_count
