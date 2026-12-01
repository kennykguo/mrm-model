# generate transmitted-bit counts, monitor bit statistics, and receiver error counts.
# DatapathHw holds line rate, pattern mode, receiver sensitivity, and counting intervals.
# DatapathBank.pattern runs before the optics and supplies the realized ones density.
# errors runs after optics and accumulates expected errors.
# bitstat samples a short monitor window at a controller edge.
# release returns channel values and new flags.
# tx.ones_count and tx.bits count transmitted data since the last release.
# datapath.bitstat_above counts samples above a monitor threshold.
# rx.error_count is a delayed Poisson draw from accumulated BER*bits.
# these are three different measurements with different windows and noise models.
# pattern_tick_row uses the chosen ones density with an ideal, binomial, or tabulated PRBS pattern.
# bitstat_window_row uses the scenario density, not one tick's realized density, to select its PRBS window.
# ber_from_oma maps received optical modulation amplitude to BER using a Gaussian receiver model.
# plant tick k covers [k, k+1).
# bits in that interval equal floor((k+1)*bitrate*dt) - floor(k*bitrate*dt).
# an error-count period ending at k+1 queues its count for k+1+latency.
# release occurs before the controller.
# PATTERN-stream draws set ones counts and PRBS start phases.
# DATAPATH-stream draws set bit statistics and error counts.
# counter keys include noise seed, lane, event tick, and slot, preserving repeatability.
# units are W for optical power, s for time, and int64 for bit counts.
# B denotes worlds and N lanes.
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from mrm.params.realize import PlantParams
from mrm.plant.sensing import MonitorBank

from numpy.typing import ArrayLike, DTypeLike, NDArray
import numpy as np
from numba import njit
from scipy.special import erfcinv

from mrm.core import rng
from mrm.core.timing import fifo_capacity, fifo_pop_ready, fifo_push, seconds_to_ticks

__all__ = [
    "PATTERN_OFF", "PATTERN_BINOMIAL", "PATTERN_PRBS", "PATTERN_NAMES", "PRBS_TAPS", "PRBS_TABLE_MAX_K",
    "BER_REF_G26", "G26_RX_SENS_OMA_DBM", "G26_RX_SENS_OMA_DBM_REREAD", "G26_LINK_LOSS_DB",
    "ERROR_COUNT_PERIOD_S_G26", "BITSTAT_WINDOW_BITS_DEFAULT",
    "prbs_bits", "prbs_table", "popcount32", "prbs_ones_before", "prbs_window_ones",
    "q_from_ber", "ber_from_oma", "p_above", "pattern_tick_row", "pattern_tick", "errors_tick_row",
    "errors_tick_ber_row", "errors_tick",
    "errors_release_row", "errors_release", "bitstat_window_row", "bitstat_window",
    "DatapathHw", "DatapathBank", "pattern_mode_from_name", "SLOT_PRBS_PHASE",
]

# pattern modes of fidelity.pattern_noise (see the module comments)
PATTERN_OFF = 0        # n1 = round(rho n) - the optics sees the scenario density exactly
PATTERN_BINOMIAL = 1   # n1 ~ Binomial(n, rho) per tick
PATTERN_PRBS = 2       # the exact PRBS-k ones count (tabulated k), else binomial
# schema enum order of fidelity.pattern_noise (= mrm.params.realize FidelityFlags.pattern_noise index)
PATTERN_NAMES = ("off", "binomial", "prbs7", "prbs9", "prbs15", "prbs23", "prbs31")
# ITU-T O.150 PRBS polynomials x^k + x^t + 1 (printed in the standard) - k -> t
PRBS_TAPS = {7: 6, 9: 5, 15: 14, 23: 18, 31: 28}
PRBS_TABLE_MAX_K = 23        # design choice - 2^23 bits = 1 MB packed - prbs31 would need 256 MB

BER_REF_G26 = 1e-9           # printed, G26 sensitivity curves are read at BER 1e-9 (LM26-P Fig. 2(b))
G26_RX_SENS_OMA_DBM = {"best": -14.0, "worst": -12.8}          # read-off, textbook REF.rxSensG26DbmOma
G26_RX_SENS_OMA_DBM_REREAD = {"best": -14.7, "worst": -12.5}   # read-off, re-read in docs/research/01 (+-0.3 dB)
G26_LINK_LOSS_DB = 3.0       # printed, LM26-P section 3.1 - ~3 dB chip-to-chip (6 connectors, 1 km SMF28)
ERROR_COUNT_PERIOD_S_G26 = 2.0  # printed, G26 BER sampled every 2 s (LM26-P Fig. 3(b))
BITSTAT_WINDOW_BITS_DEFAULT = 64  # assumed - inside the 16-128 bits of Sun et al.

# counter-RNG slots
_SLOT_PATTERN = 0       # Stream.PATTERN - the ones count of a tick
SLOT_PRBS_PHASE = 1     # Stream.PATTERN, tick 0 - the PRBS start phase of a lane (public - Plant._reset draws it too)
_SLOT_BS_N1 = 1         # Stream.DATAPATH - the ones in a bit-statistics window (when not exact)
_SLOT_BS_A1 = 2         # Stream.DATAPATH - '1' bits read above the threshold
_SLOT_BS_A0 = 3         # Stream.DATAPATH - '0' bits read above the threshold
_SLOT_ERR = 4           # Stream.DATAPATH - the Poisson error count of a counting period
_SQRT2 = math.sqrt(2.0)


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

pattern_mode_from_name = helper_pattern_mode_and_order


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

prbs_bits = assembly_prbs_cycle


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

popcount32 = helper_count_set_bits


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

_pack_bits32 = packing_prbs_words_and_prefix_counts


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

prbs_table = cache_prbs_count_table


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

prbs_ones_before = helper_count_prbs_prefix_ones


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

prbs_window_ones = helper_count_prbs_window_ones


# BER, sampler
# return the Gaussian Q value for a target BER strictly between zero and 0.5.
# Q = sqrt(2)*erfcinv(2*ber).
# Q at BER 1e-9 is about 5.998.
# receiver assumptions Units - W, s, bits (int64 counts).
# Gaussian, thermal-noise-limited receiver - Q is linear in OMA -
# BER = 0.5*erfc(Q/sqrt(2)), with Q=Q_ref*OMA_rx/OMA_sens.
# Q_ref = sqrt(2)*erfcinv(2*BER_ref), and OMA_rx=OMA_tx*10^(-link_loss/10).
# OMA_sens (W) is receiver sensitivity at BER_ref, and link_loss uses dB.
# the G26 read-off at BER_ref=1e-9 spans -14.0 to -12.8 dBm OMA across lanes.
# the textbook stores these values in REF.rxSensG26DbmOma.
# a re-read gives -14.7 to -12.5 dBm OMA - see docs/research/01_lightmatter_public.md.
# the sensitivity was measured at 56 Gb/s PRBS9 (docs/research/01) - using it at 50 Gb/s is slightly pessimistic.
def physics_gaussian_margin_from_ber(
    ber: float,  # ber = BER (1) - bit error probability - type float scalar
) -> (
    float  # return = Q (1) - Gaussian receiver decision margin - type float scalar
):

    # a finite positive Gaussian decision margin requires an error probability between zero and one half.
    if not 0.0 < ber < 0.5:
        raise ValueError("ber must be in (0, 0.5)")
    # invert the Gaussian tail probability to obtain the required decision margin.
    return float(math.sqrt(2.0) * erfcinv(2.0 * ber))

q_from_ber = physics_gaussian_margin_from_ber


# return lane BER from received OMA in W and a Gaussian receiver model.
# Q = q_ref*oma_rx_w/oma_sens_w.
# BER = 0.5*erfc(Q/sqrt(2)), bounded below by ber_floor.
# non-positive OMA or sensitivity gives 0.5.
# the model assumes thermal-noise-limited reception.
@njit(cache=True, _nrt=False)
def physics_receiver_bit_error_probability(
    oma_rx_w: float,  # oma_rx_w = OMA_rx (W) - received optical modulation amplitude - type float scalar
    oma_sens_w: float,  # oma_sens_w = OMA_sens (W) - receiver sensitivity at the reference error probability - type float scalar
    q_ref: float,  # q_ref = Q_ref (1) - Gaussian decision margin at reference sensitivity - type float scalar
    ber_floor: float,  # ber_floor = BER_min (1) - minimum modeled receiver error probability - type float scalar
) -> (
    float  # return = BER (1) - bit error probability - type float scalar
):
    # an unusable signal or sensitivity gives the random-guess error probability.
    if not (oma_rx_w > 0.0) or not (oma_sens_w > 0.0):
        return 0.5
    # scale the reference decision margin by received modulation amplitude relative to sensitivity.
    # q is the receiver decision margin measured in standard deviations.
    q = q_ref * oma_rx_w / oma_sens_w
    # ber is the one-sided Gaussian tail beyond q standard deviations.
    ber = 0.5 * math.erfc(q / _SQRT2)
    # the empirical error floor bounds how much improvement extra optical power can predict.
    return ber if ber > ber_floor else ber_floor

ber_from_oma = physics_receiver_bit_error_probability


# return the probability that a rounded monitor code is greater than thr.
# mu and sig are the unrounded level's mean and RMS noise in codes.
# the decision edge is thr + 0.5.
# with zero noise, compare the mean directly with that edge.
@njit(cache=True, _nrt=False)
def physics_monitor_threshold_probability(
    mu: float,  # mu = mu (codes) - mean unrounded monitor reading - type float scalar
    sig: float,  # sig = sigma (codes) - RMS noise of the unrounded monitor reading - type float scalar
    thr: float,  # thr = c_thr (codes) - threshold applied to rounded monitor codes - type float scalar
) -> (
    float  # return = p_above (1) - probability of a rounded code exceeding the threshold - type float scalar
):
    # rounding shifts the boundary for a strictly greater integer code by half a code.
    edge = thr + 0.5
    # a noisy reading crosses the boundary with a Gaussian upper-tail probability.
    if sig > 0.0:
        # normalize the threshold distance by the RMS noise before evaluating the tail.
        return 0.5 * math.erfc((edge - mu) / (sig * _SQRT2))
    # without noise the outcome depends only on which side of the rounding edge the mean occupies.
    return 1.0 if mu >= edge else 0.0

p_above = physics_monitor_threshold_probability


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

_bits_in_tick = helper_bits_transmitted_this_tick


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
    return rng.binomial(key, ring, tick, slot, n, rho)

_ones_in_bits = physics_transmitted_ones_in_window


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

pattern_tick_row = physics_transmit_pattern_for_world


# Batched `pattern_tick_row` ((B, N) arrays, key (B,) uint64).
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

pattern_tick = physics_transmit_patterns


# Accumulate the expected errors of interval [k, k+1) and close a counting period at instant k + 1.
# lam (N,) += BER(OMA_tx * link_t) * nbits (the expected errors so far).
# when (k + 1) % period == 0 the count
# Poisson(lam) (keyed by tick k + 1) is queued for release at k + 1 + lat and lam restarts at 0.
# oma_tx_w (N,) W at the transmitter bus output - oma_sens_w (N,) per-lane sensitivity (W OMA at BER_ref) - link_t linear transmission TX bus -> RX PD.
# period 0 disables the counter.
# out_new (N,) True when a count was queued.
# axes - D = queue slots, N = rings or lanes.
@njit(cache=True)
def physics_accumulate_lane_errors_for_world(
    k: int,  # k = k (ticks) - index of the transmitted bit interval - type int scalar
    oma_tx_w: NDArray[np.float64],  # oma_tx_w = OMA_tx (W) - optical modulation amplitude at the transmitter - type float64 ndarray, shape (N,)
    nbits: NDArray[np.int64],  # nbits = n_bits (bits) - transmitted bits in this tick - type int64 ndarray, shape (N,)
    link_t: float,  # link_t = T_link (1) - power transmission through the link - type float scalar
    oma_sens_w: NDArray[np.float64],  # oma_sens_w = OMA_sens (W) - receiver sensitivity at the reference error probability - type float64 ndarray, shape (N,)
    q_ref: float,  # q_ref = Q_ref (1) - Gaussian decision margin at reference sensitivity - type float scalar
    ber_floor: float,  # ber_floor = BER_min (1) - minimum modeled receiver error probability - type float scalar
    period: int,  # period = T_err (ticks) - error-count integration period, zero disables delivery - type int scalar
    lat: int,  # lat = d (ticks) - error-count reporting delay - type int scalar
    key: np.uint64,  # key = key (1) - counter random stream key - type uint64 scalar
    lam: NDArray[np.float64],  # lam = Lambda (errors) - accumulated Poisson mean for the unfinished window - type float64 ndarray, shape (N,)
    fv: NDArray[np.int64],  # fv = q_val (errors) - queued error-count measurements - type int64 ndarray, shape (N,D)
    fr: NDArray[np.int64],  # fr = q_tick (ticks) - release tick of each queued error count - type int64 ndarray, shape (N,D)
    fm: NDArray[np.int64],  # fm = q_state (1) - queue head and occupied slot count per lane - type int64 ndarray, shape (N,2)
    out_new: NDArray[np.bool_],  # out_new = closed (1) - whether this tick queued a new error count - type bool ndarray, shape (N,)
) -> (
    None  # return = None - accumulate expected errors and queue completed windows - type None
):
    # each lane accumulates its own expected receiver errors within the counting window.
    for n in range(oma_tx_w.shape[0]):
        out_new[n] = False
        if nbits[n] > 0:
            # transmitted bits times their error probability add to the Poisson mean.
            lam[n] += physics_receiver_bit_error_probability(oma_tx_w[n] * link_t, oma_sens_w[n], q_ref, ber_floor) * nbits[n]
        io_queue_completed_error_count(k, n, period, lat, key, lam, fv, fr, fm, out_new)

errors_tick_row = physics_accumulate_lane_errors_for_world


# draw and queue one lane's error count when its counting period ends.
# lam[n] is the accumulated expected number of errors.
# draw Poisson(lam[n]) at tick k+1, queue it for k+1+lat, then reset the accumulator.
# period <= 0 produces no delivery.
# axes - D = queue slots, N = rings or lanes.
@njit(cache=True, _nrt=False)
def io_queue_completed_error_count(
    k: int,  # k = k (ticks) - index of the transmitted bit interval - type int scalar
    n: int,  # n = k_lane (1) - lane whose counting window may close - type int scalar
    period: int,  # period = T_err (ticks) - error-count integration period, zero disables delivery - type int scalar
    lat: int,  # lat = d (ticks) - error-count reporting delay - type int scalar
    key: np.uint64,  # key = key (1) - counter random stream key - type uint64 scalar
    lam: NDArray[np.float64],  # lam = Lambda (errors) - accumulated Poisson mean for the unfinished window - type float64 ndarray, shape (N,)
    fv: NDArray[np.int64],  # fv = q_val (errors) - queued error-count measurements - type int64 ndarray, shape (N,D)
    fr: NDArray[np.int64],  # fr = q_tick (ticks) - release tick of each queued error count - type int64 ndarray, shape (N,D)
    fm: NDArray[np.int64],  # fm = q_state (1) - queue head and occupied slot count per lane - type int64 ndarray, shape (N,2)
    out_new: NDArray[np.bool_],  # out_new = closed (1) - whether this tick queued a new error count - type bool ndarray, shape (N,)
) -> (
    None  # return = None - queue a Poisson draw when the integration window closes - type None
):
    if period > 0 and (k + 1) % period == 0:
        # sample the accumulated count at the period boundary and schedule its delayed delivery.
        cnt = rng.poisson(key, n, k + 1, _SLOT_ERR, lam[n])
        lam[n] = 0.0
        fifo_push(fv, fr, fm, n, cnt, k + 1 + lat)
        out_new[n] = True

_errors_close = io_queue_completed_error_count


# `errors_tick_row` with the BER of each lane given (ber (N,) = ber_from_oma(oma_tx_w * link_t, oma_sens_w, q_ref, ber_floor), computed once by the caller for the error counter and the Truth BER).
# axes - D = queue slots, N = rings or lanes.
@njit(cache=True, _nrt=False, inline="always")
def physics_accumulate_errors_from_ber_for_world(
    k: int,  # k = k (ticks) - index of the transmitted bit interval - type int scalar
    ber: NDArray[np.float64],  # ber = BER (1) - bit error probability - type float64 ndarray, shape (N,)
    nbits: NDArray[np.int64],  # nbits = n_bits (bits) - transmitted bits in this tick - type int64 ndarray, shape (N,)
    period: int,  # period = T_err (ticks) - error-count integration period, zero disables delivery - type int scalar
    lat: int,  # lat = d (ticks) - error-count reporting delay - type int scalar
    key: np.uint64,  # key = key (1) - counter random stream key - type uint64 scalar
    lam: NDArray[np.float64],  # lam = Lambda (errors) - accumulated Poisson mean for the unfinished window - type float64 ndarray, shape (N,)
    fv: NDArray[np.int64],  # fv = q_val (errors) - queued error-count measurements - type int64 ndarray, shape (N,D)
    fr: NDArray[np.int64],  # fr = q_tick (ticks) - release tick of each queued error count - type int64 ndarray, shape (N,D)
    fm: NDArray[np.int64],  # fm = q_state (1) - queue head and occupied slot count per lane - type int64 ndarray, shape (N,2)
    out_new: NDArray[np.bool_],  # out_new = closed (1) - whether this tick queued a new error count - type bool ndarray, shape (N,)
) -> (
    None  # return = None - accumulate expected errors and queue completed windows - type None
):
    # whether instant k + 1 closes a counting period is the same for every lane, so it is tested once per tick (this saves ~0.2 us per tick)
    close = period > 0 and (k + 1) % period == 0
    # reuse the lane BER already evaluated for the physical trace.
    for n in range(ber.shape[0]):
        out_new[n] = False
        if nbits[n] > 0:
            # inactive lanes contribute no additional expected errors during this tick.
            lam[n] += ber[n] * nbits[n]
        # only a closed window can generate a new counter measurement.
        if close:
            io_queue_completed_error_count(k, n, period, lat, key, lam, fv, fr, fm, out_new)

errors_tick_ber_row = physics_accumulate_errors_from_ber_for_world


# Batched `errors_tick_row` (link_t, lat, key (B,)).
# axes - B = simulated worlds, D = queue slots, N = rings or lanes.
@njit(cache=True)
def physics_accumulate_lane_errors(
    k: int,  # k = k (ticks) - index of the transmitted bit interval - type int scalar
    oma_tx_w: NDArray[np.float64],  # oma_tx_w = OMA_tx (W) - optical modulation amplitude at the transmitter - type float64 ndarray, shape (B,N)
    nbits: NDArray[np.int64],  # nbits = n_bits (bits) - transmitted bits in this tick - type int64 ndarray, shape (B,N)
    link_t: NDArray[np.float64],  # link_t = T_link (1) - power transmission through the link - type float64 ndarray, shape (B,)
    oma_sens_w: NDArray[np.float64],  # oma_sens_w = OMA_sens (W) - receiver sensitivity at the reference error probability - type float64 ndarray, shape (B,N)
    q_ref: float,  # q_ref = Q_ref (1) - Gaussian decision margin at reference sensitivity - type float scalar
    ber_floor: float,  # ber_floor = BER_min (1) - minimum modeled receiver error probability - type float scalar
    period: int,  # period = T_err (ticks) - error-count integration period, zero disables delivery - type int scalar
    lat: NDArray[np.int64],  # lat = d (ticks) - error-count reporting delay - type int64 ndarray, shape (B,)
    key: NDArray[np.uint64],  # key = key (1) - counter random stream key - type uint64 ndarray, shape (B,)
    lam: NDArray[np.float64],  # lam = Lambda (errors) - accumulated Poisson mean for the unfinished window - type float64 ndarray, shape (B,N)
    fv: NDArray[np.int64],  # fv = q_val (errors) - queued error-count measurements - type int64 ndarray, shape (B,N,D)
    fr: NDArray[np.int64],  # fr = q_tick (ticks) - release tick of each queued error count - type int64 ndarray, shape (B,N,D)
    fm: NDArray[np.int64],  # fm = q_state (1) - queue head and occupied slot count per lane - type int64 ndarray, shape (B,N,2)
    out_new: NDArray[np.bool_],  # out_new = closed (1) - whether this tick queued a new error count - type bool ndarray, shape (B,N)
) -> (
    None  # return = None - accumulate expected errors and queue completed windows - type None
):
    # link losses and readout delays can differ between simulated devices.
    for b in range(oma_tx_w.shape[0]):
        physics_accumulate_lane_errors_for_world(k, oma_tx_w[b], nbits[b], link_t[b], oma_sens_w[b], q_ref, ber_floor, period, lat[b],
                        key[b], lam[b], fv[b], fr[b], fm[b], out_new[b])

errors_tick = physics_accumulate_lane_errors


# release ready error counts at tick now and hold the newest code for each lane.
# latest has N entries.
# out_valid marks delivery during this release, not continued validity of a held count.
# axes - D = queue slots, N = rings or lanes.
@njit(cache=True, _nrt=False)
def io_release_error_counts_for_world(
    now: int,  # now = k (ticks) - measurement or transmission event tick - type int scalar
    fv: NDArray[np.int64],  # fv = q_val (errors) - queued error-count measurements - type int64 ndarray, shape (N,D)
    fr: NDArray[np.int64],  # fr = q_tick (ticks) - release tick of each queued error count - type int64 ndarray, shape (N,D)
    fm: NDArray[np.int64],  # fm = q_state (1) - queue head and occupied slot count per lane - type int64 ndarray, shape (N,2)
    latest: NDArray[np.int64],  # latest = n_err (errors) - last error count delivered per lane - type int64 ndarray, shape (N,)
    out_valid: NDArray[np.bool_],  # out_valid = delivered (1) - whether a count was delivered during this release - type bool ndarray, shape (N,)
) -> (
    None  # return = None - write the latest delivered count and delivery flags - type None
):
    # each lane holds the last counter value actually delivered.
    for n in range(fm.shape[0]):
        out_valid[n] = False
        # drain all ready measurements so the register ends with the newest count.
        while True:
            count_ready, error_count, release_tick = fifo_pop_ready(fv, fr, fm, n, now)
            # future measurements stay queued until their delivery ticks.
            if not count_ready:
                break
            latest[n] = error_count
            out_valid[n] = True

errors_release_row = io_release_error_counts_for_world


# Batched `errors_release_row`.
# axes - B = simulated worlds, D = queue slots, N = rings or lanes.
@njit(cache=True)
def io_release_error_counts(
    now: int,  # now = k (ticks) - measurement or transmission event tick - type int scalar
    fv: NDArray[np.int64],  # fv = q_val (errors) - queued error-count measurements - type int64 ndarray, shape (B,N,D)
    fr: NDArray[np.int64],  # fr = q_tick (ticks) - release tick of each queued error count - type int64 ndarray, shape (B,N,D)
    fm: NDArray[np.int64],  # fm = q_state (1) - queue head and occupied slot count per lane - type int64 ndarray, shape (B,N,2)
    latest: NDArray[np.int64],  # latest = n_err (errors) - last error count delivered per lane - type int64 ndarray, shape (B,N)
    out_valid: NDArray[np.bool_],  # out_valid = delivered (1) - whether a count was delivered during this release - type bool ndarray, shape (B,N)
) -> (
    None  # return = None - write the latest delivered count and delivery flags - type None
):
    # each world releases its own pending counter measurements.
    for b in range(fm.shape[0]):
        io_release_error_counts_for_world(now, fv[b], fr[b], fm[b], latest[b], out_valid[b])

errors_release = io_release_error_counts


# Bit-statistics sampler of one world at controller edge `edge` (the observable of Sun et al.).
# the window holds the last n_win bits - n1 ones (pattern mode as in `pattern_tick_row` - the PRBS window ends at the lane's current bit position), n0 = n_win - n1 zeros.
# density (N,) is the clipped scenario ones density supplied to pattern_tick_row.
# do not use the tick's realized n1/nb or out_rho.
# an m-sequence tick has about 0.5 +/-0.004 ones density.
# that fluctuation would bypass the exact PRBS window and incorrectly draw Binomial(n_win,n1/nb).
# each '1' bit reads above the threshold with p1 = P(N(mu1, sig1^2) >= thr + 0.5), each '0' bit with p0 likewise, so above = Binomial(n1, p1) + Binomial(n0, p0),   E[above | n1] = n1 p1 + n0 p0.
# mu/sig (N,) in monitor codes from mrm.plant.sensing.monitor_level_codes_row - thr (N,) the threshold code.
# outputs (N,) - out_above (datapath.bitstat_above), out_n1 (the window's ones, known to the TX), out_a1, out_a0.
# axes - N = rings or lanes, W = packed words.
@njit(cache=True, _nrt=False)
def physics_monitor_bit_window_for_world(
    edge: int,  # edge = k (ticks) - measurement or transmission event tick - type int scalar
    n_win: int,  # n_win = n_win (bits) - length of the monitor bit-statistics window - type int scalar
    mode: int,  # mode = mode (1) - deterministic, binomial or PRBS pattern selector - type int scalar
    density: NDArray[np.float64],  # density = rho (1) - requested fraction of level-one bits - type float64 ndarray, shape (N,)
    mu1: NDArray[np.float64],  # mu1 = mu (codes) - mean unrounded monitor reading - type float64 ndarray, shape (N,)
    mu0: NDArray[np.float64],  # mu0 = mu (codes) - mean unrounded monitor reading - type float64 ndarray, shape (N,)
    sig1: NDArray[np.float64],  # sig1 = sigma (codes) - RMS noise of the unrounded monitor reading - type float64 ndarray, shape (N,)
    sig0: NDArray[np.float64],  # sig0 = sigma (codes) - RMS noise of the unrounded monitor reading - type float64 ndarray, shape (N,)
    thr: NDArray[np.float64],  # thr = c_thr (codes) - threshold applied to rounded monitor codes - type float64 ndarray, shape (N,)
    words: NDArray[np.int64],  # words = w (bits) - sequence packed into 32-bit groups - type int64 ndarray, shape (W,)
    pre: NDArray[np.int64],  # pre = n_pre (bits) - ones before each word including the terminal total - type int64 ndarray, shape (W+1,)
    period: int,  # period = P (bits) - period of the packed sequence, zero when absent - type int scalar
    bitpos: NDArray[np.int64],  # bitpos = j (bits) - current sequence position per lane - type int64 ndarray, shape (N,)
    key: np.uint64,  # key = key (1) - counter random stream key - type uint64 scalar
    out_above: NDArray[np.int64],  # out_above = n_above (samples) - total threshold crossings in the bit window - type int64 ndarray, shape (N,)
    out_n1: NDArray[np.int64],  # out_n1 = n_1 (bits) - number of ones written per lane - type int64 ndarray, shape (N,)
    out_a1: NDArray[np.int64],  # out_a1 = n_above_1 (samples) - threshold crossings conditional on the transmitted level at data level 1 - type int64 ndarray, shape (N,)
    out_a0: NDArray[np.int64],  # out_a0 = n_above_0 (samples) - threshold crossings conditional on the transmitted level at data level 0 - type int64 ndarray, shape (N,)
) -> (
    None  # return = None - write threshold-crossing counts for both bit levels - type None
):
    # the comparator samples each lane’s distinct level distributions.
    for n in range(density.shape[0]):
        scenario_density = density[n]
        # a bit probability below zero maps to the all-zero pattern.
        if scenario_density < 0.0:
            scenario_density = 0.0
        elif scenario_density > 1.0:
            # cap excess density at the all-ones pattern.
            scenario_density = 1.0
        # the observation window ends at the current transmit position.
        start = bitpos[n] - n_win
        if period > 0:
            # use the matching phase within the repeating PRBS sequence.
            start = start % period
            # a negative wrapped index refers to bits near the end of the period.
            if start < 0:
                # add one period to wrap a negative start into the stored pattern.
                start += period
        ones_count = physics_transmitted_ones_in_window(mode, n_win, scenario_density, words, pre, period, start, key, n, edge, _SLOT_BS_N1)
        # remove the window’s ones to obtain the number of level-zero trials.
        zeros_count = n_win - ones_count
        # sample threshold crossings separately because the two levels have different means and noise.
        above_from_ones = rng.binomial(key, n, edge, _SLOT_BS_A1, ones_count, physics_monitor_threshold_probability(mu1[n], sig1[n], thr[n]))
        above_from_zeros = rng.binomial(key, n, edge, _SLOT_BS_A0, zeros_count, physics_monitor_threshold_probability(mu0[n], sig0[n], thr[n]))
        # add crossings from the disjoint zero-bit and one-bit trials.
        out_above[n] = above_from_ones + above_from_zeros
        out_n1[n] = ones_count
        out_a1[n] = above_from_ones
        out_a0[n] = above_from_zeros

bitstat_window_row = physics_monitor_bit_window_for_world


# Batched `bitstat_window_row` ((B, N) arrays, key (B,)).
# axes - B = simulated worlds, N = rings or lanes, W = packed words.
@njit(cache=True)
def physics_monitor_bit_windows(
    edge: int,  # edge = k (ticks) - measurement or transmission event tick - type int scalar
    n_win: int,  # n_win = n_win (bits) - length of the monitor bit-statistics window - type int scalar
    mode: int,  # mode = mode (1) - deterministic, binomial or PRBS pattern selector - type int scalar
    density: NDArray[np.float64],  # density = rho (1) - requested fraction of level-one bits - type float64 ndarray, shape (B,N)
    mu1: NDArray[np.float64],  # mu1 = mu (codes) - mean unrounded monitor reading - type float64 ndarray, shape (B,N)
    mu0: NDArray[np.float64],  # mu0 = mu (codes) - mean unrounded monitor reading - type float64 ndarray, shape (B,N)
    sig1: NDArray[np.float64],  # sig1 = sigma (codes) - RMS noise of the unrounded monitor reading - type float64 ndarray, shape (B,N)
    sig0: NDArray[np.float64],  # sig0 = sigma (codes) - RMS noise of the unrounded monitor reading - type float64 ndarray, shape (B,N)
    thr: NDArray[np.float64],  # thr = c_thr (codes) - threshold applied to rounded monitor codes - type float64 ndarray, shape (B,N)
    words: NDArray[np.int64],  # words = w (bits) - sequence packed into 32-bit groups - type int64 ndarray, shape (W,)
    pre: NDArray[np.int64],  # pre = n_pre (bits) - ones before each word including the terminal total - type int64 ndarray, shape (W+1,)
    period: int,  # period = P (bits) - period of the packed sequence, zero when absent - type int scalar
    bitpos: NDArray[np.int64],  # bitpos = j (bits) - current sequence position per lane - type int64 ndarray, shape (B,N)
    key: NDArray[np.uint64],  # key = key (1) - counter random stream key - type uint64 ndarray, shape (B,)
    out_above: NDArray[np.int64],  # out_above = n_above (samples) - total threshold crossings in the bit window - type int64 ndarray, shape (B,N)
    out_n1: NDArray[np.int64],  # out_n1 = n_1 (bits) - number of ones written per lane - type int64 ndarray, shape (B,N)
    out_a1: NDArray[np.int64],  # out_a1 = n_above_1 (samples) - threshold crossings conditional on the transmitted level at data level 1 - type int64 ndarray, shape (B,N)
    out_a0: NDArray[np.int64],  # out_a0 = n_above_0 (samples) - threshold crossings conditional on the transmitted level at data level 0 - type int64 ndarray, shape (B,N)
) -> (
    None  # return = None - write threshold-crossing counts for both bit levels - type None
):
    # the window uses each device’s independent random stream.
    for b in range(density.shape[0]):
        physics_monitor_bit_window_for_world(edge, n_win, mode, density[b], mu1[b], mu0[b], sig1[b], sig0[b], thr[b], words, pre,
                           period, bitpos[b], key[b], out_above[b], out_n1[b], out_a1[b], out_a0[b])

bitstat_window = physics_monitor_bit_windows


# Python API
# copy a scalar or per-world value into a (B,) array.
# axes - B = simulated worlds.
def helper_broadcast_world_values(
    x: ArrayLike,  # x = v (input units) - values to normalize to the requested device layout - type array-like, broadcast to (B,)
    B: int,  # B = B (1) - number of simulated devices - type int scalar
    name: str,  # name = name (1) - pattern mode or parameter identifier - type str scalar
    dtype: DTypeLike = np.float64,  # dtype = dtype (1) - requested numeric storage type - type DTypeLike
) -> (
    np.ndarray  # return = v (input units) - independent values in the requested dtype - type numeric ndarray, shape (B,)
):
    array = np.asarray(x, dtype=dtype).reshape(-1)
    # a shared scalar supplies the same setting to every world.
    if array.size == 1:
        return np.full(B, array[0], dtype=dtype)
    # any other length leaves at least one world without a defined setting.
    if array.size != B:
        raise ValueError(f"{name}: shape {np.shape(x)} is not scalar or (B={B},)")
    return array.copy()

_arr_b = helper_broadcast_world_values


# copy and broadcast an input into a contiguous (B, N) array.
# a 1-D input with N entries is per lane.
# otherwise it must have B entries and is per world.
# when B == N, pass (B, 1) explicitly for per-world values.
# axes - B = simulated worlds, N = rings or lanes.
def helper_broadcast_lane_values(
    x: ArrayLike,  # x = v (input units) - values to normalize to the requested device layout - type array-like, broadcast to (B,N)
    B: int,  # B = B (1) - number of simulated devices - type int scalar
    N: int,  # N = N (1) - number of lanes per device - type int scalar
    name: str,  # name = name (1) - pattern mode or parameter identifier - type str scalar
    dtype: DTypeLike = np.float64,  # dtype = dtype (1) - requested numeric storage type - type DTypeLike
) -> (
    np.ndarray  # return = v (input units) - contiguous values per device and lane - type numeric ndarray, shape (B,N)
):
    array = np.asarray(x, dtype=dtype)
    # interpret a vector of lane length along the last axis before broadcasting worlds.
    if array.ndim == 1:
        # a world vector instead needs a singleton lane axis.
        array = array.reshape(1, -1) if array.shape[0] == N else array.reshape(-1, 1)
    # broadcasting accepts a shared row or column while preserving the required lane layout.
    try:
        return np.ascontiguousarray(np.broadcast_to(array, (B, N))).copy()
    except ValueError:
        # report the parameter name when its shape cannot describe the simulated bank.
        raise ValueError(f"{name}: shape {np.shape(x)} does not broadcast to (B={B}, N={N})") from None

_arr_bn = helper_broadcast_lane_values


# Counter-RNG keys (B,) uint64 for per-world seeds and a stream (name or mrm.core.rng.Stream number).
# axes - B = simulated worlds.
def assembly_world_stream_keys(
    seeds: ArrayLike,  # seeds = seed (1) - seed or seeds for independent device noise streams - type array-like, broadcast to (B,)
    B: int,  # B = B (1) - number of simulated devices - type int scalar
    stream: str | int,  # stream = stream (1) - counter random stream name or index - type str | int
) -> (
    NDArray[np.uint64]  # return = keys (1) - counter random keys per world - type uint64 ndarray, shape (B,)
):
    seeds = helper_broadcast_world_values(seeds, B, "seeds", np.int64)
    # seed strings identify the same counter streams as their numeric identifiers.
    sid = rng.stream_id(stream) if isinstance(stream, str) else int(stream)
    return np.array([rng.stream_key(int(s), sid) for s in seeds], dtype=np.uint64)

_keys = assembly_world_stream_keys


# Realized data-path settings for B worlds and N lanes.
# build with `build` or `from_plant_params`.
@dataclass
class DatapathHw:

    B: int
    N: int
    dt_s: float                 # plant tick, s
    bitrate_hz: float           # line rate, bit/s
    bpt_i: int                  # bits per tick when integral, else -1
    bpt_f: float                # bits per tick, bitrate * dt (float)
    mode: int                   # PATTERN_*
    prbs_k: int                 # 0 unless mode == PATTERN_PRBS
    window_bits: int            # bit-statistics window, bits
    error_period_ticks: int     # 0 - error counter off
    error_latency_ticks: np.ndarray  # (B,) int64
    link_t: np.ndarray          # (B,) linear transmission TX bus output -> RX PD
    oma_sens_w: np.ndarray      # (B, N) sensitivity OMA at BER_ref, W
    q_ref: float
    ber_floor: float
    bitstat_tau_s: float        # sampler front-end time constant, s (1/(2 pi f_3dB))
    bitstat_noise_a_per_rt_hz: float | None = None  # sampler input noise density (None - the monitor's own)

    # bitrate_hz - line rate (G26 50 Gb/s, printed).
    # pattern_noise - a fidelity.pattern_noise name.
    # rx_sensitivity_oma_dbm - per lane (N,) or per world - default the worst G26 lane (-12.8 dBm, read-off).
    # link_loss_db - TX bus output -> RX PD (default 3 dB printed chip-to-chip - on-chip TX/RX path losses are not included, assumed 0).
    # bitstat_bw_hz - 3 dB bandwidth of the bit-rate monitor sampler (no Lightmatter value - default 16 GHz, the G25 RX AFE bandwidth (printed, simulated, 01), assumed to carry over).
    # bitstat_noise_a_per_rt_hz - one-sided input noise density of that sampler - None (default) reuses the slow monitor's ring.monitor.input_noise (assumed - a bit-rate TIA is usually noisier per root hertz, no data).
    # error_count_period_s None or 0 disables the error counter.
    # error_count_latency_s defaults to 0 here, while mrm.core.channels.ChannelHardware assumes 1 ms for the ChannelSpec - presets should set the key.
    # axes - B = simulated worlds, N = rings or lanes.
    @classmethod
    def assembly_datapath_hardware(
        cls: type[DatapathHw],  # cls = cls (1) - hardware record constructor - type type[DatapathHw]
        B: int,  # B = B (1) - number of simulated devices - type int scalar
        N: int,  # N = N (1) - number of lanes per device - type int scalar
        dt_s: float,  # dt_s = h (s) - duration of one plant tick - type float scalar
        *,
        bitrate_hz: float,  # bitrate_hz = R_bit (bits/s) - serial bit rate per lane - type float scalar
        pattern_noise: str = "off",  # pattern_noise = mode (1) - name of the traffic pattern model - type str scalar
        bitstat_window_bits: int = BITSTAT_WINDOW_BITS_DEFAULT,  # bitstat_window_bits = n_win (bits) - length of the monitor bit-statistics window - type int scalar
        error_count_period_s: float = ERROR_COUNT_PERIOD_S_G26,  # error_count_period_s = T_err (s) - duration of the receiver counting window - type float scalar
        error_count_latency_s: ArrayLike = 0.0,  # error_count_latency_s = d_err (s) - delivery delay after a counting window closes - type array-like, broadcast to (B,)
        rx_sensitivity_oma_dbm: ArrayLike = G26_RX_SENS_OMA_DBM["worst"],  # rx_sensitivity_oma_dbm = OMA_sens (dBm) - receiver sensitivity at the reference BER - type array-like, broadcast to (B,N)
        ber_ref: float = BER_REF_G26,  # ber_ref = BER_ref (1) - reference error probability for receiver sensitivity - type float scalar
        link_loss_db: ArrayLike = G26_LINK_LOSS_DB,  # link_loss_db = L_link (dB) - optical loss between transmitter and receiver - type array-like, broadcast to (B,)
        ber_floor: float = 0.0,  # ber_floor = BER_min (1) - minimum modeled receiver error probability - type float scalar
        bitstat_bw_hz: float = 16e9,  # bitstat_bw_hz = BW (Hz) - receiver bandwidth used for bit statistics - type float scalar
        bitstat_noise_a_per_rt_hz: float | None = None,  # bitstat_noise_a_per_rt_hz = i_n (A/sqrt(Hz)) - optional input current noise density - type float | None
    ) -> (
        DatapathHw  # return = hardware (mixed units) - pattern timing and receiver measurement settings - type DatapathHw
    ):
        dt = float(dt_s)
        r = float(bitrate_hz)
        # a finite positive line rate is required to convert ticks to bit counts.
        if not (math.isfinite(r) and r > 0.0):
            raise ValueError("bitrate_hz must be finite and > 0")
        # rate times tick duration gives bits per interval including fractional bits.
        bpt = r * dt
        # use integer counting only when roundoff accounts for the entire fractional part.
        bpt_i = int(round(bpt)) if abs(bpt - round(bpt)) <= 1e-9 * max(bpt, 1.0) else -1
        mode, k = helper_pattern_mode_and_order(pattern_noise)
        # quantize an enabled counting interval to whole simulation ticks.
        if error_count_period_s:
            per = seconds_to_ticks(float(error_count_period_s), dt, "datapath.error_count_period_s",
                                   allow_zero=False)
        else:
            # zero disables the error-count sampling clock.
            per = 0
        lat = helper_broadcast_world_values(error_count_latency_s, B, "error_count_latency_s")
        lat_t = np.array([seconds_to_ticks(float(x), dt, "datapath.error_count_latency_s") for x in lat], np.int64)
        sens = helper_broadcast_lane_values(rx_sensitivity_oma_dbm, B, N, "rx_sensitivity_oma_dbm")
        # convert link loss from decibels into the transmitted power fraction.
        link = 10.0 ** (-helper_broadcast_world_values(link_loss_db, B, "link_loss_db") / 10.0)
        # an empty window cannot measure a threshold crossing.
        if int(bitstat_window_bits) < 1:
            raise ValueError("bitstat_window_bits must be >= 1")
        # the floor must be a probability below random guessing.
        if not 0.0 <= ber_floor < 0.5:
            raise ValueError("ber_floor must be in [0, 0.5)")
        # the RMS noise calculation needs a positive finite measurement bandwidth.
        if not (math.isfinite(float(bitstat_bw_hz)) and float(bitstat_bw_hz) > 0.0):
            raise ValueError("bitstat_bw_hz must be finite and > 0")
        # a spectral noise amplitude is a nonnegative magnitude.
        if bitstat_noise_a_per_rt_hz is not None and not float(bitstat_noise_a_per_rt_hz) >= 0.0:
            raise ValueError("bitstat_noise_a_per_rt_hz must be >= 0")
        # store the derived clocks and receiver scales together so all lanes use the same conventions.
        return cls(B=int(B), N=int(N), dt_s=dt, bitrate_hz=r, bpt_i=bpt_i, bpt_f=bpt, mode=mode, prbs_k=k,
                   window_bits=int(bitstat_window_bits), error_period_ticks=int(per), error_latency_ticks=lat_t,
                   link_t=link, oma_sens_w=1e-3 * 10.0 ** (sens / 10.0), q_ref=physics_gaussian_margin_from_ber(ber_ref),
                   ber_floor=float(ber_floor), bitstat_tau_s=1.0 / (2.0 * math.pi * float(bitstat_bw_hz)),
                   bitstat_noise_a_per_rt_hz=(None if bitstat_noise_a_per_rt_hz is None
                                              else float(bitstat_noise_a_per_rt_hz)))

    build = assembly_datapath_hardware

    # from PlantParams.
    # datapath.bitrate_hz is a shared setting - use the first world's value.
    # bitstat_window_bits=0 selects the default window.
    # error_count_period_ticks=0 selects the G26 period of 2.0 s.
    # timing.error_count_latency_ticks sets count delivery delay.
    # flags.pattern_noise enables pattern noise.
    # DatapathParams supplies rx_sensitivity_oma_w, ber_ref, link_transmission, and ber_floor.
    # it also supplies bitstat_bw_hz and bitstat_noise_a_per_rt_hz.
    # convert the corresponding dBm, dB, GHz, and pA/sqrt(Hz) config values to SI.
    # a field left nan (key absent) keeps the module default of `build`.
    # ber_ref, ber_floor, the sampler bandwidth and noise are settings of one instrument, so the first world's value is used.
    # Keyword arguments override everything.
    @classmethod
    def assembly_datapath_from_preset(
        cls: type[DatapathHw],  # cls = cls (1) - hardware record constructor - type type[DatapathHw]
        pp: PlantParams,  # pp = params (mixed units) - realized optical link and data-path parameters - type PlantParams
        **kw: Any,  # kw = overrides (mixed units) - named hardware settings that override the preset - type Any
    ) -> (
        DatapathHw  # return = hardware (mixed units) - pattern timing and receiver measurement settings - type DatapathHw
    ):
        d, t = pp.datapath, pp.timing
        dt = float(t.dt_s)
        br = np.asarray(d.bitrate_hz, dtype=float).reshape(-1)
        # the line rate is needed to translate elapsed time into transmitted bits.
        if not np.all(np.isfinite(br)):
            raise ValueError("datapath.bitrate_gbps is needed for the data path")
        # convert the realized bit rate and converter delays into the hardware builder’s units.
        args = dict(bitrate_hz=float(br[0]), pattern_noise=PATTERN_NAMES[int(pp.flags.pattern_noise)],
                    bitstat_window_bits=int(d.bitstat_window_bits) or BITSTAT_WINDOW_BITS_DEFAULT,
                    error_count_period_s=(int(d.error_count_period_ticks) * dt if d.error_count_period_ticks
                                          else ERROR_COUNT_PERIOD_S_G26),
                    error_count_latency_s=np.asarray(t.error_count_latency_ticks).reshape(-1) * dt)

        sens = helper_finite_datapath_setting(d, "rx_sensitivity_oma_w")
        # the preset expresses sensitivity as power but the hardware builder takes dBm.
        if sens is not None:
            # reference one milliwatt when converting watts to dBm.
            args["rx_sensitivity_oma_dbm"] = 10.0 * np.log10(sens / 1e-3)      # W -> dBm
        link = helper_finite_datapath_setting(d, "link_transmission")
        # link transmission is a power fraction so attenuation has the opposite logarithmic sign.
        if link is not None:
            args["link_loss_db"] = -10.0 * np.log10(link.reshape(-1))          # transmission -> dB loss
        # copy optional scalar measurement settings only when supplied by the realized preset.
        for name, arg in (("ber_ref", "ber_ref"), ("ber_floor", "ber_floor"), ("bitstat_bw_hz", "bitstat_bw_hz"),
                          ("bitstat_noise_a_per_rt_hz", "bitstat_noise_a_per_rt_hz")):
            v = helper_finite_datapath_setting(d, name)
            # a missing setting retains the builder’s documented default.
            if v is not None:
                args[arg] = float(v.reshape(-1)[0])
        # explicit caller overrides take precedence over realized parameter values.
        args.update(kw)
        return cls.build(int(pp.batch), int(pp.n_rings), dt, **args)

    from_plant_params = assembly_datapath_from_preset

    # BER (B, N) at a transmitter OMA (W, broadcast to (B, N)) (vectorized `ber_from_oma`).
    # axes - B = simulated worlds, N = rings or lanes.
    def physics_lane_error_probabilities(
        self: DatapathHw,  # self = state (mixed units) - receiver sensitivity and link transmission per device - type DatapathHw
        oma_tx_w: ArrayLike,  # oma_tx_w = OMA_tx (W) - optical modulation amplitude at the transmitter - type array-like, broadcast to (B,N)
    ) -> (
        NDArray[np.float64]  # return = BER (1) - bit error probability - type float64 ndarray, shape (B,N)
    ):
        from scipy.special import erfc
        # link transmission converts launched modulation amplitude into received modulation amplitude.
        received_oma_w = helper_broadcast_lane_values(oma_tx_w, self.B, self.N, "oma_tx_w") * self.link_t[:, None]
        # q is the reference margin times received amplitude divided by sensitivity.
        q = self.q_ref * received_oma_w / self.oma_sens_w
        # integrate the Gaussian tail beyond q standard deviations, or use equal odds at zero signal.
        bit_error_rate = np.where(received_oma_w > 0, 0.5 * erfc(q / math.sqrt(2.0)), 0.5)
        # clamp the predicted probability to the configured bit-error floor.
        return np.maximum(bit_error_rate, self.ber_floor)

    ber = physics_lane_error_probabilities


# hold pattern, bit-statistics, and error-counter state for B worlds and N lanes.
# call pattern before optics, then errors with the resulting transmitter OMA.
# at a controller edge, call bitstat with monitor level means/noise and the scenario density, then release the channels.
# pattern and bitstat return views of reusable buffers.
# release copies values that a controller can retain.
class DatapathBank:

    # allocate per-lane pattern state, counter queues and monitor-window measurements.
    # axes - B = simulated worlds.
    def assembly_datapath_bank(
        self: DatapathBank,  # self = state (mixed units) - lane counters, traffic settings and pending error reports - type DatapathBank
        hw: DatapathHw,  # hw = hardware (mixed units) - pattern timing and receiver measurement settings - type DatapathHw
        noise_seeds: ArrayLike,  # noise_seeds = seed (1) - seed or seeds for independent device noise streams - type array-like, broadcast to (B,)
        pop_period_ticks: int = 1,  # pop_period_ticks = T_pop (ticks) - maximum interval between readouts used to size queues - type int scalar
    ) -> (
        None  # return = None - allocate lane counters and queues - type None
    ):
        self.hw = hw
        B, N = hw.B, hw.N
        # only a tabulated PRBS needs a packed cycle and prefix counts.
        if hw.mode == PATTERN_PRBS and hw.prbs_k <= PRBS_TABLE_MAX_K:
            self.words, self.pre, self.period = cache_prbs_count_table(hw.prbs_k)
        else:
            # zero period selects the non-tabulated counting path.
            self.words, self.pre, self.period = np.zeros(1, np.int64), np.zeros(2, np.int64), 0
        per = hw.error_period_ticks
        cap = fifo_capacity(int(hw.error_latency_ticks.max()), max(per, 1), max(int(pop_period_ticks), 1))
        self.fv = np.zeros((B, N, cap), np.int64)
        # store a delivery tick beside each queued error count.
        self.fr = np.zeros((B, N, cap), np.int64)
        self.fm = np.zeros((B, N, 2), np.int64)
        self.lam = np.zeros((B, N))
        self.bitpos = np.zeros((B, N), np.int64)
        self.ones_acc = np.zeros((B, N), np.int64)
        self.bits_acc = np.zeros((B, N), np.int64)
        # keep delivered errors distinct from the unfinished window’s Poisson mean.
        self.err_latest = np.zeros((B, N), np.int64)
        self.err_valid = np.zeros((B, N), np.bool_)
        self.err_new_tick = np.zeros((B, N), np.bool_)
        self.n1 = np.zeros((B, N), np.int64)
        self.nb = np.zeros((B, N), np.int64)
        self.rho = np.zeros((B, N))
        # keep level-resolved threshold counts alongside their sum.
        self.bs_above = np.zeros((B, N), np.int64)
        self.bs_n1 = np.zeros((B, N), np.int64)
        self.bs_a1 = np.zeros((B, N), np.int64)
        self.bs_a0 = np.zeros((B, N), np.int64)
        self.bs_new = False
        self._on = np.ones((B, N), np.bool_)
        # initialize sequence phases and counter streams using this device’s noise seeds.
        self.reset(noise_seeds)

    __init__ = assembly_datapath_bank

    # Clear the state - PRBS start phases are drawn per lane from the pattern stream (tick 0, its own slot).
    # axes - B = simulated worlds.
    def assembly_reset_lane_counters(
        self: DatapathBank,  # self = state (mixed units) - lane counters, traffic settings and pending error reports - type DatapathBank
        noise_seeds: ArrayLike | None = None,  # noise_seeds = seed (1) - seed or seeds for independent device noise streams - type array-like, broadcast to (B,) or None
    ) -> (
        None  # return = None - clear measurements and initialize pattern phases - type None
    ):
        hw = self.hw
        # a new seed replaces the counter streams while an ordinary reset retains them.
        if noise_seeds is not None:
            self.key_pattern = assembly_world_stream_keys(noise_seeds, hw.B, "pattern")
            self.key_dp = assembly_world_stream_keys(noise_seeds, hw.B, "datapath")
        self.lam[:] = 0.0
        self.fm[:] = 0
        self.ones_acc[:] = 0
        self.bits_acc[:] = 0
        # clear stale receiver measurements from the preceding run.
        self.err_latest[:] = 0
        self.err_valid[:] = False
        self.err_new_tick[:] = False
        self.n1[:] = 0
        self.nb[:] = 0
        self.rho[:] = 0.0
        # the comparator window starts without any counted crossings.
        self.bs_above[:] = 0
        self.bs_n1[:] = 0
        self.bs_a1[:] = 0
        self.bs_a0[:] = 0
        self.bs_new = False
        self.bitpos[:] = 0
        # only a repeating sequence needs an initial phase inside its period.
        if self.period > 0:
            # independent devices use independently keyed pattern draws.
            for b in range(hw.B):
                # each lane may start at a different phase even within the same device.
                for n in range(hw.N):
                    u = rng.uniform(self.key_pattern[b], n, 0, SLOT_PRBS_PHASE)
                    # map the uniform draw to a valid discrete bit position.
                    self.bitpos[b, n] = int(u * self.period)

    reset = assembly_reset_lane_counters

    # return the ones density used by optics for tick interval [k, k+1).
    # also accumulate tx.ones_count and tx.bits.
    # density is the scenario's data.ones_density.
    # traffic_on is boolean or turns on at values >= 0.5.
    # when off, count no bits but retain the scenario
    # density for optical averaging.
    # the returned (B, N) array reuses an internal buffer.
    # axes - B = simulated worlds, N = rings or lanes.
    def physics_transmit_bits(
        self: DatapathBank,  # self = state (mixed units) - lane counters, traffic settings and pending error reports - type DatapathBank
        k: int,  # k = k (ticks) - index of the transmitted bit interval - type int scalar
        density: ArrayLike = 0.5,  # density = rho (1) - requested fraction of level-one bits - type array-like, broadcast to (B,N)
        traffic_on: ArrayLike | None = None,  # traffic_on = enabled (1) - lane enable mask - type array-like, broadcast to (B,N) or None
    ) -> (
        NDArray[np.float64]  # return = rho_eff (1) - ones density presented to the optical model - type float64 ndarray, shape (B,N)
    ):
        hw = self.hw
        scenario_density = helper_broadcast_lane_values(density, hw.B, hw.N, "density")
        # an omitted enable mask means all lanes transmit.
        if traffic_on is None:
            traffic_enabled = self._on
        else:
            # a supplied mask can enable individual lanes or whole devices.
            traffic_setting = np.asarray(traffic_on)
            # use an all-enabled shortcut only for a scalar true setting.
            traffic_enabled = (helper_broadcast_lane_values(traffic_setting, hw.B, hw.N, "traffic_on",
                np.bool_) if traffic_setting.dtype == np.bool_
                  else helper_broadcast_lane_values(traffic_setting, hw.B, hw.N, "traffic_on") >= 0.5)
        physics_transmit_patterns(np.int64(k), hw.mode, hw.bpt_i, hw.bpt_f, scenario_density, traffic_enabled, self.words,
            self.pre, self.period,
                     self.key_pattern, self.bitpos, self.n1, self.nb, self.rho)
        # accumulate transmitted ones per lane across windows.
        self.ones_acc += self.n1
        # accumulate the matching number of transmitted bits for the density denominator.
        self.bits_acc += self.nb
        # expose the realized density immediately so optics uses the transmitted pattern this tick.
        return self.rho

    pattern = physics_transmit_bits

    # accumulate expected errors for interval [k, k+1) after the optical calculation.
    # oma_tx_w uses W at the transmitter output.
    # multiply BER by the bit count from the most recent pattern call.
    # the hardware counting period and latency determine when a sampled count reaches the controller.
    # axes - B = simulated worlds, N = rings or lanes.
    def physics_accumulate_receiver_errors(
        self: DatapathBank,  # self = state (mixed units) - lane counters, traffic settings and pending error reports - type DatapathBank
        k: int,  # k = k (ticks) - index of the transmitted bit interval - type int scalar
        oma_tx_w: ArrayLike,  # oma_tx_w = OMA_tx (W) - optical modulation amplitude at the transmitter - type array-like, broadcast to (B,N)
    ) -> (
        None  # return = None - accumulate expected errors and queue completed windows - type None
    ):
        hw = self.hw
        transmitted_oma_w = helper_broadcast_lane_values(oma_tx_w, hw.B, hw.N, "oma_tx_w")
        physics_accumulate_lane_errors(np.int64(k), transmitted_oma_w, self.nb, hw.link_t, hw.oma_sens_w, hw.q_ref, hw.ber_floor,
                    hw.error_period_ticks, hw.error_latency_ticks, self.key_dp, self.lam, self.fv, self.fr, self.fm,
                    self.err_new_tick)

    errors = physics_accumulate_receiver_errors

    # Draw datapath.bitstat_above (B, N) at controller edge `edge`.
    # density - the scenario's data.ones_density of the last interval (what `pattern` was given), not the ones density it returned (`bitstat_window_row`).
    # axes - B = simulated worlds, N = rings or lanes.
    def physics_sample_threshold_window(
        self: DatapathBank,  # self = state (mixed units) - lane counters, traffic settings and pending error reports - type DatapathBank
        edge: int,  # edge = k (ticks) - measurement or transmission event tick - type int scalar
        mu1: ArrayLike,  # mu1 = mu (codes) - mean unrounded monitor reading - type array-like, broadcast to (B,N)
        mu0: ArrayLike,  # mu0 = mu (codes) - mean unrounded monitor reading - type array-like, broadcast to (B,N)
        sig1: ArrayLike,  # sig1 = sigma (codes) - RMS noise of the unrounded monitor reading - type array-like, broadcast to (B,N)
        sig0: ArrayLike,  # sig0 = sigma (codes) - RMS noise of the unrounded monitor reading - type array-like, broadcast to (B,N)
        thr: ArrayLike,  # thr = c_thr (codes) - threshold applied to rounded monitor codes - type array-like, broadcast to (B,N)
        density: ArrayLike = 0.5,  # density = rho (1) - requested fraction of level-one bits - type array-like, broadcast to (B,N)
    ) -> (
        NDArray[np.int64]  # return = n_above (samples) - total threshold crossings in the bit window - type int64 ndarray, shape (B,N)
    ):
        hw = self.hw
        B, N = hw.B, hw.N
        sampler_inputs = [helper_broadcast_lane_values(x, B, N, nm) for x, nm in ((mu1, "mu1"), (mu0, "mu0"), (sig1, "sig1"), (sig0, "sig0"),
                                                (thr, "thr"), (density, "density"))]
        physics_monitor_bit_windows(np.int64(edge), hw.window_bits, hw.mode, sampler_inputs[5], sampler_inputs[0],
            sampler_inputs[1], sampler_inputs[2], sampler_inputs[3], sampler_inputs[4], self.words,
                       self.pre, self.period, self.bitpos, self.key_dp, self.bs_above, self.bs_n1, self.bs_a1,
                       self.bs_a0)
        self.bs_new = True
        return self.bs_above

    bitstat = physics_sample_threshold_window

    # `bitstat` with the level codes computed by a mrm.plant.sensing.MonitorBank from the per-level PD powers p1_w / p0_w (W - optics RING_OUTPUT_ROW_LEVEL_ONE_TOTAL_CLOCKWISE_DROP_POWER / RING_OUTPUT_ROW_LEVEL_ZERO_TOTAL_CLOCKWISE_DROP_POWER) through this sampler's bandwidth.
    # rin_per_hz - the laser RIN (pp.laser.rin_per_hz, (B,) or scalar), which the sampler sees over its whole bandwidth.
    # t_adc_k / t_base_k - the ADC reference temperature, as in MonitorBank.tick.
    # axes - B = simulated worlds, N = rings or lanes.
    def physics_sample_monitor_window(
        self: DatapathBank,  # self = state (mixed units) - lane counters, traffic settings and pending error reports - type DatapathBank
        edge: int,  # edge = k (ticks) - measurement or transmission event tick - type int scalar
        monitor: MonitorBank,  # monitor = monitor (mixed units) - monitor front end supplying level means and noise - type MonitorBank
        p1_w: ArrayLike,  # p1_w = P_PD (W) - monitor input power at the indicated data level - type array-like, broadcast to (B,N)
        p0_w: ArrayLike,  # p0_w = P_PD (W) - monitor input power at the indicated data level - type array-like, broadcast to (B,N)
        thr: ArrayLike,  # thr = c_thr (codes) - threshold applied to rounded monitor codes - type array-like, broadcast to (B,N)
        density: ArrayLike = 0.5,  # density = rho (1) - requested fraction of level-one bits - type array-like, broadcast to (B,N)
        p_bg_w: ArrayLike = 0.0,  # p_bg_w = P_bg (W) - optical background power at the detector - type array-like, broadcast to (B,N)
        t_pd_k: ArrayLike | None = None,  # t_pd_k = T_PD (K) - photodiode temperature - type array-like, broadcast to (B,N) or None
        t_adc_k: ArrayLike | None = None,  # t_adc_k = T_ADC (K) - converter temperature - type array-like, broadcast to (B,N) or None
        pga_select: ArrayLike | None = None,  # pga_select = g_sel (codes) - monitor gain setting - type array-like, broadcast to (B,N) or None
        rin_per_hz: ArrayLike = 0.0,  # rin_per_hz = RIN (1/Hz) - relative intensity noise spectral density - type array-like, broadcast to (B,N)
        t_base_k: ArrayLike | None = None,  # t_base_k = T_base (K) - package temperature used by the monitor model - type array-like, broadcast to (B,) or None
    ) -> (
        NDArray[np.int64]  # return = n_above (samples) - total threshold crossings in the bit window - type int64 ndarray, shape (B,N)
    ):
        mu1, mu0, s1, s0 = monitor.level_codes(p1_w, p0_w, p_bg_w, t_pd_k, t_adc_k, pga_select,
                                               tau_s=self.hw.bitstat_tau_s,
                                               noise_a_per_rt_hz=self.hw.bitstat_noise_a_per_rt_hz,
                                               rin_per_hz=rin_per_hz, t_base_k=t_base_k)
        return self.bitstat(edge, mu1, mu0, s1, s0, thr, density)

    bitstat_from_monitor = physics_sample_monitor_window

    # return data-path channel values and new flags at controller edge now.
    # ones and total bits are sums since the previous release and are reset afterward.
    # error_count holds the last delivered count.
    # error_count_valid marks a delivery at this release.
    # bitstat_above holds the last sampler window and is new only when bitstat ran.
    # returned channel arrays are copies.
    def io_release_lane_counts(
        self: DatapathBank,  # self = state (mixed units) - lane counters, traffic settings and pending error reports - type DatapathBank
        now: int,  # now = k (ticks) - measurement or transmission event tick - type int scalar
    ) -> tuple[
        dict,  # return[0] = y (channel units) - count snapshots keyed by channel - type dict
        dict,  # return[1] = new (1) - delivery flags keyed by channel - type dict
    ]:
        io_release_error_counts(np.int64(now), self.fv, self.fr, self.fm, self.err_latest, self.err_valid)
        B, N = self.hw.B, self.hw.N
        always = np.ones((B, N), np.bool_)
        sensors = {"tx.ones_count": self.ones_acc.copy(), "tx.bits": self.bits_acc.copy(),
                   "datapath.bitstat_above": self.bs_above.astype(np.int32),
                   "rx.error_count": self.err_latest.copy(), "rx.error_count_valid": self.err_valid.copy()}
        new = {"tx.ones_count": always, "tx.bits": always,
               "datapath.bitstat_above": np.full((B, N), self.bs_new, np.bool_),
               "rx.error_count": self.err_valid.copy(), "rx.error_count_valid": always}
        self.ones_acc[:] = 0
        # the returned counts are snapshots and the next release starts a fresh interval.
        self.bits_acc[:] = 0
        self.bs_new = False
        return (
            sensors,
            new,
        )

    release = io_release_lane_counts

__all__ += [
    "helper_pattern_mode_and_order",
    "assembly_prbs_cycle",
    "helper_count_set_bits",
    "cache_prbs_count_table",
    "helper_count_prbs_prefix_ones",
    "helper_count_prbs_window_ones",
    "physics_gaussian_margin_from_ber",
    "physics_receiver_bit_error_probability",
    "physics_monitor_threshold_probability",
    "physics_transmit_pattern_for_world",
    "physics_transmit_patterns",
    "physics_accumulate_lane_errors_for_world",
    "physics_accumulate_errors_from_ber_for_world",
    "physics_accumulate_lane_errors",
    "io_release_error_counts_for_world",
    "io_release_error_counts",
    "physics_monitor_bit_window_for_world",
    "physics_monitor_bit_windows",
]
