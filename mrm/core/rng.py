# generate repeatable random draws from their addresses, without mutable generator state.
# a draw depends on seed, stream, element index, tick, and slot.
# it does not depend on earlier draws, thread order, or batch size.
# world b with base seed s matches a single-world run with seed s+b.
# separate streams keep ADC noise unchanged when shot noise is enabled.
# matching seeds let controller comparisons share random draws.
# overlapping seed ranges also share draws when Monte Carlo sets are pooled.
# stream_id converts a source name to a stable ID.
# stream_key combines that ID with a world's seed.
# uniform, normal, poisson, and binomial draw values at an element/tick/slot address.
# fill_* writes batched arrays, parallelizing worlds only.
# tests/verification/test_core_rng.py checks batch/thread repeatability and the Random123 known-answer vectors.
# the generator is Philox4x32-10 — Salmon, Moraes, Dror, Shaw, SC'11, Random123.
# it maps a 128-bit counter and a 64-bit key to 128 random bits.
# it passes TestU01 BigCrush. 32x32-bit products fit in uint64, giving identical numba and NUMBA_DISABLE_JIT results.
# per-draw kernels declare uint64 keys explicitly.
# about half of keys exceed int64 range.
# lazy int64 inference would overflow.
# see helper_event_random_words for counter layout and the samplers for algorithms.
from __future__ import annotations

import enum
import math
import zlib

import numba as nb
import numpy as np
from numpy.typing import NDArray

__all__ = [
    "Stream", "helper_stream_id", "assembly_world_seeds", "helper_philox_words", "helper_world_stream_key", "helper_event_random_words", "helper_uniform_draw", "helper_uniform_pair",
    "helper_normal_draw", "helper_normal_pair", "helper_poisson_count", "helper_binomial_count", "assembly_uniform_draws", "assembly_normal_draws", "assembly_poisson_counts", "assembly_binomial_counts",
    "SLOT_MAX", "INNER_MAX",
]

# Philox4x32-10 constants (Random123 philox.h)
_MASK32 = np.uint64(0xFFFFFFFF)       # low 32 bits of a uint64
_SHIFT32 = np.uint64(32)              # shift from the low to the high 32-bit word
_PHILOX_M0 = np.uint64(0xD2511F53)    # Random123 PHILOX_M4x32_0 (round multiplier)
_PHILOX_M1 = np.uint64(0xCD9E8D57)    # Random123 PHILOX_M4x32_1 (round multiplier)
_PHILOX_W0 = np.uint64(0x9E3779B9)    # Random123 PHILOX_W32_0, the key increment per round (golden ratio)
_PHILOX_W1 = np.uint64(0xBB67AE85)    # Random123 PHILOX_W32_1, the key increment per round (sqrt(3) - 1)
_KEYGEN_TAG = np.uint64(0x5EED5EED)   # arbitrary constant that separates key derivation from draws (design choice)

# counter word 3 = slot << 12 | inner
_SLOT_SHIFT = np.uint64(12)           # the slot sits above the 12 bits of the rejection-sampler counter
_INNER_MASK = np.uint64(0xFFF)        # the low 12 bits - the rejection-sampler iteration
SLOT_MAX = (1 << 20) - 1              # largest slot index - the 32 - 12 = 20 upper bits of counter word 3
INNER_MAX = (1 << 12) - 1             # largest inner counter - the rejection samplers try INNER_MAX + 1 = 4096 times, then fall back to the normal approximation

# float constants
_TWO_PI = 2.0 * math.pi
_INV_2_53 = 1.0 / 9007199254740992.0  # 2**-53
_TWO_26 = 67108864.0                  # 2**26
_ONE_MINUS_ULP = 1.0 - 2.0**-53       # largest float64 below 1.0
_TWO_62 = 4611686018427387904.0       # 2**62 - Poisson saturation level (fits an int64 with margin)
_TWO_62_INT = 4611686018427387904     # the same level as an int


# assign stable stream IDs.
# append new entries without changing existing values.
# the top byte is the category.
# adc_<channel>, scenario_<name>, and dac_<channel> combine that category with the suffix's low 24 CRC-32 bits.
# stream_id detects collisions issued in this process.
class Stream(enum.IntEnum):
    VARIATION = 0x01000000      # per-ring and per-line device variation (realize)
    UNCERTAINTY = 0x02000000    # epistemic world draws (realize)
    LASER_RIN = 0x03000000      # laser relative intensity noise
    LASER_DRIFT = 0x04000000    # laser wavelength and power random walk
    SHOT_NOISE = 0x05000000     # photodiode shot noise (including dark-current shot noise)
    CONTROLLER = 0x06000000     # randomness owned by a Python controller (dithers, exploration)
    ADC = 0x07000000            # category of adc_<channel> - AFE and quantizer noise of one converter channel
    SCENARIO = 0x08000000       # category of scenario_<name>
    DATAPATH = 0x09000000       # bit-statistics binomials and error-count Poisson draws of the data path
    PATTERN = 0x0A000000        # ones-density pattern noise (fidelity.pattern_noise)
    DAC = 0x0B000000            # category of dac_<channel> - DAC output noise (ring.bias_dac.noise_rms_codes)
    SCHEDULE = 0x0C000000       # controller tick jitter (controller_interface.tick_jitter_s)


_CATEGORY_BY_PREFIX = {"adc_": Stream.ADC, "scenario_": Stream.SCENARIO, "dac_": Stream.DAC}
_FIXED_BY_NAME = {m.name.lower(): int(m) for m in Stream if m not in _CATEGORY_BY_PREFIX.values()}
_ISSUED_IDS: dict[int, str] = {}       # parametric stream id -> the name that got it first in this process


# return a case-insensitive fixed or parametric stream ID.
# fixed names match Stream entries.
# adc_<channel>, scenario_<name>, and dac_<channel> use category | (crc32(suffix) & 0xFFFFFF).
# CRC-32 is stable across platforms and processes, unlike hash().
# reject unknown names and two different issued names sharing an ID.
# collision detection is local to this process.
def helper_stream_id(
    name: str,  # name = name (1) - registered stream or a category prefix and a channel name - type str scalar
) -> (
    int  # return = id (1) - stable stream identifier - type int scalar
):
    # a stream needs a text identifier so the same channel can be recognized in another run.
    if not isinstance(name, str) or not name:
        # an empty or non-text name cannot identify a source of draws.
        raise ValueError(f"stream name must be a non-empty string, got {name!r}")
    key = name.lower()
    # fixed streams have assigned identifiers shared by all runs.
    if key in _FIXED_BY_NAME:
        # return the published code before checking channel-specific names.
        return _FIXED_BY_NAME[key]
    # named channels share their category bits and differ in the low 24 bits.
    for prefix, category in _CATEGORY_BY_PREFIX.items():
        # the recognized prefix chooses the category bits.
        if key.startswith(prefix):
            suffix = key[len(prefix):]           # case-insensitive like the prefix (channel names are lower case)
            # the suffix distinguishes two named channels in the same category.
            if not suffix:
                # a missing suffix would give every unnamed channel the same draw.
                raise ValueError(f"stream name {name!r} needs a suffix after {prefix!r}")
            # combine the category bits with the low 24 bits of a repeatable checksum.
            stream_code = int(category) | (zlib.crc32(suffix.encode("utf-8")) & 0xFFFFFF)
            previous_name = _ISSUED_IDS.setdefault(stream_code, key)
            # two different names sharing a code would make their random draws identical.
            if previous_name != key:
                # refuse the colliding stream rather than correlate independent noise sources.
                raise ValueError(f"stream ids of {previous_name!r} and {name!r} collide (0x{stream_code:08x}); rename one of them")
            # this name has a unique identifier among all streams issued so far.
            return stream_code
    # use the valid stream names to identify a spelling or missing-prefix error.
    known = sorted(_FIXED_BY_NAME) + [p + "<name>" for p in _CATEGORY_BY_PREFIX]
    # an unknown name has no assigned random stream.
    raise ValueError(f"unknown stream {name!r}; known: {known}")


# Per-element seeds `base_seed + b` for b in 0 ..
# n_batch - 1, as int64 (the seed rule of this module).
# base_seed must lie in [0, 2**63 - n_batch].
# then the last seed, base_seed + n_batch - 1, still fits an int64 (at most 2**63 - 1).
# a negative seed has no uint64 value under NUMBA_DISABLE_JIT.
# axes - B = simulated worlds, N = rings or lanes.
def assembly_world_seeds(
    base_seed: int,  # base_seed = s_0 (1) - seed assigned to the first world - type int scalar
    n_batch: int,  # n_batch = B (worlds) - number of independent simulated devices - type int scalar
) -> (
    NDArray[np.int64]  # return = s (1) - seed assigned to each world in index order - type int64 ndarray, shape (B,)
):
    base = int(base_seed)
    # the last world uses the largest seed, while an empty batch still validates its base seed.
    last_seed = base + max(int(n_batch), 1) - 1     # the largest seed (base itself when n_batch = 0)
    # keep every generated seed in the nonnegative signed 64-bit range.
    if base < 0 or last_seed > 2**63 - 1:
        # an overflowing seed would wrap and could silently repeat another world.
        raise ValueError(f"seed {base_seed} out of range [0, 2**63 - B] (B = {n_batch})")
    # adding the world index reproduces a batched world as an individual run.
    return base + np.arange(int(n_batch), dtype=np.int64)


# Philox core

# one Philox4x32 round on the counter words (c0, c1, c2, c3) with the round key (k0, k1).
@nb.njit("UniTuple(uint64, 4)(uint64, uint64, uint64, uint64, uint64, uint64)", cache=True)
def _helper_philox_round(
    c0: np.uint64,  # c0 = c_0 (1) - counter word 0 of four - type uint64 scalar
    c1: np.uint64,  # c1 = c_1 (1) - counter word 1 of four - type uint64 scalar
    c2: np.uint64,  # c2 = c_2 (1) - counter word 2 of four - type uint64 scalar
    c3: np.uint64,  # c3 = c_3 (1) - counter word 3 of four - type uint64 scalar
    k0: np.uint64,  # k0 = k_0 (1) - word 0 of the two-word key - type uint64 scalar
    k1: np.uint64,  # k1 = k_1 (1) - word 1 of the two-word key - type uint64 scalar
) -> tuple[
    np.uint64,  # return[0] = w_0 (1) - 32-bit output word 0 of the counter permutation - type uint64 scalar
    np.uint64,  # return[1] = w_1 (1) - 32-bit output word 1 of the counter permutation - type uint64 scalar
    np.uint64,  # return[2] = w_2 (1) - 32-bit output word 2 of the counter permutation - type uint64 scalar
    np.uint64,  # return[3] = w_3 (1) - 32-bit output word 3 of the counter permutation - type uint64 scalar
]:
    # multiply two counter words by the fixed Philox multipliers, retaining each full 64-bit product.
    p0 = _PHILOX_M0 * c0              # 32 x 32 -> 64 bit product - never overflows a uint64
    p1 = _PHILOX_M1 * c2
    # split both products into the high and low 32-bit halves used by the permutation.
    hi0 = p0 >> _SHIFT32
    lo0 = p0 & _MASK32
    hi1 = p1 >> _SHIFT32
    lo1 = p1 & _MASK32
    # mix each high half with the opposite counter and key, and keep the low halves for the next round.
    return (
        hi1 ^ c1 ^ k0,
        lo1,
        hi0 ^ c3 ^ k1,
        lo0,
    )


# Philox4x32 with 10 rounds.
# inputs and outputs are uint64 values that hold 32-bit words.
# Counter (c0, c1, c2, c3), key (k0, k1).
# returns the four output words.
# Reference - Random123 philox.h.
@nb.njit("UniTuple(uint64, 4)(uint64, uint64, uint64, uint64, uint64, uint64)", cache=True)
def helper_philox_words(
    c0: np.uint64,  # c0 = c_0 (1) - counter word 0 of four - type uint64 scalar
    c1: np.uint64,  # c1 = c_1 (1) - counter word 1 of four - type uint64 scalar
    c2: np.uint64,  # c2 = c_2 (1) - counter word 2 of four - type uint64 scalar
    c3: np.uint64,  # c3 = c_3 (1) - counter word 3 of four - type uint64 scalar
    k0: np.uint64,  # k0 = k_0 (1) - word 0 of the two-word key - type uint64 scalar
    k1: np.uint64,  # k1 = k_1 (1) - word 1 of the two-word key - type uint64 scalar
) -> tuple[
    np.uint64,  # return[0] = w_0 (1) - 32-bit output word 0 of the counter permutation - type uint64 scalar
    np.uint64,  # return[1] = w_1 (1) - 32-bit output word 1 of the counter permutation - type uint64 scalar
    np.uint64,  # return[2] = w_2 (1) - 32-bit output word 2 of the counter permutation - type uint64 scalar
    np.uint64,  # return[3] = w_3 (1) - 32-bit output word 3 of the counter permutation - type uint64 scalar
]:
    # only the low 32 bits of each input participate in the Philox4x32 permutation.
    c0 = np.uint64(c0) & _MASK32
    c1 = np.uint64(c1) & _MASK32
    c2 = np.uint64(c2) & _MASK32
    c3 = np.uint64(c3) & _MASK32
    k0 = np.uint64(k0) & _MASK32
    k1 = np.uint64(k1) & _MASK32
    # ten rounds give the published Philox4x32-10 transformation.
    for round_index in range(10):
        # round zero uses the seed key, and each later round advances both 32-bit key words.
        if round_index > 0:                     # the key advances by the Weyl increments before every round but the first
            # the fixed odd increments select successive keys modulo two to the power of 32.
            k0 = (k0 + _PHILOX_W0) & _MASK32
            k1 = (k1 + _PHILOX_W1) & _MASK32
        # feed the permuted counter into the following round.
        c0, c1, c2, c3 = _helper_philox_round(c0, c1, c2, c3, k0, k1)
    return (
        c0,
        c1,
        c2,
        c3,
    )


# derive a uint64 Philox key from non-negative seed and stream ID.
# split the stream into two 32-bit counter words and append (0, _KEYGEN_TAG).
# use the seed as the Philox key.
# this separates stream-key derivation from ordinary draw addresses.
@nb.njit("uint64(int64, int64)", cache=True)
def helper_world_stream_key(
    seed: int,  # seed = s_b (1) - seed assigned to this world - type int scalar
    stream: int,  # stream = stream (1) - integer identifier for the device process or noise source - type int scalar
) -> (
    np.uint64  # return = K (1) - key identifying the world and random process - type uint64 scalar
):
    seed_u = np.uint64(seed)
    stream_u = np.uint64(stream)
    # hash the stream identifier under the world seed in the dedicated key-generation domain.
    x0, x1, _x2, _x3 = helper_philox_words(stream_u & _MASK32, stream_u >> _SHIFT32, np.uint64(0), _KEYGEN_TAG,
                                     seed_u & _MASK32, seed_u >> _SHIFT32)
    # join the two independent output words to produce one 64-bit key.
    return (x1 << _SHIFT32) | x0


# return four random 32-bit words stored as uint64 values.
# use counter (tick_low32, tick_high32, element_index, slot<<12 | inner) under key.
# tick is a non-negative int64 plant tick.
# ring is an element index below 2^32, including a ring, laser line, sensor, or sample.
# slot<2^20 separates draws at the same element/tick.
# inner<2^12 separates rejection attempts.
# callers of the public samplers do not set inner.
@nb.njit("UniTuple(uint64, 4)(uint64, int64, int64, int64, int64)", cache=True)
def helper_event_random_words(
    key: np.uint64,  # key = K (1) - random key for this world and process - type uint64 scalar
    ring: int,  # ring = i (1) - index of the ring or lane in this world - type int scalar
    tick: int,  # tick = k (ticks) - time index or independent event counter - type int scalar
    slot: int,  # slot = j (1) - distinct draw at this ring and tick, from zero through SLOT_MAX - type int scalar
    inner: int,  # inner = h (1) - rejection attempt in this draw, from zero through INNER_MAX - type int scalar
) -> tuple[
    np.uint64,  # return[0] = w_0 (1) - 32-bit output word 0 of the counter permutation - type uint64 scalar
    np.uint64,  # return[1] = w_1 (1) - 32-bit output word 1 of the counter permutation - type uint64 scalar
    np.uint64,  # return[2] = w_2 (1) - 32-bit output word 2 of the counter permutation - type uint64 scalar
    np.uint64,  # return[3] = w_3 (1) - 32-bit output word 3 of the counter permutation - type uint64 scalar
]:
    key_u = np.uint64(key)
    tick_u = np.uint64(tick)
    # packing slot and retry index keeps different draws at one tick from reusing a counter.
    word3 = (np.uint64(slot) << _SLOT_SHIFT) | (np.uint64(inner) & _INNER_MASK)
    # both halves of the tick identify time, with separate counter words for the ring and draw.
    return helper_philox_words(tick_u & _MASK32, tick_u >> _SHIFT32, np.uint64(ring), word3, key_u & _MASK32,
                         key_u >> _SHIFT32)


# form an open-interval (0, 1) uniform from 27+26 random bits and a half-LSB offset.
# at the largest input, x+0.5 rounds to 2^53 in float64.
# clamp that case to the largest float below one.
# its probability is 2^-53.
# allowing exactly one would cause a zero denominator in PTRS/BTRS.
# all other values are unchanged.
@nb.njit("float64(uint64, uint64)", cache=True)
def _helper_uniform_from_words(
    a: np.uint64,  # a = a (1) - first 32-bit random word, supplying the high 27 bits - type uint64 scalar
    b: np.uint64,  # b = b (1) - second 32-bit random word, supplying the low 26 bits - type uint64 scalar
) -> (
    float  # return = u (1) - uniform variate strictly between zero and one - type float scalar
):
    # retain 27 high bits from the first word and 26 from the second.
    hi = np.float64(a >> np.uint64(5))
    lo = np.float64(b >> np.uint64(6))
    # the half-unit offset places the value at a bin center and avoids a zero input to logarithms.
    u = (hi * _TWO_26 + lo + 0.5) * _INV_2_53
    # rounding the highest bin center can produce one, so use the nearest interior value.
    return u if u < 1.0 else _ONE_MINUS_ULP


# distributions

# Two independent uniforms in (0, 1) from one Philox call.
@nb.njit("UniTuple(float64, 2)(uint64, int64, int64, int64, int64)", cache=True)
def helper_uniform_pair(
    key: np.uint64,  # key = K (1) - random key for this world and process - type uint64 scalar
    ring: int,  # ring = i (1) - index of the ring or lane in this world - type int scalar
    tick: int,  # tick = k (ticks) - time index or independent event counter - type int scalar
    slot: int,  # slot = j (1) - distinct draw at this ring and tick, from zero through SLOT_MAX - type int scalar
    inner: int,  # inner = h (1) - rejection attempt in this draw, from zero through INNER_MAX - type int scalar
) -> tuple[
    float,  # return[0] = x_0 (1) - uniform on the open unit interval variate from coordinate 0 of the pair - type float scalar
    float,  # return[1] = x_1 (1) - uniform on the open unit interval variate from coordinate 1 of the pair - type float scalar
]:
    # one counter evaluation yields four words, enough for two uniform draws.
    x0, x1, x2, x3 = helper_event_random_words(key, ring, tick, slot, inner)
    # each pair of 32-bit words supplies an independent 53-bit mantissa.
    return (
        _helper_uniform_from_words(x0, x1),
        _helper_uniform_from_words(x2, x3),
    )


# one uniform in (0, 1) for (ring, tick, slot) under `key`.
@nb.njit("float64(uint64, int64, int64, int64)", cache=True)
def helper_uniform_draw(
    key: np.uint64,  # key = K (1) - random key for this world and process - type uint64 scalar
    ring: int,  # ring = i (1) - index of the ring or lane in this world - type int scalar
    tick: int,  # tick = k (ticks) - time index or independent event counter - type int scalar
    slot: int,  # slot = j (1) - distinct draw at this ring and tick, from zero through SLOT_MAX - type int scalar
) -> (
    float  # return = u (1) - uniform variate strictly between zero and one - type float scalar
):
    # the first member of the event’s pair is the convention for a one-sample draw.
    u, _v = helper_uniform_pair(key, ring, tick, slot, 0)
    return u


# Two independent standard normals (Box-Muller on one Philox call).
@nb.njit("UniTuple(float64, 2)(uint64, int64, int64, int64)", cache=True)
def helper_normal_pair(
    key: np.uint64,  # key = K (1) - random key for this world and process - type uint64 scalar
    ring: int,  # ring = i (1) - index of the ring or lane in this world - type int scalar
    tick: int,  # tick = k (ticks) - time index or independent event counter - type int scalar
    slot: int,  # slot = j (1) - distinct draw at this ring and tick, from zero through SLOT_MAX - type int scalar
) -> tuple[
    float,  # return[0] = x_0 (1) - standard normal variate from coordinate 0 of the pair - type float scalar
    float,  # return[1] = x_1 (1) - standard normal variate from coordinate 1 of the pair - type float scalar
]:
    # the Box–Muller transform needs two independent uniform samples inside the open interval.
    u1, u2 = helper_uniform_pair(key, ring, tick, slot, 0)
    # inverting the radial distribution of a pair of normal variables gives this radius.
    r = math.sqrt(-2.0 * math.log(u1))
    # a uniform angle supplies the two independent Cartesian components.
    return (
        r * math.cos(_TWO_PI * u2),
        r * math.sin(_TWO_PI * u2),
    )


# one standard normal N(0, 1) for (ring, tick, slot) under `key`.
@nb.njit("float64(uint64, int64, int64, int64)", cache=True)
def helper_normal_draw(
    key: np.uint64,  # key = K (1) - random key for this world and process - type uint64 scalar
    ring: int,  # ring = i (1) - index of the ring or lane in this world - type int scalar
    tick: int,  # tick = k (ticks) - time index or independent event counter - type int scalar
    slot: int,  # slot = j (1) - distinct draw at this ring and tick, from zero through SLOT_MAX - type int scalar
) -> (
    float  # return = z (1) - standard normal variate - type float scalar
):
    # use the first coordinate so single and paired draws agree for the same event.
    z, _w = helper_normal_pair(key, ring, tick, slot)
    return z


# return an int64 Poisson count with mean lam.
# lam<=0 or NaN returns zero.
# lam>=2^62, including +infinity, saturates at 2^62 to protect int64.
# for lam<10, invert the cumulative distribution using one uniform draw.
# otherwise use PTRS with Hoermann's published constants — Insurance — Mathematics and Economics 12, 39–45, 1993.
# NumPy uses the same constants.
# each rejection attempt uses a distinct inner counter.
# after INNER_MAX+1 attempts, return a normal approximation.
# exhausting the limit is estimated to have probability below 1e-100.
@nb.njit("int64(uint64, int64, int64, int64, float64)", cache=True)
def helper_poisson_count(
    key: np.uint64,  # key = K (1) - random key for this world and process - type uint64 scalar
    ring: int,  # ring = i (1) - index of the ring or lane in this world - type int scalar
    tick: int,  # tick = k (ticks) - time index or independent event counter - type int scalar
    slot: int,  # slot = j (1) - distinct draw at this ring and tick, from zero through SLOT_MAX - type int scalar
    lam: float,  # lam = lambda (counts) - expected number of events in the interval - type float scalar
) -> (
    np.int64  # return = x (counts) - number of events in the interval - type int64 scalar
):
    # a nonpositive or undefined mean has no usable Poisson rate.
    if not (lam > 0.0):
        # this sampler assigns zero events to an invalid or empty interval.
        return np.int64(0)
    # very large means need headroom for later signed count accumulation.
    if lam >= _TWO_62:
        # saturate the count before converting it to signed 64-bit storage.
        return np.int64(_TWO_62_INT)
    # at small means the cumulative Poisson probabilities reach the draw in few steps.
    if lam < 10.0:
        u = helper_uniform_draw(key, ring, tick, slot)
        # start at zero events with its exact Poisson probability.
        p = math.exp(-lam)            # P(X = 0)
        f = p                         # running CDF
        k = 0
        # limit inversion if rounding leaves the cumulative sum just below the draw.
        kmax = int(10.0 * lam + 100.0)
        # move up the distribution until its cumulative mass covers the sampled probability.
        while u > f and k < kmax:
            # each next event count contributes one more probability mass.
            k += 1
            # successive Poisson probabilities have ratio lambda divided by the new count.
            p *= lam / k
            f += p
        # the first count whose cumulative mass covers the draw is the inverse-CDF sample.
        return np.int64(k)
    # PTRS (Hoermann 1993 - the same constants as NumPy random_poisson_ptrs).
    # the one-letter names (a, b, invalpha, vr, u, v, us, k) follow the paper.
    sqrt_lam = math.sqrt(lam)
    log_lam = math.log(lam)
    # these constants shape the transformed-rejection envelope for this mean.
    b = 0.931 + 2.53 * sqrt_lam
    a = -0.059 + 0.02483 * b
    invalpha = 1.1239 + 1.1328 / (b - 3.4)
    vr = 0.9277 - 3.6224 / (b - 2.0)
    # each rejected proposal gets its own event subcounter without consuming another draw slot.
    for inner in range(INNER_MAX + 1):
        uu, v = helper_uniform_pair(key, ring, tick, slot, inner)
        # center the horizontal variate and measure distance from its nearest boundary.
        u = uu - 0.5
        us = 0.5 - abs(u)
        # map the envelope proposal to the candidate integer event count.
        k = math.floor((2.0 * a / us + b) * u + lam + 0.43)
        # the inner rectangle lies entirely under the accepted portion of the envelope.
        if us >= 0.07 and v <= vr:    # fast acceptance
            # a proposal in that rectangle passes without a logarithmic probability calculation.
            return np.int64(k)
        # a negative count is impossible, and the thin outer strip can be rejected immediately.
        if k < 0.0 or (us < 0.013 and v > us):
            # another subcounter supplies a fresh envelope proposal.
            continue
        # outside the squeeze region compare the proposal density with the Poisson mass in log space.
        if ((math.log(v) + math.log(invalpha) - math.log(a / (us * us) + b))
                <= (-lam + k * log_lam - math.lgamma(k + 1.0))):
            # the candidate has passed the full Poisson acceptance test.
            return np.int64(k)
    # exhausting the finite retry counter falls back to a normal draw with the same mean and variance.
    z = helper_normal_draw(key, ring, tick, slot)
    # round the fallback variate to a nonnegative integer count.
    return np.int64(max(0.0, math.floor(lam + sqrt_lam * z + 0.5)))


# draw Binomial(n, p) for n>=1 and 0<p<=0.5.
# for n*p<10, use BINV inversion — Kachitvichyanukul and Schmeiser, CACM 31, 1988.
# otherwise use BTRS — Hoermann, J.
# Statist.
# Comput.
# Simul. 46, 101–110, 1993.
# constants follow the paper, also used by TensorFlow.
# after INNER_MAX+1 rejected candidates, return a normal approximation.
# helper_binomial_count handles endpoints and symmetry.
@nb.njit("int64(uint64, int64, int64, int64, int64, float64)", cache=True)
def _helper_binomial_lower_probability(
    key: np.uint64,  # key = K (1) - random key for this world and process - type uint64 scalar
    ring: int,  # ring = i (1) - index of the ring or lane in this world - type int scalar
    tick: int,  # tick = k (ticks) - time index or independent event counter - type int scalar
    slot: int,  # slot = j (1) - distinct draw at this ring and tick, from zero through SLOT_MAX - type int scalar
    n: int,  # n = n (trials) - number of independent Bernoulli trials - type int scalar
    p: float,  # p = p (1) - success probability per trial - type float scalar
) -> (
    np.int64  # return = x (counts) - number of successful trials - type int64 scalar
):
    # q is the probability of one failed trial.
    q = 1.0 - p
    # for a small expected success count it is cheaper to invert the discrete cumulative distribution.
    if n * p < 10.0:
        # BINV inversion (Kachitvichyanukul and Schmeiser 1988) on one uniform
        u = helper_uniform_draw(key, ring, tick, slot)
        # the success-to-failure odds determine successive binomial masses.
        s = p / q
        # combine the trial count and odds for the probability recurrence.
        a = (n + 1) * s
        # start with the probability of observing zero successes.
        r = math.exp(n * math.log1p(-p))       # P(X = 0) = q**n - log1p keeps full precision when p << 1
        x = 0
        # subtract each mass until the remaining draw lies in the next occupied bin.
        while u > r and x < n:
            # remove the current mass before moving to the next success count.
            u -= r
            x += 1
            # update the mass using the adjacent binomial probability ratio.
            r *= (a / x - s)
        # the occupied bin gives the number of successful trials.
        return np.int64(x)
    # BTRS (Hoermann 1993).
    # the one-letter names (a, b, c, vr, alpha, m, h, u, v, us, k) follow the paper.
    # the proposal width is set by the binomial standard deviation.
    sqrt_npq = math.sqrt(n * p * q)
    # the BTRS constants set the width, center and squeeze bound of the rejection envelope.
    b = 1.15 + 2.53 * sqrt_npq
    a = -0.0873 + 0.0248 * b + 0.01 * p
    c = n * p + 0.5
    vr = 0.92 - 4.2 / b
    alpha = (2.83 + 5.1 / b) * sqrt_npq
    # use log odds and the probability at the mode for a stable acceptance comparison.
    log_p_over_q = math.log(p / q)
    m = math.floor((n + 1) * p)                # the mode
    h = math.lgamma(m + 1.0) + math.lgamma(n - m + 1.0)
    # the subcounter indexes independent retries of the same event.
    for inner in range(INNER_MAX + 1):
        uu, v = helper_uniform_pair(key, ring, tick, slot, inner)
        # center the variate and measure its distance from the edge of the proposal region.
        u = uu - 0.5
        us = 0.5 - abs(u)
        # map a point in the envelope to a possible integer number of successes.
        k = math.floor((2.0 * a / us + b) * u + c)
        # a count outside zero through n has zero binomial probability.
        if k < 0.0 or k > n:
            # discard the out-of-range proposal before accessing its probability.
            continue
        # the inner acceptance rectangle avoids a full log-mass evaluation.
        if us >= 0.07 and v <= vr:             # fast acceptance
            # the proposal is inside the guaranteed acceptance region.
            return np.int64(k)
        # convert the envelope height into the log probability scale of the target distribution.
        lv = math.log(v * alpha / (a / (us * us) + b))
        # compare with the binomial log mass relative to its mode.
        if lv <= h - math.lgamma(k + 1.0) - math.lgamma(n - k + 1.0) + (k - m) * log_p_over_q:
            # the candidate passed the probability-ratio test.
            return np.int64(k)
    # after all distinct retry counters are exhausted, use a normal draw with matching moments.
    z = helper_normal_draw(key, ring, tick, slot)
    # round and clip the approximation to the possible number of successes.
    return np.int64(min(float(n), max(0.0, math.floor(n * p + sqrt_npq * z + 0.5))))


# return an int64 Binomial(n, p) count.
# n<=0 or p<=0, including NaN, returns zero.
# p>=1 returns n.
# use n-Binomial(n, 1-p) when p>0.5.
# see _helper_binomial_lower_probability for the sampling algorithms.
@nb.njit("int64(uint64, int64, int64, int64, int64, float64)", cache=True)
def helper_binomial_count(
    key: np.uint64,  # key = K (1) - random key for this world and process - type uint64 scalar
    ring: int,  # ring = i (1) - index of the ring or lane in this world - type int scalar
    tick: int,  # tick = k (ticks) - time index or independent event counter - type int scalar
    slot: int,  # slot = j (1) - distinct draw at this ring and tick, from zero through SLOT_MAX - type int scalar
    n: int,  # n = n (trials) - number of independent Bernoulli trials - type int scalar
    p: float,  # p = p (1) - success probability per trial - type float scalar
) -> (
    np.int64  # return = x (counts) - number of successful trials - type int64 scalar
):
    # zero trials or a nonpositive or undefined probability yields no counted successes.
    if n <= 0 or not (p > 0.0):
        # the result is deterministic at this endpoint.
        return np.int64(0)
    # all trials succeed when the requested success probability is at least one.
    if p >= 1.0:
        # the upper endpoint returns exactly the number of trials.
        return np.int64(n)
    # count failures when successes are more likely, keeping the core probability at most one half.
    if p > 0.5:
        # subtract the sampled failures from the known number of trials.
        return np.int64(n) - _helper_binomial_lower_probability(key, ring, tick, slot, n, 1.0 - p)
    # the lower-probability sampler can draw the successes directly.
    return _helper_binomial_lower_probability(key, ring, tick, slot, n, p)


# batched helpers (prange over b only)

# out[b, i] = uniform(stream_key(seeds[b], stream), i, tick, slot).
# out - (B, K) float64 - seeds - (B,) int64.
# axes - B = simulated worlds, N = rings or lanes.
@nb.njit(cache=True, parallel=True)
def assembly_uniform_draws(
    out: NDArray[np.float64],  # out = x (1) - destination for samples indexed by world and ring - type float64 ndarray, shape (B,N)
    seeds: NDArray[np.int64],  # seeds = s (1) - seed for each simulated world - type int64 ndarray, shape (B,)
    stream: int,  # stream = stream (1) - integer identifier for the device process or noise source - type int scalar
    tick: int,  # tick = k (ticks) - time index or independent event counter - type int scalar
    slot: int,  # slot = j (1) - distinct draw at this ring and tick, from zero through SLOT_MAX - type int scalar
) -> (
    None  # return = None - write one sample per world and ring to out - type None
):
    # different world rows use separate seeds and can run on different threads.
    for b in nb.prange(out.shape[0]):
        key = helper_world_stream_key(seeds[b], stream)
        # the ring index selects a distinct counter within this world.
        for i in range(out.shape[1]):
            # write this event at its original world and ring indices, independent of scheduling.
            out[b, i] = helper_uniform_draw(key, i, tick, slot)


# out[b, i] = normal(stream_key(seeds[b], stream), i, tick, slot).
# out - (B, K) float64.
# axes - B = simulated worlds, N = rings or lanes.
@nb.njit(cache=True, parallel=True)
def assembly_normal_draws(
    out: NDArray[np.float64],  # out = x (1) - destination for samples indexed by world and ring - type float64 ndarray, shape (B,N)
    seeds: NDArray[np.int64],  # seeds = s (1) - seed for each simulated world - type int64 ndarray, shape (B,)
    stream: int,  # stream = stream (1) - integer identifier for the device process or noise source - type int scalar
    tick: int,  # tick = k (ticks) - time index or independent event counter - type int scalar
    slot: int,  # slot = j (1) - distinct draw at this ring and tick, from zero through SLOT_MAX - type int scalar
) -> (
    None  # return = None - write one sample per world and ring to out - type None
):
    # different world rows use separate seeds and can run on different threads.
    for b in nb.prange(out.shape[0]):
        key = helper_world_stream_key(seeds[b], stream)
        # the ring index selects a distinct counter within this world.
        for i in range(out.shape[1]):
            # write this event at its original world and ring indices, independent of scheduling.
            out[b, i] = helper_normal_draw(key, i, tick, slot)


# out[b, i] = Poisson(lam[b, i]).
# out - (B, K) int64 - lam - (B, K) float64.
# axes - B = simulated worlds, N = rings or lanes.
@nb.njit(cache=True, parallel=True)
def assembly_poisson_counts(
    out: NDArray[np.int64],  # out = x (1) - destination for samples indexed by world and ring - type int64 ndarray, shape (B,N)
    seeds: NDArray[np.int64],  # seeds = s (1) - seed for each simulated world - type int64 ndarray, shape (B,)
    stream: int,  # stream = stream (1) - integer identifier for the device process or noise source - type int scalar
    tick: int,  # tick = k (ticks) - time index or independent event counter - type int scalar
    slot: int,  # slot = j (1) - distinct draw at this ring and tick, from zero through SLOT_MAX - type int scalar
    lam: NDArray[np.float64],  # lam = lambda (counts) - expected number of events in the interval for each ring - type float64 ndarray, shape (B,N)
) -> (
    None  # return = None - write one sample per world and ring to out - type None
):
    # different world rows use separate seeds and can run on different threads.
    for b in nb.prange(out.shape[0]):
        key = helper_world_stream_key(seeds[b], stream)
        # the ring index selects a distinct counter within this world.
        for i in range(out.shape[1]):
            # write this event at its original world and ring indices, independent of scheduling.
            out[b, i] = helper_poisson_count(key, i, tick, slot, lam[b, i])


# out[b, i] = Binomial(n[b, i], p[b, i]).
# out - (B, K) int64 - n - (B, K) int64 - p - (B, K) float64.
# axes - B = simulated worlds, N = rings or lanes.
@nb.njit(cache=True, parallel=True)
def assembly_binomial_counts(
    out: NDArray[np.int64],  # out = x (1) - destination for samples indexed by world and ring - type int64 ndarray, shape (B,N)
    seeds: NDArray[np.int64],  # seeds = s (1) - seed for each simulated world - type int64 ndarray, shape (B,)
    stream: int,  # stream = stream (1) - integer identifier for the device process or noise source - type int scalar
    tick: int,  # tick = k (ticks) - time index or independent event counter - type int scalar
    slot: int,  # slot = j (1) - distinct draw at this ring and tick, from zero through SLOT_MAX - type int scalar
    n: NDArray[np.int64],  # n = n (trials) - number of independent Bernoulli trials for each ring - type int64 ndarray, shape (B,N)
    p: NDArray[np.float64],  # p = p (1) - success probability per trial for each ring - type float64 ndarray, shape (B,N)
) -> (
    None  # return = None - write one sample per world and ring to out - type None
):
    # different world rows use separate seeds and can run on different threads.
    for b in nb.prange(out.shape[0]):
        key = helper_world_stream_key(seeds[b], stream)
        # the ring index selects a distinct counter within this world.
        for i in range(out.shape[1]):
            # write this event at its original world and ring indices, independent of scheduling.
            out[b, i] = helper_binomial_count(key, i, tick, slot, n[b, i], p[b, i])
