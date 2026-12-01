# bit-exact register arithmetic for the fixed-point controller and its array interface.
from __future__ import annotations

import enum
import math

import numba as nb
import numpy as np
from numpy.typing import NDArray

MAX_BITS = 62   # widest format - keeps every sum and every exact product of the allowed operands inside an int64


# Rounding mode of a right shift (drop of fraction bits).
class Rounding(enum.IntEnum):
    FLOOR = 0        # toward -inf - an arithmetic right shift (Verilog >>> on a signed value)
    HALF_UP = 1      # round half toward +inf - (x + half) >>> s
    HALF_EVEN = 2    # convergent rounding (round half to even)
    TOWARD_ZERO = 3  # truncate toward zero
    HALF_AWAY = 4    # round half away from zero


# What happens when a result does not fit its format.
class Overflow(enum.IntEnum):
    WRAP = 0         # two's complement wrap (what RTL does without a saturator)
    SATURATE = 1     # clip to the format range
    CHECKED = 2      # raise OverflowError (use in tests to prove no overflow occurs)


# the mode values as plain integers, for the numba kernels (equal to the Rounding and Overflow members)
_FLOOR, _HALF_UP, _HALF_EVEN, _TOWARD_ZERO, _HALF_AWAY = 0, 1, 2, 3, 4
_WRAP, _SATURATE, _CHECKED = 0, 1, 2
_I64_ONE = np.int64(1)


# scalar kernels

# smallest raw value of a `bits`-wide format.
@nb.njit(cache=True)
def helper_fixed_raw_min(
    bits: int,  # bits = width (bits) - register width including any sign bit - type int scalar
    signed: bool,  # signed = signed format (1) - true for a two’s-complement register - type bool scalar
) -> int:  # return = result (codes) - smallest representable raw integer - type int scalar
    # the high bit has negative weight in two’s complement.
    if signed:
        return -(_I64_ONE << (bits - 1))
    # zero is the smallest unsigned bit pattern.
    return np.int64(0)


# largest raw value of a `bits`-wide format.
@nb.njit(cache=True)
def helper_fixed_raw_max(
    bits: int,  # bits = width (bits) - register width including any sign bit - type int scalar
    signed: bool,  # signed = signed format (1) - true for a two’s-complement register - type bool scalar
) -> int:  # return = result (codes) - largest representable raw integer - type int scalar
    # reserving the high bit for the sign leaves bits-1 positive magnitude bits.
    if signed:
        return (_I64_ONE << (bits - 1)) - 1
    # all bits set gives the unsigned maximum.
    return (_I64_ONE << bits) - 1


# fit raw x into `bits` (signed or not) by WRAP, SATURATE or CHECKED (raises OverflowError).
@nb.njit(cache=True)
def helper_fixed_overflow(
    x: int,  # x = operand (codes) - raw integer before fitting or rescaling - type int scalar
    bits: int,  # bits = width (bits) - register width including any sign bit - type int scalar
    signed: bool,  # signed = signed format (1) - true for a two’s-complement register - type bool scalar
    ovf: int,  # ovf = overflow mode (1) - Overflow selector for values outside the register range - type int scalar
) -> int:  # return = result (codes) - raw integer fitted to the register range - type int scalar
    lo = helper_fixed_raw_min(bits, signed)
    hi = helper_fixed_raw_max(bits, signed)
    # every overflow policy preserves an already representable value.
    if x >= lo and x <= hi:
        return np.int64(x)
    # saturation chooses the nearest endpoint to the out-of-range operand.
    if ovf == _SATURATE:
        return lo if x < lo else hi
    # checked arithmetic reports the first unrepresentable result.
    if ovf == _CHECKED:
        raise OverflowError("fixed-point overflow (Overflow.CHECKED)")
    # the register keeps its low bits, equivalent to reduction modulo 2**bits.
    m = _I64_ONE << bits
    y = np.int64(x) & (m - 1)
    # a set high bit moves a signed residue into the negative half of the range.
    if signed and y >= (m >> 1):
        y -= m
    return y


# round x*2^-s to an integer for 0<=s<=62.
# FLOOR is an arithmetic shift toward negative infinity.
# HALF_UP sends ties toward positive infinity.
# HALF_EVEN sends ties to even.
# TOWARD_ZERO truncates.
# HALF_AWAY sends ties away from zero.
@nb.njit(cache=True)
def helper_fixed_round_shift(
    x: int,  # x = operand (codes) - raw integer before fitting or rescaling - type int scalar
    s: int,  # s = shift (bits) - number of bit positions to shift - type int scalar
    rnd: int,  # rnd = rounding mode (1) - Rounding selector for discarded fractional bits - type int scalar
) -> int:  # return = result (codes) - rounded quotient after division by the power of two - type int scalar
    # only nonnegative shifts within the supported word width are defined.
    if s < 0 or s > MAX_BITS:
        raise ValueError("helper_fixed_round_shift: shift must be in 0..62")
    x = np.int64(x)
    # shifting zero places discards no bits, so every rounding rule agrees.
    if s == 0:
        return x
    # an arithmetic shift rounds a signed quotient down, including for negative values.
    if rnd == _FLOOR:
        return x >> s
    # half a destination code equals 2**(s-1) input codes.
    half = _I64_ONE << (s - 1)
    # adding half a code before flooring sends exact ties upward.
    if rnd == _HALF_UP:
        return (x + half) >> s
    # rounding the magnitude lets both signs use the same away-from-zero tie rule.
    if rnd == _HALF_AWAY:
        # a nonnegative operand already equals its magnitude.
        if x >= 0:
            return (x + half) >> s
        # round the magnitude of a negative operand and restore its sign.
        return -((half - x) >> s)
    # split the operand into a floor quotient and a nonnegative remainder.
    q = x >> s
    r = x - (q << s)          # 0 <= r < 2**s
    # the parity of the floor quotient decides exact half-code ties.
    if rnd == _HALF_EVEN:
        # move to the upper neighbor above halfway or when the lower tie neighbor is odd.
        if r > half or (r == half and (q & 1) == 1):
            q += 1
        # the adjusted quotient is the nearest integer with an even tie winner.
        return q
    # flooring undershoots truncation only for negative nonintegers.
    if rnd == _TOWARD_ZERO:
        # a nonzero remainder distinguishes a negative fraction from an exact integer.
        if x < 0 and r != 0:
            q += 1
        # the corrected quotient now truncates the magnitude.
        return q
    # an unrecognized mode has no defined tie rule.
    raise ValueError("helper_fixed_round_shift: unknown rounding mode")


# x * 2**s fitted into `bits` (0 < s <= 62) - overflow detected before the shift.
@nb.njit(cache=True)
def _helper_fixed_shift_left(
    x: int,  # x = operand (codes) - raw integer before fitting or rescaling - type int scalar
    s: int,  # s = shift (bits) - number of bit positions to shift - type int scalar
    bits: int,  # bits = width (bits) - register width including any sign bit - type int scalar
    signed: bool,  # signed = signed format (1) - true for a two’s-complement register - type bool scalar
    ovf: int,  # ovf = overflow mode (1) - Overflow selector for values outside the register range - type int scalar
) -> int:  # return = result (codes) - left-shifted operand fitted to the register - type int scalar
    lo = helper_fixed_raw_min(bits, signed)
    hi = helper_fixed_raw_max(bits, signed)
    # dividing the register limits by the scale gives the interval safe to shift.
    hi_q = hi >> s
    lo_q = -((-lo) >> s)      # ceil(lo / 2**s)
    # test before shifting so an overflowing machine operation cannot erase the sign.
    if x > hi_q or x < lo_q:
        # the offending endpoint identifies which saturation code to return.
        if ovf == _SATURATE:
            return lo if x < lo_q else hi
        # checked mode reports overflow even when the low bits would fit.
        if ovf == _CHECKED:
            raise OverflowError("fixed-point overflow (Overflow.CHECKED)")
        # use only the destination bits because left shifting cannot move higher bits back down.
        m = _I64_ONE << bits
        y = (np.int64(x) & (m - 1)) << s          # exact modulo 2**64, then wrap to bits
        # interpret the retained bits with the destination signedness.
        return helper_fixed_overflow(y & (m - 1), bits, signed, _WRAP)
    # the interval test guarantees the shifted value fits.
    return np.int64(x) << s


# Re-quantize raw x (frac_in fraction bits) into the format (bits_out, frac_out, signed_out).
@nb.njit(cache=True)
def helper_fixed_cast(
    x: int,  # x = operand (codes) - raw integer before fitting or rescaling - type int scalar
    frac_in: int,  # frac_in = input precision (bits) - fractional bits in the input - type int scalar
    bits_out: int,  # bits_out = width (bits) - destination register width including any sign bit - type int scalar
    frac_out: int,  # frac_out = output precision (bits) - fractional bits in the destination register - type int scalar
    signed_out: bool,  # signed_out = signed output (1) - true for a two’s-complement destination register - type bool scalar
    rnd: int,  # rnd = rounding mode (1) - Rounding selector for discarded fractional bits - type int scalar
    ovf: int,  # ovf = overflow mode (1) - Overflow selector for values outside the register range - type int scalar
) -> int:  # return = result (codes) - rescaled operand in the destination format - type int scalar
    # subtract the fractional widths to count the input bits the destination discards.
    s = frac_in - frac_out
    # equal or lower precision needs a right shift followed by the destination overflow rule.
    if s >= 0:
        return helper_fixed_overflow(helper_fixed_round_shift(x, s, rnd), bits_out, signed_out, ovf)
    # increasing precision appends zero bits and may overflow the destination width.
    return _helper_fixed_shift_left(x, -s, bits_out, signed_out, ovf)


# quantize a float64 value to raw int64 with one scaling, rounding, and overflow decision.
# scale by 2^frac.
# separate the integer floor and fraction before rounding.
# compare rounded values in int64 when |r|<2^63, because float(hi) can round above 53 bits.
# NaN returns zero for wrap/saturate and raises for checked.
# infinity saturates unless checked raises.
# when 2^frac*|v|>=2^115, wrap returns zero because all bits below 2^62 are zero.
# the arithmetic preserves the input float64 value, subject to the declared quantization.
@nb.njit(cache=True)
def packing_fixed_from_float(
    v: float,  # v = real value (1) - value before quantization - type float scalar
    bits: int,  # bits = width (bits) - register width including any sign bit - type int scalar
    frac: int,  # frac = precision (bits) - number of fractional bits in the fixed-point format - type int scalar
    signed: bool,  # signed = signed format (1) - true for a two’s-complement register - type bool scalar
    rnd: int,  # rnd = rounding mode (1) - Rounding selector for discarded fractional bits - type int scalar
    ovf: int,  # ovf = overflow mode (1) - Overflow selector for values outside the register range - type int scalar
) -> int:  # return = result (codes) - quantized integer encoding the input - type int scalar
    # NaN has no ordered value from which to select a register code.
    if math.isnan(v):
        # checked mode reports the undefined conversion.
        if ovf == _CHECKED:
            raise OverflowError("fixed-point conversion of NaN (Overflow.CHECKED)")
        # the other modes assign NaN the designated zero code.
        return np.int64(0)
    lo = helper_fixed_raw_min(bits, signed)
    hi = helper_fixed_raw_max(bits, signed)
    # above this threshold the float spacing is at least 2**62 in raw units.
    if math.isinf(v) or abs(v) >= 2.0 ** (115 - frac):
        # every such magnitude exceeds the largest supported register.
        if ovf == _CHECKED:
            raise OverflowError("fixed-point overflow (Overflow.CHECKED)")
        # infinity has no modular residue, so its sign chooses a rail even in wrap mode.
        if ovf == _SATURATE or math.isinf(v):
            return lo if v < 0.0 else hi
        # a finite value at this spacing has zeros in all supported low bits.
        return np.int64(0)
    # scaling by the binary-point weight expresses the input in raw codes.
    scaled = v * (2.0 ** frac)
    floor_value = np.floor(scaled)
    fraction = scaled - floor_value                  # exact - 0 <= d < 1
    # every rounding rule chooses either the integer floor or its immediate successor.
    if rnd == _FLOOR:
        increment = False
    # half-up selects the upper neighbor at and above the midpoint.
    elif rnd == _HALF_UP:
        increment = fraction >= 0.5
    # a midpoint must land on the even neighbor.
    elif rnd == _HALF_EVEN:
        # subtract twice the integer half to recover parity without a narrowing integer conversion.
        odd = (floor_value - 2.0 * np.floor(0.5 * floor_value)) != 0.0
        increment = fraction > 0.5 or (fraction == 0.5 and odd)
    # for negative nonintegers the upper neighbor lies closer to zero.
    elif rnd == _TOWARD_ZERO:
        increment = scaled < 0.0 and fraction > 0.0
    # the upper neighbor wins an exact tie only on the positive side of zero.
    elif rnd == _HALF_AWAY:
        increment = fraction > 0.5 or (fraction == 0.5 and scaled >= 0.0)
    else:
        # an unrecognized mode has no defined quantization rule.
        raise ValueError("packing_fixed_from_float: unknown rounding mode")
    # move at most one raw code from the floor before fitting the destination register.
    rounded_value = floor_value + 1.0 if increment else floor_value
    # this conservative cutoff leaves room for conversion to a signed machine integer.
    if abs(rounded_value) < 9.2e18:             # below 2**63 - exact conversion, then the integer overflow rule
        return helper_fixed_overflow(np.int64(rounded_value), bits, signed, ovf)
    # even the widest supported register overflows at this magnitude.
    if ovf == _CHECKED:
        raise OverflowError("fixed-point overflow (Overflow.CHECKED)")
    # the sign alone identifies the nearest rail.
    if ovf == _SATURATE:
        return lo if rounded_value < 0.0 else hi
    # reduce in floating point first to avoid overflowing an intermediate int64.
    modulus = 2.0 ** bits                 # |r| >= 2**63 > m - r - m*floor(r/m) is exact (Sterbenz)
    wrapped_value = rounded_value - modulus * np.floor(rounded_value / modulus)
    # signed residues in the upper half denote negative integers.
    if signed and wrapped_value >= 0.5 * modulus:
        wrapped_value -= modulus
    return np.int64(wrapped_value)


# Real value of raw (exact while |raw| < 2**53).
@nb.njit(cache=True)
def packing_fixed_to_float(
    raw: int,  # raw = operand (codes) - signed or unsigned integer at the specified binary point - type int scalar
    frac: int,  # frac = precision (bits) - number of fractional bits in the fixed-point format - type int scalar
) -> float:  # return = result (1) - real value represented by the raw integer - type float scalar
    # each raw code contributes one unit of weight 2**(-frac).
    return float(raw) * (2.0 ** (-frac))


# a + b in one format (same fraction bits), fitted by `ovf`.
@nb.njit(cache=True)
def helper_fixed_add(
    a: int,  # a = left operand (codes) - first raw integer operand - type int scalar
    b: int,  # b = right operand (codes) - second raw integer operand - type int scalar
    bits: int,  # bits = width (bits) - register width including any sign bit - type int scalar
    signed: bool,  # signed = signed format (1) - true for a two’s-complement register - type bool scalar
    ovf: int,  # ovf = overflow mode (1) - Overflow selector for values outside the register range - type int scalar
) -> int:  # return = result (codes) - sum fitted to the register - type int scalar
    # a common binary point lets the raw integers add before applying register overflow.
    return helper_fixed_overflow(np.int64(a) + np.int64(b), bits, signed, ovf)


# a - b in one format (same fraction bits), fitted by `ovf`.
@nb.njit(cache=True)
def helper_fixed_subtract(
    a: int,  # a = left operand (codes) - first raw integer operand - type int scalar
    b: int,  # b = right operand (codes) - second raw integer operand - type int scalar
    bits: int,  # bits = width (bits) - register width including any sign bit - type int scalar
    signed: bool,  # signed = signed format (1) - true for a two’s-complement register - type bool scalar
    ovf: int,  # ovf = overflow mode (1) - Overflow selector for values outside the register range - type int scalar
) -> int:  # return = result (codes) - difference fitted to the register - type int scalar
    # a common binary point lets the raw integers subtract before applying register overflow.
    return helper_fixed_overflow(np.int64(a) - np.int64(b), bits, signed, ovf)


# -a fitted by `ovf` (-min overflows a signed format).
@nb.njit(cache=True)
def helper_fixed_negate(
    a: int,  # a = left operand (codes) - first raw integer operand - type int scalar
    bits: int,  # bits = width (bits) - register width including any sign bit - type int scalar
    signed: bool,  # signed = signed format (1) - true for a two’s-complement register - type bool scalar
    ovf: int,  # ovf = overflow mode (1) - Overflow selector for values outside the register range - type int scalar
) -> int:  # return = result (codes) - additive inverse fitted to the register - type int scalar
    # the additive inverse of the smallest signed code exceeds the positive rail by one.
    return helper_fixed_overflow(-np.int64(a), bits, signed, ovf)


# a * b - exact int64 product at frac_a + frac_b fraction bits, one rounding to frac_out, one overflow step.
# raises ValueError (in every mode) if |a * b| would reach 2**62, which this int64-backed toolkit cannot hold.
@nb.njit(cache=True)
def helper_fixed_multiply(
    a: int,  # a = left operand (codes) - first raw integer operand - type int scalar
    frac_a: int,  # frac_a = left precision (bits) - fractional bits in the first factor - type int scalar
    b: int,  # b = right operand (codes) - second raw integer operand - type int scalar
    frac_b: int,  # frac_b = right precision (bits) - fractional bits in the second factor - type int scalar
    bits_out: int,  # bits_out = width (bits) - destination register width including any sign bit - type int scalar
    frac_out: int,  # frac_out = output precision (bits) - fractional bits in the destination register - type int scalar
    signed_out: bool,  # signed_out = signed output (1) - true for a two’s-complement destination register - type bool scalar
    rnd: int,  # rnd = rounding mode (1) - Rounding selector for discarded fractional bits - type int scalar
    ovf: int,  # ovf = overflow mode (1) - Overflow selector for values outside the register range - type int scalar
) -> int:  # return = result (codes) - product rounded and fitted to the destination format - type int scalar
    a = np.int64(a)
    b = np.int64(b)
    # dividing the product limit by one factor detects overflow before multiplication.
    if a != 0 and abs(b) > ((_I64_ONE << MAX_BITS) - 1) // abs(a):
        raise ValueError("helper_fixed_multiply: exact product exceeds 2**62; use narrower operand formats")
    # multiplying the two binary scales adds their fractional widths.
    return helper_fixed_cast(a * b, frac_a + frac_b, bits_out, frac_out, signed_out, rnd, ovf)


# write a fixed-point dense layer into raw int64 out, shape (O,).
# w has shape (O, I) at frac_w fractional bits.
# x has shape (I,) at frac_x.
# bias has shape (O,) at frac_b.
# accumulate at frac_w+frac_x fractional bits with acc_bits width.
# align bias with helper_fixed_cast.
# fit each product and each added accumulator value using ovf, matching the RTL MAC sequence.
# cast the final accumulator to the output format once.
# when relu is nonzero, clamp negative outputs to zero after that cast.
@nb.njit(cache=True)
def helper_fixed_matvec(
    w: NDArray[np.int64],  # w = w (codes) - weight matrix, shape (outputs, inputs) - type int64 ndarray
    x: NDArray[np.int64],  # x = x (codes) - input vector, length inputs - type int64 ndarray
    bias: NDArray[np.int64],  # bias = bias (codes) - bias vector, length outputs - type int64 ndarray
    frac_w: int,  # frac_w = weight precision (bits) - fractional bits in each weight - type int scalar
    frac_x: int,  # frac_x = input precision (bits) - fractional bits in each input sample - type int scalar
    frac_b: int,  # frac_b = bias precision (bits) - fractional bits in each bias - type int scalar
    acc_bits: int,  # acc_bits = accumulator width (bits) - total width of the signed running sum - type int scalar
    bits_out: int,  # bits_out = width (bits) - destination register width including any sign bit - type int scalar
    frac_out: int,  # frac_out = output precision (bits) - fractional bits in the destination register - type int scalar
    signed_out: bool,  # signed_out = signed output (1) - true for a two’s-complement destination register - type bool scalar
    rnd: int,  # rnd = rounding mode (1) - Rounding selector for discarded fractional bits - type int scalar
    ovf: int,  # ovf = overflow mode (1) - Overflow selector for values outside the register range - type int scalar
    relu: int,  # relu = rectifier enable (1) - nonzero to clamp negative outputs to zero - type int scalar
    out: NDArray[np.int64],  # out = out (codes) - writable result vector, length outputs - type int64 ndarray
) -> None:  # return = None - write one result per output row into out - type None
    # keep every product bit by accumulating at the sum of the fractional widths.
    frac_acc = frac_w + frac_x
    # each output row starts with its own bias aligned to the accumulator scale.
    for o in range(w.shape[0]):
        acc = helper_fixed_cast(bias[o], frac_b, acc_bits, frac_acc, True, rnd, ovf)
        # fit each multiply and add separately to reproduce register overflow at each clocked operation.
        for i in range(w.shape[1]):
            p = helper_fixed_multiply(w[o, i], frac_w, x[i], frac_x, acc_bits, frac_acc, True, rnd, ovf)
            acc = helper_fixed_add(acc, p, acc_bits, True, ovf)
        y = helper_fixed_cast(acc, frac_acc, bits_out, frac_out, signed_out, rnd, ovf)
        # the rectifier tests the quantized output after the final rounding and overflow.
        if relu != 0 and y < 0:
            y = np.int64(0)
        out[o] = y


# array kernels (used by the Python wrappers)

# out[i] = packing_fixed_from_float(v[i], ...) for every i (1-D arrays).
@nb.njit(cache=True)
def _helper_quantize_arr(
    v: NDArray[np.float64],  # v = v (1) - unquantized input vector, length elements - type float64 ndarray
    bits: int,  # bits = width (bits) - register width including any sign bit - type int scalar
    frac: int,  # frac = precision (bits) - number of fractional bits in the fixed-point format - type int scalar
    signed: bool,  # signed = signed format (1) - true for a two’s-complement register - type bool scalar
    rnd: int,  # rnd = rounding mode (1) - Rounding selector for discarded fractional bits - type int scalar
    ovf: int,  # ovf = overflow mode (1) - Overflow selector for values outside the register range - type int scalar
    out: NDArray[np.int64],  # out = out (codes) - writable result vector, length elements - type int64 ndarray
) -> None:  # return = None - write one result per input element into out - type None
    # each real sample rounds independently at the same binary point.
    for i in range(v.size):
        out[i] = packing_fixed_from_float(v[i], bits, frac, signed, rnd, ovf)


# out[i] = helper_fixed_overflow(x[i], ...) for every i (1-D arrays).
@nb.njit(cache=True)
def _helper_overflow_arr(
    x: NDArray[np.int64],  # x = x (codes) - raw input vector, length elements - type int64 ndarray
    bits: int,  # bits = width (bits) - register width including any sign bit - type int scalar
    signed: bool,  # signed = signed format (1) - true for a two’s-complement register - type bool scalar
    ovf: int,  # ovf = overflow mode (1) - Overflow selector for values outside the register range - type int scalar
    out: NDArray[np.int64],  # out = out (codes) - writable result vector, length elements - type int64 ndarray
) -> None:  # return = None - write one result per input element into out - type None
    # apply the register limits independently to each raw code.
    for i in range(x.size):
        out[i] = helper_fixed_overflow(x[i], bits, signed, ovf)


# out[i] = helper_fixed_cast(x[i], ...) for every i (1-D arrays).
@nb.njit(cache=True)
def _helper_cast_arr(
    x: NDArray[np.int64],  # x = x (codes) - raw input vector, length elements - type int64 ndarray
    frac_in: int,  # frac_in = input precision (bits) - fractional bits in the input - type int scalar
    bits_out: int,  # bits_out = width (bits) - destination register width including any sign bit - type int scalar
    frac_out: int,  # frac_out = output precision (bits) - fractional bits in the destination register - type int scalar
    signed_out: bool,  # signed_out = signed output (1) - true for a two’s-complement destination register - type bool scalar
    rnd: int,  # rnd = rounding mode (1) - Rounding selector for discarded fractional bits - type int scalar
    ovf: int,  # ovf = overflow mode (1) - Overflow selector for values outside the register range - type int scalar
    out: NDArray[np.int64],  # out = out (codes) - writable result vector, length elements - type int64 ndarray
) -> None:  # return = None - write one result per input element into out - type None
    # rescale each raw code before applying its destination overflow policy.
    for i in range(x.size):
        out[i] = helper_fixed_cast(x[i], frac_in, bits_out, frac_out, signed_out, rnd, ovf)


# out[i] = helper_fixed_multiply(a[i], ..., b[i], ...) for every i (1-D arrays).
@nb.njit(cache=True)
def _helper_mul_arr(
    a: NDArray[np.int64],  # a = a (codes) - first factor vector, length elements - type int64 ndarray
    frac_a: int,  # frac_a = left precision (bits) - fractional bits in the first factor - type int scalar
    b: NDArray[np.int64],  # b = b (codes) - second factor vector, length elements - type int64 ndarray
    frac_b: int,  # frac_b = right precision (bits) - fractional bits in the second factor - type int scalar
    bits_out: int,  # bits_out = width (bits) - destination register width including any sign bit - type int scalar
    frac_out: int,  # frac_out = output precision (bits) - fractional bits in the destination register - type int scalar
    signed_out: bool,  # signed_out = signed output (1) - true for a two’s-complement destination register - type bool scalar
    rnd: int,  # rnd = rounding mode (1) - Rounding selector for discarded fractional bits - type int scalar
    ovf: int,  # ovf = overflow mode (1) - Overflow selector for values outside the register range - type int scalar
    out: NDArray[np.int64],  # out = out (codes) - writable result vector, length elements - type int64 ndarray
) -> None:  # return = None - write one result per input element into out - type None
    # pair corresponding factors so each product receives its own rounding and overflow decision.
    for i in range(a.size):
        out[i] = helper_fixed_multiply(a[i], frac_a, b[i], frac_b, bits_out, frac_out, signed_out, rnd, ovf)
