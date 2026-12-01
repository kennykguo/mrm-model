# match controller arithmetic across Python, numba, C, and Verilog.
# Python integers do not overflow.
# numba int64 wraps at 64 bits.
# FPGA registers often use 16–48 bits.
# QFormat declares the register width and binary point.
# each operation also declares rounding and overflow, so all implementations can agree bit for bit.
# in TI notation, signed Qm.n has one sign bit, m integer bits, and n fractional bits.
# unsigned UQm.n has m+n bits.
# raw integer r represents r*2^-n.
# in Q7.8, Kp=0.37512 rounds to raw 96, representing 0.375.
# raw 40000 saturates to 32767.
# formats use at most 62 bits.
# exact multiplication also requires suitably narrow operands.
# QFormat wraps scalar kernels for Python arrays.
# fx_overflow selects wrap, saturate, or checked error.
# fx_round_shift selects the rounding rule.
# fx_cast moves the binary point.
# fx_mul forms an exact
# product, rounds once, then applies overflow.
# it rejects |a*b|>=2^62 in every overflow mode.
# fx_matvec fits the accumulator after each addition.
# FxpPi holds a monitor setpoint with fx_pi_update.
# it needs a ring already near lock.
# its C twin is in mrm.sim.bridge and its Verilog twin is tests/hdl/fxp_pi_update.v.
# keep all three bit-exact.
# textbook chapter 17 motivates checking integrator fractional precision.
from __future__ import annotations

import enum
import math
import re
from dataclasses import dataclass

import numba as nb
import numpy as np

__all__ = [
    "Rounding", "Overflow", "QFormat", "MAX_BITS",
    "fx_raw_min", "fx_raw_max", "fx_overflow", "fx_round_shift", "fx_from_float", "fx_to_float", "fx_add", "fx_sub",
    "fx_neg", "fx_mul", "fx_cast", "fx_matvec",
    "quantize", "to_float", "add", "sub", "mul", "cast",
    # the reference fixed-point PI controller
    "fx_pi_update", "fxp_pi_init", "fxp_pi_step", "FxpPi", "pi_float_bound_codes",
]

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
def fx_raw_min(bits, signed):
    if signed:
        return -(_I64_ONE << (bits - 1))
    return np.int64(0)


# largest raw value of a `bits`-wide format.
@nb.njit(cache=True)
def fx_raw_max(bits, signed):
    if signed:
        return (_I64_ONE << (bits - 1)) - 1
    return (_I64_ONE << bits) - 1


# fit raw x into `bits` (signed or not) by WRAP, SATURATE or CHECKED (raises OverflowError).
@nb.njit(cache=True)
def fx_overflow(x, bits, signed, ovf):
    lo = fx_raw_min(bits, signed)
    hi = fx_raw_max(bits, signed)
    if x >= lo and x <= hi:
        return np.int64(x)
    if ovf == _SATURATE:
        return lo if x < lo else hi
    if ovf == _CHECKED:
        raise OverflowError("fixed-point overflow (Overflow.CHECKED)")
    m = _I64_ONE << bits
    y = np.int64(x) & (m - 1)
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
def fx_round_shift(x, s, rnd):
    if s < 0 or s > MAX_BITS:
        raise ValueError("fx_round_shift: shift must be in 0..62")
    x = np.int64(x)
    if s == 0:
        return x
    if rnd == _FLOOR:
        return x >> s
    half = _I64_ONE << (s - 1)
    if rnd == _HALF_UP:
        return (x + half) >> s
    if rnd == _HALF_AWAY:
        if x >= 0:
            return (x + half) >> s
        return -((half - x) >> s)
    q = x >> s
    r = x - (q << s)          # 0 <= r < 2**s
    if rnd == _HALF_EVEN:
        if r > half or (r == half and (q & 1) == 1):
            q += 1
        return q
    if rnd == _TOWARD_ZERO:
        if x < 0 and r != 0:
            q += 1
        return q
    raise ValueError("fx_round_shift: unknown rounding mode")


# x * 2**s fitted into `bits` (0 < s <= 62) - overflow detected before the shift.
@nb.njit(cache=True)
def _shift_left_checked(x, s, bits, signed, ovf):
    lo = fx_raw_min(bits, signed)
    hi = fx_raw_max(bits, signed)
    hi_q = hi >> s
    lo_q = -((-lo) >> s)      # ceil(lo / 2**s)
    if x > hi_q or x < lo_q:
        if ovf == _SATURATE:
            return lo if x < lo_q else hi
        if ovf == _CHECKED:
            raise OverflowError("fixed-point overflow (Overflow.CHECKED)")
        m = _I64_ONE << bits
        y = (np.int64(x) & (m - 1)) << s          # exact modulo 2**64, then wrap to bits
        return fx_overflow(y & (m - 1), bits, signed, _WRAP)
    return np.int64(x) << s


# Re-quantize raw x (frac_in fraction bits) into the format (bits_out, frac_out, signed_out).
@nb.njit(cache=True)
def fx_cast(x, frac_in, bits_out, frac_out, signed_out, rnd, ovf):
    s = frac_in - frac_out
    if s >= 0:
        return fx_overflow(fx_round_shift(x, s, rnd), bits_out, signed_out, ovf)
    return _shift_left_checked(x, -s, bits_out, signed_out, ovf)


# quantize a float64 value to raw int64 with one scaling, rounding, and overflow decision.
# scale by 2^frac.
# separate the integer floor and fraction before rounding.
# compare rounded values in int64 when |r|<2^63, because float(hi) can round above 53 bits.
# NaN returns zero for wrap/saturate and raises for checked.
# infinity saturates unless checked raises.
# when 2^frac*|v|>=2^115, wrap returns zero because all bits below 2^62 are zero.
# the arithmetic preserves the input float64 value, subject to the declared quantization.
@nb.njit(cache=True)
def fx_from_float(v, bits, frac, signed, rnd, ovf):
    if math.isnan(v):
        if ovf == _CHECKED:
            raise OverflowError("fixed-point conversion of NaN (Overflow.CHECKED)")
        return np.int64(0)
    lo = fx_raw_min(bits, signed)
    hi = fx_raw_max(bits, signed)
    if math.isinf(v) or abs(v) >= 2.0 ** (115 - frac):
        if ovf == _CHECKED:
            raise OverflowError("fixed-point overflow (Overflow.CHECKED)")
        if ovf == _SATURATE or math.isinf(v):
            return lo if v < 0.0 else hi
        return np.int64(0)
    scaled = v * (2.0 ** frac)
    floor_value = np.floor(scaled)
    fraction = scaled - floor_value                  # exact - 0 <= d < 1
    if rnd == _FLOOR:
        rounded_value = floor_value
    elif rnd == _HALF_UP:
        rounded_value = floor_value + 1.0 if fraction >= 0.5 else floor_value
    elif rnd == _HALF_EVEN:
        odd = (floor_value - 2.0 * np.floor(0.5 * floor_value)) != 0.0
        rounded_value = floor_value + 1.0 if (fraction > 0.5 or (fraction == 0.5 and odd)) else floor_value
    elif rnd == _TOWARD_ZERO:
        rounded_value = floor_value + 1.0 if (scaled < 0.0 and fraction > 0.0) else floor_value
    elif rnd == _HALF_AWAY:
        if scaled >= 0.0:
            rounded_value = floor_value + 1.0 if fraction >= 0.5 else floor_value
        else:
            rounded_value = floor_value + 1.0 if fraction > 0.5 else floor_value
    else:
        raise ValueError("fx_from_float: unknown rounding mode")
    if abs(rounded_value) < 9.2e18:             # below 2**63 - exact conversion, then the integer overflow rule
        return fx_overflow(np.int64(rounded_value), bits, signed, ovf)
    if ovf == _CHECKED:
        raise OverflowError("fixed-point overflow (Overflow.CHECKED)")
    if ovf == _SATURATE:
        return lo if rounded_value < 0.0 else hi
    modulus = 2.0 ** bits                 # |r| >= 2**63 > m - r - m*floor(r/m) is exact (Sterbenz)
    wrapped_value = rounded_value - modulus * np.floor(rounded_value / modulus)
    if signed and wrapped_value >= 0.5 * modulus:
        wrapped_value -= modulus
    return np.int64(wrapped_value)


# Real value of raw (exact while |raw| < 2**53).
@nb.njit(cache=True)
def fx_to_float(raw, frac):
    return float(raw) * (2.0 ** (-frac))


# a + b in one format (same fraction bits), fitted by `ovf`.
@nb.njit(cache=True)
def fx_add(a, b, bits, signed, ovf):
    return fx_overflow(np.int64(a) + np.int64(b), bits, signed, ovf)


# a - b in one format (same fraction bits), fitted by `ovf`.
@nb.njit(cache=True)
def fx_sub(a, b, bits, signed, ovf):
    return fx_overflow(np.int64(a) - np.int64(b), bits, signed, ovf)


# -a fitted by `ovf` (-min overflows a signed format).
@nb.njit(cache=True)
def fx_neg(a, bits, signed, ovf):
    return fx_overflow(-np.int64(a), bits, signed, ovf)


# a * b - exact int64 product at frac_a + frac_b fraction bits, one rounding to frac_out, one overflow step.
# raises ValueError (in every mode) if |a * b| would reach 2**62, which this int64-backed toolkit cannot hold.
@nb.njit(cache=True)
def fx_mul(a, frac_a, b, frac_b, bits_out, frac_out, signed_out, rnd, ovf):
    a = np.int64(a)
    b = np.int64(b)
    if a != 0 and abs(b) > ((_I64_ONE << MAX_BITS) - 1) // abs(a):
        raise ValueError("fx_mul: exact product exceeds 2**62; use narrower operand formats")
    return fx_cast(a * b, frac_a + frac_b, bits_out, frac_out, signed_out, rnd, ovf)


# write a fixed-point dense layer into raw int64 out, shape (O,).
# w has shape (O, I) at frac_w fractional bits.
# x has shape (I,) at frac_x.
# bias has shape (O,) at frac_b.
# accumulate at frac_w+frac_x fractional bits with acc_bits width.
# align bias with fx_cast.
# fit each product and each added accumulator value using ovf, matching the RTL MAC sequence.
# cast the final accumulator to the output format once.
# when relu is nonzero, clamp negative outputs to zero after that cast.
@nb.njit(cache=True)
def fx_matvec(w, x, bias, frac_w, frac_x, frac_b, acc_bits, bits_out, frac_out, signed_out, rnd, ovf, relu, out):
    frac_acc = frac_w + frac_x
    for o in range(w.shape[0]):
        acc = fx_cast(bias[o], frac_b, acc_bits, frac_acc, True, rnd, ovf)
        for i in range(w.shape[1]):
            p = fx_mul(w[o, i], frac_w, x[i], frac_x, acc_bits, frac_acc, True, rnd, ovf)
            acc = fx_add(acc, p, acc_bits, True, ovf)
        y = fx_cast(acc, frac_acc, bits_out, frac_out, signed_out, rnd, ovf)
        if relu != 0 and y < 0:
            y = np.int64(0)
        out[o] = y


# array kernels (used by the Python wrappers)

# out[i] = fx_from_float(v[i], ...) for every i (1-D arrays).
@nb.njit(cache=True)
def _quantize_arr(v, bits, frac, signed, rnd, ovf, out):
    for i in range(v.size):
        out[i] = fx_from_float(v[i], bits, frac, signed, rnd, ovf)


# out[i] = fx_overflow(x[i], ...) for every i (1-D arrays).
@nb.njit(cache=True)
def _overflow_arr(x, bits, signed, ovf, out):
    for i in range(x.size):
        out[i] = fx_overflow(x[i], bits, signed, ovf)


# out[i] = fx_cast(x[i], ...) for every i (1-D arrays).
@nb.njit(cache=True)
def _cast_arr(x, frac_in, bits_out, frac_out, signed_out, rnd, ovf, out):
    for i in range(x.size):
        out[i] = fx_cast(x[i], frac_in, bits_out, frac_out, signed_out, rnd, ovf)


# out[i] = fx_mul(a[i], ..., b[i], ...) for every i (1-D arrays).
@nb.njit(cache=True)
def _mul_arr(a, frac_a, b, frac_b, bits_out, frac_out, signed_out, rnd, ovf, out):
    for i in range(a.size):
        out[i] = fx_mul(a[i], frac_a, b[i], frac_b, bits_out, frac_out, signed_out, rnd, ovf)


# Python wrappers

_QFORMAT_RE = re.compile(r"^\s*(U?)Q(\d+)\.(\d+)\s*$", re.IGNORECASE)     # 'Q7.8', 'UQ8.8'


# the integer value of a Rounding or Overflow mode given by name ('half_even') or by value.
def _mode(value, enum_cls) -> int:
    if isinstance(value, str):
        try:
            return int(enum_cls[value.upper()])
        except KeyError:
            raise ValueError(f"unknown {enum_cls.__name__} {value!r}; use one of {[m.name.lower() for m in enum_cls]}")
    return int(enum_cls(value))


# declare TI fixed-point notation — signed Qm.n uses 1+m+n bits, unsigned UQm.n uses m+n.
@dataclass(frozen=True)
class QFormat:
    int_bits: int
    frac_bits: int
    signed: bool = True

    def __post_init__(self):
        if self.int_bits < 0 or self.frac_bits < 0:
            raise ValueError(f"{self}: int_bits and frac_bits must be >= 0")
        if not 1 <= self.bits <= MAX_BITS:
            raise ValueError(f"{self}: total width {self.bits} outside 1..{MAX_BITS} bits")

    # Parse 'Q7.8' (signed, 16 bits) or 'UQ8.8' (unsigned, 16 bits).
    @classmethod
    def parse(cls, text: str) -> "QFormat":
        match = _QFORMAT_RE.match(text)
        if not match:
            raise ValueError(f"cannot parse Q format {text!r}; expected 'Qm.n' or 'UQm.n'")
        return cls(int(match.group(2)), int(match.group(3)), signed=not match.group(1))

    def __str__(self) -> str:
        return f"{'' if self.signed else 'U'}Q{self.int_bits}.{self.frac_bits}"

    # Total width in bits.
    @property
    def bits(self) -> int:
        return self.int_bits + self.frac_bits + (1 if self.signed else 0)

    # smallest raw value.
    @property
    def raw_min(self) -> int:
        return -(1 << (self.bits - 1)) if self.signed else 0

    # largest raw value.
    @property
    def raw_max(self) -> int:
        return (1 << (self.bits - 1)) - 1 if self.signed else (1 << self.bits) - 1

    # value of one LSB, 2**-frac_bits.
    @property
    def lsb(self) -> float:
        return 2.0 ** -self.frac_bits

    # smallest real value, raw_min * lsb.
    @property
    def min_value(self) -> float:
        return self.raw_min * self.lsb

    # largest real value, raw_max * lsb.
    @property
    def max_value(self) -> float:
        return self.raw_max * self.lsb

    # Real value(s) -> raw int64 (scalar in, int out - array in, int64 array out).
    def quantize(self, v, rounding="half_even", overflow="saturate"):
        return quantize(v, self, rounding, overflow)

    # Raw value(s) -> real value(s).
    def to_float(self, raw):
        return to_float(raw, self)

    # fit raw integer(s) of any size into this format by wrap, saturate or checked.
    def fit(self, raw, overflow="saturate"):
        arr = np.atleast_1d(np.asarray(raw, dtype=np.int64))
        out = np.empty(arr.shape, dtype=np.int64)       # row-major, so out.ravel() is a view the kernel writes into
        _overflow_arr(arr.ravel(), self.bits, self.signed, _mode(overflow, Overflow), out.ravel())
        return _scalar_or_array(out.reshape(arr.shape), raw)


# a Python int when the input `like` was a scalar, else the array.
def _scalar_or_array(arr: np.ndarray, like):
    return int(arr.reshape(-1)[0]) if np.ndim(like) == 0 else arr


# Real value(s) -> raw int64 in `fmt`.
def quantize(v, fmt: QFormat, rounding="half_even", overflow="saturate"):
    arr = np.atleast_1d(np.asarray(v, dtype=np.float64))
    out = np.empty(arr.shape, dtype=np.int64)
    _quantize_arr(arr.ravel(), fmt.bits, fmt.frac_bits, fmt.signed, _mode(rounding, Rounding),
                  _mode(overflow, Overflow), out.ravel())
    return _scalar_or_array(out, v)


# Raw value(s) in `fmt` -> real value(s).
def to_float(raw, fmt: QFormat):
    r = np.asarray(raw, dtype=np.int64).astype(np.float64) * fmt.lsb
    return float(r) if np.ndim(raw) == 0 else r


# Raw a + b in one format.
def add(a, b, fmt: QFormat, overflow="saturate"):
    s = np.asarray(a, dtype=np.int64) + np.asarray(b, dtype=np.int64)
    return fmt.fit(s if np.ndim(s) else int(s), overflow)


# Raw a - b in one format.
def sub(a, b, fmt: QFormat, overflow="saturate"):
    s = np.asarray(a, dtype=np.int64) - np.asarray(b, dtype=np.int64)
    return fmt.fit(s if np.ndim(s) else int(s), overflow)


# Raw a (in fa) times raw b (in fb), rounded and fitted into `out`.
def mul(a, fa: QFormat, b, fb: QFormat, out: QFormat, rounding="half_even", overflow="saturate"):
    if fa.bits + fb.bits > MAX_BITS:
        raise ValueError(f"{fa} x {fb}: operand widths {fa.bits} + {fb.bits} exceed {MAX_BITS}; the exact product "
                         "would not fit an int64")
    aa, bb = np.broadcast_arrays(np.atleast_1d(np.asarray(a, dtype=np.int64)),
                                 np.atleast_1d(np.asarray(b, dtype=np.int64)))
    aa, bb = np.ascontiguousarray(aa), np.ascontiguousarray(bb)
    res = np.empty(aa.shape, dtype=np.int64)
    _mul_arr(aa.ravel(), fa.frac_bits, bb.ravel(), fb.frac_bits, out.bits, out.frac_bits, out.signed,
             _mode(rounding, Rounding), _mode(overflow, Overflow), res.ravel())
    return int(res.reshape(-1)[0]) if (np.ndim(a) == 0 and np.ndim(b) == 0) else res


# Re-quantize raw x from `fin` to `fout`.
def cast(x, fin: QFormat, fout: QFormat, rounding="half_even", overflow="saturate"):
    arr = np.atleast_1d(np.asarray(x, dtype=np.int64))
    res = np.empty(arr.shape, dtype=np.int64)
    _cast_arr(np.ascontiguousarray(arr).ravel(), fin.frac_bits, fout.bits, fout.frac_bits, fout.signed,
              _mode(rounding, Rounding), _mode(overflow, Overflow), res.ravel())
    return _scalar_or_array(res, x)


# the reference fixed-point PI controller
# FxpPi is the controller of the golden vectors (mrm.sim.vectors), of the binary bridge reference (mrm.sim.bridge, whose C twin is C_FXP_PI_SOURCE) and of the Verilog twin in tests/hdl/.
# keep the three bit-exact.

from mrm.control import api                                # noqa: E402  (api never imports fxp: no cycle)
from mrm.core.channels import ActId, ObsId                 # noqa: E402

_ERROR_BITS = 17      # e = y - y_set for a 16-bit ADC - [-65535, 65535] needs 17 signed bits


# return (heater_code, next_integrator_raw) for one fixed-point positional PI update.
# e=y-y_set uses ADC codes, signed Q16.0 for a 16-bit ADC.
# kp and ki use frac fractional bits.
# gains convert ADC-code error to heater codes.
# ki is per update.
# integ uses the same fractional bits in an acc_bits-wide signed register.
# u0 is the handoff heater code.
# lo/hi bound the output.
# 1.
# saturate integ+ki*e to the accumulator width.
# 2.
# clamp the integrator to [(lo-u0)*2^frac, (hi-u0)*2^frac] for anti-windup.
# 3.
# form u0*2^frac+kp*e+integrator exactly, then round away frac fractional bits using rnd.
# 4.
# clamp the result to the heater code range.
# FxpPi checks 17+gain_bits<=62 and acc_bits+1<=62 so products and sums fit int64.
# the C and Verilog twins apply these same four quantization steps.
@nb.njit(cache=True)
def fx_pi_update(e, integ, kp, ki, u0, frac, acc_bits, lo, hi, rnd):
    next_integrator_raw = fx_overflow(np.int64(integ) + np.int64(e) * np.int64(ki), acc_bits, True, _SATURATE)
    i_lo = (np.int64(lo) - np.int64(u0)) << frac
    i_hi = (np.int64(hi) - np.int64(u0)) << frac
    if next_integrator_raw < i_lo:
        next_integrator_raw = i_lo
    elif next_integrator_raw > i_hi:
        next_integrator_raw = i_hi
    output_raw = (np.int64(u0) << frac) + np.int64(e) * np.int64(kp) + next_integrator_raw
    heater_code = fx_round_shift(output_raw, frac, rnd)
    if heater_code < lo:
        heater_code = np.int64(lo)
    elif heater_code > hi:
        heater_code = np.int64(hi)
    return heater_code, next_integrator_raw


# p_i64 of the compiled controller (indices).
# the *_OFF entries are offsets in obs_i64 / act_i64 (-1 = absent).
_P_N_RINGS = 0          # N
_P_LATEST_OFF = 1       # tx.monitor.latest (ADC codes)
_P_NEW_OFF = 2          # its new-sample flags
_P_VALID_OFF = 3        # monitor_valid
_P_APPLIED_OFF = 4      # tx.heater.applied (the latched heater DAC register)
_P_HEATER_OFF = 5       # tx.heater in act_i64
_P_KP = 6               # kp raw, at F fraction bits (_P_FRAC)
_P_KI = 7               # ki raw, at F fraction bits (_P_FRAC)
_P_FRAC = 8             # fraction bits F of the gains and the integrator
_P_ACC_BITS = 9         # width of the integrator register
_P_CODE_MIN = 10        # smallest heater code
_P_CODE_MAX = 11        # largest heater code
_P_ROUNDING = 12        # output rounding mode (a Rounding value)
_P_N_SETPOINTS = 13     # 0 (capture mode), 1 (one for every ring) or N
_P_SETPOINTS = 14       # N set-points follow (ADC codes, filled from the user list)
# the user integers of spec_i64 (FxpPi.__init__ writes them in this order)
_U_KP, _U_KI, _U_FRAC, _U_ACC_BITS, _U_ROUNDING, _U_N_SETPOINTS, _U_SETPOINTS = 0, 1, 2, 3, 4, 5, 6
# s_i64 = [started flag, then _S_N_BLOCKS blocks of N values]
_S_STARTED = 0          # 0 until the first step has set the per-ring state
_S_BLOCKS = 1           # index where the per-ring blocks start
_S_N_BLOCKS = 5         # number of per-ring blocks
# block index k of each per-ring state - ring i of block k is s_i64[_S_BLOCKS + k * N + i] -
_S_CAPTURED = 0         # 1 once the ring has its set-point
_S_Y_SET = 1            # set-point, ADC codes
_S_U0 = 2               # hand-off heater code - tx.heater.applied at the first step, else the held command
_S_INTEGRATOR = 3       # integrator, at F fraction bits
_S_OUTPUT = 4           # last heater code written
_LATEST_ID, _VALID_ID = int(ObsId.TX_MONITOR_LATEST), int(ObsId.MONITOR_VALID)
_APPLIED_ID, _HEATER_ID = int(ObsId.TX_HEATER_APPLIED), int(ActId.TX_HEATER)


# compiled-ABI init of `FxpPi`.
# User integers - [kp, ki, frac, acc_bits, rnd, n_set, setpoints...].
@nb.njit(cache=True)
def fxp_pi_init(spec_i64, spec_f64):
    n_rings = spec_i64[api.SPEC_I_N_RINGS]
    params = np.zeros(_P_SETPOINTS + n_rings, dtype=np.int64)
    params[_P_N_RINGS] = n_rings
    params[_P_LATEST_OFF] = api.helper_sensor_channel_offset(spec_i64, _LATEST_ID)
    params[_P_NEW_OFF] = api.helper_new_sample_flags_offset(spec_i64, _LATEST_ID)
    params[_P_VALID_OFF] = api.helper_sensor_channel_offset(spec_i64, _VALID_ID)
    params[_P_APPLIED_OFF] = api.helper_sensor_channel_offset(spec_i64, _APPLIED_ID)
    params[_P_HEATER_OFF] = api.helper_actuator_channel_offset(spec_i64, _HEATER_ID)
    if params[_P_LATEST_OFF] < 0 or params[_P_NEW_OFF] < 0 or params[_P_HEATER_OFF] < 0:
        raise ValueError("FxpPi needs tx.monitor.latest (with its new-sample flags) and tx.heater")
    params[_P_KP] = api.helper_integer_controller_parameter(spec_i64, _U_KP)
    params[_P_KI] = api.helper_integer_controller_parameter(spec_i64, _U_KI)
    params[_P_FRAC] = api.helper_integer_controller_parameter(spec_i64, _U_FRAC)
    params[_P_ACC_BITS] = api.helper_integer_controller_parameter(spec_i64, _U_ACC_BITS)
    params[_P_ROUNDING] = api.helper_integer_controller_parameter(spec_i64, _U_ROUNDING)
    n_set = api.helper_integer_controller_parameter(spec_i64, _U_N_SETPOINTS)
    if n_set != 0 and n_set != 1 and n_set != n_rings:
        raise ValueError("FxpPi: setpoint_codes must be None, one value or one per ring")
    params[_P_N_SETPOINTS] = n_set
    for i in range(n_rings):
        if n_set == 1:
            params[_P_SETPOINTS + i] = api.helper_integer_controller_parameter(spec_i64, _U_SETPOINTS)
        elif n_set == n_rings:
            params[_P_SETPOINTS + i] = api.helper_integer_controller_parameter(spec_i64, _U_SETPOINTS + i)
    params[_P_CODE_MIN] = spec_i64[api.SPEC_I_HEATER_MIN]
    params[_P_CODE_MAX] = spec_i64[api.SPEC_I_HEATER_MAX]
    state = np.zeros(_S_BLOCKS + _S_N_BLOCKS * n_rings, dtype=np.int64)
    return params, np.zeros(0), state, np.zeros(0)


# update each ring once when its latest monitor sample is new and valid.
# initialize u0 from the applied heater register, or the held command when readback is absent.
# start the integrator at zero.
# take user setpoints or capture each ring's first new valid sample.
# a captured first sample sets the target without running PI.
# missing or invalid samples hold output.
# write every held heater output on every step, matching C/RTL without relying on action prefill.
@nb.njit(cache=True)
def fxp_pi_step(p, pf, s, sf, obs, act):
    n_rings = p[_P_N_RINGS]
    if s[_S_STARTED] == 0:
        for i in range(n_rings):
            u0 = obs[p[_P_APPLIED_OFF] + i] if p[_P_APPLIED_OFF] >= 0 else act[p[_P_HEATER_OFF] + i]
            s[_S_BLOCKS + _S_U0 * n_rings + i] = u0
            s[_S_BLOCKS + _S_OUTPUT * n_rings + i] = u0
            s[_S_BLOCKS + _S_INTEGRATOR * n_rings + i] = 0
            if p[_P_N_SETPOINTS] > 0:
                s[_S_BLOCKS + _S_CAPTURED * n_rings + i] = 1
                s[_S_BLOCKS + _S_Y_SET * n_rings + i] = p[_P_SETPOINTS + i]
        s[_S_STARTED] = 1
    for i in range(n_rings):
        update = obs[p[_P_NEW_OFF] + i] != 0 and (p[_P_VALID_OFF] < 0 or obs[p[_P_VALID_OFF] + i] != 0)
        if update:
            y = obs[p[_P_LATEST_OFF] + i]
            if s[_S_BLOCKS + _S_CAPTURED * n_rings + i] == 0:          # capture mode - the first sample is the set-point
                s[_S_BLOCKS + _S_Y_SET * n_rings + i] = y
                s[_S_BLOCKS + _S_CAPTURED * n_rings + i] = 1
            else:
                error = y - s[_S_BLOCKS + _S_Y_SET * n_rings + i]
                heater_code, next_integrator_raw = fx_pi_update(error, s[_S_BLOCKS + _S_INTEGRATOR * n_rings + i],
                    p[_P_KP], p[_P_KI],
                                    s[_S_BLOCKS + _S_U0 * n_rings + i], p[_P_FRAC], p[_P_ACC_BITS], p[_P_CODE_MIN],
                                    p[_P_CODE_MAX], p[_P_ROUNDING])
                s[_S_BLOCKS + _S_INTEGRATOR * n_rings + i] = next_integrator_raw
                s[_S_BLOCKS + _S_OUTPUT * n_rings + i] = heater_code
        # the output register is driven every step (as in C / RTL)
        act[p[_P_HEATER_OFF] + i] = s[_S_BLOCKS + _S_OUTPUT * n_rings + i]


# bound fixed-versus-float output error in heater codes on the same input sequence.
# with F fractional bits, gain errors are at most 2^-(F+1) under nearest rounding.
# exact products/sums and 1-Lipschitz clamps give pre-rounding error
# d = 2^-(F+1)*(sum_j(abs(e_j)) + abs(e_k)).
# two output roundings add at most one code.
# return 1+d.
# abs_e_sum includes the current update.
# abs_e is its error magnitude, both in ADC codes.
# require the same u0, setpoint, and integrator clamp in the float twin.
# the entire clamp range (hi-lo)*2^F must fit the accumulator, as for default Q19.20 with a 16-bit heater.
# a narrower accumulator can saturate first and invalidate the bound.
# neglect about 1e-11 code of float64 rounding.
# this bound is derived here.
# test_vectors_equivalence demonstrates the integrator precision failure discussed in textbook chapter 17.
def pi_float_bound_codes(abs_e_sum: float, abs_e: float, frac_bits: int) -> float:
    return 1.0 + 2.0 ** (-(int(frac_bits) + 1)) * (float(abs_e_sum) + float(abs_e))


# hold a monitor setpoint with the same fixed-point code on compiled and Python paths.
# use e=y-y_set from tx.monitor.latest.
# positive gains lock on the drop-power flank with dy/dcode<0.
# start at a lock, for example heater_code='locked_steady_state' with settle=True.
# this controller
# captures or accepts a setpoint.
# it does not sweep for a peak or reacquire after losing lock.
# kp and ki use heater codes per ADC code.
# ki is per controller update.
# default gains 0.0193/0.0148 are design choices for nominal g26, not general physical constants.
# they use a 2.5 kHz crossover, 13 us PI zero, and measured |dy/dcode|=10.6 with self-heating relief.
# the heater-error loop gain is 2*pi*2500*13e-6=0.204, with T/T_i=10/13.
# gain_format defaults to Q3.20, signed 24 bits.
# acc_format defaults to Q19.20, signed 40 bits.
# both use the same fractional width, default 20.
# output rounding defaults to half_up, matching RTL.
# setpoint_codes accepts None to capture the first valid sample, one code, or one per ring.
# latency_ticks sets the digital pipeline depth.
class FxpPi(api.CompiledController):
    def __init__(self, kp: float = 0.0193, ki: float = 0.0148, *, gain_format: str = "Q3.20",
                 acc_format: str = "Q19.20", rounding: str = "half_up", setpoint_codes=None, latency_ticks: int = 0,
                 name: str = "fxp_pi"):
        gain_fmt, acc_fmt = QFormat.parse(gain_format), QFormat.parse(acc_format)
        if not (gain_fmt.signed and acc_fmt.signed):
            raise ValueError("FxpPi: gain and accumulator formats must be signed (Qm.n)")
        if gain_fmt.frac_bits != acc_fmt.frac_bits:
            raise ValueError(f"FxpPi: gain {gain_fmt} and accumulator {acc_fmt} must have the same fraction bits")
        if _ERROR_BITS + gain_fmt.bits > MAX_BITS or acc_fmt.bits + 1 > MAX_BITS or gain_fmt.frac_bits > 40:
            raise ValueError(f"FxpPi: {gain_fmt} x 17-bit error or {acc_fmt} would not stay exact in int64")
        self.gain_format, self.acc_format = gain_fmt, acc_fmt
        self.frac_bits = gain_fmt.frac_bits
        self.rounding = Rounding[rounding.upper()] if isinstance(rounding, str) else Rounding(rounding)
        self.kp, self.ki = float(kp), float(ki)
        # CHECKED - a gain outside its format is a design error, not something to saturate silently
        self.kp_raw = int(quantize(self.kp, gain_fmt, "half_even", "checked"))
        self.ki_raw = int(quantize(self.ki, gain_fmt, "half_even", "checked"))
        if setpoint_codes is None:
            setpoints: list[int] = []
        else:
            setpoints = [int(x) for x in np.atleast_1d(np.asarray(setpoint_codes)).ravel()]
        self.setpoint_codes = None if setpoint_codes is None else tuple(setpoints)
        user = [self.kp_raw, self.ki_raw, self.frac_bits, acc_fmt.bits, int(self.rounding), len(setpoints), *setpoints]
        super().__init__(name, fxp_pi_init, fxp_pi_step, params_i64=user, latency_ticks=latency_ticks)

    # Registry entry point (`mrm.control.registry.create('mrm.control.fxp:FxpPi', params)`).
    @classmethod
    def from_params(cls, params) -> "FxpPi":
        return cls(**dict(params or {}))

    # CompiledController.reset, after checking the exactness premise of `fx_pi_update` on this spec -
    # the monitor codes span < 2^16, so e = y - y_set fits the 17 signed bits the constructor sized the int64
    # products for (an 18-bit ADC would need a narrower gain format).
    def reset(self, spec) -> None:
        monitor_channel = spec.channels.get("tx.monitor.latest")
        if monitor_channel is None or "tx.heater" not in spec.channels:
            raise ValueError("FxpPi needs tx.monitor.latest exposed and tx.heater bound to the controller")
        if int(monitor_channel.max) - int(monitor_channel.min) >= 1 << (_ERROR_BITS - 1):
            raise ValueError(f"FxpPi: monitor range [{monitor_channel.min}, {monitor_channel.max}] needs errors wider than {_ERROR_BITS} "
                             f"bits")
        super().reset(spec)

    # the quantized kp (real value).
    @property
    def kp_q(self) -> float:
        return self.kp_raw * 2.0 ** -self.frac_bits

    # the quantized ki (real value).
    @property
    def ki_q(self) -> float:
        return self.ki_raw * 2.0 ** -self.frac_bits

    # Formats and raw parameters (for the vectors' metadata and the C / Verilog twins).
    def describe(self) -> dict:
        return {"controller": "fxp_pi", "kp": self.kp, "ki": self.ki, "kp_raw": self.kp_raw, "ki_raw": self.ki_raw,
                "frac_bits": self.frac_bits, "gain_format": str(self.gain_format),
                "acc_format": str(self.acc_format), "acc_bits": self.acc_format.bits,
                "rounding": self.rounding.name.lower(), "setpoint_codes": self.setpoint_codes,
                "latency_ticks": self.latency_ticks}
