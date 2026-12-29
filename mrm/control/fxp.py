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
# helper_fixed_overflow selects wrap, saturate, or checked error.
# helper_fixed_round_shift selects the rounding rule.
# helper_fixed_cast moves the binary point.
# helper_fixed_multiply forms an exact
# product, rounds once, then applies overflow.
# it rejects |a*b|>=2^62 in every overflow mode.
# helper_fixed_matvec fits the accumulator after each addition.
# FxpPi holds a monitor setpoint with helper_fixed_pi_update.
# it needs a ring already near lock.
# its C twin is in mrm.sim.bridge and its Verilog twin is tests/hdl/fxp_pi_update.v.
# keep all three bit-exact.
# textbook chapter 17 motivates checking integrator fractional precision.
from __future__ import annotations

import re
from dataclasses import dataclass

import numba as nb
import numpy as np
from numpy.typing import ArrayLike, NDArray
from collections.abc import Mapping

from mrm.control.fixed_point_arithmetic import (
    MAX_BITS, Overflow, Rounding, _SATURATE, _helper_cast_arr, _helper_mul_arr,
    _helper_overflow_arr, _helper_quantize_arr, helper_fixed_add, helper_fixed_cast, packing_fixed_from_float,
    helper_fixed_matvec, helper_fixed_multiply, helper_fixed_negate, helper_fixed_overflow, helper_fixed_raw_max, helper_fixed_raw_min, helper_fixed_round_shift,
    helper_fixed_subtract, packing_fixed_to_float,
)

__all__ = [
    "Rounding", "Overflow", "QFormat", "MAX_BITS",
    "helper_fixed_raw_min", "helper_fixed_raw_max", "helper_fixed_overflow", "helper_fixed_round_shift", "packing_fixed_from_float", "packing_fixed_to_float", "helper_fixed_add", "helper_fixed_subtract",
    "helper_fixed_negate", "helper_fixed_multiply", "helper_fixed_cast", "helper_fixed_matvec",
    "packing_quantized_codes", "packing_real_values", "helper_add_codes", "helper_subtract_codes",
    "helper_multiply_codes", "packing_cast_codes",
    # the reference fixed-point PI controller
    "helper_fixed_pi_update", "assembly_fixed_pi_state", "helper_fixed_pi_step", "FxpPi", "validation_fixed_pi_error_bound",
]

# Python wrappers

_QFORMAT_RE = re.compile(r"^\s*(U?)Q(\d+)\.(\d+)\s*$", re.IGNORECASE)     # 'Q7.8', 'UQ8.8'


# the integer value of a Rounding or Overflow mode given by name ('half_even') or by value.
def _helper_mode(
    value: str | int,  # value = selector (1) - symbolic name or integral enumeration value - type str | int
    enum_cls: type[Rounding] | type[Overflow],  # enum_cls = enumeration (1) - mode family used by the target integer kernel - type type[Rounding] | type[Overflow]
) -> int:  # return = mode (1) - integer selector understood by the compiled arithmetic kernel - type int
    # text settings name enumeration members, while numeric settings encode their values directly.
    if isinstance(value, str):
        # mode names are case insensitive in configuration files.
        try:
            return int(enum_cls[value.upper()])
        except KeyError:
            # report the available names when a configuration uses an unknown spelling.
            raise ValueError(f"unknown {enum_cls.__name__} {value!r}; use one of {[m.name.lower() for m in enum_cls]}")
    return int(enum_cls(value))


# declare TI fixed-point notation — signed Qm.n uses 1+m+n bits, unsigned UQm.n uses m+n.
@dataclass(frozen=True)
class QFormat:
    int_bits: int
    frac_bits: int
    signed: bool = True

    # reject fixed-point formats outside the supported register widths.
    def __post_init__(
        self: QFormat,  # self = register format (bits) - word width, signedness and fractional precision - type QFormat
    ) -> None:  # return = None - reject invalid word or fractional widths during format construction - type None
        # the binary point partitions a word into nonnegative integer and fractional bit counts.
        if self.int_bits < 0 or self.frac_bits < 0:
            raise ValueError(f"{self}: int_bits and frac_bits must be >= 0")
        # the arithmetic kernels reserve two of the 64 machine bits for intermediate operations.
        if not 1 <= self.helper_word_width <= MAX_BITS:
            raise ValueError(f"{self}: total width {self.helper_word_width} outside 1..{MAX_BITS} bits")

    # Parse 'Q7.8' (signed, 16 bits) or 'UQ8.8' (unsigned, 16 bits).
    @classmethod
    def assembly_from_notation(
        cls: type[QFormat],  # cls = constructor (1) - class used to construct the requested QFormat - type type[QFormat]
        text: str,  # text = notation (1) - TI register notation such as Q7.8 or UQ8.8 - type str
    ) -> QFormat:  # return = format (bits) - validated signed or unsigned register format - type QFormat
        match = _QFORMAT_RE.match(text)
        # the parser needs both integer and fractional widths to define the register.
        if not match:
            raise ValueError(f"cannot parse Q format {text!r}; expected 'Qm.n' or 'UQm.n'")
        return cls(int(match.group(2)), int(match.group(3)), signed=not match.group(1))

    # format the word in TI notation for configuration and replay metadata.
    def __str__(
        self: QFormat,  # self = register format (bits) - word width, signedness and fractional precision - type QFormat
    ) -> str:  # return = notation (1) - canonical Qm.n or UQm.n spelling - type str
        # only unsigned words use the U prefix.
        return f"{'' if self.signed else 'U'}Q{self.int_bits}.{self.frac_bits}"

    # Total width in bits.
    @property
    def helper_word_width(
        self: QFormat,  # self = register format (bits) - word width, signedness and fractional precision - type QFormat
    ) -> int:  # return = width (bits) - total register width including any sign bit - type int
        # signed notation counts the sign bit separately from its integer magnitude bits.
        return self.int_bits + self.frac_bits + (1 if self.signed else 0)

    # smallest raw value.
    @property
    def helper_raw_minimum(
        self: QFormat,  # self = register format (bits) - word width, signedness and fractional precision - type QFormat
    ) -> int:  # return = minimum (raw codes) - lowest integer representable by this register - type int
        # the sign bit carries weight minus two to the number of remaining bits.
        return -(1 << (self.helper_word_width - 1)) if self.signed else 0

    # largest raw value.
    @property
    def helper_raw_maximum(
        self: QFormat,  # self = register format (bits) - word width, signedness and fractional precision - type QFormat
    ) -> int:  # return = maximum (raw codes) - highest integer representable by this register - type int
        # reserving the high bit for sign leaves one fewer positive magnitude bit.
        return (1 << (self.helper_word_width - 1)) - 1 if self.signed else (1 << self.helper_word_width) - 1

    # value of one LSB, 2**-frac_bits.
    @property
    def helper_code_weight(
        self: QFormat,  # self = register format (bits) - word width, signedness and fractional precision - type QFormat
    ) -> float:  # return = step (1) - real increment represented by one raw code - type float
        # moving the binary point frac_bits places divides one raw code by 2**frac_bits.
        return 2.0 ** -self.frac_bits

    # smallest real value represented by the register.
    @property
    def helper_real_minimum(
        self: QFormat,  # self = register format (bits) - word width, signedness and fractional precision - type QFormat
    ) -> float:  # return = minimum (1) - lowest representable real value - type float
        # scale the negative or zero endpoint by the real weight of a raw code.
        return self.helper_raw_minimum * self.helper_code_weight

    # largest real value represented by the register.
    @property
    def helper_real_maximum(
        self: QFormat,  # self = register format (bits) - word width, signedness and fractional precision - type QFormat
    ) -> float:  # return = maximum (1) - highest representable real value - type float
        # scale the positive endpoint by the real weight of a raw code.
        return self.helper_raw_maximum * self.helper_code_weight

    # Real value(s) -> raw int64 (scalar in, int out - array in, int64 array out).
    def packing_quantized_codes(
        self: QFormat,  # self = register format (bits) - word width, signedness and fractional precision - type QFormat
        v: ArrayLike,  # v = sample (1) - real scalar or samples in the desired shape - type ArrayLike
        rounding: str | int = 'half_even',  # rounding = rounding mode (1) - symbolic or numeric mode for discarded fractional bits - type str | int
        overflow: str | int = 'saturate',  # overflow = overflow policy (1) - symbolic or numeric choice of wrap, saturate or checked overflow - type str | int
    ) -> int | NDArray[np.int64]:  # return = result (raw codes) - quantized scalar or integer array with the input shape - type int | int64 ndarray
        # the shared conversion kernel applies this format’s binary point and overflow limits.
        return packing_quantized_codes(v, self, rounding, overflow)

    # Raw value(s) -> real value(s).
    def packing_real_values(
        self: QFormat,  # self = register format (bits) - word width, signedness and fractional precision - type QFormat
        raw: ArrayLike,  # raw = code (raw codes) - scalar or shaped integer input at the format binary point - type ArrayLike
    ) -> float | NDArray[np.float64]:  # return = value (1) - decoded scalar or real samples with the input shape - type float | float64 ndarray
        # decode the raw code with this register’s fractional-bit weight.
        return packing_real_values(raw, self)

    # fit int64 raw codes to this register with wrap, saturate or checked overflow.
    def helper_fit_codes(
        self: QFormat,  # self = register format (bits) - word width, signedness and fractional precision - type QFormat
        raw: ArrayLike,  # raw = code (raw codes) - scalar or shaped integer input at the format binary point - type ArrayLike
        overflow: str | int = 'saturate',  # overflow = overflow policy (1) - symbolic or numeric choice of wrap, saturate or checked overflow - type str | int
    ) -> int | NDArray[np.int64]:  # return = result (raw codes) - register-sized raw integer, with shape inherited from the input or broadcast operands - type int | int64 ndarray
        arr = np.atleast_1d(np.asarray(raw, dtype=np.int64))
        out = np.empty(arr.shape, dtype=np.int64)       # row-major, so out.ravel() is a view the kernel writes into
        _helper_overflow_arr(arr.ravel(), self.helper_word_width, self.signed, _helper_mode(overflow, Overflow), out.ravel())
        return _helper_scalar_or_array(out.reshape(arr.shape), raw)


# a Python int when the input `like` was a scalar, else the array.
def _helper_scalar_or_array(
    arr: NDArray[np.int64],  # arr = result (raw codes) - integer kernel output, shape inherited from the input - type int64 ndarray
    like: ArrayLike,  # like = prototype (1) - input whose dimensionality determines the output representation - type ArrayLike
) -> int | NDArray[np.int64]:  # return = result (raw codes) - raw Python integer for a scalar input or the integer array with its input shape - type int | int64 ndarray
    # the flat kernel always writes an array, even for a scalar supplied by the caller.
    return int(arr.reshape(-1)[0]) if np.ndim(like) == 0 else arr


# Real value(s) -> raw int64 in `fmt`.
def packing_quantized_codes(
    v: ArrayLike,  # v = sample (1) - real scalar or samples in the desired shape - type ArrayLike
    fmt: QFormat,  # fmt = format (bits) - register width, binary point and signedness - type QFormat
    rounding: str | int = 'half_even',  # rounding = rounding mode (1) - symbolic or numeric mode for discarded fractional bits - type str | int
    overflow: str | int = 'saturate',  # overflow = overflow policy (1) - symbolic or numeric choice of wrap, saturate or checked overflow - type str | int
) -> int | NDArray[np.int64]:  # return = result (raw codes) - quantized scalar or integer array with the input shape - type int | int64 ndarray
    arr = np.atleast_1d(np.asarray(v, dtype=np.float64))
    out = np.empty(arr.shape, dtype=np.int64)
    _helper_quantize_arr(arr.ravel(), fmt.helper_word_width, fmt.frac_bits, fmt.signed, _helper_mode(rounding, Rounding),
                  _helper_mode(overflow, Overflow), out.ravel())
    return _helper_scalar_or_array(out, v)


# Raw value(s) in `fmt` -> real value(s).
def packing_real_values(
    raw: ArrayLike,  # raw = code (raw codes) - scalar or shaped integer input at the format binary point - type ArrayLike
    fmt: QFormat,  # fmt = format (bits) - register width, binary point and signedness - type QFormat
) -> float | NDArray[np.float64]:  # return = value (1) - decoded scalar or real samples with the input shape - type float | float64 ndarray
    # each integer code represents one least-significant-bit increment.
    r = np.asarray(raw, dtype=np.int64).astype(np.float64) * fmt.helper_code_weight
    # preserve the input’s scalar or array representation after decoding.
    return float(r) if np.ndim(raw) == 0 else r


# Raw a + b in one format.
def helper_add_codes(
    a: ArrayLike,  # a = left (raw codes) - first integer operand, broadcast with the second operand - type ArrayLike
    b: ArrayLike,  # b = right (raw codes) - second integer operand, broadcast with the first operand - type ArrayLike
    fmt: QFormat,  # fmt = format (bits) - register width, binary point and signedness - type QFormat
    overflow: str | int = 'saturate',  # overflow = overflow policy (1) - symbolic or numeric choice of wrap, saturate or checked overflow - type str | int
) -> int | NDArray[np.int64]:  # return = result (raw codes) - sum fitted to the shared register, with shape inherited from the input or broadcast operands - type int | int64 ndarray
    # both raw operands use the same fractional scale, so adding their codes preserves the binary point.
    s = np.asarray(a, dtype=np.int64) + np.asarray(b, dtype=np.int64)
    # fit the sum to the register rails and retain a Python integer for scalar arithmetic.
    return fmt.helper_fit_codes(s if np.ndim(s) else int(s), overflow)


# Raw a - b in one format.
def helper_subtract_codes(
    a: ArrayLike,  # a = left (raw codes) - first integer operand, broadcast with the second operand - type ArrayLike
    b: ArrayLike,  # b = right (raw codes) - second integer operand, broadcast with the first operand - type ArrayLike
    fmt: QFormat,  # fmt = format (bits) - register width, binary point and signedness - type QFormat
    overflow: str | int = 'saturate',  # overflow = overflow policy (1) - symbolic or numeric choice of wrap, saturate or checked overflow - type str | int
) -> int | NDArray[np.int64]:  # return = result (raw codes) - difference fitted to the shared register, with shape inherited from the input or broadcast operands - type int | int64 ndarray
    # the common binary point lets subtraction proceed directly in raw codes.
    s = np.asarray(a, dtype=np.int64) - np.asarray(b, dtype=np.int64)
    # fit the difference to the register rails and retain a Python integer for scalar arithmetic.
    return fmt.helper_fit_codes(s if np.ndim(s) else int(s), overflow)


# Raw a (in fa) times raw b (in fb), rounded and fitted into `out`.
def helper_multiply_codes(
    a: ArrayLike,  # a = left (raw codes) - first integer operand, broadcast with the second operand - type ArrayLike
    fa: QFormat,  # fa = left format (bits) - register format of the first factor - type QFormat
    b: ArrayLike,  # b = right (raw codes) - second integer operand, broadcast with the first operand - type ArrayLike
    fb: QFormat,  # fb = right format (bits) - register format of the second factor - type QFormat
    out: QFormat,  # out = product format (bits) - destination register width, fractional scale and signedness - type QFormat
    rounding: str | int = 'half_even',  # rounding = rounding mode (1) - symbolic or numeric mode for discarded fractional bits - type str | int
    overflow: str | int = 'saturate',  # overflow = overflow policy (1) - symbolic or numeric choice of wrap, saturate or checked overflow - type str | int
) -> int | NDArray[np.int64]:  # return = result (raw codes) - product fitted to the destination register, with shape inherited from the input or broadcast operands - type int | int64 ndarray
    # the full-precision product needs at most the sum of the two declared word widths.
    if fa.helper_word_width + fb.helper_word_width > MAX_BITS:
        raise ValueError(f"{fa} x {fb}: operand widths {fa.helper_word_width} + {fb.helper_word_width} exceed {MAX_BITS}; the exact product "
                         "would not fit an int64")
    aa, bb = np.broadcast_arrays(np.atleast_1d(np.asarray(a, dtype=np.int64)),
                                 np.atleast_1d(np.asarray(b, dtype=np.int64)))
    aa, bb = np.ascontiguousarray(aa), np.ascontiguousarray(bb)
    res = np.empty(aa.shape, dtype=np.int64)
    _helper_mul_arr(aa.ravel(), fa.frac_bits, bb.ravel(), fb.frac_bits, out.helper_word_width, out.frac_bits, out.signed,
             _helper_mode(rounding, Rounding), _helper_mode(overflow, Overflow), res.ravel())
    # a product of two scalars has no array axes to preserve.
    return int(res.reshape(-1)[0]) if (np.ndim(a) == 0 and np.ndim(b) == 0) else res


# Re-quantize raw x from `fin` to `fout`.
def packing_cast_codes(
    x: ArrayLike,  # x = operand (raw codes) - integer scalar or shaped input represented in fin - type ArrayLike
    fin: QFormat,  # fin = input format (bits) - source register scale and width - type QFormat
    fout: QFormat,  # fout = output format (bits) - destination register scale, width and signedness - type QFormat
    rounding: str | int = 'half_even',  # rounding = rounding mode (1) - symbolic or numeric mode for discarded fractional bits - type str | int
    overflow: str | int = 'saturate',  # overflow = overflow policy (1) - symbolic or numeric choice of wrap, saturate or checked overflow - type str | int
) -> int | NDArray[np.int64]:  # return = result (raw codes) - input fitted to the destination register, with shape inherited from the input or broadcast operands - type int | int64 ndarray
    arr = np.atleast_1d(np.asarray(x, dtype=np.int64))
    res = np.empty(arr.shape, dtype=np.int64)
    _helper_cast_arr(np.ascontiguousarray(arr).ravel(), fin.frac_bits, fout.helper_word_width, fout.frac_bits, fout.signed,
              _helper_mode(rounding, Rounding), _helper_mode(overflow, Overflow), res.ravel())
    return _helper_scalar_or_array(res, x)


# the reference fixed-point PI controller
# FxpPi is the controller of the golden vectors (mrm.sim.vectors), of the binary bridge reference (mrm.sim.bridge, whose C twin is C_FXP_PI_SOURCE) and of the Verilog twin in tests/hdl/.
# keep the three bit-exact.

from mrm.control import api                                # noqa: E402  (api never imports fxp: no cycle)
from mrm.core.channels import ActId, ObsId                 # noqa: E402

_ERROR_BITS = 17      # e = y - y_set for a 16-bit ADC - [-65535, 65535] needs 17 signed bits


# update the fixed-point integrator and heater code for one valid monitor sample.
# gains and integrator share frac fractional bits, so raw gain times error adds directly to the integrator register.
# the controller constructor limits register widths so the intermediate products and sums fit signed int64.
@nb.njit(cache=True)
def helper_fixed_pi_update(
    e: int,  # e = error (ADC codes) - measured monitor code minus its setpoint - type int scalar
    integ: int,  # integ = integrator (scaled heater codes) - previous raw integrator with frac fractional bits - type int scalar
    kp: int,  # kp = proportional gain (scaled heater codes per ADC code) - proportional gain multiplied by 2**frac - type int scalar
    ki: int,  # ki = integral gain (scaled heater codes per ADC code) - per-update integral gain multiplied by 2**frac - type int scalar
    u0: int,  # u0 = handoff (heater codes) - bias command captured when the controller started - type int scalar
    frac: int,  # frac = fractional width (bits) - binary scale shared by the gains and integrator - type int scalar
    acc_bits: int,  # acc_bits = register width (bits) - signed integrator storage including sign and fractional bits - type int scalar
    lo: int,  # lo = lower rail (heater codes) - minimum command accepted by the actuator - type int scalar
    hi: int,  # hi = upper rail (heater codes) - maximum command accepted by the actuator - type int scalar
    rnd: int,  # rnd = rounding mode (1) - Rounding selector for conversion to whole DAC codes - type int scalar
) -> tuple[
    int,  # return[0] = command (heater codes) - clipped whole-code actuator output - type int scalar
    int,  # return[1] = integrator (scaled heater codes) - anti-windup state retained for the next sample - type int scalar
]:
    # add the new integral contribution at register precision and saturate at the signed accumulator rails.
    next_integrator_raw = helper_fixed_overflow(np.int64(integ) + np.int64(e) * np.int64(ki), acc_bits, True, _SATURATE)
    # express actuator headroom relative to the handoff code at the integrator binary point.
    i_lo = (np.int64(lo) - np.int64(u0)) << frac
    i_hi = (np.int64(hi) - np.int64(u0)) << frac
    # prevent negative windup beyond the reduction in drive available from handoff.
    if next_integrator_raw < i_lo:
        next_integrator_raw = i_lo
    # positive integration stops at the available upward heater headroom.
    elif next_integrator_raw > i_hi:
        next_integrator_raw = i_hi
    # align the handoff code with both feedback contributions before rounding their sum once.
    output_raw = (np.int64(u0) << frac) + np.int64(e) * np.int64(kp) + next_integrator_raw
    heater_code = helper_fixed_round_shift(output_raw, frac, rnd)
    # the proportional term can still demand a command below the DAC range.
    if heater_code < lo:
        heater_code = np.int64(lo)
    # the upper rail likewise limits the rounded command.
    elif heater_code > hi:
        heater_code = np.int64(hi)
    return (
        heater_code,
        next_integrator_raw,
    )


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
def assembly_fixed_pi_state(
    spec_i64: NDArray[np.int64],  # spec_i64 = integer specification (mixed units) - channel offsets, code limits and PI settings - type int64 ndarray of packed header length
    spec_f64: NDArray[np.float64],  # spec_f64 = float specification (mixed units) - ABI float input unused by this integer controller - type float64 ndarray of packed specification length
) -> tuple[
    NDArray[np.int64],  # return[0] = parameters (mixed units) - immutable channel offsets, fixed-point settings and per-ring targets - type int64 ndarray of header length plus ring count
    NDArray[np.float64],  # return[1] = float parameters (1) - unused floating parameter block - type float64 ndarray of length zero
    NDArray[np.int64],  # return[2] = state (mixed units) - startup flag and five controller registers per ring - type int64 ndarray of length one plus five times ring count
    NDArray[np.float64],  # return[3] = float state (1) - unused floating state block - type float64 ndarray of length zero
]:
    n_rings = spec_i64[api.SPEC_I_N_RINGS]
    # reserve one target slot per ring after the fixed parameter header.
    params = np.zeros(_P_SETPOINTS + n_rings, dtype=np.int64)
    params[_P_N_RINGS] = n_rings
    # record packet offsets once so each sample update can use direct integer indexing.
    params[_P_LATEST_OFF] = api.helper_sensor_channel_offset(spec_i64, _LATEST_ID)
    params[_P_NEW_OFF] = api.helper_new_sample_flags_offset(spec_i64, _LATEST_ID)
    params[_P_VALID_OFF] = api.helper_sensor_channel_offset(spec_i64, _VALID_ID)
    params[_P_APPLIED_OFF] = api.helper_sensor_channel_offset(spec_i64, _APPLIED_ID)
    params[_P_HEATER_OFF] = api.helper_actuator_channel_offset(spec_i64, _HEATER_ID)
    # feedback needs a new monitor code and a writable heater command for every ring.
    if params[_P_LATEST_OFF] < 0 or params[_P_NEW_OFF] < 0 or params[_P_HEATER_OFF] < 0:
        raise ValueError("FxpPi needs tx.monitor.latest (with its new-sample flags) and tx.heater")
    # copy the quantized gains and register settings into the parameter block consumed by each world.
    params[_P_KP] = api.helper_integer_controller_parameter(spec_i64, _U_KP)
    params[_P_KI] = api.helper_integer_controller_parameter(spec_i64, _U_KI)
    params[_P_FRAC] = api.helper_integer_controller_parameter(spec_i64, _U_FRAC)
    params[_P_ACC_BITS] = api.helper_integer_controller_parameter(spec_i64, _U_ACC_BITS)
    params[_P_ROUNDING] = api.helper_integer_controller_parameter(spec_i64, _U_ROUNDING)
    n_set = api.helper_integer_controller_parameter(spec_i64, _U_N_SETPOINTS)
    # targets may be captured, shared across rings, or supplied independently for every ring.
    if n_set != 0 and n_set != 1 and n_set != n_rings:
        raise ValueError("FxpPi: setpoint_codes must be None, one value or one per ring")
    params[_P_N_SETPOINTS] = n_set
    # expand explicit target settings to one slot per physical ring.
    for i in range(n_rings):
        # a single supplied ADC code is a shared target.
        if n_set == 1:
            # copy the shared value into this ring’s parameter slot.
            params[_P_SETPOINTS + i] = api.helper_integer_controller_parameter(spec_i64, _U_SETPOINTS)
        elif n_set == n_rings:
            # independent target values follow ring order in the user parameter block.
            params[_P_SETPOINTS + i] = api.helper_integer_controller_parameter(spec_i64, _U_SETPOINTS + i)
    # the actuator limits determine both the output rails and the permissible integrator headroom.
    params[_P_CODE_MIN] = spec_i64[api.SPEC_I_HEATER_MIN]
    params[_P_CODE_MAX] = spec_i64[api.SPEC_I_HEATER_MAX]
    # a fresh world begins with five cleared per-ring registers and a cleared startup flag.
    state = np.zeros(_S_BLOCKS + _S_N_BLOCKS * n_rings, dtype=np.int64)
    return (
        params,
        np.zeros(0),
        state,
        np.zeros(0),
    )


# update each ring once when its latest monitor sample is new and valid.
# initialize u0 from the applied heater register, or the held command when readback is absent.
# start the integrator at zero.
# take user setpoints or capture each ring's first new valid sample.
# a captured first sample sets the target without running PI.
# missing or invalid samples hold output.
# write every held heater output on every step, matching C/RTL without relying on action prefill.
@nb.njit(cache=True)
def helper_fixed_pi_step(
    p: NDArray[np.int64],  # p = parameters (mixed units) - packed offsets, register formats, limits and optional targets - type int64 ndarray of header length plus ring count
    pf: NDArray[np.float64],  # pf = float parameters (1) - unused float parameter block - type float64 ndarray of length zero
    s: NDArray[np.int64],  # s = state (mixed units) - startup flag, per-ring setpoints, initial codes, integrators and outputs - type int64 ndarray of length one plus five times ring count
    sf: NDArray[np.float64],  # sf = float state (1) - unused float state block - type float64 ndarray of length zero
    obs: NDArray[np.int64],  # obs = observations (mixed units) - latest monitor codes, freshness and optional heater readback and validity - type int64 ndarray of observation packet length
    act: NDArray[np.int64],  # act = commands (actuator codes) - prefilled packet receiving the held or updated heater commands - type int64 ndarray of action packet length
) -> None:  # return = None - advance per-ring registers and write every held heater code into act - type None
    n_rings = p[_P_N_RINGS]
    # capture the handoff exactly once so subsequent corrections remain relative to the original command.
    if s[_S_STARTED] == 0:
        # each ring starts with its own applied heater code and an empty integrator.
        for i in range(n_rings):
            # prefer the latched heater readback and use the held output when firmware lacks that channel.
            u0 = obs[p[_P_APPLIED_OFF] + i] if p[_P_APPLIED_OFF] >= 0 else act[p[_P_HEATER_OFF] + i]
            s[_S_BLOCKS + _S_U0 * n_rings + i] = u0
            s[_S_BLOCKS + _S_OUTPUT * n_rings + i] = u0
            s[_S_BLOCKS + _S_INTEGRATOR * n_rings + i] = 0
            # a configured target permits an immediate PI correction on the first usable sample.
            if p[_P_N_SETPOINTS] > 0:
                # mark this target as already captured before accepting monitor measurements.
                s[_S_BLOCKS + _S_CAPTURED * n_rings + i] = 1
                s[_S_BLOCKS + _S_Y_SET * n_rings + i] = p[_P_SETPOINTS + i]
        s[_S_STARTED] = 1
    # freshness and validity can differ across rings on the same controller edge.
    for i in range(n_rings):
        # use a freshness flag on every ring and honor the validity channel when it exists.
        update = obs[p[_P_NEW_OFF] + i] != 0 and (p[_P_VALID_OFF] < 0 or obs[p[_P_VALID_OFF] + i] != 0)
        # an unusable sample leaves the target, integrator and output registers untouched.
        if update:
            # read the latest ADC code once for target capture or feedback.
            y = obs[p[_P_LATEST_OFF] + i]
            # without a supplied setpoint the first usable measurement defines the target.
            if s[_S_BLOCKS + _S_CAPTURED * n_rings + i] == 0:          # capture mode - the first sample is the set-point
                # record the target and hold the handoff code for this initial sample.
                s[_S_BLOCKS + _S_Y_SET * n_rings + i] = y
                s[_S_BLOCKS + _S_CAPTURED * n_rings + i] = 1
            else:
                # the controller sign convention uses measured monitor code minus its target.
                error = y - s[_S_BLOCKS + _S_Y_SET * n_rings + i]
                heater_code, next_integrator_raw = helper_fixed_pi_update(
                    error, s[_S_BLOCKS + _S_INTEGRATOR * n_rings + i], p[_P_KP], p[_P_KI],
                    s[_S_BLOCKS + _S_U0 * n_rings + i], p[_P_FRAC], p[_P_ACC_BITS],
                    p[_P_CODE_MIN], p[_P_CODE_MAX], p[_P_ROUNDING],
                )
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
def validation_fixed_pi_error_bound(
    abs_e_sum: float,  # abs_e_sum = cumulative error magnitude (ADC codes) - sum of absolute errors through the current accepted update - type float scalar
    abs_e: float,  # abs_e = present error magnitude (ADC codes) - absolute error in the current proportional term - type float scalar
    frac_bits: int,  # frac_bits = gain precision (bits) - number of fractional bits shared by the two nearest-rounded gains - type int scalar
) -> float:  # return = error bound (heater codes) - maximum output deviation under the stated common-clamp and rounding assumptions - type float scalar
    # each gain contributes at most half a gain LSB times its error, plus one code for the two output roundings.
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
# default gains 0.0193/0.0148 are design choices for nominal lightmatter_2026_eight_ring_transmitter, not general physical constants.
# they use a 2.5 kHz crossover, 13 us PI zero, and measured |dy/dcode|=10.6 with self-heating relief.
# the heater-error loop gain is 2*pi*2500*13e-6=0.204, with T/T_i=10/13.
# gain_format defaults to Q3.20, signed 24 bits.
# acc_format defaults to Q19.20, signed 40 bits.
# both use the same fractional width, default 20.
# output rounding defaults to half_up, matching RTL.
# setpoint_codes accepts None to capture the first valid sample, one code, or one per ring.
# latency_ticks sets the digital pipeline depth.
class FxpPi(api.CompiledController):
    # configure the fixed-point PI gain registers, integrator and target-capture mode.
    def __init__(
        self: FxpPi,  # self = controller (1) - fixed-point PI settings and compiled controller state - type FxpPi
        kp: float = 0.0193,  # kp = proportional gain (heater codes per ADC code) - requested proportional correction per code of monitor error - type float
        ki: float = 0.0148,  # ki = integral gain (heater codes per ADC code per update) - requested integrator increment per accepted error sample - type float
        *,
        gain_format: str = 'Q3.20',  # gain_format = gain register (bits) - TI notation for both signed fixed-point gains - type str
        acc_format: str = 'Q19.20',  # acc_format = integrator register (bits) - TI notation for the signed integral state - type str
        rounding: str | int = 'half_up',  # rounding = rounding mode (1) - symbolic or numeric mode for discarded fractional bits - type str | int
        setpoint_codes: ArrayLike | None = None,  # setpoint_codes = targets (ADC codes) - one common target, one per ring, or None to capture the first valid samples - type ArrayLike | None
        latency_ticks: int = 0,  # latency_ticks = latency (plant ticks) - digital pipeline delay between observation and command - type int
        name: str = 'fxp_pi',  # name = controller name (1) - identifier recorded for this compiled controller instance - type str
    ) -> None:  # return = None - quantize the gains and configure the integer PI controller - type None
        gain_fmt, acc_fmt = QFormat.assembly_from_notation(gain_format), QFormat.assembly_from_notation(acc_format)
        # a signed monitor error requires registers that can store corrections in either direction.
        if not (gain_fmt.signed and acc_fmt.signed):
            raise ValueError("FxpPi: gain and accumulator formats must be signed (Qm.n)")
        # the integral gain product must add to the stored integrator without an intermediate binary-point shift.
        if gain_fmt.frac_bits != acc_fmt.frac_bits:
            raise ValueError(f"FxpPi: gain {gain_fmt} and accumulator {acc_fmt} must have the same fraction bits")
        # reserve headroom for the error product, integrator sum and scaled heater code within int64.
        if _ERROR_BITS + gain_fmt.helper_word_width > MAX_BITS or acc_fmt.helper_word_width + 1 > MAX_BITS or gain_fmt.frac_bits > 40:
            raise ValueError(f"FxpPi: {gain_fmt} x 17-bit error or {acc_fmt} would not stay exact in int64")
        self.gain_format, self.acc_format = gain_fmt, acc_fmt
        self.frac_bits = gain_fmt.frac_bits
        # accept a named output rounding policy or its integer encoding from a replay configuration.
        self.rounding = Rounding[rounding.upper()] if isinstance(rounding, str) else Rounding(rounding)
        self.kp, self.ki = float(kp), float(ki)
        # CHECKED - a gain outside its format is a design error, not something to saturate silently
        self.kp_raw = int(packing_quantized_codes(self.kp, gain_fmt, "half_even", "checked"))
        self.ki_raw = int(packing_quantized_codes(self.ki, gain_fmt, "half_even", "checked"))
        # zero explicit targets selects first-valid-sample capture in the compiled state machine.
        if setpoint_codes is None:
            setpoints: list[int] = []
        else:
            # flatten the supplied target codes in ring order for the packed integer parameter block.
            setpoints = [int(x) for x in np.atleast_1d(np.asarray(setpoint_codes)).ravel()]
        # retain the capture or explicit-target choice in controller metadata.
        self.setpoint_codes = None if setpoint_codes is None else tuple(setpoints)
        user = [self.kp_raw, self.ki_raw, self.frac_bits, acc_fmt.helper_word_width, int(self.rounding), len(setpoints), *setpoints]
        super().__init__(name, assembly_fixed_pi_state, helper_fixed_pi_step, params_i64=user, latency_ticks=latency_ticks)

    # Registry entry point (`mrm.control.registry.assembly_controller('mrm.control.fxp:FxpPi', params)`).
    @classmethod
    def from_params(
        cls: type[FxpPi],  # cls = constructor (1) - class used to construct the requested FxpPi - type type[FxpPi]
        params: Mapping[str, object] | None,  # params = options (mixed units) - keyword settings for construction or None for the default design - type Mapping[str, object] | None
    ) -> FxpPi:  # return = controller (1) - configured fixed-point PI instance - type FxpPi
        # unpack registry keyword settings and let the constructor apply its fixed-point width checks.
        return cls(**dict(params or {}))

    # CompiledController.reset, after checking the exactness premise of `helper_fixed_pi_update` on this spec -
    # the monitor codes span < 2^16, so e = y - y_set fits the 17 signed bits the constructor sized the int64
    # products for (an 18-bit ADC would need a narrower gain format).
    def reset(
        self: FxpPi,  # self = controller (1) - fixed-point PI settings and compiled controller state - type FxpPi
        spec: api.ControllerSpec,  # spec = hardware (mixed units) - declared channel ranges, timing and packet layout - type api.ControllerSpec
    ) -> None:  # return = None - validate the hardware error width and initialize controller state for this run - type None
        monitor_channel = spec.channels.get("tx.monitor.latest")
        # the feedback loop cannot observe its error or command a correction without these bindings.
        if monitor_channel is None or "tx.heater" not in spec.channels:
            raise ValueError("FxpPi needs tx.monitor.latest exposed and tx.heater bound to the controller")
        # the greatest possible signed error is the difference between the two monitor code limits.
        if int(monitor_channel.max) - int(monitor_channel.min) >= 1 << (_ERROR_BITS - 1):
            raise ValueError(f"FxpPi: monitor range [{monitor_channel.min}, {monitor_channel.max}] needs errors wider than {_ERROR_BITS} "
                             f"bits")
        super().reset(spec)

    # the quantized kp (real value).
    @property
    def helper_quantized_proportional_gain(
        self: FxpPi,  # self = controller (1) - fixed-point PI settings and compiled controller state - type FxpPi
    ) -> float:  # return = implemented proportional gain (heater codes per ADC code) - effective proportional gain after quantization - type float
        # each raw proportional-gain count represents 2**(-frac_bits) heater codes per ADC code.
        return self.kp_raw * 2.0 ** -self.frac_bits

    # the quantized ki (real value).
    @property
    def helper_quantized_integral_gain(
        self: FxpPi,  # self = controller (1) - fixed-point PI settings and compiled controller state - type FxpPi
    ) -> float:  # return = implemented integral gain (heater codes per ADC code per update) - effective integral gain after quantization - type float
        # convert the raw integral gain to its per-update correction at the shared binary point.
        return self.ki_raw * 2.0 ** -self.frac_bits

    # Formats and raw parameters (for the vectors' metadata and the C / Verilog twins).
    def packing_register_settings(
        self: FxpPi,  # self = controller (1) - fixed-point PI settings and compiled controller state - type FxpPi
    ) -> dict:  # return = settings (mixed units) - controller settings and exact register encodings used by replay tools - type dict
        return {"controller": "fxp_pi", "kp": self.kp, "ki": self.ki, "kp_raw": self.kp_raw, "ki_raw": self.ki_raw,
                "frac_bits": self.frac_bits, "gain_format": str(self.gain_format),
                "acc_format": str(self.acc_format), "acc_bits": self.acc_format.helper_word_width,
                "rounding": self.rounding.name.lower(), "setpoint_codes": self.setpoint_codes,
                "latency_ticks": self.latency_ticks}
