# Parameter names carry their units. For example, dlambda_dt_pm_per_k is a wavelength shift in pm/K.
# A field with no recognized suffix is dimensionless. SI values go into the plant and preset units go into reports.
# Absolute temperature, power levels and logarithmic loss need their own conversions.
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mrm.units import Q_E, T0_K

__all__ = [
    "TOKENS", "UnitSpec", "UnitError", "helper_split_unit_suffix", "helper_parameter_unit", "helper_to_si", "helper_from_si", "helper_unit_description", "CELSIUS_OFFSET_K",
]

CELSIUS_OFFSET_K = T0_K     # 0 degC in K (definition of the Celsius scale)
_LN10_OVER_10 = math.log(10.0) / 10.0      # x dB of a power ratio is ln(P2/P1) = x * ln(10)/10 (-)

# Base dimensions - exponents of (m, kg, s, A, K).
# a parsed unit holds floats, so that rt (square root) gives 0.5.
_DIM_NAMES = ("m", "kg", "s", "A", "K")
_DIM_M = (1, 0, 0, 0, 0)
_DIM_S = (0, 0, 1, 0, 0)
_DIM_NONE = (0, 0, 0, 0, 0)
_DIM_W = (2, 1, -3, 0, 0)
_DIM_A = (0, 0, 0, 1, 0)
_DIM_V = (2, 1, -3, -1, 0)
_DIM_OHM = (2, 1, -3, -2, 0)
_DIM_F = (-2, -1, 4, 2, 0)
_DIM_J = (2, 1, -2, 0, 0)
_DIM_K = (0, 0, 0, 0, 1)
_DIM_HZ = (0, 0, -1, 0, 0)

# token -> (SI scale, dimension exponents, note). Exact SI prefixes - eV from the exact elementary charge.
TOKENS: dict[str, tuple[float, tuple[int, ...], str]] = {
    # length
    "pm": (1e-12, _DIM_M, "picometre"), "nm": (1e-9, _DIM_M, "nanometre"), "um": (1e-6, _DIM_M, "micrometre"),
    "mm": (1e-3, _DIM_M, "millimetre"), "cm": (1e-2, _DIM_M, "centimetre (added: loss per cm)"),
    "m": (1.0, _DIM_M, "metre"),
    # time
    "ps": (1e-12, _DIM_S, "picosecond"), "ns": (1e-9, _DIM_S, "nanosecond"), "us": (1e-6, _DIM_S, "microsecond"),
    "ms": (1e-3, _DIM_S, "millisecond"), "s": (1.0, _DIM_S, "second"),
    # frequency (cycles per second)
    "hz": (1.0, _DIM_HZ, "hertz"), "khz": (1e3, _DIM_HZ, "kilohertz"), "mhz": (1e6, _DIM_HZ, "megahertz"),
    "ghz": (1e9, _DIM_HZ, "gigahertz"), "thz": (1e12, _DIM_HZ, "terahertz"),
    "gbps": (1e9, _DIM_HZ, "gigabit per second (added: data rates)"),
    # power
    "w": (1.0, _DIM_W, "watt"), "mw": (1e-3, _DIM_W, "milliwatt"), "uw": (1e-6, _DIM_W, "microwatt"),
    "nw": (1e-9, _DIM_W, "nanowatt"),
    # current
    "a": (1.0, _DIM_A, "ampere"), "ma": (1e-3, _DIM_A, "milliampere"), "ua": (1e-6, _DIM_A, "microampere"),
    "na": (1e-9, _DIM_A, "nanoampere"), "pa": (1e-12, _DIM_A, "picoampere (added: noise densities)"),
    # voltage, resistance, capacitance
    "v": (1.0, _DIM_V, "volt"), "mv": (1e-3, _DIM_V, "millivolt"), "ohm": (1.0, _DIM_OHM, "ohm"),
    "f": (1.0, _DIM_F, "farad"), "pf": (1e-12, _DIM_F, "picofarad (added)"), "ff": (1e-15, _DIM_F, "femtofarad"),
    # temperature (k = kelvin - c is affine and handled separately)
    "k": (1.0, _DIM_K, "kelvin"),
    # energy
    "ev": (Q_E, _DIM_J, "electronvolt"), "j": (1.0, _DIM_J, "joule (added)"),
    "pj": (1e-12, _DIM_J, "picojoule (added)"), "fj": (1e-15, _DIM_J, "femtojoule (added)"),
    # dimensionless multipliers and counts
    "pct": (1e-2, _DIM_NONE, "percent"), "frac": (1.0, _DIM_NONE, "fraction"),
    "ppm": (1e-6, _DIM_NONE, "parts per million (added)"),
    "codes": (1.0, _DIM_NONE, "converter codes (added)"), "lsb": (1.0, _DIM_NONE, "least significant bits (added)"),
}
_SPECIAL = {"c", "db", "dbm"}           # units that are not a scale factor (affine or logarithmic)
# qualifiers that mark a temperature difference - such keys must use ``_k``, not the affine ``_c``.
_DIFF_QUALIFIERS = ("sigma", "delta", "rise", "offset", "span", "diff", "swing", "error", "noise", "resolution", "step")

_TOKEN_RE = re.compile(r"^([a-z]+?)([23])?$")      # a unit token with an optional exponent 2 or 3


# a key violates the unit-suffix grammar.
class UnitError(ValueError):
    pass


# Store the conversion and its dimensions in the order metre, kilogram, second, ampere, kelvin.
@dataclass(frozen=True)
class UnitSpec:
    expr: str | None
    kind: str
    scale: float
    dims: tuple[float, ...]

    # Label a converted quantity with its SI unit or its logarithmic convention.
    @property
    def helper_si_label(
        self: UnitSpec,  # self = unit (1) - conversion rule and exponents of the five base dimensions - type UnitSpec
    ) -> (
        str  # return = label (1) - readable unit for a value stored inside the model - type str
    ):
        # A logarithm of a power ratio needs a different label from an ordinary dimensionless ratio.
        special = {"celsius": "K", "dbm": "W", "db": "ln(P2/P1)",
                   "db_per_len": "m^-1 (ln power)", "db_per_hz": "Hz^-1"}
        # These names also preserve the reference convention used to display absolute power and loss.
        if self.kind in special:
            return special[self.kind]
        parts = []
        # Each nonzero exponent contributes one base dimension to the product.
        for name, exponent in zip(_DIM_NAMES, self.dims):
            # A factor raised to zero is one and can be omitted from the label.
            if exponent:
                # Print an exponent only when it changes the meaning of the unit.
                parts.append(name if exponent == 1 else f"{name}^{exponent:g}")
        # A product with no factors is dimensionless.
        return " ".join(parts) or "1"


_UNITLESS = UnitSpec(None, "none", 1.0, _DIM_NONE)
UnitFactor = tuple[float, tuple[float, ...]]


# Resolve a single token such as um2 to its SI multiplier and its dimension exponents.
def _helper_unit_factor(
    token: str,  # token = factor (1) - unit name optionally followed by a square or cube - type str
) -> (
    UnitFactor | None  # return = factor (SI per input unit) - scale and five exponents, or None for an unknown token - type UnitFactor or None
):
    match = _TOKEN_RE.fullmatch(token)
    # Unknown words may belong to the quantity name rather than its unit suffix.
    if match is None or match[1] not in TOKENS:
        return None
    scale, dimensions, _ = TOKENS[match[1]]
    # An unmarked factor is first power. Squaring or cubing acts on the scale and each dimension.
    exponent = int(match[2] or 1)
    return (
        scale ** exponent,
        tuple(power * exponent for power in dimensions),
    )


# Decode one possible unit suffix while keeping affine and logarithmic conventions explicit.
def _helper_unit_expression(
    tokens: list[str],  # tokens = terms (1) - ordered underscore-separated factors and operators - type list[str]
) -> (
    UnitSpec | None  # return = unit (1) - conversion rule for the entire suffix, or None if no such expression exists - type UnitSpec or None
):
    # A suffix must contain at least one unit.
    if not tokens:
        return None
    expr = "_".join(tokens)
    # Celsius uses an additive offset. Absolute dBm and relative dB have different reference powers.
    special = {"c": ("celsius", 1.0, _DIM_K), "dbm": ("dbm", 1e-3, _DIM_W),
               "db": ("db", _LN10_OVER_10, _DIM_NONE)}
    # Each standalone special unit supplies its own conversion rule.
    if expr in special:
        return UnitSpec(expr, *special[expr])
    # Loss per length and noise density per hertz are the two supported compound decibel conventions.
    if tokens[:2] == ["db", "per"]:
        denominator = _helper_unit_expression(tokens[2:])
        # A logarithm or an absolute temperature cannot be the denominator of either convention.
        if denominator is None or denominator.kind != "linear":
            return None
        # Dividing the logarithmic loss by distance gives a coefficient with dimensions of inverse length.
        if denominator.dims == _DIM_M:
            return UnitSpec(expr, "db_per_len", denominator.scale, tuple(-power for power in denominator.dims))
        # A density in dB/Hz is quoted relative to one inverse hertz.
        if tokens[2:] == ["hz"]:
            return UnitSpec(expr, "db_per_hz", 1.0, tuple(-power for power in _DIM_HZ))
        # No conversion is defined for the other decibel denominators.
        return None
    # Other compound expressions can contain only multiplicative units.
    if any(token in _SPECIAL for token in tokens):
        return None
    scale = 1.0
    # Each base dimension starts at power zero in the empty product.
    dims = [0.0] * len(_DIM_NAMES)
    sign = 1.0
    i = 0
    # Consume factors left to right so per applies to all following factors and rt to just its operand.
    while i < len(tokens):
        token = tokens[i]
        # Denominator factors have negative dimensions and divide the SI multiplier.
        if token == "per":
            # A trailing operator leaves its operand unspecified.
            if i + 1 == len(tokens):
                return None
            sign = -1.0
            i += 1
            # The next token supplies the first denominator factor.
            continue
        exponent = sign
        # A square root halves the exponent of its immediate operand, including in a denominator.
        if token == "rt":
            # A root without a factor has no dimensions to halve.
            if i + 1 == len(tokens):
                return None
            exponent *= 0.5
            i += 1
            token = tokens[i]
        factor = _helper_unit_factor(token)
        # A word outside the unit vocabulary invalidates this whole candidate suffix.
        if factor is None:
            return None
        factor_scale, powers = factor
        # Multiplication combines SI scale factors and adds their base-dimension exponents.
        scale *= factor_scale ** exponent
        dims = [prior + exponent * power for prior, power in zip(dims, powers)]
        i += 1
    return UnitSpec(expr, "linear", scale, tuple(dims))


# Split a parameter into its name and its longest valid unit suffix.
@lru_cache(maxsize=4096)
def helper_split_unit_suffix(
    key: str,  # key = field (1) - parameter path whose last component carries its unit - type str
) -> tuple[
    str,  # return[0] = name (1) - last field name with the recognized unit removed - type str
    UnitSpec,  # return[1] = unit (1) - scale or special conversion to the model's internal convention - type UnitSpec
]:
    segment = key.rsplit(".", 1)[-1]
    tokens = segment.split("_")
    # Leave at least one word for the name and try the longest possible suffix first.
    for i in range(1, len(tokens)):
        unit = _helper_unit_expression(tokens[i:])
        # A shorter suffix can still match when the discarded word belongs to the name.
        if unit is None:
            continue
        # The word immediately before the suffix identifies a spread, change or other special qualifier.
        qualifier = tokens[i - 1]
        # A temperature difference has no absolute zero-point offset.
        if unit.kind == "celsius" and qualifier in _DIFF_QUALIFIERS:
            raise UnitError(f"{key!r}: '_c' is an absolute (affine) temperature; a difference or spread must use '_k'")
        # Differences of absolute power levels in dBm are ratios expressed in dB.
        if unit.kind == "dbm" and qualifier in ("sigma", "delta", "offset", "step", "swing"):
            raise UnitError(f"{key!r}: a spread or step of a power is a ratio; use '_db', not '_dbm'")
        # A failed compound must not turn a coefficient per degree into an absolute Celsius value.
        if qualifier == "per" and unit.kind in ("celsius", "dbm", "db"):
            raise UnitError(f"{key!r}: '_per_{unit.expr}' is not a unit; a coefficient per degree is '_per_k' "
                            "('_c' is affine, '_db'/'_dbm' are logarithmic)")
        # Reject an unsupported compound even when its denominator alone looks like a valid unit.
        if qualifier in _SPECIAL and tokens[i] == "per":
            raise UnitError(f"{key!r}: '_{qualifier}_{unit.expr}' is not a supported unit (only dB per length and dB per Hz are)")
        # The first valid suffix leaves the complete quantity name on its left.
        return (
            "_".join(tokens[:i]),
            unit,
        )
    # Counts and dimensionless fields such as q_loaded keep their full name.
    return (
        segment,
        _UNITLESS,
    )


# Return the conversion rule attached to a device field.
def helper_parameter_unit(
    key: str,  # key = field (1) - device path whose final name may end in a unit - type str
) -> (
    UnitSpec  # return = unit (1) - suffix, conversion kind, scale and dimensions used for this field - type UnitSpec
):
    # Only the unit part of the split determines how its numeric values convert.
    return helper_split_unit_suffix(key)[1]


# Convert a preset value to the convention used by the physical equations.
def helper_to_si(
    key: str | UnitSpec,  # key = unit (1) - field name or its parsed conversion rule - type str or UnitSpec
    value: ArrayLike,  # value = input (field units) - preset scalar or numeric collection of any shape - type array-like
) -> (
    float | NDArray[np.float64]  # return = converted (SI units) - scalar or values with the input shape - type float or float64 ndarray
):
    # A caller may already have parsed the suffix when converting several fields of the same type.
    spec = key if isinstance(key, UnitSpec) else helper_parameter_unit(key)
    x = np.asarray(value, dtype=np.float64)
    # A unitless key carries an ordinary dimensionless number.
    if spec.kind == "none":
        out = x
    # SI prefixes and powers contribute a single scale factor.
    elif spec.kind == "linear":
        # Multiply each value by the number of SI units per original unit.
        out = x * spec.scale
    # Temperature in kelvin uses the same degree size and an absolute zero point.
    elif spec.kind == "celsius":
        # Zero degrees Celsius corresponds to 273.15 K.
        out = x + CELSIUS_OFFSET_K
    # A decibel power ratio becomes ln(P2/P1) so propagation loss can use an exponential.
    elif spec.kind == "db":
        # For x = 10 log10(r), the natural logarithm of r is x ln(10)/10.
        out = x * _LN10_OVER_10
    # A level of zero dBm denotes one milliwatt, and ten dB changes power tenfold.
    elif spec.kind == "dbm":
        # The power in watts is the one-milliwatt reference times its linear power ratio.
        out = 1e-3 * np.power(10.0, x / 10.0)
    # Convert logarithmic attenuation to the coefficient per metre in P(z) = P(0) exp(-alpha*z).
    elif spec.kind == "db_per_len":
        # One unit of the quoted length spans spec.scale metres.
        out = x * _LN10_OVER_10 / spec.scale
    # A logarithmic noise density becomes linear fractional power per hertz.
    elif spec.kind == "db_per_hz":
        # Invert x = 10 log10(density) at the one-per-hertz reference.
        out = np.power(10.0, x / 10.0)
    else:
        # An unknown rule cannot supply a physical unit for the returned value.
        raise UnitError(f"unknown unit kind {spec.kind}")
    # Scalar configuration fields use Python numbers. Ring and world arrays retain their axes.
    return out if out.ndim else float(out)


# Express an internal value in the device preset's units for display.
def helper_from_si(
    key: str | UnitSpec,  # key = unit (1) - field name or its parsed conversion rule - type str or UnitSpec
    value: ArrayLike,  # value = internal (SI units) - scalar or numeric collection of any shape - type array-like
) -> (
    float | NDArray[np.float64]  # return = displayed (field units) - scalar or values with the input shape - type float or float64 ndarray
):
    # A parsed rule can be reused across several displayed values.
    spec = key if isinstance(key, UnitSpec) else helper_parameter_unit(key)
    x = np.asarray(value, dtype=np.float64)
    # Dimensionless numbers have the same internal and displayed value.
    if spec.kind == "none":
        out = x
    # Dividing by the SI scale restores the engineering prefix and powers.
    elif spec.kind == "linear":
        # One engineering unit contains spec.scale SI units.
        out = x / spec.scale
    # Removing the offset from absolute zero gives degrees Celsius.
    elif spec.kind == "celsius":
        # The displayed temperature is zero at 273.15 K.
        out = x - CELSIUS_OFFSET_K
    # Divide the natural-log power ratio by ln(10)/10 to express it in dB.
    elif spec.kind == "db":
        # Each dB corresponds to ln(10)/10 natural-log units of power.
        out = x / _LN10_OVER_10
    # Reference the power to one milliwatt and floor only the display input to keep the logarithm finite.
    elif spec.kind == "dbm":
        # Clamp the internal watt value before taking log10 of its ratio to one milliwatt.
        out = 10.0 * np.log10(np.maximum(x, 1e-300) / 1e-3)
    # Restore the distance in the original suffix before converting natural-log loss to dB.
    elif spec.kind == "db_per_len":
        # The loss across one preset length is the coefficient per metre times that length in metres.
        out = x * spec.scale / _LN10_OVER_10
    # Convert fractional noise power per hertz to a logarithmic density, using the same display floor.
    elif spec.kind == "db_per_hz":
        # At one inverse hertz the reference density is one, so no power reference enters this logarithm.
        out = 10.0 * np.log10(np.maximum(x, 1e-300))
    else:
        # An unknown convention has no corresponding preset display scale.
        raise UnitError(f"unknown unit kind {spec.kind}")
    # A ring or world axis survives display conversion and a scalar remains a scalar.
    return out if out.ndim else float(out)


# Describe how a preset unit maps to its internal representation.
def helper_unit_description(
    key: str,  # key = field (1) - parameter name or dotted path - type str
) -> (
    str  # return = description (1) - original suffix, resulting unit and conversion convention - type str
):
    unit = helper_parameter_unit(key)
    # Dimensionless settings need no scale or unit on a report.
    if unit.kind == "none":
        return "unitless"
    # A scale is enough to recover any linear SI conversion.
    if unit.kind == "linear":
        return f"{unit.expr} -> {unit.helper_si_label} (x {unit.scale:g})"
    return f"{unit.expr} -> {unit.helper_si_label} ({unit.kind})"
