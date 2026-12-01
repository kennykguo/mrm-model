# Interpret the units used by measured targets, predictions and error bands.
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from mrm.units import Q_E, T0_K

# units
# Unit tokens of the unit-suffix grammar, kept identical to mrm/params/units.py (tests/closure/test_targets_schema.py cross-checks the two).
# the values are the SI scales of exact SI prefixes (definitions, not measurements) - eV uses the exact elementary charge.
# "codes" (converter counts) and the targets-only "1" are dimensionless.
# "c" (absolute degC, affine), "db" and "dbm" are special and allowed only alone - a temperature rate or difference uses "k" (for example "k_per_s").
_UNIT_FACTORS: dict[str, float] = {
    "pm": 1e-12, "nm": 1e-9, "um": 1e-6, "mm": 1e-3, "cm": 1e-2, "m": 1.0,
    "ps": 1e-12, "ns": 1e-9, "us": 1e-6, "ms": 1e-3, "s": 1.0,
    "hz": 1.0, "khz": 1e3, "mhz": 1e6, "ghz": 1e9, "thz": 1e12, "gbps": 1e9,
    "w": 1.0, "mw": 1e-3, "uw": 1e-6, "nw": 1e-9,
    "a": 1.0, "ma": 1e-3, "ua": 1e-6, "na": 1e-9, "pa": 1e-12,
    "v": 1.0, "mv": 1e-3, "ohm": 1.0, "f": 1.0, "pf": 1e-12, "ff": 1e-15,
    "k": 1.0, "ev": Q_E, "j": 1.0, "pj": 1e-12, "fj": 1e-15,
    "pct": 1e-2, "frac": 1.0, "ppm": 1e-6, "codes": 1.0, "lsb": 1.0,
}
_SPECIAL_UNITS = ("c", "db", "dbm")           # not linear - allowed only alone, converted by physics_to_si()
_DIMENSIONLESS = "1"
# values of the unit field that are not units.
# "mixed" - a set whose keys end in their own units (kind set only).
# "none" - no unit (excluded.yaml only).
_NON_UNITS = ("mixed", "none")
_LN10_OVER_10 = math.log(10.0) / 10.0       # dB -> natural-log power ratio (definition of the decibel)
_TOKEN_RE = re.compile(r"^([a-z]+?)([23])?$")  # a unit token with an optional exponent digit, for example "um2"


# raised when a target file violates the schema or the calibration / held-out split.
class TargetSchemaError(ValueError):
    pass


# sI scale of one unit token (`"um2"` -> 1e-12), or None for an unknown token.
def _helper_token_scale(
    tok: str,  # tok = token (1) - one factor of the unit-suffix grammar with an optional exponent digit, such as um2 - type str
) -> float | None:  # return = scale (SI per unit) - SI scale of the token raised to its exponent, or None for an unknown token - type float or None
    match = _TOKEN_RE.match(tok)
    # a token outside the shared unit table has no defined SI scale.
    if not match or match.group(1) not in _UNIT_FACTORS:
        return None
    # an exponent digit raises the prefix scale to that power, so um2 is 1e-12, and a bare token keeps exponent 1.
    return _UNIT_FACTORS[match.group(1)] ** (int(match.group(2)) if match.group(2) else 1)


# split a unit string of the suffix grammar into numerator and denominator factors.
# Grammar (as mrm/params/units.py) — factors are tokens with an optional exponent digit (`um2`), optionally preceded by `rt` (square root).
# every factor after the first `per` is in the denominator.
# `"pm_per_k"` -> (("pm",), ("k",)).
# `"pa_per_rt_hz"` -> (("pa",), ("rt_hz",)).
# `"db"` -> (("db",), ()).
# `"1"` (dimensionless), `"mixed"` and `"none"` parse to themselves.
# raises ValueError otherwise.
def helper_parse_unit(
    unit: str,  # unit = unit (1) - unit string of the target key-suffix grammar, such as pm_per_k - type str
) -> tuple[
    tuple[str, ...],  # return[0] = numerator (1) - factor tokens before the first per, with rt_ marking a square root - type tuple[str, ...]
    tuple[str, ...],  # return[1] = denominator (1) - factor tokens after the first per, with rt_ marking a square root - type tuple[str, ...]
]:
    # an empty or non-string unit field has no factors to parse.
    if not isinstance(unit, str) or not unit:
        raise ValueError(f"unit must be a non-empty string, got {unit!r}")
    # special, dimensionless and non-unit values are allowed only alone, so they parse to themselves.
    if unit in _SPECIAL_UNITS or unit in _NON_UNITS or unit == _DIMENSIONLESS:
        return (
            (unit,),
            (),
        )
    raw = unit.split("_")
    numerator: list[str] = []
    denominator: list[str] = []
    target = numerator
    i = 0
    # every factor after the first per is in the denominator, so the walk switches lists there.
    while i < len(raw):
        token = raw[i]
        # per separates the numerator factors from the denominator factors.
        if token == "per":
            # a leading or trailing per leaves one side of the ratio without a factor.
            if i == len(raw) - 1 or i == 0:
                raise ValueError(f"unit {unit!r}: 'per' needs factors on both sides")
            target = denominator
            i += 1
            # the per token itself is not a factor, so the walk resumes at the next token.
            continue
        prefix = ""
        # rt marks the square root of the factor that follows it.
        if token == "rt":
            # a trailing rt has no factor to take the root of.
            if i == len(raw) - 1:
                raise ValueError(f"unit {unit!r}: 'rt' must precede a unit token")
            # keep the root marker and advance to the factor it modifies.
            prefix, i = "rt_", i + 1
            token = raw[i]
        # c, db and dbm are not linear, so they cannot combine with other factors.
        if token in _SPECIAL_UNITS:
            raise ValueError(f"unit {unit!r}: {token!r} is only allowed alone (use 'k' for a temperature rate)")
        # a token outside the shared unit table has no SI scale.
        if _helper_token_scale(token) is None:
            raise ValueError(f"unit {unit!r}: unknown token {token!r}")
        # record the factor with its root marker on the current side of the ratio.
        target.append(prefix + token)
        i += 1
    # a ratio needs a numerator factor to define its scale.
    if not numerator:
        raise ValueError(f"unit {unit!r}: no numerator factor")
    return (
        tuple(numerator),
        tuple(denominator),
    )


# scale in SI of one parsed factor, where an rt_ factor is the square root of its token.
def _physics_factor_scale(
    tok: str,  # tok = factor (1) - one parsed factor token, optionally prefixed by rt_ - type str
) -> float:  # return = scale (SI per unit) - SI scale of the factor - type float
    if tok.startswith("rt_"):
        # rt marks a square root in the unit grammar, so the factor scale is sqrt(token scale).
        return math.sqrt(_helper_token_scale(tok[3:]))
    # a factor without rt uses its token scale directly.
    return _helper_token_scale(tok)


# sI scale of a linear unit — value_SI = factor * value (`"1"` -> 1).
# raises ValueError for the special units `c` (affine), `db` and `dbm` (logarithmic. use `physics_to_si`) and for `mixed`/`none`.
def physics_unit_factor(
    unit: str,  # unit = unit (1) - linear unit string of the target key-suffix grammar - type str
) -> float:  # return = factor (SI per unit) - scale with value_SI = factor * value - type float
    # affine degC and logarithmic dB units have no single multiplicative scale.
    if unit in _SPECIAL_UNITS:
        raise ValueError(f"{unit!r} is not linear; use to_si()")
    # mixed and none are values of the unit field that are not units.
    if unit in _NON_UNITS:
        raise ValueError(f"{unit!r} is not a unit")
    # a dimensionless value is already in SI, so its factor is 1.
    if unit == _DIMENSIONLESS:
        return 1.0
    numerator, denominator = helper_parse_unit(unit)

    factor = 1.0
    for t in numerator:
        # value_SI = factor * value - each numerator factor multiplies the scale.
        factor *= _physics_factor_scale(t)
    for t in denominator:
        # each factor after per divides the scale.
        factor /= _physics_factor_scale(t)
    return factor


# convert a value (scalar, sequence or ndarray) from `unit` to SI, with the conventions of mrm.params.units.
# Equations — linear units, x_SI = scale * x.
# absolute degC (`c`), T_K = T_C + 273.15.
# `db` becomes the natural-log power ratio x * ln(10) / 10.
# `dbm` becomes watts, P_W = 1e-3 * 10**(P_dBm / 10).
# Targets are compared in their printed unit (`validation_score_prediction`).
# this is a convenience for replicas.
def physics_to_si(
    value: Any,  # value = x (unit) - scalar, sequence or ndarray in the printed unit, any shape - type scalar, sequence or ndarray
    unit: str,  # unit = unit (1) - printed unit of value in the key-suffix grammar - type str
) -> Any:  # return = x_SI (SI units) - float for a scalar input, else a float64 ndarray of the shape of value - type float or ndarray
    arr = np.asarray(value, dtype=float)
    if unit == "db":
        # db becomes the natural-log power ratio x * ln(10) / 10.
        out = arr * _LN10_OVER_10
    elif unit == "dbm":
        # dbm becomes watts, P_W = 1e-3 * 10**(P_dBm / 10).
        out = 1e-3 * 10.0 ** (arr / 10.0)
    elif unit == "c":
        # absolute degC becomes kelvin, T_K = T_C + 273.15.
        out = arr + T0_K
    else:
        # linear units scale by their SI factor, x_SI = scale * x.
        out = arr * physics_unit_factor(unit)
    # a scalar input returns a Python float rather than a zero-dimensional array.
    return out.item() if out.ndim == 0 else out
