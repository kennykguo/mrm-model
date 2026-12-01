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
def _helper_token_scale(tok: str) -> float | None:
    match = _TOKEN_RE.match(tok)
    if not match or match.group(1) not in _UNIT_FACTORS:
        return None
    return _UNIT_FACTORS[match.group(1)] ** (int(match.group(2)) if match.group(2) else 1)


# split a unit string of the suffix grammar into numerator and denominator factors.
# Grammar (as mrm/params/units.py) — factors are tokens with an optional exponent digit (`um2`), optionally preceded by `rt` (square root).
# every factor after the first `per` is in the denominator.
# `"pm_per_k"` -> (("pm",), ("k",)).
# `"pa_per_rt_hz"` -> (("pa",), ("rt_hz",)).
# `"db"` -> (("db",), ()).
# `"1"` (dimensionless), `"mixed"` and `"none"` parse to themselves.
# raises ValueError otherwise.
def helper_parse_unit(unit: str) -> tuple[
    tuple[str, ...],
    tuple[str, ...],
]:
    if not isinstance(unit, str) or not unit:
        raise ValueError(f"unit must be a non-empty string, got {unit!r}")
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
    while i < len(raw):
        token = raw[i]
        if token == "per":
            if i == len(raw) - 1 or i == 0:
                raise ValueError(f"unit {unit!r}: 'per' needs factors on both sides")
            target = denominator
            i += 1
            continue
        prefix = ""
        if token == "rt":
            if i == len(raw) - 1:
                raise ValueError(f"unit {unit!r}: 'rt' must precede a unit token")
            prefix, i = "rt_", i + 1
            token = raw[i]
        if token in _SPECIAL_UNITS:
            raise ValueError(f"unit {unit!r}: {token!r} is only allowed alone (use 'k' for a temperature rate)")
        if _helper_token_scale(token) is None:
            raise ValueError(f"unit {unit!r}: unknown token {token!r}")
        target.append(prefix + token)
        i += 1
    if not numerator:
        raise ValueError(f"unit {unit!r}: no numerator factor")
    return (
        tuple(numerator),
        tuple(denominator),
    )


# sI scale of a linear unit — value_SI = factor * value (`"1"` -> 1).
# raises ValueError for the special units `c` (affine), `db` and `dbm` (logarithmic. use `physics_to_si`) and for `mixed`/`none`.
def physics_unit_factor(unit: str) -> float:
    if unit in _SPECIAL_UNITS:
        raise ValueError(f"{unit!r} is not linear; use to_si()")
    if unit in _NON_UNITS:
        raise ValueError(f"{unit!r} is not a unit")
    if unit == _DIMENSIONLESS:
        return 1.0
    numerator, denominator = helper_parse_unit(unit)

    def physics_factor_scale(tok: str) -> float:
        if tok.startswith("rt_"):
            return math.sqrt(_helper_token_scale(tok[3:]))
        return _helper_token_scale(tok)

    factor = 1.0
    for t in numerator:
        factor *= physics_factor_scale(t)
    for t in denominator:
        factor /= physics_factor_scale(t)
    return factor


# convert a value (scalar, sequence or ndarray) from `unit` to SI, with the conventions of mrm.params.units.
# Equations — linear units, x_SI = scale * x.
# absolute degC (`c`), T_K = T_C + 273.15.
# `db` becomes the natural-log power ratio x * ln(10) / 10.
# `dbm` becomes watts, P_W = 1e-3 * 10**(P_dBm / 10).
# Targets are compared in their printed unit (`validation_score_prediction`).
# this is a convenience for replicas.
def physics_to_si(
    value: Any,
    unit: str,
) -> Any:
    arr = np.asarray(value, dtype=float)
    if unit == "db":
        out = arr * _LN10_OVER_10
    elif unit == "dbm":
        out = 1e-3 * 10.0 ** (arr / 10.0)
    elif unit == "c":
        out = arr + T0_K
    else:
        out = arr * physics_unit_factor(unit)
    return out.item() if out.ndim == 0 else out
