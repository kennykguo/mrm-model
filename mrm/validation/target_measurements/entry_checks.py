# check the value shape, tolerance and quantity unit of one target entry for the schema check of targets_io.
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from mrm.validation.target_measurements.types import _validation_is_number
from mrm.validation.target_measurements.units import _SPECIAL_UNITS, _UNIT_FACTORS

# closed sets
TOLERANCE_KINDS = ("abs", "rel", "interval", "inequality", "band", "rms_abs", "contour_asymmetry", "none",
                   "pending")
# Allowed keys per tolerance kind (required ones first) - an unknown key such as `hardvalue` is an error.
TOLERANCE_KEYS = {
    "abs": ("value",), "rel": ("value",), "rms_abs": ("value",), "interval": ("lo", "hi"),
    "inequality": ("op", "value", "hard_value"), "band": ("lo", "hi", "slack", "either_sign"),
    "contour_asymmetry": ("abs", "require"), "none": (), "pending": (),
}
# the required keys per tolerance kind (the leading keys of TOLERANCE_KEYS).
_REQUIRED_TOLERANCE_KEYS = {
    "abs": ("value",), "rel": ("value",), "rms_abs": ("value",), "interval": ("lo", "hi"),
    "inequality": ("op", "value"), "band": ("lo", "hi", "slack"), "contour_asymmetry": ("abs", "require"),
    "none": (), "pending": (),
}


# flatten the numeric leaves of a value or sigma (scalars, lists, mappings).
def _helper_numbers(
    x: Any,  # x = value (target unit) - number, list or mapping holding the numeric leaves of a value or sigma - type Any
) -> list[float]:  # return = numbers (target unit) - finite numeric leaves in traversal order - type list[float]
    # a finite number is its own only leaf.
    if _validation_is_number(x):
        return [float(x)]
    # a mapping contributes the leaves of its values.
    if isinstance(x, Mapping):
        out: list[float] = []
        # a value can itself be a list or mapping.
        for v in x.values():
            out.extend(_helper_numbers(v))
        # every value has been flattened, so the mapping's leaves are complete.
        return out
    # a list or tuple contributes the leaves of its items.
    if isinstance(x, (list, tuple)):
        out = []
        # an item can itself be a list or mapping.
        for v in x:
            out.extend(_helper_numbers(v))
        # every item has been flattened, so the sequence's leaves are complete.
        return out
    return []


# errors in the shape of `value` (and `sigma`) for the entry kind.
# only a deferred entry may omit value.
def _validation_value_shape(
    tid: str,  # tid = id (1) - entry id used as the message prefix - type str
    kind: str,  # kind = kind (1) - entry kind from KINDS - type str
    value: Any,  # value = value (target unit) - entry value as printed by the source, or None - type Any
    sigma: Any,  # sigma = sigma (target unit) - one standard deviation of the value, or None - type Any
    status: str,  # status = status (1) - entry status from STATUSES - type str
) -> list[str]:  # return = errors (1) - one message per shape problem, empty when valid - type list[str]
    errors: list[str] = []
    # only a deferred entry may omit its value.
    if value is None:
        # a missing value is an error unless the entry is deferred.
        if status != "deferred":
            errors.append(f"{tid}: value is null but status is {status!r} (only deferred entries may omit it)")
        # an absent value has no shape to check against its kind.
        return errors
    if kind in ("scalar", "inequality"):
        # scalar and inequality values must be single numbers.
        if not _validation_is_number(value):
            errors.append(f"{tid}: kind {kind} needs a numeric value")
    elif kind in ("interval", "band"):
        # interval and band values must be ordered [lo, hi] pairs.
        if not (isinstance(value, list) and len(value) == 2 and all(_validation_is_number(v) for v in value)
                and value[0] <= value[1]):
            errors.append(f"{tid}: kind {kind} needs value [lo, hi] with lo <= hi")
    elif kind == "curve":
        # a curve needs its x and y lists with the name and unit of x.
        if not isinstance(value, Mapping) or not {"x", "y", "x_name", "x_unit"} <= set(value):
            errors.append(f"{tid}: curve needs value {{x_name, x_unit, x, y}}")
        else:
            # with the required keys present, check the x and y lists.
            x, y = value["x"], value["y"]
            # each x needs one y, and an empty curve has nothing to compare.
            if not (isinstance(x, list) and isinstance(y, list) and len(x) == len(y) and len(x) > 0):
                errors.append(f"{tid}: curve x and y must be equal-length non-empty lists")
            # non-numeric points cannot be compared with a prediction.
            elif not all(_validation_is_number(v) for v in x + y):
                errors.append(f"{tid}: curve x and y must be numeric")
            # the x grid must be strictly increasing, so each y has a distinct ordered abscissa.
            elif any(b <= a for a, b in zip(x, x[1:])):
                errors.append(f"{tid}: curve x must be strictly increasing")
            # a sigma list gives one standard deviation per y value.
            if isinstance(sigma, list) and isinstance(y, list) and len(sigma) != len(y):
                errors.append(f"{tid}: curve sigma list must match y")
    elif kind == "set":
        # a set maps names to numbers.
        if not isinstance(value, Mapping) or not all(_validation_is_number(v) for v in value.values()):
            errors.append(f"{tid}: set needs a mapping of named numbers")
        # a sigma mapping must name the same quantities as the value.
        if isinstance(sigma, Mapping) and isinstance(value, Mapping) and set(sigma) != set(value):
            errors.append(f"{tid}: set sigma keys must match value keys")
    elif kind == "parametric":
        # a parametric value names its form and the parameters of that form.
        if not isinstance(value, Mapping) or "form" not in value or "params" not in value:
            errors.append(f"{tid}: parametric needs value {{form, params}}")
        # rectified_sine is the only parametric form that the scorer evaluates.
        elif value["form"] != "rectified_sine":
            errors.append(f"{tid}: unknown parametric form {value['form']!r}")
        # the rectified sine needs its peak, swing and period, while t0_s defaults to 0.
        elif not {"t_max_c", "delta_t_k", "period_s"} <= set(value["params"]):
            errors.append(f"{tid}: rectified_sine needs params t_max_c, delta_t_k, period_s")
    elif kind == "contour_offsets":
        # contour offsets need one level and one offset on each side of the peak per contour.
        keys = ("levels_db", "below_peak_k", "above_peak_k")
        ok = (isinstance(value, Mapping) and set(keys) <= set(value)
              and all(isinstance(value[k], list) and value[k] and all(_validation_is_number(v) for v in value[k]) for k in keys)
              and len(value["levels_db"]) == len(value["below_peak_k"]) == len(value["above_peak_k"]))
        # a missing key, an empty list, a non-number or a length mismatch fails the structure check.
        if not ok:
            errors.append(f"{tid}: contour_offsets needs equal-length numeric levels_db, below_peak_k, above_peak_k")
    return errors


# errors in one tolerance mapping — kind, required and unknown keys, numeric values, ordering and sign rules.
def _validation_tolerance(
    tid: str,  # tid = id (1) - entry id used as the message prefix - type str
    tol: Any,  # tol = tolerance (target unit) - tolerance mapping of the entry - type Any
    status: str,  # status = status (1) - entry status from STATUSES - type str
) -> list[str]:  # return = errors (1) - one message per tolerance problem, empty when valid - type list[str]
    errors: list[str] = []
    # without a known kind, no key rule applies to the mapping.
    if not isinstance(tol, Mapping) or tol.get("kind") not in TOLERANCE_KINDS:
        return [f"{tid}: tolerance must be a mapping with kind in {TOLERANCE_KINDS}"]
    kind = tol["kind"]
    for key in _REQUIRED_TOLERANCE_KEYS[kind]:
        # every required key of the kind must be present.
        if key not in tol:
            errors.append(f"{tid}: tolerance kind {kind} needs {key!r}")
    # a key outside the kind's allowed set is an error, such as hardvalue for hard_value.
    unknown = sorted(set(tol) - {"kind"} - set(TOLERANCE_KEYS[kind]))
    # a misspelt key would otherwise be ignored silently.
    if unknown:
        errors.append(f"{tid}: tolerance kind {kind} does not take {unknown}")
    for key in ("value", "lo", "hi", "slack", "abs", "hard_value"):
        # every numeric tolerance key must hold a finite number.
        if key in tol and key != "require" and not _validation_is_number(tol[key]):
            errors.append(f"{tid}: tolerance {key} must be numeric")
    # abs, rel and rms_abs limits on the size of a miss must be positive.
    if kind in ("abs", "rel", "rms_abs") and _validation_is_number(tol.get("value")) and tol["value"] <= 0:
        errors.append(f"{tid}: tolerance value must be positive")
    # an interval or band must be ordered with lo <= hi.
    if kind in ("interval", "band") and _validation_is_number(tol.get("lo")) and _validation_is_number(tol.get("hi")) and tol["lo"] > tol["hi"]:
        errors.append(f"{tid}: tolerance lo must not exceed hi")
    # band slack widens both limits, so it cannot be negative.
    if kind == "band" and _validation_is_number(tol.get("slack")) and tol["slack"] < 0:
        errors.append(f"{tid}: band slack must be non-negative")
    # either_sign mirrors a band, so it applies only to kind band and must be a boolean.
    if "either_sign" in tol and (kind != "band" or not isinstance(tol["either_sign"], bool)):
        errors.append(f"{tid}: either_sign is a boolean allowed only for kind band")
    # an inequality is a lower bound with >= or an upper bound with <=.
    if kind == "inequality" and tol.get("op") not in (">=", "<="):
        errors.append(f"{tid}: inequality op must be '>=' or '<='")
    # hard_value must lie on the failing side of value so that a soft fail lies between the two limits.
    if kind == "inequality" and "hard_value" in tol and _validation_is_number(tol.get("value")) and _validation_is_number(tol["hard_value"]):
        # for >= the hard limit is at or below value, and for <= it is at or above value.
        worse_ok = tol["hard_value"] <= tol["value"] if tol.get("op") == ">=" else tol["hard_value"] >= tol["value"]
        # a hard limit on the passing side would leave no soft fail region.
        if not worse_ok:
            errors.append(f"{tid}: hard_value must be on the failing side of value")
    # contour_asymmetry states which side of the peak must be wider.
    if kind == "contour_asymmetry" and tol.get("require") not in ("cold_side_wider", "hot_side_wider"):
        errors.append(f"{tid}: contour_asymmetry require must be cold_side_wider or hot_side_wider")
    # a pending tolerance is allowed only on a deferred entry, which is not scored.
    if kind == "pending" and status != "deferred":
        errors.append(f"{tid}: tolerance 'pending' is allowed only for deferred entries")
    return errors


# a quantity name that ends in a unit token must end in its own unit (the unit-suffix grammar).
def _validation_quantity_unit_errors(
    tid: str,  # tid = id (1) - entry id used as the message prefix - type str
    quantity: str,  # quantity = quantity (1) - snake_case quantity name of the entry - type str
    unit: str,  # unit = unit (1) - unit string of the entry - type str
) -> list[str]:  # return = errors (1) - one message when the name ends in another unit token, else empty - type list[str]
    # a dimensionless, mixed or none unit has no suffix to match, and a name ending in its own unit is consistent.
    if unit in ("1", "mixed", "none") or quantity.endswith("_" + unit):
        return []
    last = quantity.rsplit("_", 1)[-1]
    # a name that ends in another unit token contradicts the entry's unit.
    if last in _UNIT_FACTORS or last in _SPECIAL_UNITS:
        return [f"{tid}: quantity {quantity!r} ends in unit token {last!r} but unit is {unit!r}"]
    return []
