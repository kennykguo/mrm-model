# Check that a numerical uncertainty distribution can be drawn and respects its declared physical range.
from __future__ import annotations

from mrm.params import schema
from mrm.params.configuration.records import Config, UncertaintyEntry
from mrm.params.configuration.value_checks import _validation_finite_number, _validation_numeric_value, _validation_within_bounds
from mrm.params.units import helper_split_unit_suffix


# Return valid endpoints of a bounded draw so the caller can check them against the device.
def _validation_interval_limits(
    fields: dict,  # fields = declaration (mixed units) - settings and provenance of this distribution - type dict
    where: str,  # where = location (1) - path of the entry in the device document - type str scalar
    errs: list[str],  # errs = problems (1) - destination for diagnostics from this preset - type list[str]
) -> (
    list[float]  # return = limits (field units) - endpoints to check against the physical range of the target - type list[float]
):
    bounds = []
    lo, hi = fields.get("low"), fields.get("high")
    # Finite ordered endpoints are required to transform a uniform probability into a draw.
    if not all(_validation_finite_number(x) for x in (lo, hi)) or lo > hi:
        errs.append(f"{where}: needs numbers low <= high")
    else:
        # Valid endpoints can now be compared with the physical limits of the target.
        bounds = [lo, hi]
    d = fields.get("dist", "uniform")
    # The sampler implements these three bounded probability laws.
    if d not in ("uniform", "loguniform", "triangular"):
        errs.append(f"{where}: dist {d!r} must be uniform, loguniform or triangular")
    # A log-uniform interval needs a finite logarithm at both endpoints.
    if d == "loguniform" and _validation_finite_number(lo) and lo <= 0:
        errs.append(f"{where}: loguniform needs low > 0")
    nominal = fields.get("nominal")
    # The peak must lie inside the triangle or its inverse distribution is undefined.
    if d == "triangular" and bounds and _validation_finite_number(nominal) and not bounds[0] <= nominal <= bounds[1]:
        errs.append(f"{where}: the triangular mode (nominal {nominal}) must lie in [low, high]")
    return bounds


# Check support, spread and truncation of a normal or lognormal draw.
def _validation_distribution_limits(
    fields: dict,  # fields = declaration (mixed units) - settings and provenance of this distribution - type dict
    where: str,  # where = location (1) - path of the entry in the device document - type str scalar
    errs: list[str],  # errs = problems (1) - destination for diagnostics from this preset - type list[str]
) -> (
    list[float]  # return = limits (field units) - endpoints to check against the physical range of the target - type list[float]
):
    distribution = fields.get("dist", "normal")
    # A distribution entry uses a normal axis, optionally exponentiated for multiplicative uncertainty.
    if distribution not in ("normal", "lognormal"):
        errs.append(f"{where}: dist {distribution!r} must be normal or lognormal")
    center, sigma = fields.get("mean"), fields.get("sigma")
    valid = _validation_finite_number(center) and _validation_finite_number(sigma) and sigma >= 0
    # A negative or nonfinite spread cannot define the intended Gaussian distribution.
    if not valid:
        errs.append(f"{where}: needs finite numbers mean and sigma >= 0")
    # Exponentiating a normal draw multiplies a strictly positive median.
    elif distribution == "lognormal" and center <= 0:
        errs.append(f"{where}: lognormal needs mean > 0 (the median)")
    bounds = fields.get("truncate")
    # An untruncated distribution supplies no finite cutoffs to check against a leaf.
    if bounds is None:
        return []
    # The two bounds must enclose probability mass on an ordered axis.
    if not (isinstance(bounds, (list, tuple)) and len(bounds) == 2 and _validation_numeric_value(bounds) and bounds[0] < bounds[1]):
        errs.append(f"{where}: truncate must be [low, high] with finite low < high")
        # Invalid endpoints cannot be compared with the physical range of the device.
        return []
    low, high = bounds
    # The lognormal distribution assigns zero mass to every nonpositive interval.
    if distribution == "lognormal" and high <= 0:
        errs.append(f"{where}: lognormal truncation must include positive values")
    # Conditioning a constant on an interval excluding it leaves no values to draw.
    if valid and sigma == 0 and not low <= center <= high:
        errs.append(f"{where}: truncation excludes the only possible value {center}")
    return [low, high]


# Check absolute draw limits and named corners against the declared range of the physical input.
def _validation_numeric_uncertainty(
    cfg: Config,  # cfg = device (mixed units) - nominal device and the registry of its physical inputs - type Config
    entry: UncertaintyEntry,  # entry = uncertainty (mixed units) - one distribution shared by the rings in a world - type UncertaintyEntry
    where: str,  # where = location (1) - path of the entry in the device document - type str scalar
    errs: list[str],  # errs = problems (1) - destination for diagnostics from this preset - type list[str]
) -> (
    None  # return = None - append problems found in this declaration to the device diagnostics - type None
):
    target = entry.fields.get("target")
    mode = entry.fields.get("mode", "absolute")
    # These modes determine whether the draw replaces, scales or shifts the input.
    if mode not in ("absolute", "scale", "offset"):
        errs.append(f"{where}: mode {mode!r} must be absolute, scale or offset")
    # A standalone uncertainty has no schema entry specifying native units.
    target_key = schema.SCHEMA.get(target) if target is not None else None
    # Multiplying a Celsius reading depends on the chosen zero and multiplying dBm scales a logarithm.
    if target_key is not None and mode == "scale" and helper_split_unit_suffix(target)[1].kind in ("celsius", "dbm"):
        errs.append(f"{where}: mode scale multiplies {target}, an affine (_c) or logarithmic (_dbm) value; use "
                    f"mode offset")
    # An interval has two direct physical endpoints.
    if entry.fields.get("kind") == "interval":
        values = _validation_interval_limits(entry.fields, where, errs)
    else:
        # An unbounded law supplies finite limits only when truncation is specified.
        values = _validation_distribution_limits(entry.fields, where, errs)
    corners = entry.fields.get("corners", {})
    # A named corner must be selectable independently by its name.
    if not isinstance(corners, dict):
        errs.append(f"{where}.corners: expected a mapping of names to values")
        corners = {}
    # Each explicit corner is also reachable as a pinned device input.
    for name, corner in corners.items():
        # A corner may attach source metadata alongside its numeric value.
        value = corner.get("value") if isinstance(corner, dict) else corner
        # Only finite scalar corners can become a physical value in a world.
        if _validation_finite_number(value):
            values.append(value)
        else:
            # An invalid corner must be reported by name so the preset can be corrected.
            errs.append(f"{where}.corners.{name}: must be a finite number or {{value, ...}}")
    nominal = entry.fields.get("nominal")
    # Without a target the nominal run has no base input to inherit.
    if target is None and nominal is None:
        errs.append(f"{where}: an entry without target needs a nominal value")
    # A declared nominal value is reachable even when no random worlds are requested.
    if nominal is not None:
        # Include the nominal value in the checks on every reachable absolute input.
        if _validation_finite_number(nominal):
            values.append(nominal)
        else:
            # Nonfinite nominal values would corrupt a deterministic experiment.
            errs.append(f"{where}: nominal must be a finite number")
    # Only absolute draws are expressed directly in the units of the target.
    if target_key is not None and mode == "absolute" and target_key.bounds is not None:
        # Every explicit endpoint and selectable corner must meet the model’s physical limits.
        if values and not _validation_within_bounds(values, *target_key.bounds):
            errs.append(f"{where}: values {values} reach outside the physical bounds {list(target_key.bounds)} "
                        f"of {target}")
    # A device may declare a tighter range than the schema allows.
    leaf_range = cfg.leaves[target].range if (target_key is not None and target in cfg.leaves) else None
    # Compare numbers only when both ends of the declared device range are valid.
    if (mode == "absolute" and isinstance(leaf_range, tuple) and len(leaf_range) == 2
            and _validation_numeric_value(list(leaf_range))):
        # a world's value of the target is the drawn or pinned value itself, so the leaf's declared range must hold every one of them (a range includes every selectable value)
        out = [x for x in values if not float(leaf_range[0]) <= float(x) <= float(leaf_range[1])]
        # Report all reachable values that contradict the range recorded for this device.
        if out:
            errs.append(f"{where}: values {out} lie outside the range {list(leaf_range)} of {target}; a "
                        f"leaf's range must include every value a world can take (widen it or move the "
                        f"bound/corner)")
