# Validate the manufacturing variation drawn separately for each device, ring or laser line.
from __future__ import annotations

from mrm.params import schema
from mrm.params.configuration.definitions import _VARIATION_FIELDS, _GEOMETRY_DIMS, _GEOMETRY_DIM_FIELDS, _GEOMETRY_FIELDS
from mrm.params.configuration.entry_evidence import _validation_entry_evidence, _validation_entry_fields
from mrm.params.configuration.records import Config
from mrm.params.configuration.value_checks import _validation_finite_number
from mrm.params.units import helper_split_unit_suffix


# Check the spreads and the device axes that receive independent manufacturing errors.
def _validation_device_variation(
    cfg: Config,  # cfg = device (mixed units) - nominal device and the registry of its physical inputs - type Config
    strict: bool,  # strict = required (1) - whether the preset must supply complete provenance - type bool scalar
    errs: list[str],  # errs = problems (1) - destination for diagnostics from this preset - type list[str]
) -> (
    None  # return = None - append problems found in this declaration to the device diagnostics - type None
):
    # Each entry describes manufacturing errors for a physical property at its own device level.
    for path, entry in cfg.variation.items():
        where = f"variation.{path}"
        _validation_entry_fields(entry.fields, _VARIATION_FIELDS, where, errs)
        _validation_entry_evidence(entry.fields, where, strict, cfg, errs)
        key = schema.SCHEMA.get(path)
        # A misspelled key has no axis along which a device spread could be drawn.
        if key is None:
            suggestions = schema.helper_suggest_fields(path)
            # When a similar key exists, include it in the diagnostic without changing the input.
            errs.append(f"{where}: {path!r} is not a schema key (variation is keyed by config path)"
                        + (f" (did you mean {', '.join(suggestions)}?)" if suggestions else ""))
            # Skip the remaining checks for this unknown physical quantity.
            continue
        # A relation determines its outputs from the manufacturing variation of its inputs.
        if key.derived_only:
            errs.append(f"{where}: {path} is derived; vary an input")
        # A spread is defined around a base value supplied by the selected device.
        if path not in cfg.leaves:
            errs.append(f"{where}: {path} is not set in this config")
        # The relation solver supplies a free member only after the independent inputs are sampled.
        elif cfg.leaves[path].helper_needs_relation:
            errs.append(f"{where}: {path} is a free relation member; vary an input")
        # Manufacturing variation acts on numerical inputs that belong to one die, ring or laser line.
        if key.type != "float" or key.level == "global":
            errs.append(f"{where}: only die-, ring- or line-level float leaves can vary (level of {path}: {key.level})")
        level = entry.fields.get("level", key.level)
        allowed = {"die": ("die",), "ring": ("die", "ring"), "line": ("die", "line")}.get(key.level, ())
        # A die-wide error can act on rings or lines, while a local error needs the matching axis.
        if level not in allowed:
            errs.append(f"{where}: level {level!r} not allowed for a {key.level}-level leaf (allowed {list(allowed)})")
        dist = entry.fields.get("dist", "normal")
        # These three distributions have implemented device-variation samplers.
        if dist not in ("normal", "lognormal", "uniform"):
            errs.append(f"{where}: dist {dist!r} must be normal, lognormal or uniform")
        # Relative errors and lognormal spreads naturally multiply the base value.
        mode = entry.fields.get("mode", "scale" if (dist == "lognormal" or "rel_sigma" in entry.fields) else "offset")
        # Manufacturing errors can shift or scale a given property.
        if mode not in ("offset", "scale"):
            errs.append(f"{where}: mode {mode!r} must be offset or scale")
        # A lognormal law is the product of a positive base value and an exponentiated normal draw.
        if dist == "lognormal" and mode != "scale":
            errs.append(f"{where}: lognormal variation is multiplicative (mode: scale)")
        # Offsets preserve the meaning of a temperature difference or a power difference in dB.
        if mode == "scale" and helper_split_unit_suffix(path)[1].kind in ("celsius", "dbm"):
            errs.append(f"{where}: a multiplicative (scale, lognormal or rel_sigma) variation of an affine (_c) or "
                        f"logarithmic (_dbm) value has no meaning; use mode offset with sigmas in K or dB")
        corr = entry.fields.get("corr_length_um")
        # Exponential spatial correlation requires a positive finite decay length.
        if corr is not None and not (_validation_finite_number(corr) and corr > 0):
            errs.append(f"{where}.corr_length_um: must be a number > 0")
        # Spatial separation is defined between physical rings on the die.
        if corr is not None and level != "ring":
            errs.append(f"{where}.corr_length_um: spatial correlation needs level ring")
        # A fractional tolerance already defines the local spread and would hide a second ring or line sigma.
        if entry.fields.get("rel_sigma") and any(entry.fields.get(f) for f in ("ring_sigma", "line_sigma")):
            errs.append(f"{where}: choose rel_sigma or a local ring_sigma/line_sigma for this property")
        # A linear fractional perturbation has a different distribution from exponentiating a normal draw.
        if entry.fields.get("rel_sigma") and dist == "lognormal":
            errs.append(f"{where}: a lognormal local spread uses ring_sigma or line_sigma in log units")
        sigma_fields = [f for f in ("die_sigma", "ring_sigma", "line_sigma", "rel_sigma") if f in entry.fields]
        # A variation entry must specify the magnitude of at least one random component.
        if not sigma_fields:
            errs.append(f"{where}: needs die_sigma, ring_sigma/line_sigma or rel_sigma")
        # Each named sigma is the spread of one independent source of variation.
        for f in sigma_fields:
            # Standard deviations are finite and nonnegative, including a deterministic zero.
            if not _validation_finite_number(entry.fields[f]) or entry.fields[f] < 0:
                errs.append(f"{where}.{f}: must be a number >= 0")
        # A ring-specific draw needs one slot per ring.
        if "ring_sigma" in entry.fields and level != "ring":
            errs.append(f"{where}: ring_sigma needs level ring")
        # A line-specific draw needs one slot per laser line.
        if "line_sigma" in entry.fields and level != "line":
            errs.append(f"{where}: line_sigma needs level line")
        # A relative deviation is a fraction of the base physical value.
        if "rel_sigma" in entry.fields and mode != "scale":
            errs.append(f"{where}: rel_sigma is a relative (scale) variation")
    # Geometry errors share sensitivities and are validated together across dimensions.
    if cfg.geometry:
        _validation_geometry_variation(cfg, strict, errs)


# Check dimensional errors and the optical sensitivities that turn them into device-property changes.
def _validation_geometry_variation(
    cfg: Config,  # cfg = device (mixed units) - nominal device and the registry of its physical inputs - type Config
    strict: bool,  # strict = required (1) - whether the preset must supply complete provenance - type bool scalar
    errs: list[str],  # errs = problems (1) - destination for diagnostics from this preset - type list[str]
) -> (
    None  # return = None - append problems found in this declaration to the device diagnostics - type None
):
    geometry = cfg.geometry
    _validation_entry_fields(geometry, _GEOMETRY_FIELDS, "variation.geometry", errs)
    _validation_entry_evidence(geometry, "variation.geometry", strict, cfg, errs)
    # Each geometric dimension may have its own fabrication and spatial spreads.
    for d in _GEOMETRY_DIMS:
        # Dimensions omitted from the preset do not generate a manufacturing error.
        if d in geometry:
            # Only the named dimensional fields have a defined meaning for the geometry sampler.
            if not isinstance(geometry[d], dict) or set(geometry[d]) - _GEOMETRY_DIM_FIELDS:
                errs.append(f"variation.geometry.{d}: fields must be {sorted(_GEOMETRY_DIM_FIELDS)}")
                # An invalid dimensional record cannot supply physical spreads.
                continue
            # Each distance field uses its own permissible range.
            for f, x in geometry[d].items():
                # RMS errors may vanish, while the decay length of a spatial correlation must be positive.
                if not _validation_finite_number(x) or x < 0 or (f == "corr_length_um" and x == 0):
                    errs.append(f"variation.geometry.{d}.{f}: must be a number >= 0 (corr_length_um > 0)")
    # The gap convention decides whether a wider guide reduces both coupling gaps.
    if "width_closes_gaps" in geometry and not isinstance(geometry["width_closes_gaps"], bool):
        errs.append("variation.geometry.width_closes_gaps: must be true or false")
    jacobians = geometry.get("jacobians", ["ring.geometry.jacobian"])
    # A single sensitivity table is shorthand for a list with one member.
    if isinstance(jacobians, str):
        jacobians = [jacobians]
    # Geometry sensitivities are identified by physical leaf paths in this preset.
    if not isinstance(jacobians, (list, tuple)) or any(not isinstance(path, str) for path in jacobians):
        errs.append("variation.geometry.jacobians: expected one leaf path or a list of paths")
        # Malformed references cannot be checked against the device leaves.
        return
    # Every specified table contributes derivatives for the geometry changes.
    for jacobian_path in jacobians:
        # Without the referenced sensitivity the sampler cannot turn a dimension change into a physical change.
        if jacobian_path not in cfg.leaves:
            errs.append(f"variation.geometry: Jacobian leaf {jacobian_path!r} is not set (the extraction stores the "
                        f"Jacobians; inline them with provenance until it does)")
