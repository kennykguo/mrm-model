# Check uncertainty distributions, manufacturing variation and their evidence.
from __future__ import annotations

import difflib

from mrm.params import schema
from mrm.params.configuration.choices import (
    _assembly_hypothesis_choices,
)
from mrm.params.configuration.definitions import (
    _GEOMETRY_DIM_FIELDS,
    _GEOMETRY_DIMS,
    _GEOMETRY_FIELDS,
    _UNCERTAINTY_FIELDS,
    _VARIATION_FIELDS,
    GENERATIONS,
    _validation_evidence_label,
)
from mrm.params.configuration.overrides import (
    _validate_label_entry,
)
from mrm.params.configuration.records import (
    Config,
)
from mrm.params.configuration.value_checks import (
    _validation_field_value,
    _validation_within_bounds,
    _helper_device_axis_sizes,
    _validation_numeric_value,
)
from mrm.params.units import parse_key


# check the provenance, generation and source of an uncertainty or variation entry.
def _check_entry_provenance(fields: dict, where: str, strict: bool, cfg: Config, errs: list[str]) -> None:
    prov = fields.get("provenance")
    if prov is None:
        if strict:
            errs.append(f"{where}: entry has no provenance")
        return
    _validation_evidence_label(prov, where, errs)
    if strict and prov != "override":
        for f in ("generation", "source"):
            if fields.get(f) is None:
                errs.append(f"{where}: entry has no {f}")
    generation = fields.get("generation")
    if generation is not None and generation not in GENERATIONS:
        errs.append(f"{where}: generation {generation!r} not in {sorted(GENERATIONS)}")
    source = fields.get("source")
    if source is not None and cfg.sources is not None and str(source) not in cfg.sources:
        errs.append(f"{where}: source {source!r} is not a known source key")


# check shared model uncertainty, its targets, and its possible values.
# hypotheses must define valid choices consistent with the nominal config.
# numeric entries must use valid distributions, bounds, and units.
# absolute draws and corners must fit the target's physical bounds and declared range.
def _validate_uncertainty(cfg: Config, strict: bool, errs: list[str]) -> None:
    for name, entry in cfg.uncertainty.items():
        where = f"uncertainty.{name}"
        kind = entry.kind
        if kind not in _UNCERTAINTY_FIELDS:
            errs.append(f"{where}: kind {kind!r} must be one of {sorted(_UNCERTAINTY_FIELDS)}")
            continue
        bad = set(entry.fields) - _UNCERTAINTY_FIELDS[kind] - {"_override_paths"}
        if bad:
            for b in sorted(bad):
                s = difflib.get_close_matches(b, sorted(_UNCERTAINTY_FIELDS[kind]), n=1)
                errs.append(f"{where}: unknown field {b!r} for kind {kind}"
                            + (f" (did you mean {s[0]!r}?)" if s else ""))
        _check_entry_provenance(entry.fields, where, strict, cfg, errs)
        target = entry.target
        if target is not None:
            key = schema.lookup(target)
            if key is None:
                sugg = schema.suggest(target)
                errs.append(f"{where}: target {target!r} is not a schema key"
                            + (f" (did you mean {', '.join(sugg)}?)" if sugg else ""))
                continue
            if key.derived_only:
                errs.append(f"{where}: target {target!r} is derived; vary an input instead")
            if kind != "hypothesis" and key.physical and target not in cfg.leaves:
                errs.append(f"{where}: target {target!r} is not set in this config")
            if kind != "hypothesis" and cfg.is_given(target) is False and target in cfg.leaves:
                errs.append(f"{where}: target {target!r} is a free relation member (null or derived); vary an input")
        if kind == "hypothesis":
            choice_map = _assembly_hypothesis_choices(entry)
            if not choice_map:
                errs.append(f"{where}: needs choices (a list with target:, or {{choice: {{path: alternative}}}})")
                continue
            if "follows" in entry.fields or "map" in entry.fields:
                _validate_label_entry(cfg, entry, choice_map, where, errs)
            nominal = entry.fields.get("nominal")
            if nominal is None or str(nominal) not in choice_map:
                errs.append(f"{where}: nominal {nominal!r} must be one of the choices {sorted(choice_map)}")
            elif entry.pinned is None and entry.restrict is None:
                # derive(), the parameter table, and explain must use the config as written.
                # the nominal choice may only select what the leaves and switches already hold
                skip = set(entry.fields.get("_override_paths", []))
                for p, a in choice_map[str(nominal)].items():
                    if p in skip:
                        continue
                    k = schema.lookup(p)
                    if k is None:
                        continue
                    if not k.physical:
                        held = cfg.get(p)
                        ok = held == a
                    elif p in cfg.leaves and isinstance(a, str):
                        held = cfg.leaves[p].selected_alt or "default"
                        ok = held == a
                    elif p in cfg.leaves and isinstance(a, dict):
                        held = cfg.leaves[p].value
                        ok = held == a.get("value")
                    else:
                        continue
                    if not ok:
                        errs.append(f"{where}: the nominal choice {nominal!r} sets {p} to {a!r} but the config holds "
                                    f"{held!r}; make the leaf (or switch) the nominal choice's value, or pin the "
                                    f"entry with alts (the nominal world must be the config as written)")
            w = entry.fields.get("weights")
            if w is not None:
                if not isinstance(w, dict) or set(map(str, w)) - set(choice_map) or any(
                        not isinstance(x, (int, float)) or x < 0 for x in w.values()):
                    errs.append(f"{where}: weights must map choices to numbers >= 0")
            for c, m in choice_map.items():
                for p, a in m.items():
                    key = schema.lookup(p)
                    if key is None:
                        errs.append(f"{where}.choices.{c}: {p!r} is not a schema key")
                        continue
                    if key.physical and key.type != "enum":
                        if p not in cfg.leaves:
                            errs.append(f"{where}.choices.{c}: {p!r} is not set in this config")
                        elif cfg.leaves[p].is_free and key.type != "table":
                            errs.append(f"{where}.choices.{c}: {p} is a free relation member (null or derived); "
                                        f"a hypothesis can only set given leaves")
                        elif isinstance(a, str) and a not in cfg.leaves[p].alternatives:
                            errs.append(f"{where}.choices.{c}: {p} has no alternative {a!r}; known: "
                                        f"{sorted(cfg.leaves[p].alternatives)}")
                        elif not isinstance(a, (str, dict)) and strict:
                            errs.append(f"{where}.choices.{c}: give an alternative name or {{value, provenance}} "
                                        f"for {p}, not a bare number")
                        elif isinstance(a, dict):
                            if a.get("value") is None:
                                errs.append(f"{where}.choices.{c}: {p} needs {{value, provenance}}")
                            else:
                                _validation_field_value(key, a["value"], f"{where}.choices.{c}.{p}", _helper_device_axis_sizes(cfg), errs)
                                if "provenance" in a:
                                    _validation_evidence_label(a["provenance"], f"{where}.choices.{c}.{p}", errs)
                    elif not key.physical:
                        if not key.per_world:
                            errs.append(f"{where}.choices.{c}: {p} is not a per-world switch")
                        elif a not in key.enum:
                            errs.append(f"{where}.choices.{c}: {p}={a!r} not in {list(key.enum)}")
        else:
            mode = entry.fields.get("mode", "absolute")
            if mode not in ("absolute", "scale", "offset"):
                errs.append(f"{where}: mode {mode!r} must be absolute, scale or offset")
            target_key = schema.lookup(target) if target is not None else None
            if target_key is not None and mode == "scale" and parse_key(target)[1].kind in ("celsius", "dbm"):
                errs.append(f"{where}: mode scale multiplies {target}, an affine (_c) or logarithmic (_dbm) value; use "
                            f"mode offset")
            bounds = []
            if kind == "interval":
                lo, hi = entry.fields.get("low"), entry.fields.get("high")
                if not all(_validation_numeric_value(x) for x in (lo, hi)) or lo > hi:
                    errs.append(f"{where}: needs numbers low <= high")
                else:
                    bounds = [lo, hi]
                d = entry.fields.get("dist", "uniform")
                if d not in ("uniform", "loguniform", "triangular"):
                    errs.append(f"{where}: dist {d!r} must be uniform, loguniform or triangular")
                if d == "loguniform" and _validation_numeric_value(lo) and lo <= 0:
                    errs.append(f"{where}: loguniform needs low > 0")
                nominal = entry.fields.get("nominal")
                if d == "triangular" and bounds and _validation_numeric_value(nominal) and not bounds[0] <= nominal <= bounds[1]:
                    errs.append(f"{where}: the triangular mode (nominal {nominal}) must lie in [low, high]")
            else:
                d = entry.fields.get("dist", "normal")
                if d not in ("normal", "lognormal"):
                    errs.append(f"{where}: dist {d!r} must be normal or lognormal")
                if (not _validation_numeric_value(entry.fields.get("mean")) or not _validation_numeric_value(entry.fields.get("sigma"))
                        or entry.fields["sigma"] < 0):
                    errs.append(f"{where}: needs numbers mean and sigma >= 0")
                elif d == "lognormal" and entry.fields["mean"] <= 0:
                    errs.append(f"{where}: lognormal needs mean > 0 (x = mean exp(sigma z); mean is the median)")
                truncate = entry.fields.get("truncate")
                if truncate is not None:
                    if not (isinstance(truncate, (list,
                        tuple)) and len(truncate) == 2 and _validation_numeric_value(list(truncate)) and truncate[0] < truncate[1]):
                        errs.append(f"{where}: truncate must be [low, high] with low < high")
                    else:
                        bounds = list(truncate)
            corner_specs = (entry.fields.get("corners") or {}).values()
            values = bounds + [c["value"] if isinstance(c, dict) else c for c in corner_specs]
            values = [x for x in values if _validation_numeric_value(x)]
            if target_key is not None and mode == "absolute" and target_key.bounds is not None:
                if values and not _validation_within_bounds(values, *target_key.bounds):
                    errs.append(f"{where}: values {values} reach outside the physical bounds {list(target_key.bounds)} "
                                f"of {target}")
            leaf_range = cfg.leaves[target].range if (target_key is not None and target in cfg.leaves) else None
            if (mode == "absolute" and isinstance(leaf_range, tuple) and len(leaf_range) == 2
                    and _validation_numeric_value(list(leaf_range))):
                # a world's value of the target is the drawn or pinned value itself, so the leaf's declared range must hold every one of them (a range includes every selectable value)
                out = [x for x in values if not float(leaf_range[0]) <= float(x) <= float(leaf_range[1])]
                if out:
                    errs.append(f"{where}: values {out} lie outside the range {list(leaf_range)} of {target}; a "
                                f"leaf's range must include every value a world can take (widen it or move the "
                                f"bound/corner)")
            if target is None and entry.fields.get("nominal") is None:
                errs.append(f"{where}: an entry without target needs a nominal value")
            nominal = entry.fields.get("nominal")
            if target is not None and nominal is not None and not isinstance(nominal, (int, float)):
                errs.append(f"{where}: nominal must be a number")
            for corner_name, c in (entry.fields.get("corners") or {}).items():
                corner_value = c["value"] if isinstance(c, dict) else c
                if not isinstance(corner_value, (int, float)):
                    errs.append(f"{where}.corners.{corner_name}: must be a number or {{value, ...}}")


# check per-device variation and shared geometry-error settings.
# check target levels, distributions, nonnegative spreads, and correlation lengths.
# offset spreads use the target units.
# scale spreads multiply the target and cannot be applied to Celsius or dBm values.
# geometry spreads use nm.
def _validate_variation(cfg: Config, strict: bool, errs: list[str]) -> None:
    for path, entry in cfg.variation.items():
        where = f"variation.{path}"
        bad = set(entry.fields) - _VARIATION_FIELDS
        for b in sorted(bad):
            s = difflib.get_close_matches(b, sorted(_VARIATION_FIELDS), n=1)
            errs.append(f"{where}: unknown field {b!r}" + (f" (did you mean {s[0]!r}?)" if s else ""))
        _check_entry_provenance(entry.fields, where, strict, cfg, errs)
        key = schema.lookup(path)
        if key is None:
            suggestions = schema.suggest(path)
            errs.append(f"{where}: {path!r} is not a schema key (variation is keyed by config path)"
                        + (f" (did you mean {', '.join(suggestions)}?)" if suggestions else ""))
            continue
        if key.derived_only:
            errs.append(f"{where}: {path} is derived; vary an input")
        if path not in cfg.leaves:
            errs.append(f"{where}: {path} is not set in this config")
        elif cfg.leaves[path].is_free:
            errs.append(f"{where}: {path} is a free relation member; vary an input")
        if key.type != "float" or key.level == "global":
            errs.append(f"{where}: only die-, ring- or line-level float leaves can vary (level of {path}: {key.level})")
        level = entry.fields.get("level", key.level)
        allowed = {"die": ("die",), "ring": ("die", "ring"), "line": ("die", "line")}.get(key.level, ())
        if level not in allowed:
            errs.append(f"{where}: level {level!r} not allowed for a {key.level}-level leaf (allowed {list(allowed)})")
        dist = entry.fields.get("dist", "normal")
        if dist not in ("normal", "lognormal", "uniform"):
            errs.append(f"{where}: dist {dist!r} must be normal, lognormal or uniform")
        mode = entry.fields.get("mode", "scale" if (dist == "lognormal" or "rel_sigma" in entry.fields) else "offset")
        if mode not in ("offset", "scale"):
            errs.append(f"{where}: mode {mode!r} must be offset or scale")
        if dist == "lognormal" and mode != "scale":
            errs.append(f"{where}: lognormal variation is multiplicative (mode: scale)")
        if mode == "scale" and parse_key(path)[1].kind in ("celsius", "dbm"):
            errs.append(f"{where}: a multiplicative (scale, lognormal or rel_sigma) variation of an affine (_c) or "
                        f"logarithmic (_dbm) value has no meaning; use mode offset with sigmas in K or dB")
        corr = entry.fields.get("corr_length_um")
        if corr is not None and not (_validation_numeric_value(corr) and corr > 0):
            errs.append(f"{where}.corr_length_um: must be a number > 0")
        sigma_fields = [f for f in ("die_sigma", "ring_sigma", "line_sigma", "rel_sigma") if f in entry.fields]
        if not sigma_fields:
            errs.append(f"{where}: needs die_sigma, ring_sigma/line_sigma or rel_sigma")
        for f in sigma_fields:
            if not isinstance(entry.fields[f], (int, float)) or entry.fields[f] < 0:
                errs.append(f"{where}.{f}: must be a number >= 0")
        if "ring_sigma" in entry.fields and level != "ring":
            errs.append(f"{where}: ring_sigma needs level ring")
        if "line_sigma" in entry.fields and level != "line":
            errs.append(f"{where}: line_sigma needs level line")
        if "rel_sigma" in entry.fields and mode != "scale":
            errs.append(f"{where}: rel_sigma is a relative (scale) variation")
    geometry = cfg.geometry
    if geometry:
        bad = set(geometry) - _GEOMETRY_FIELDS
        for b in sorted(bad):
            s = difflib.get_close_matches(b, sorted(_GEOMETRY_FIELDS), n=1)
            errs.append(f"variation.geometry: unknown field {b!r}" + (f" (did you mean {s[0]!r}?)" if s else ""))
        _check_entry_provenance(geometry, "variation.geometry", strict, cfg, errs)
        for d in _GEOMETRY_DIMS:
            if d in geometry:
                if not isinstance(geometry[d], dict) or set(geometry[d]) - _GEOMETRY_DIM_FIELDS:
                    errs.append(f"variation.geometry.{d}: fields must be {sorted(_GEOMETRY_DIM_FIELDS)}")
                    continue
                for f, x in geometry[d].items():
                    if not _validation_numeric_value(x) or x < 0 or (f == "corr_length_um" and x == 0):
                        errs.append(f"variation.geometry.{d}.{f}: must be a number >= 0 (corr_length_um > 0)")
        if "width_closes_gaps" in geometry and not isinstance(geometry["width_closes_gaps"], bool):
            errs.append("variation.geometry.width_closes_gaps: must be true or false")
        jacobians = geometry.get("jacobians", ["ring.geometry.jacobian"])
        if isinstance(jacobians, str):
            jacobians = [jacobians]
        for jacobian_path in jacobians:
            if jacobian_path not in cfg.leaves:
                errs.append(f"variation.geometry: Jacobian leaf {jacobian_path!r} is not set (the extraction stores the "
                            f"Jacobians; inline them with provenance until it does)")
