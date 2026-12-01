# Check the consistency of settings, physical parameters and the distributions of a complete device.
from __future__ import annotations

import difflib

from mrm.params import schema
from mrm.params.configuration.choices import (
    _hypothesis_choice_map,
)
from mrm.params.configuration.definitions import (
    _STRICT_KINDS,
    GENERATIONS,
    _check_provenance_word,
)
from mrm.params.configuration.records import (
    Config,
)
from mrm.params.configuration.value_checks import (
    _check_tick,
    _check_type,
    _in_bounds,
    _level_sizes,
    _numeric,
)
from mrm.params.configuration.variation_checks import (
    _validate_uncertainty,
    _validate_variation,
)


# check the resolved config and append all detected errors.
# check physical leaves, settings, timing, channel layout, and fidelity rules.
# also check required inputs for switches reachable through hypotheses.
# then validate relation options, uncertainty, and per-device variation.
def _validate(cfg: Config, errs: list[str]) -> None:
    dt = cfg.get("sim.dt_plant_s")
    level_sizes = _level_sizes(cfg)
    strict = cfg.kind in _STRICT_KINDS
    # unknown keys, types, provenance fields
    for path, leaf in cfg.leaves.items():
        key = schema.lookup(path)
        if key is None:
            msg = schema.DELETED.get(path)
            if msg:
                errs.append(f"{path}: {msg}")
            else:
                suggestions = schema.suggest(path)
                errs.append(f"unknown key {path!r}" + (f" (did you mean {', '.join(suggestions)}?)" if suggestions else ""))
            continue
        if not key.physical:  # pragma: no cover - settings never become leaves (see load)
            continue
        if key.derived_only and not leaf.is_free:
            rel = ", ".join(key.relation) or "a relation"
            errs.append(f"{path}: is computed by {rel}; a preset must not set it")
        if leaf.provenance == "derived" and leaf.value is not None:
            errs.append(f"{path}: a leaf tagged 'derived' must not carry a value; the relations compute it")
        if leaf.provenance == "derived" and not key.relation and not key.derived_only:
            errs.append(f"{path}: tagged 'derived' but no relation computes it (relation members are listed in "
                        f"docs/PARAMETERS_FORMAT.md section 8); give a value or leave the key out")
        _check_provenance_word(leaf.provenance, path, errs)
        if leaf.provenance.startswith("private") and cfg.kind != "private" and not any(
                "/private/" in f or f.startswith("private") for f in cfg.files):
            errs.append(f"{path}: provenance 'private' is allowed only in presets/private/")
        if strict and leaf.provenance != "override" and not leaf.is_free:
            if leaf.generation is None:
                errs.append(f"{path}: leaf has no generation (one of {sorted(GENERATIONS)})")
            if leaf.source is None:
                errs.append(f"{path}: leaf has no source (a key of mrm/params/sources.yaml)")
        if leaf.generation is not None and leaf.generation not in GENERATIONS:
            suggestions = difflib.get_close_matches(str(leaf.generation), sorted(GENERATIONS), n=1)
            errs.append(f"{path}: generation {leaf.generation!r} not in {sorted(GENERATIONS)}"
                        + (f" (did you mean {suggestions[0]!r}?)" if suggestions else ""))
        if leaf.source is not None and cfg.sources is not None and str(leaf.source) not in cfg.sources:
            suggestions = difflib.get_close_matches(str(leaf.source), sorted(cfg.sources), n=1)
            errs.append(f"{path}: source {leaf.source!r} is not a key of sources.yaml or meta.sources"
                        + (f" (did you mean {suggestions[0]!r}?)" if suggestions else ""))
        if leaf.provenance.startswith("calibrated") and not leaf.targets:
            errs.append(f"{path}: a calibrated leaf must list its targets: [CAL-ids]")
        for alternative_name, a in leaf.alternatives.items():
            if a.get("_bare") and strict:
                errs.append(f"{path}: alternative {alternative_name!r} is a bare value; give {{value, provenance}}")
            elif "provenance" in a and a["provenance"] is not None:
                _check_provenance_word(a["provenance"], f"{path}.alternatives.{alternative_name}", errs)
            alternative_value = a.get("value")
            if (alternative_name != "default" and alternative_value is not None
                    and not (isinstance(alternative_value, dict) and "from" in alternative_value)
                    and "from" not in a):
                # alternatives must satisfy the same type, shape, and bounds as the base value.
                # include each selectable alternative in the declared leaf range.
                _check_type(key, alternative_value, f"{path}.alternatives.{alternative_name}", level_sizes, errs)
                if key.type in ("float", "int") and key.bounds is not None and _numeric(alternative_value) and not _in_bounds(
                        alternative_value, *key.bounds):
                    errs.append(f"{path}.alternatives.{alternative_name}: value {alternative_value!r} is outside the physical bounds "
                                f"{list(key.bounds)}")
                leaf_range = leaf.range
                if (strict and key.type in ("float", "int") and isinstance(leaf_range, tuple) and len(leaf_range) == 2
                        and _numeric(list(leaf_range)) and _numeric(alternative_value) and not _in_bounds(alternative_value, *leaf_range)):
                    errs.append(f"{path}.alternatives.{alternative_name}: value {alternative_value!r} lies outside the leaf's range "
                                f"{list(leaf_range)}, so it can never be selected; widen the range, or remove the "
                                f"alternative (null in a child preset)")
        if leaf.range is not None and not (isinstance(leaf.range, tuple) and len(leaf.range) == 2
                                           and all(_numeric(x) and not isinstance(x, list) for x in leaf.range)):
            errs.append(f"{path}: range must be [low, high] with two numbers, got {leaf.range!r}")
            leaf.range = None
        if leaf.value is None:
            continue
        _check_type(key, leaf.value, path, level_sizes, errs)
        if key.type in ("float", "int") and _numeric(leaf.value):
            if leaf.range is not None:
                lo, hi = leaf.range
                if lo > hi:
                    errs.append(f"{path}: range {list(leaf.range)} has low > high")
                elif not _in_bounds(leaf.value, lo, hi):
                    errs.append(f"{path}: value {leaf.value!r} is outside its own range {list(leaf.range)}")
            if key.bounds is not None and not _in_bounds(leaf.value, *key.bounds):
                errs.append(f"{path}: value {leaf.value!r} is outside the physical bounds {list(key.bounds)}")
        if key.tick and dt:
            _check_tick(path, key.tick, leaf.value, dt, errs)
        if key.type == "table" and key.fields and dt:
            records = leaf.value if isinstance(leaf.value, list) else list((leaf.value or {}).values())
            for r in records:
                if isinstance(r, dict):
                    for fname, field_value in r.items():
                        field_key = schema.table_field(key, fname)
                        if field_key is not None and field_key.tick:
                            _check_tick(f"{path}.{fname}", field_key.tick, field_value, dt, errs)
    for path, v in cfg.settings.items():
        key = schema.lookup(path)
        if key is None:
            msg = schema.DELETED.get(path)
            if msg:
                errs.append(f"{path}: {msg}")
            else:
                suggestions = schema.suggest(path)
                errs.append(f"unknown key {path!r}" + (f" (did you mean {', '.join(suggestions)}?)" if suggestions else ""))
            continue
        if key.physical:
            continue
        _check_type(key, v, path, level_sizes, errs)
        if key.bounds is not None and isinstance(v, (int, float)) and not _in_bounds(v, *key.bounds):
            errs.append(f"{path}: {v!r} is outside {list(key.bounds)}")
        if key.tick and dt and v is not None:
            _check_tick(path, key.tick, v, dt, errs)
    # the line grid - a lines table, or centre + spacing + count
    if not cfg.get("channel_plan.lines") and any(cfg.get(k) is None for k in (
            "channel_plan.center_thz", "channel_plan.spacing_ghz", "channel_plan.n_lines")):
        errs.append("channel_plan: give channel_plan.lines, or center_thz, spacing_ghz and n_lines")
    # fidelity rules
    present = {p for p, lf in cfg.leaves.items() if lf.value is not None} | {
        p for p, v in cfg.settings.items() if v is not None}
    base_errors = schema.check_conditions(lambda p: cfg.get(p), present)
    errs.extend(base_errors)
    # check required inputs for every reachable switch choice, including non-nominal worlds.
    for entry_name, entry in sorted(cfg.uncertainty.items()):
        if entry.kind != "hypothesis":
            continue
        for c, m in _hypothesis_choice_map(entry).items():
            switches = {p: a for p, a in m.items()
                        if (k := schema.lookup(p)) is not None and k.per_world and not k.physical}
            if not switches:
                continue
            for msg in schema.check_conditions(
                    lambda p, switches=switches: switches[p] if p in switches else cfg.get(p), present):
                if msg not in base_errors:
                    errs.append(f"uncertainty.{entry_name}={c}: {msg}")
    # relations section
    from mrm.params.relations import RELATION_NAMES
    for r, d in cfg.relations_cfg.items():
        if r not in RELATION_NAMES:
            suggestions = difflib.get_close_matches(r, RELATION_NAMES, n=1)
            errs.append(f"relations.{r}: unknown relation" + (f" (did you mean {suggestions[0]!r}?)" if suggestions else ""))
        elif not isinstance(d, dict) or set(d) - {"tolerance_rel", "note", "source"}:
            errs.append(f"relations.{r}: allowed fields are tolerance_rel, note, source")
        elif "tolerance_rel" in d and not (isinstance(d["tolerance_rel"], (int, float)) and d["tolerance_rel"] >= 0):
            errs.append(f"relations.{r}.tolerance_rel must be a number >= 0")
    _validate_uncertainty(cfg, strict, errs)
    _validate_variation(cfg, strict, errs)
