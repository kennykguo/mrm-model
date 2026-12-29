# Check the consistency of settings, physical parameters and the distributions of a complete device.
from __future__ import annotations

import difflib
from functools import partial
from typing import Any

from mrm.params import schema
from mrm.params.configuration.choices import (
    _assembly_hypothesis_choices,
)
from mrm.params.configuration.definitions import (
    _STRICT_KINDS,
    GENERATIONS,
    _validation_evidence_label,
)
from mrm.params.configuration.records import (
    Config,
)
from mrm.params.configuration.value_checks import (
    _validation_period_in_ticks,
    _validation_field_value,
    _validation_within_bounds,
    _helper_device_axis_sizes,
    _validation_numeric_value,
    _validation_finite_number,
)
from mrm.params.configuration.uncertainty_checks import _validation_world_uncertainty
from mrm.params.configuration.variation_checks import _validation_device_variation


# Look up a setting as it would be seen under one named uncertainty choice.
def _helper_hypothesis_setting(
    path: str,  # path = key (1) - physical setting referenced by the conditional schema rule - type str scalar
    *,
    switches: dict,  # switches = overrides (mixed units) - settings changed by this world hypothesis - type dict
    cfg: Config,  # cfg = nominal (mixed units) - device supplying the remaining settings - type Config
) -> (
    Any  # return = setting (field units) - value the condition would see for this hypothesis - type Any
):
    # Membership distinguishes an explicit null selection from an unchanged field.
    return switches[path] if path in switches else cfg.helper_device_value(path)


# check the resolved config and append all detected errors.
# check physical leaves, settings, timing, channel layout, and fidelity rules.
# also check required inputs for switches reachable through hypotheses.
# then validate relation options, uncertainty, and per-device variation.
def _validation_resolved_device(
    cfg: Config,  # cfg = device (mixed units) - inherited and resolved values, source register and world distributions - type Config
    errs: list[str],  # errs = errors (1) - destination for consistency problems across the whole device - type list[str]
) -> (
    None  # return = None - append each violated schema or physical requirement to the diagnostics - type None
):
    dt = cfg.helper_device_value("sim.dt_plant_s")
    level_sizes = _helper_device_axis_sizes(cfg)
    strict = cfg.kind in _STRICT_KINDS
    # unknown keys, types, provenance fields
    # Check the actual physical values and the evidence attached to them together.
    for path, leaf in cfg.leaves.items():
        key = schema.SCHEMA.get(path)
        # An unknown path cannot supply units or equations for a physical quantity.
        if key is None:
            msg = schema.DELETED.get(path)
            # A retired field has a specific explanation of its replacement.
            if msg:
                errs.append(f"{path}: {msg}")
            else:
                # A new spelling can often be matched to a nearby registered quantity.
                suggestions = schema.helper_suggest_fields(path)
                # Only include an alternative spelling when one is plausible.
                errs.append(f"unknown key {path!r}" + (f" (did you mean {', '.join(suggestions)}?)" if suggestions else ""))
            # The remaining checks require a registered physical field.
            continue
        # Nonphysical settings follow their own validation pass.
        if not key.physical:  # pragma: no cover - settings never become leaves (see load)
            continue
        # A value fixed by an identity cannot also be imposed independently by a preset.
        if key.derived_only and not leaf.helper_needs_relation:
            rel = ", ".join(key.relation) or "a relation"
            errs.append(f"{path}: is computed by {rel}; a preset must not set it")
        # The relation solver must be free to fill a quantity marked as derived.
        if leaf.provenance == "derived" and leaf.value is not None:
            errs.append(f"{path}: a leaf tagged 'derived' must not carry a value; the relations compute it")
        # A free parameter needs a documented equation that can determine it.
        if leaf.provenance == "derived" and not key.relation and not key.derived_only:
            errs.append(f"{path}: tagged 'derived' but no relation computes it (relation members are listed in "
                        f"docs/how-to/DESCRIBE-A-DEVICE.md); give a value or leave the key out")
        _validation_evidence_label(leaf.provenance, path, errs)
        # Private evidence must come from a source explicitly associated with the private device data.
        if leaf.provenance.startswith("private") and cfg.kind != "private" and not any(
                "/private/" in f or f.startswith("private") for f in cfg.files):
            errs.append(f"{path}: provenance 'private' is allowed only in presets/private/")
        # A preset parameter used as physical evidence must identify the device generation and original source.
        if strict and leaf.provenance != "override" and not leaf.helper_needs_relation:
            # A missing generation hides whether a value was borrowed from another device.
            if leaf.generation is None:
                errs.append(f"{path}: leaf has no generation (one of {sorted(GENERATIONS)})")
            # A missing citation prevents checking the number against its original evidence.
            if leaf.source is None:
                errs.append(f"{path}: leaf has no source (a key of mrm/params/sources.yaml)")
        # A misspelled generation could silently associate a value with the wrong device.
        if leaf.generation is not None and leaf.generation not in GENERATIONS:
            suggestions = difflib.get_close_matches(str(leaf.generation), sorted(GENERATIONS), n=1)
            # Suggest a known generation label when its spelling is close.
            errs.append(f"{path}: generation {leaf.generation!r} not in {sorted(GENERATIONS)}"
                        + (f" (did you mean {suggestions[0]!r}?)" if suggestions else ""))
        # Validate citation membership only when the device has a source register available.
        if leaf.source is not None and cfg.sources is not None and str(leaf.source) not in cfg.sources:
            suggestions = difflib.get_close_matches(str(leaf.source), sorted(cfg.sources), n=1)
            # A nearby source name can help recover the intended citation.
            errs.append(f"{path}: source {leaf.source!r} is not a key of sources.yaml or meta.sources"
                        + (f" (did you mean {suggestions[0]!r}?)" if suggestions else ""))
        # A fit needs identifiable calibration targets before it can justify a physical value.
        if leaf.provenance.startswith("calibrated") and not leaf.targets:
            errs.append(f"{path}: a calibrated leaf must list its targets: [CAL-ids]")
        # An alternative can be selected in another world and must meet the same physical requirements.
        for alternative_name, a in leaf.alternatives.items():
            # A bare alternative in a strict preset drops its evidence.
            if a.get("_bare") and strict:
                errs.append(f"{path}: alternative {alternative_name!r} is a bare value; give {{value, provenance}}")
            # An explicit source label is subject to the same vocabulary as the nominal value.
            elif "provenance" in a and a["provenance"] is not None:
                _validation_evidence_label(a["provenance"], f"{path}.alternatives.{alternative_name}", errs)
            alternative_value = a.get("value")
            # A literal alternative can be checked immediately. Solver-backed alternatives are verified during lookup.
            if (alternative_name != "default" and alternative_value is not None
                    and not (isinstance(alternative_value, dict) and "from" in alternative_value)
                    and "from" not in a):
                # alternatives must satisfy the same type, shape, and bounds as the base value.
                # include each selectable alternative in the declared leaf range.
                _validation_field_value(key, alternative_value, f"{path}.alternatives.{alternative_name}", level_sizes, errs)
                # An alternative outside the physical domain can invalidate the equations of a sampled device.
                if key.type in ("float", "int") and key.bounds is not None and _validation_numeric_value(alternative_value) and not _validation_within_bounds(
                        alternative_value, *key.bounds):
                    errs.append(f"{path}.alternatives.{alternative_name}: value {alternative_value!r} is outside the physical bounds "
                                f"{list(key.bounds)}")
                leaf_range = leaf.range
                # The preset range must contain every literal choice it offers for this property.
                if (strict and key.type in ("float", "int") and isinstance(leaf_range, tuple) and len(leaf_range) == 2
                        and _validation_numeric_value(list(leaf_range)) and _validation_numeric_value(alternative_value) and not _validation_within_bounds(alternative_value, *leaf_range)):
                    errs.append(f"{path}.alternatives.{alternative_name}: value {alternative_value!r} lies outside the leaf's range "
                                f"{list(leaf_range)}, so it can never be selected; widen the range, or remove the "
                                f"alternative (null in a child preset)")
        # Range checks need two scalar numerical endpoints in the field units.
        if leaf.range is not None and not (isinstance(leaf.range, tuple) and len(leaf.range) == 2
                                           and all(_validation_numeric_value(x) and not isinstance(x, list) for x in leaf.range)):
            errs.append(f"{path}: range must be [low, high] with two numbers, got {leaf.range!r}")
            leaf.range = None
        # A free leaf will obtain its physical value only after running its relation solver.
        if leaf.value is None:
            continue
        _validation_field_value(key, leaf.value, path, level_sizes, errs)
        # Numerical bounds apply after the value is known to be finite.
        if key.type in ("float", "int") and _validation_numeric_value(leaf.value):
            # The source can restrict the range further than the physical domain allows.
            if leaf.range is not None:
                lo, hi = leaf.range
                # Interchanging the bounds would change which device values appear admissible.
                if lo > hi:
                    errs.append(f"{path}: range {list(leaf.range)} has low > high")
                # Every supplied nominal value must be supported by its own stated range.
                elif not _validation_within_bounds(leaf.value, lo, hi):
                    errs.append(f"{path}: value {leaf.value!r} is outside its own range {list(leaf.range)}")
            # The schema independently constrains the physically admissible domain.
            if key.bounds is not None and not _validation_within_bounds(leaf.value, *key.bounds):
                errs.append(f"{path}: value {leaf.value!r} is outside the physical bounds {list(key.bounds)}")
        # Sampling periods and delays must agree with the clock used for this device.
        if key.tick and dt:
            _validation_period_in_ticks(path, key.tick, leaf.value, dt, errs)
        # Hardware timing can also be specified inside a structured device table.
        if key.type == "table" and key.fields and dt and isinstance(leaf.value, (list, dict)):
            # Table rows can be indexed by position or by a device-specific key.
            records = leaf.value if isinstance(leaf.value, list) else list((leaf.value or {}).values())
            # Each record may specify a separate device event.
            for r in records:
                # Row type errors are reported separately before checking timing fields.
                if isinstance(r, dict):
                    # Only schema fields documented as periods or rates carry a clock constraint.
                    for fname, field_value in r.items():
                        field_key = schema.helper_table_field(key, fname)
                        # An identified timing field uses the same integer clock as the containing device.
                        if field_key is not None and field_key.tick:
                            _validation_period_in_ticks(f"{path}.{fname}", field_key.tick, field_value, dt, errs)
    # Settings have their own types and physical bounds even when they carry no evidence record.
    for path, v in cfg.settings.items():
        key = schema.SCHEMA.get(path)
        # An unregistered setting cannot affect a current experiment.
        if key is None:
            msg = schema.DELETED.get(path)
            # Provide the migration note for a retired setting.
            if msg:
                errs.append(f"{path}: {msg}")
            else:
                # An unrecognized spelling can be compared against the known settings.
                suggestions = schema.helper_suggest_fields(path)
                # Show a spelling suggestion only when the schema has a close match.
                errs.append(f"unknown key {path!r}" + (f" (did you mean {', '.join(suggestions)}?)" if suggestions else ""))
            # Validation cannot infer a type for an unknown setting.
            continue
        # The physical-leaf pass already checked the inputs to the equations.
        if key.physical:
            continue
        _validation_field_value(key, v, path, level_sizes, errs)
        # A bounded setting such as a delay must stay inside its allowed range.
        if key.bounds is not None and isinstance(v, (int, float)) and not _validation_within_bounds(v, *key.bounds):
            errs.append(f"{path}: {v!r} is outside {list(key.bounds)}")
        # A clocked setting must be representable at the chosen time resolution.
        if key.tick and dt and v is not None:
            _validation_period_in_ticks(path, key.tick, v, dt, errs)
    # the line grid - a lines table, or centre + spacing + count
    if not cfg.helper_device_value("channel_plan.lines") and any(cfg.helper_device_value(k) is None for k in (
            "channel_plan.center_thz", "channel_plan.spacing_ghz", "channel_plan.n_lines")):
        errs.append("channel_plan: give channel_plan.lines, or center_thz, spacing_ghz and n_lines")
    # fidelity rules
    present = {p for p, lf in cfg.leaves.items() if lf.value is not None} | {
        # Physical and ordinary settings together determine which conditional inputs are present.
        p for p, v in cfg.settings.items() if v is not None}
    base_errors = schema.validation_required_fields(cfg.helper_device_value, present)
    errs.extend(base_errors)
    # check required inputs for every reachable switch choice, including non-nominal worlds.
    for entry_name, entry in sorted(cfg.uncertainty.items()):
        # Only hypotheses select among alternative device configurations.
        if entry.fields.get("kind") != "hypothesis":
            continue
        # Check each choice, including choices absent from the nominal run.
        for c, m in _assembly_hypothesis_choices(entry).items():
            switches = {p: a for p, a in m.items()
                        if (k := schema.SCHEMA.get(p)) is not None and k.per_world and not k.physical}
            # A hypothesis that changes only a physical value cannot enable a different set of required fields.
            if not switches:
                continue
            # Evaluate the conditional schema with this hypothetical set of switches.
            for msg in schema.validation_required_fields(
                    partial(_helper_hypothesis_setting, switches=switches, cfg=cfg), present):
                # Report each new problem with the choice that makes it reachable.
                if msg not in base_errors:
                    errs.append(f"uncertainty.{entry_name}={c}: {msg}")
    # relations section
    from mrm.params.relations import RELATION_NAMES
    # A named relation must exist and carry only its defined tolerance metadata.
    for r, d in cfg.relations_cfg.items():
        # A mistyped relation name could otherwise suppress the intended check.
        if r not in RELATION_NAMES:
            suggestions = difflib.get_close_matches(r, RELATION_NAMES, n=1)
            # Include a candidate name when the intended relation can be recognized.
            errs.append(f"relations.{r}: unknown relation" + (f" (did you mean {suggestions[0]!r}?)" if suggestions else ""))
        # Only tolerance and evidence may be overridden for an existing relation.
        elif not isinstance(d, dict) or set(d) - {"tolerance_rel", "note", "source"}:
            errs.append(f"relations.{r}: allowed fields are tolerance_rel, note, source")
        # A negative tolerance has no interpretation as an allowed relative difference.
        elif "tolerance_rel" in d and not (_validation_finite_number(d["tolerance_rel"]) and d["tolerance_rel"] >= 0):
            errs.append(f"relations.{r}.tolerance_rel must be a finite number >= 0")
    _validation_world_uncertainty(cfg, strict, errs)
    _validation_device_variation(cfg, strict, errs)
