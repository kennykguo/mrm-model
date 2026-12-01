# Check named physical alternatives and how they relate to the nominal device.
from __future__ import annotations

from mrm.params import schema
from mrm.params.configuration.choices import _assembly_hypothesis_choices, packing_hypothesis_input
from mrm.params.configuration.entry_evidence import _validation_entry_evidence
from mrm.params.configuration.pins import _validation_hypothesis_label
from mrm.params.configuration.records import Config, UncertaintyEntry
from mrm.params.configuration.value_checks import (_validation_field_value, _helper_device_axis_sizes, _validation_finite_number,
                                                  _validation_numeric_value, _validation_within_bounds)


# Check which named alternatives can occur together in one world.
def _validation_device_hypothesis(
    cfg: Config,  # cfg = device (mixed units) - nominal device and the registry of its physical inputs - type Config
    entry: UncertaintyEntry,  # entry = uncertainty (mixed units) - one distribution shared by the rings in a world - type UncertaintyEntry
    where: str,  # where = location (1) - path of the entry in the device document - type str scalar
    strict: bool,  # strict = required (1) - whether the preset must supply complete provenance - type bool scalar
    errs: list[str],  # errs = problems (1) - destination for diagnostics from this preset - type list[str]
) -> (
    None  # return = None - append problems found in this declaration to the device diagnostics - type None
):
    choice_map = _assembly_hypothesis_choices(entry)
    # An empty hypothesis has no world that the sampler could select.
    if not choice_map:
        errs.append(f"{where}: needs choices (a list with target:, or {{choice: {{path: alternative}}}})")
        # Later checks need the physical assignments for at least one choice.
        return
    # A dependent label must agree with the choice of its leader in the same world.
    if "follows" in entry.fields or "map" in entry.fields:
        _validation_hypothesis_label(cfg, entry, choice_map, where, errs)
    nominal = entry.fields.get("nominal")
    # A nominal run must identify a specific member of the declared alternatives.
    if nominal is None or str(nominal) not in choice_map:
        errs.append(f"{where}: nominal {nominal!r} must be one of the choices {sorted(choice_map)}")
    # Explicit pins or restrictions can deliberately place a device away from its preset nominal.
    elif entry.pinned is None and entry.restrict is None:
        _validation_nominal_hypothesis(cfg, entry, choice_map[str(nominal)], where, errs)
    weights = entry.fields.get("weights")
    # Omitted weights give each allowed alternative equal weight.
    if weights is not None:
        # Weights assign finite nonnegative mass to named choices in this hypothesis.
        if not isinstance(weights, dict) or set(map(str, weights)) - set(choice_map) or any(
            not _validation_finite_number(weight) or weight < 0 for weight in weights.values()
        ):
            errs.append(f"{where}: weights must map choices to finite numbers >= 0")
        # Pins can intentionally select a zero-weight stress corner without drawing from the distribution.
        elif entry.pinned is None:
            weight_map = {str(name): weight for name, weight in weights.items()}
            allowed = entry.restrict or choice_map
            # A random draw needs positive mass among choices that remain reachable after restrictions.
            if not any(weight_map.get(name, 1.0) > 0 for name in allowed):
                errs.append(f"{where}: weights sum to zero for the allowed choices")
    # An unavailable or physically invalid alternative would break worlds that happened to draw it.
    for choice, selections in choice_map.items():
        _validation_hypothesis_values(cfg, entry, selections, f"{where}.choices.{choice}", strict, errs)


# Verify that the default choice really describes the device recorded in the preset.
def _validation_nominal_hypothesis(
    cfg: Config,  # cfg = device (mixed units) - nominal device and the registry of its physical inputs - type Config
    entry: UncertaintyEntry,  # entry = uncertainty (mixed units) - one distribution shared by the rings in a world - type UncertaintyEntry
    selections: dict,  # selections = changes (mixed units) - physical inputs and settings chosen together - type dict
    where: str,  # where = location (1) - path of the entry in the device document - type str scalar
    errs: list[str],  # errs = problems (1) - destination for diagnostics from this preset - type list[str]
) -> (
    None  # return = None - append problems found in this declaration to the device diagnostics - type None
):
    nominal = entry.fields["nominal"]
    skip = set(entry.fields.get("_override_paths", []))
    # One hypothesis can change several properties of the same device.
    for p, a in selections.items():
        # Explicit experiment overrides take precedence over this nominal assignment.
        if p in skip:
            continue
        k = schema.SCHEMA.get(p)
        # The separate choice check reports unrecognized device fields.
        if k is None:
            continue
        # A setting is recorded directly as its current value.
        if not k.physical:
            held = cfg.helper_device_value(p)
            ok = held == a
        # A named physical alternative is identified by its selected label.
        elif p in cfg.leaves and isinstance(a, str):
            held = cfg.leaves[p].selected_alt or "default"
            ok = held == a
        # An inline assignment specifies the physical value itself.
        elif p in cfg.leaves:
            held = cfg.leaves[p].value
            ok = held == packing_hypothesis_input(a, entry)["value"]
        else:
            # The preset cannot supply a comparable value for this malformed assignment.
            continue
        # The default hypothesis and the preset must describe the same nominal world.
        if not ok:
            errs.append(f"{where}: the nominal choice {nominal!r} sets {p} to {a!r} but the config holds "
                        f"{held!r}; make the leaf (or switch) the nominal choice's value, or pin the "
                        f"entry with alts (the nominal world must be the config as written)")


# Validate the changes to physical values and settings implied by a single hypothesis.
def _validation_hypothesis_values(
    cfg: Config,  # cfg = device (mixed units) - nominal device and the registry of its physical inputs - type Config
    entry: UncertaintyEntry,  # entry = hypothesis (1) - default evidence for values supplied by this hypothesis - type UncertaintyEntry
    selections: dict,  # selections = changes (mixed units) - physical inputs and settings chosen together - type dict
    where: str,  # where = location (1) - path of the entry in the device document - type str scalar
    strict: bool,  # strict = required (1) - whether the preset must supply complete provenance - type bool scalar
    errs: list[str],  # errs = problems (1) - destination for diagnostics from this preset - type list[str]
) -> (
    None  # return = None - append problems found in this declaration to the device diagnostics - type None
):
    # Check every physical change made by this choice before any world can draw it.
    for p, a in selections.items():
        key = schema.SCHEMA.get(p)
        # A world cannot assign an input that has no schema entry.
        if key is None:
            errs.append(f"{where}: {p!r} is not a schema key")
            # No type, unit or bounds can be checked for an unknown field.
            continue
        # Physical inputs carry values or named alternatives with evidence.
        if key.physical and key.type != "enum":
            # A choice cannot override a leaf absent from the device.
            if p not in cfg.leaves:
                errs.append(f"{where}: {p!r} is not set in this config")
            # The relation solver computes free numeric members after sampling.
            elif cfg.leaves[p].helper_needs_relation and key.type != "table":
                errs.append(f"{where}: {p} is a free relation member (null or derived); "
                            f"a hypothesis can only set given leaves")
            # A name in a choice must identify an alternative of that particular input.
            elif isinstance(a, str) and a not in cfg.leaves[p].alternatives:
                errs.append(f"{where}: {p} has no alternative {a!r}; known: "
                            f"{sorted(cfg.leaves[p].alternatives)}")
            # A shipped preset needs a traceable physical assignment for each possible world.
            elif not isinstance(a, (str, dict)) and strict:
                errs.append(f"{where}: give an alternative name or {{value, provenance}} "
                            f"for {p}, not a bare number")
            # Validate every possible inline assignment before random draws select an otherwise untested one.
            elif not isinstance(a, str):
                record = packing_hypothesis_input(a, entry)
                value = record["value"]
                # A physical choice needs a specified value, including in custom experiment files.
                if value is None:
                    errs.append(f"{where}: {p} needs {{value, provenance}}")
                else:
                    # Shape and evidence checks apply equally to a pinned choice and an unpinned sampled world.
                    _validation_field_value(key, value, f"{where}.{p}", _helper_device_axis_sizes(cfg), errs)
                    _validation_entry_evidence(record, f"{where}.{p}", strict, cfg, errs)
                    # A finite value of the right type can still fall outside the physical domain.
                    if key.bounds is not None and _validation_numeric_value(value) and not _validation_within_bounds(value, *key.bounds):
                        errs.append(f"{where}: {p}={value!r} is outside the physical bounds {list(key.bounds)}")
        # Settings chosen by a hypothesis must support a separate value in each world.
        elif not key.physical:
            # A global run setting cannot be changed independently for one selected world.
            if not key.per_world:
                errs.append(f"{where}: {p} is not a per-world switch")
            # The selected setting must have a known code in the model.
            elif a not in key.enum:
                errs.append(f"{where}: {p}={a!r} not in {list(key.enum)}")
