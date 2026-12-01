# Pin device properties and restrict correlated hypotheses to compatible choices.
from __future__ import annotations

import difflib

from mrm.params import schema
from mrm.params.configuration.choices import _assembly_hypothesis_choices, packing_hypothesis_input
from mrm.params.configuration.leaves import _helper_select_leaf_alternative
from mrm.params.configuration.records import Config, UncertaintyEntry


# Narrow a correlated hypothesis to worlds compatible with every selection made so far.
def _assembly_restrict_world_choices(
    entry: UncertaintyEntry,  # entry = hypothesis (1) - choices for one shared assumption about the device - type UncertaintyEntry
    matches: list[str],  # matches = candidates (1) - choices that satisfy the new selection in declaration order - type list[str]
    selection: str,  # selection = request (1) - device property and choice that require this restriction - type str scalar
    errs: list[str],  # errs = problems (1) - destination for conflicting experiment selections - type list[str]
) -> (
    None  # return = None - keep only compatible worlds or record why this device cannot be realized - type None
):
    # A previous selection may already fix the whole hypothesis.
    if entry.pinned is not None:
        # A world with a fixed choice must also satisfy the new request.
        if entry.pinned not in matches:
            errs.append(f"{selection} requires uncertainty.{entry.name} in {matches}, "
                        f"but another selection pins it to {entry.pinned!r}")
        # Agreement leaves the existing exact choice intact.
        return
    # Each additional constraint applies to the same world, so permitted choices intersect.
    remaining = matches if entry.restrict is None else [name for name in matches if name in entry.restrict]
    # An empty intersection describes a device outside every declared hypothesis.
    if not remaining:
        errs.append(f"{selection} requires uncertainty.{entry.name} in {matches}, "
                    f"but earlier selections require one of {entry.restrict}")
    # A single surviving choice fixes the other properties controlled by this hypothesis.
    elif len(remaining) == 1:
        entry.pinned = remaining[0]
        entry.restrict = None
    else:
        # Several compatible worlds remain available to a subsequent random draw.
        entry.restrict = remaining


# select a leaf alternative or pin an uncertainty choice.
# keep any hypothesis that controls the leaf consistent with this selection.
# pin an absolute numeric uncertainty so that a draw cannot replace the value.
def _assembly_pin_alternative(
    cfg: Config,  # cfg = device (mixed units) - resolved device whose inputs and selection history are being assembled - type Config
    path: str,  # path = key (1) - dotted name of the input or uncertainty entry in the preset - type str scalar
    name: str,  # name = choice (1) - alternative or corner named by the experiment - type str scalar
    errs: list[str],  # errs = problems (1) - destination for diagnostics across the whole device - type list[str]
) -> (
    None  # return = None - update the resolved device and record any inconsistent selections - type None
):
    # An uncertainty path pins the underlying draw for every world in the experiment.
    if path.startswith("uncertainty."):
        entry_name = path[len("uncertainty."):]
        entry = cfg.uncertainty.get(entry_name)
        # Only draws declared by this device can be pinned.
        if entry is None:
            errs.append(f"alts: no uncertainty entry {entry_name!r}; known: {sorted(cfg.uncertainty)}")
            # Without that entry there is no distribution or choice to modify.
            return
        # A hypothesis selects a correlated set of physical changes as one world assumption.
        if entry.fields.get("kind") == "hypothesis":
            choices = _assembly_hypothesis_choices(entry)
            # A pin must refer to a choice that the hypothesis can produce.
            if name not in choices:
                errs.append(f"alts: uncertainty.{entry_name} has no choice {name!r}; known: {sorted(choices)}")
                # No device fields belong to an unknown choice.
                return
            _assembly_restrict_world_choices(entry, [name], f"{path}={name}", errs)
            # Apply every member of the chosen hypothesis to the same resolved device.
            for p, a in choices[name].items():
                # A string identifies an alternative already declared on the physical input.
                if p in cfg.leaves and isinstance(a, str):
                    _helper_select_leaf_alternative(cfg, p, a, f"pinned by uncertainty.{entry_name}={name}", errs)
                # An inline record supplies the value and evidence for this choice directly.
                elif p in cfg.leaves:
                    leaf = cfg.leaves[p]
                    selected = packing_hypothesis_input(a, entry)
                    leaf.value = selected["value"]
                    leaf.provenance = selected["provenance"]
                    leaf.generation = selected["generation"]
                    leaf.source = selected["source"]
                    # The choice supplies a literal value, independent of the previously selected file or alternative.
                    leaf.artefact = None
                    leaf.selected_alt = None
                    leaf.origin.append(f"set by uncertainty.{entry_name}={name}")
                # A nonphysical per-world switch stores its selected setting directly.
                elif schema.SCHEMA.get(p) is not None and not schema.SCHEMA.get(p).physical:
                    cfg.settings[p] = a
        else:
            # A numeric entry can be pinned at a bound, at its nominal value, or at a named corner.
            corners = entry.fields.get("corners", {})
            # Corner names must each identify one numeric assignment.
            if not isinstance(corners, dict):
                errs.append(f"uncertainty.{entry_name}.corners: expected a mapping of names to values")
                # A malformed corner mapping cannot resolve a requested physical value.
                return
            # Low and high select the limits stored on this distribution.
            if name in ("low", "high"):
                # Some distributions have no finite bound with the requested name.
                if name not in entry.fields:
                    errs.append(f"alts: uncertainty.{entry_name} has no {name!r}")
                    # Do not pin a missing limit as a usable value.
                    return
                entry.pinned = entry.fields[name]
            # Nominal uses the base input or the distribution’s explicitly declared central value.
            elif name == "nominal":
                entry.pinned = "nominal"
            # A named corner can carry its own evidence alongside its numeric value.
            elif name in corners:
                c = corners[name]
                # A record wraps its value with a citation, while a scalar already is the requested corner.
                entry.pinned = c.get("value") if isinstance(c, dict) else c
            else:
                # An unknown corner has no physical value in this preset.
                errs.append(f"alts: uncertainty.{entry_name} has no corner {name!r}; known: low, high, nominal, "
                            f"{sorted(corners)}")
                # The rejected pin must not be recorded as applied.
                return
        cfg.alts_applied[path] = name
        # The uncertainty entry and all values it governs now carry the selection.
        return
    # Every remaining path must identify a physical leaf with named alternatives.
    if path not in cfg.leaves:
        suggestions = difflib.get_close_matches(path, list(cfg.leaves), n=1)
        # Include the nearest declared input when one can be identified.
        errs.append(f"alts: {path!r} is not a leaf of this config" + (f" (did you mean {suggestions[0]!r}?)" if suggestions else ""))
        # An unrecognized physical key cannot constrain any draw.
        return
    _helper_select_leaf_alternative(cfg, path, name, "alt", errs)
    # keep hypothesis entries that set this leaf consistent with the selection
    for entry in cfg.uncertainty.values():
        # Numeric uncertainty and discrete hypotheses react differently to an explicit leaf selection.
        if entry.fields.get("kind") != "hypothesis":
            # A fresh absolute draw would erase the selected physical value.
            if entry.fields.get("target") == path and entry.fields.get("mode", "absolute") == "absolute":
                # pin this entry so a later draw cannot replace the selected value.
                entry.pinned = "override"
            # A numeric distribution contains no hypothesis choices to filter.
            continue
        choice_map = _assembly_hypothesis_choices(entry)
        touching = {c: m[path] for c, m in choice_map.items() if path in m}
        # A hypothesis about other inputs places no constraint on this selection.
        if not touching:
            continue
        matching_choices = [c for c, a in touching.items() if a == name]
        # No device world can combine a choice absent from the governing hypothesis with that hypothesis.
        if not matching_choices:
            errs.append(f"alts: {path}={name} is not reachable from uncertainty.{entry.name} (choices "
                        f"{touching}); select the hypothesis with uncertainty.{entry.name}=<choice> instead")
        else:
            # Earlier selections constrain the same world even when this leaf has several matching choices.
            _assembly_restrict_world_choices(entry, matching_choices, f"{path}={name}", errs)
    cfg.alts_applied[path] = name


# check a hypothesis label that follows a leader choice.
# the label changes no parameters and has no draw or weights of its own.
# its map must cover the leader choices and agree with the nominal label.
def _validation_hypothesis_label(
    cfg: Config,  # cfg = device (mixed units) - resolved device whose inputs and selection history are being assembled - type Config
    entry: UncertaintyEntry,  # entry = label (1) - uncertainty entry whose value follows a separate hypothesis - type UncertaintyEntry
    choice_map: dict,  # choice_map = choices (1) - label names and the properties each declares - type dict
    where: str,  # where = location (1) - full preset path used to identify inconsistent labels - type str scalar
    errs: list[str],  # errs = problems (1) - destination for diagnostics across the whole device - type list[str]
) -> (
    None  # return = None - record inconsistent or unreachable follower labels in the device diagnostics - type None
):
    leader_name, label_map = entry.fields.get("follows"), entry.fields.get("map")
    # An absent leader has no independent draw to look up.
    leader = cfg.uncertainty.get(str(leader_name)) if leader_name is not None else None
    # A follower label needs an existing discrete hypothesis as its source.
    if leader is None or leader.fields.get("kind") != "hypothesis":
        errs.append(f"{where}: follows {leader_name!r} must name another hypothesis entry")
        # There are no leader choices to compare against a missing or numeric source.
        return
    # A follower takes its label directly from an independent hypothesis.
    if leader.name == entry.name or leader.helper_leader_name is not None:
        errs.append(f"{where}: follows uncertainty.{leader.name}, which is itself a label entry (or this entry)")
        # Self-reference or another follower would make the source of the draw ambiguous.
        return
    # The mapping must identify a label for each leader choice.
    if not isinstance(label_map, dict):
        errs.append(f"{where}: a label entry needs map: {{<choice of uncertainty.{leader.name}>: <choice>}}")
        # No choice-to-label assignments can be verified without a mapping.
        return
    leader_choices = list(_assembly_hypothesis_choices(leader))
    label_map = {str(k): str(v) for k, v in label_map.items()}
    # Every possible draw of the leader needs exactly one defined label.
    if set(label_map) != set(leader_choices):
        errs.append(f"{where}: map must name every choice of uncertainty.{leader.name} exactly once "
                    f"({leader_choices}), got {sorted(label_map)}")
    # The difference identifies labels produced by the mapping but never declared.
    unknown_labels = set(label_map.values()) - set(choice_map)
    # An undeclared result cannot be encoded in the saved world choice list.
    if unknown_labels:
        errs.append(f"{where}: map gives labels {sorted(unknown_labels)} that are not choices {sorted(choice_map)}")
    # Declared labels missing from the mapping cannot occur in a draw.
    unused = set(choice_map) - set(label_map.values())
    # Report unreachable labels so a requested corner cannot silently have zero coverage.
    if unused:
        errs.append(f"{where}: choices {sorted(unused)} are never implied by uncertainty.{leader.name} (map)")
    # A follower only names its leader’s result. The leader owns the physical assignments.
    if any(choice_map[c] for c in choice_map):
        errs.append(f"{where}: the choices of a label entry set nothing (its leader's choices do): "
                    f"{ {c: v for c, v in choice_map.items() if v} }")
    # Follower probabilities and targets come entirely from the leader.
    if entry.fields.get("weights") is not None or entry.fields.get("target") is not None:
        errs.append(f"{where}: a label entry is not drawn: no weights or target")
    leader_nominal = leader.fields.get("nominal")
    # The nominal device must receive the label implied by the leader’s nominal draw.
    if (leader_nominal is not None and str(leader_nominal) in label_map
            and str(entry.fields.get("nominal")) != label_map[str(leader_nominal)]):
        errs.append(f"{where}: nominal {entry.fields.get('nominal')!r} must be the label of "
                    f"uncertainty.{leader.name}'s nominal {leader_nominal!r}: {label_map[str(leader_nominal)]!r}")


# translate a pinned label into allowed choices of its leader hypothesis.
# one allowed choice pins the leader.
# several choices restrict its draw.
# a conflicting leader pin is an error.
# leave malformed entries to validation.
def _assembly_resolve_labels(
    cfg: Config,  # cfg = device (mixed units) - resolved device whose inputs and selection history are being assembled - type Config
    errs: list[str],  # errs = problems (1) - destination for diagnostics across the whole device - type list[str]
) -> (
    None  # return = None - update the resolved device and record any inconsistent selections - type None
):
    # Resolve each explicit follower pin against its independent leader before sampling.
    for entry in cfg.uncertainty.values():
        # Only a pinned dependent hypothesis restricts another entry.
        if entry.fields.get("kind") != "hypothesis" or entry.helper_leader_name is None or entry.pinned is None:
            continue
        leader = cfg.uncertainty.get(entry.helper_leader_name)
        label_map = entry.fields.get("map")
        # Validation reports malformed maps and invalid leader chains without creating new pins.
        if (leader is None or leader.fields.get("kind") != "hypothesis" or leader.helper_leader_name is not None
                or not isinstance(label_map, dict)):
            continue
        allowed = [c for c in _assembly_hypothesis_choices(leader) if str(label_map.get(c)) == str(entry.pinned)]
        # A second restriction can only narrow choices that were already allowed.
        if leader.restrict is not None:
            allowed = [c for c in allowed if c in leader.restrict]
        # An explicit leader pin takes precedence when it agrees with the requested label.
        if leader.pinned is not None:
            # Conflicting pins describe no possible world.
            if str(leader.pinned) not in allowed:
                errs.append(f"alts: uncertainty.{entry.name}={entry.pinned} needs uncertainty.{leader.name} in "
                            f"{allowed}, but it is pinned to {leader.pinned!r} (uncertainty.{entry.name} follows "
                            f"uncertainty.{leader.name})")
            # A pinned leader already has a fixed selection.
            continue
        # No leader draw can produce the requested follower label.
        if not allowed:
            errs.append(f"alts: uncertainty.{entry.name}={entry.pinned}: no allowed choice of "
                        f"uncertainty.{leader.name} implies it (map {label_map})")
        # One surviving choice identifies all physical changes to apply together.
        elif len(allowed) == 1:
            _assembly_pin_alternative(cfg, f"uncertainty.{leader.name}", allowed[0], errs)
            leader.origin.append(f"pinned by uncertainty.{entry.name}={entry.pinned} (a label entry)")
        else:
            # Multiple compatible choices preserve residual uncertainty in the leader.
            leader.restrict = allowed
            leader.origin.append(f"restricted to {allowed} by uncertainty.{entry.name}={entry.pinned} (a label entry)")


# hold the user's physical override in every world.
# disable numeric draws for this leaf.
# pin a touching hypothesis to its nominal choice and record this path so that the choice cannot overwrite the override.
def _assembly_hold_overridden_leaf(
    cfg: Config,  # cfg = device (mixed units) - resolved device whose inputs and selection history are being assembled - type Config
    path: str,  # path = key (1) - dotted name of the input or uncertainty entry in the preset - type str scalar
) -> (
    None  # return = None - update the resolved device and record any inconsistent selections - type None
):
    # Every distribution touching this input must respect a final explicit experiment override.
    for entry in cfg.uncertainty.values():
        # The override replaces both the nominal numeric input and its potential draw.
        if entry.fields.get("target") == path and entry.fields.get("kind") in ("interval", "dist"):
            entry.pinned = "override"
        # A correlated hypothesis still supplies its other inputs from its nominal choice.
        elif entry.fields.get("kind") == "hypothesis" and any(path in m for m in _assembly_hypothesis_choices(entry).values()):
            cfg.warnings.append(f"override of {path} conflicts with hypothesis uncertainty.{entry.name}; the "
                                f"hypothesis is pinned to its nominal choice and {path} keeps the override")
            # Record which member to keep when realization applies the nominal hypothesis.
            entry.pinned = entry.fields.get("nominal")
            override_paths = sorted(set(entry.fields.get("_override_paths", [])) | {path})
            entry.fields = dict(entry.fields, _override_paths=override_paths)
