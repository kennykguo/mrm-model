# Apply alternative values, hypotheses and explicit overrides to a resolved device.
from __future__ import annotations

import difflib
from typing import Any

from mrm.params import schema
from mrm.params.configuration.artifacts import (
    io_read_solver_value,
)
from mrm.params.configuration.choices import (
    _assembly_hypothesis_choices,
)
from mrm.params.configuration.definitions import (
    _ALTERNATIVE_FIELDS,
    _VARIATION_FIELDS,
    ARTEFACT_FALLBACK_ALT,
    ArtefactError,
)
from mrm.params.configuration.records import (
    Config,
    Leaf,
    UncertaintyEntry,
    VariationEntry,
)


# build a physical leaf, resolve its artefact, and collect its alternatives.
# add a default alternative for the original value when other alternatives exist.
# a missing artefact file can use the declared fallback.
# an invalid checksum, sidecar, or dotted key remains an error.
def _make_leaf(path: str, d: dict, origin: list[str], cfg: Config, errs: list[str]) -> Leaf:
    d = dict(d)
    artefact = None
    value = d.get("value")
    from_spec = d.get("from")
    at = d.get("at")
    fell_back = False
    if isinstance(value, dict) and "from" in value:
        from_spec = value["from"]
        at = value.get("at", at)
    if from_spec is not None:
        try:
            value, artefact = io_read_solver_value(from_spec, at, cfg.data_root)
        except ArtefactError as e:
            # use a fallback only while the artefact file is missing.
            # report invalid existing files.
            fallback = (d.get("alternatives") or {}).get(ARTEFACT_FALLBACK_ALT)
            if "not found under" in str(e) and isinstance(fallback, dict) and "value" in fallback:
                value = fallback["value"]
                for f in ("provenance", "generation", "source"):
                    if fallback.get(f) is not None:
                        d[f] = fallback[f]
                fell_back = True
                cfg.warnings.append(f"{path}: {e}; using its '{ARTEFACT_FALLBACK_ALT}' alternative {value!r} "
                                    f"({d.get('provenance')}) until the artefact exists")
            else:
                errs.append(f"{path}: {e}")
                value = None
        if not fell_back:
            if "provenance" not in d:
                d["provenance"] = artefact["provenance"] if artefact is not None else "solver"
            elif artefact is not None and not str(d.get("provenance", "")).startswith("solver"):
                errs.append(f"{path}: a value taken from a solver artefact must have provenance 'solver' "
                            f"(got {d.get('provenance')!r})")
    provenance = d.get("provenance")
    if provenance is None:
        errs.append(f"{path}: leaf has no provenance (a number without a provenance word is a bug)")
        provenance = "assumed"
    alternatives = {}
    for name, alternative in (d.get("alternatives") or {}).items():
        if alternative is None:
            errs.append(f"{path}: alternative {name!r} is null; null only removes an inherited alternative in a child "
                        f"preset")
            continue
        if isinstance(alternative, dict) and ("value" in alternative or "from" in alternative):
            bad = set(alternative) - _ALTERNATIVE_FIELDS
            if bad:
                errs.append(f"{path}: alternative {name!r} has unknown fields {sorted(bad)}")
            alternatives[str(name)] = dict(alternative)
        else:
            alternatives[str(name)] = {"value": alternative, "_bare": True}
    if alternatives and "default" not in alternatives:
        alternatives["default"] = {"value": value, "provenance": provenance, "generation": d.get("generation"),
                           "source": d.get("source"), "_resolved_artefact": artefact}
    leaf_range = d.get("range")
    leaf = Leaf(path=path, value=value, provenance=provenance, generation=d.get("generation"), source=d.get("source"),
                range=tuple(leaf_range) if isinstance(leaf_range, (list, tuple)) else leaf_range,
                    alternatives=alternatives,
                note=d.get("note"), textbook=d.get("textbook"), disagrees=d.get("disagrees"), targets=d.get("targets"),
                residual=d.get("residual"), identifiable=d.get("identifiable"), origin=list(origin), artefact=artefact)
    if fell_back:
        leaf.selected_alt = ARTEFACT_FALLBACK_ALT
        leaf.origin.append(f"artefact {from_spec!r} missing: alternative {ARTEFACT_FALLBACK_ALT!r}")
    return leaf


# select a leaf alternative or pin an uncertainty choice.
# keep any hypothesis that controls the leaf consistent with this selection.
# pin an absolute numeric uncertainty so that a draw cannot replace the value.
def _apply_alt(cfg: Config, path: str, name: str, errs: list[str]) -> None:
    if path.startswith("uncertainty."):
        entry_name = path[len("uncertainty."):]
        entry = cfg.uncertainty.get(entry_name)
        if entry is None:
            errs.append(f"alts: no uncertainty entry {entry_name!r}; known: {sorted(cfg.uncertainty)}")
            return
        if entry.kind == "hypothesis":
            choices = _assembly_hypothesis_choices(entry)
            if name not in choices:
                errs.append(f"alts: uncertainty.{entry_name} has no choice {name!r}; known: {sorted(choices)}")
                return
            entry.pinned = name
            for p, a in choices[name].items():
                if p in cfg.leaves and isinstance(a, str):
                    _select_leaf_alt(cfg, p, a, f"pinned by uncertainty.{entry_name}={name}", errs)
                elif p in cfg.leaves and isinstance(a, dict):
                    leaf = cfg.leaves[p]
                    leaf.value = a.get("value")
                    leaf.provenance = a.get("provenance", leaf.provenance)
                    leaf.origin.append(f"set by uncertainty.{entry_name}={name}")
                elif schema.lookup(p) is not None and not schema.lookup(p).physical:
                    cfg.settings[p] = a
        else:
            corners = entry.fields.get("corners", {})
            if not isinstance(corners, dict):
                errs.append(f"uncertainty.{entry_name}.corners: expected a mapping of names to values")
                return
            if name in ("low", "high"):
                if name not in entry.fields:
                    errs.append(f"alts: uncertainty.{entry_name} has no {name!r}")
                    return
                entry.pinned = entry.fields[name]
            elif name == "nominal":
                entry.pinned = "nominal"
            elif name in corners:
                c = corners[name]
                entry.pinned = c.get("value") if isinstance(c, dict) else c
            else:
                errs.append(f"alts: uncertainty.{entry_name} has no corner {name!r}; known: low, high, nominal, "
                            f"{sorted(corners)}")
                return
        cfg.alts_applied[path] = name
        return
    if path not in cfg.leaves:
        suggestions = difflib.get_close_matches(path, list(cfg.leaves), n=1)
        errs.append(f"alts: {path!r} is not a leaf of this config" + (f" (did you mean {suggestions[0]!r}?)" if suggestions else ""))
        return
    _select_leaf_alt(cfg, path, name, "alt", errs)
    # keep hypothesis entries that set this leaf consistent with the selection
    for entry in cfg.uncertainty.values():
        if entry.kind != "hypothesis":
            if entry.target == path and entry.fields.get("mode", "absolute") == "absolute":
                # pin this entry so a later draw cannot replace the selected value.
                entry.pinned = "override"
            continue
        choice_map = _assembly_hypothesis_choices(entry)
        touching = {c: m[path] for c, m in choice_map.items() if path in m}
        if not touching:
            continue
        matching_choices = [c for c, a in touching.items() if a == name]
        if not matching_choices:
            errs.append(f"alts: {path}={name} is not reachable from uncertainty.{entry.name} (choices "
                        f"{touching}); select the hypothesis with uncertainty.{entry.name}=<choice> instead")
        elif len(matching_choices) == 1:
            entry.pinned = matching_choices[0]
        else:
            entry.restrict = matching_choices
    cfg.alts_applied[path] = name


# check a hypothesis label that follows a leader choice.
# the label changes no parameters and has no draw or weights of its own.
# its map must cover the leader choices and agree with the nominal label.
def _validate_label_entry(cfg: Config, entry: UncertaintyEntry, choice_map: dict, where: str, errs: list[str]) -> None:
    leader_name, label_map = entry.fields.get("follows"), entry.fields.get("map")
    leader = cfg.uncertainty.get(str(leader_name)) if leader_name is not None else None
    if leader is None or leader.kind != "hypothesis":
        errs.append(f"{where}: follows {leader_name!r} must name another hypothesis entry")
        return
    if leader.name == entry.name or leader.follows is not None:
        errs.append(f"{where}: follows uncertainty.{leader.name}, which is itself a label entry (or this entry)")
        return
    if not isinstance(label_map, dict):
        errs.append(f"{where}: a label entry needs map: {{<choice of uncertainty.{leader.name}>: <choice>}}")
        return
    leader_choices = list(_assembly_hypothesis_choices(leader))
    label_map = {str(k): str(v) for k, v in label_map.items()}
    if set(label_map) != set(leader_choices):
        errs.append(f"{where}: map must name every choice of uncertainty.{leader.name} exactly once "
                    f"({leader_choices}), got {sorted(label_map)}")
    unknown_labels = set(label_map.values()) - set(choice_map)
    if unknown_labels:
        errs.append(f"{where}: map gives labels {sorted(unknown_labels)} that are not choices {sorted(choice_map)}")
    unused = set(choice_map) - set(label_map.values())
    if unused:
        errs.append(f"{where}: choices {sorted(unused)} are never implied by uncertainty.{leader.name} (map)")
    if any(choice_map[c] for c in choice_map):
        errs.append(f"{where}: the choices of a label entry set nothing (its leader's choices do): "
                    f"{ {c: v for c, v in choice_map.items() if v} }")
    if entry.fields.get("weights") is not None or entry.target is not None:
        errs.append(f"{where}: a label entry is not drawn: no weights or target")
    leader_nominal = leader.fields.get("nominal")
    if (leader_nominal is not None and str(leader_nominal) in label_map
            and str(entry.fields.get("nominal")) != label_map[str(leader_nominal)]):
        errs.append(f"{where}: nominal {entry.fields.get('nominal')!r} must be the label of "
                    f"uncertainty.{leader.name}'s nominal {leader_nominal!r}: {label_map[str(leader_nominal)]!r}")


# translate a pinned label into allowed choices of its leader hypothesis.
# one allowed choice pins the leader.
# several choices restrict its draw.
# a conflicting leader pin is an error.
# leave malformed entries to validation.
def _resolve_label_entries(cfg: Config, errs: list[str]) -> None:
    for entry in cfg.uncertainty.values():
        if entry.kind != "hypothesis" or entry.follows is None or entry.pinned is None:
            continue
        leader = cfg.uncertainty.get(entry.follows)
        label_map = entry.fields.get("map")
        if (leader is None or leader.kind != "hypothesis" or leader.follows is not None
                or not isinstance(label_map, dict)):
            continue
        allowed = [c for c in _assembly_hypothesis_choices(leader) if str(label_map.get(c)) == str(entry.pinned)]
        if leader.restrict is not None:
            allowed = [c for c in allowed if c in leader.restrict]
        if leader.pinned is not None:
            if str(leader.pinned) not in allowed:
                errs.append(f"alts: uncertainty.{entry.name}={entry.pinned} needs uncertainty.{leader.name} in "
                            f"{allowed}, but it is pinned to {leader.pinned!r} (uncertainty.{entry.name} follows "
                            f"uncertainty.{leader.name})")
            continue
        if not allowed:
            errs.append(f"alts: uncertainty.{entry.name}={entry.pinned}: no allowed choice of "
                        f"uncertainty.{leader.name} implies it (map {label_map})")
        elif len(allowed) == 1:
            _apply_alt(cfg, f"uncertainty.{leader.name}", allowed[0], errs)
            leader.origin.append(f"pinned by uncertainty.{entry.name}={entry.pinned} (a label entry)")
        else:
            leader.restrict = allowed
            leader.origin.append(f"restricted to {allowed} by uncertainty.{entry.name}={entry.pinned} (a label entry)")


# make alternative `name` the value of leaf `path`.
# `why` is recorded in the leaf's origin.
def _select_leaf_alt(cfg: Config, path: str, name: str, why: str, errs: list[str]) -> None:
    leaf = cfg.leaves[path]
    if name not in leaf.alternatives:
        errs.append(f"alts: {path} has no alternative {name!r}; known: {sorted(leaf.alternatives)}")
        return
    try:
        alternative = cfg.alt_value(path, name)
    except ArtefactError as e:
        errs.append(f"{path}: alternative {name!r}: {e}")
        return
    leaf.value = alternative["value"]
    leaf.provenance = alternative["provenance"]
    leaf.generation = alternative["generation"]
    leaf.source = alternative["source"]
    leaf.artefact = alternative["artefact"] if alternative["artefact"] else (leaf.artefact if name == "default" else None)
    leaf.selected_alt = name
    leaf.origin.append(f"{why}: alternative {name!r}")


# hold the user's physical override in every world.
# disable numeric draws for this leaf.
# pin a touching hypothesis to its nominal choice and record this path so that the choice cannot overwrite the override.
def _pin_for_leaf_override(cfg: Config, path: str) -> None:
    for entry in cfg.uncertainty.values():
        if entry.target == path and entry.kind in ("interval", "dist"):
            entry.pinned = "override"
        elif entry.kind == "hypothesis" and any(path in m for m in _assembly_hypothesis_choices(entry).values()):
            cfg.warnings.append(f"override of {path} conflicts with hypothesis uncertainty.{entry.name}; the "
                                f"hypothesis is pinned to its nominal choice and {path} keeps the override")
            entry.pinned = entry.fields.get("nominal")
            override_paths = sorted(set(entry.fields.get("_override_paths", [])) | {path})
            entry.fields = dict(entry.fields, _override_paths=override_paths)


# apply a final value to an entry field, open value, physical leaf, or setting.
# match entry names from longest to shortest because names can contain dots.
# tag physical values as overrides and hold them across world draws.
def _apply_override(cfg: Config, path: str, v: Any, errs: list[str]) -> None:
    if path.startswith("uncertainty."):
        rest = path[len("uncertainty."):]
        for entry_name in sorted(cfg.uncertainty, key=len, reverse=True):
            if rest.startswith(entry_name + "."):
                field_path = rest[len(entry_name) + 1:]
                cfg.uncertainty[entry_name].fields[field_path] = v
                cfg.uncertainty[entry_name].origin.append(f"override {field_path}={v!r}")
                cfg.overrides_applied[path] = v
                return
        errs.append(f"override {path!r}: no uncertainty entry; known: {sorted(cfg.uncertainty)}")
        return
    if path.startswith("variation."):
        rest = path[len("variation."):]
        if rest.startswith("geometry."):
            parts = rest.split(".")[1:]
            node = cfg.geometry if cfg.geometry is not None else {}
            cfg.geometry = node
            for p in parts[:-1]:
                node = node.setdefault(p, {})
            node[parts[-1]] = v
            cfg.overrides_applied[path] = v
            return
        for variation_path in sorted(cfg.variation, key=len, reverse=True):
            if rest.startswith(variation_path + "."):
                cfg.variation[variation_path].fields[rest[len(variation_path) + 1:]] = v
                cfg.variation[variation_path].origin.append(f"override {rest[len(variation_path) + 1:]}={v!r}")
                cfg.overrides_applied[path] = v
                return
        field_path = rest.rsplit(".", 1)
        if len(field_path) == 2 and field_path[1] in _VARIATION_FIELDS:
            cfg.variation[field_path[0]] = VariationEntry(field_path[0], {field_path[1]: v,
                "provenance": "override"}, ["override"])
            cfg.overrides_applied[path] = v
            return
        errs.append(f"override {path!r}: not a variation entry field")
        return
    key = schema.lookup(path)
    if schema.is_open(path):
        cfg.open_values[path] = v
        cfg.overrides_applied[path] = v
        return
    if key is None:
        # an override inside an open map whose parent is known (e.g. controller.params.kp)
        msg = schema.DELETED.get(path)
        if msg:
            errs.append(f"override {path!r}: {msg}")
        else:
            suggestions = schema.suggest(path)
            errs.append(f"override {path!r}: unknown key" + (f" (did you mean {', '.join(suggestions)}?)" if suggestions else ""))
        return
    if key.physical:
        leaf = cfg.leaves.get(path)
        value = v["value"] if isinstance(v, dict) and "value" in v else v
        if leaf is None:
            cfg.leaves[path] = Leaf(path=path, value=value, provenance="override", origin=["override"])
        else:
            leaf.base_provenance = leaf.base_provenance or leaf.provenance
            leaf.origin.append(f"override (was {leaf.value!r}, {leaf.provenance})")
            leaf.value = value
            leaf.provenance = "override"
            leaf.selected_alt = None
            leaf.artefact = None
        _pin_for_leaf_override(cfg, path)
    else:
        cfg.settings[path] = v
        if key.per_world:
            # keep choices that agree with the user's switch value.
            # if none agree, use the nominal hypothesis for its other leaves and preserve this switch override.
            for entry in cfg.uncertainty.values():
                if entry.kind != "hypothesis":
                    continue
                choice_map = _assembly_hypothesis_choices(entry)
                touching = {c: m[path] for c, m in choice_map.items() if path in m}
                if not touching:
                    continue
                matching_choices = [c for c, a in touching.items() if a == v]
                if len(matching_choices) == 1:
                    entry.pinned = matching_choices[0]
                elif matching_choices:
                    entry.restrict = matching_choices
                else:
                    cfg.warnings.append(f"override {path}={v!r} is not a choice of hypothesis "
                                        f"uncertainty.{entry.name}; the hypothesis is pinned to its nominal and "
                                        f"{path} keeps the override")
                    entry.pinned = entry.fields.get("nominal")
                    override_paths = sorted(set(entry.fields.get("_override_paths", [])) | {path})
                    entry.fields = dict(entry.fields, _override_paths=override_paths)
    cfg.overrides_applied[path] = v
