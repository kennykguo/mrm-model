# Represent a resolved parameter, its alternatives and the configuration in preset units.
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from mrm.params import schema
from mrm.params.configuration.artifacts import (
    io_read_solver_value,
)
from mrm.params.configuration.definitions import (
    DATA_ROOT,
    ConfigError,
)
from mrm.params.units import to_si


# one physical leaf after merging, alternative selection and overrides.
# `value` is in config units.
@dataclass
class Leaf:
    path: str
    value: Any
    provenance: str
    generation: str | None = None
    source: str | None = None
    range: tuple | None = None
    alternatives: dict[str, dict] = field(default_factory=dict)
    note: str | None = None
    textbook: str | None = None
    disagrees: str | None = None
    targets: list | None = None
    residual: Any = None
    identifiable: Any = None
    origin: list[str] = field(default_factory=list)
    artefact: dict | None = None
    selected_alt: str | None = None
    base_provenance: str | None = None   # provenance before an override replaced it

    # true when a relation must compute this leaf (value null or provenance `derived`).
    @property
    def is_free(self) -> bool:
        return self.value is None or self.provenance == "derived"


# a model uncertainty shared by all rings in one simulated world.
# a world is one possible device model.
# a normal entry is drawn once per world.
# a label entry follows another hypothesis choice and needs no separate draw.
@dataclass
class UncertaintyEntry:
    name: str
    fields: dict
    origin: list[str] = field(default_factory=list)
    pinned: Any = None                 # a choice name (hypothesis) or a value (interval/dist) used in every world
    restrict: list[str] | None = None  # hypothesis choices still allowed after a leaf alternative was selected

    @property
    def kind(self) -> str:
        return self.fields.get("kind")

    @property
    def target(self) -> str | None:
        return self.fields.get("target")

    # return the leader hypothesis name, or None for an independent entry.
    @property
    def follows(self) -> str | None:
        leader = self.fields.get("follows")
        return str(leader) if leader is not None else None

    # return the label implied by the leader hypothesis choice.
    def label_of(self, leader_choice: str) -> str:
        return str((self.fields.get("map") or {})[str(leader_choice)])


# one per-device variation entry, keyed by the config path it varies.
@dataclass
class VariationEntry:
    path: str
    fields: dict
    origin: list[str] = field(default_factory=list)


# a validated config with values in config units and metadata for each physical leaf.
class Config:

    def __init__(self):
        self.name: str = ""
        self.kind: str = "preset"
        self.files: list[str] = []
        self.leaves: dict[str, Leaf] = {}
        self.settings: dict[str, Any] = {}
        self.open_values: dict[str, Any] = {}
        self.setting_leaves: dict[str, Leaf] = {}     # settings that were written as provenance mappings
        self.uncertainty: dict[str, UncertaintyEntry] = {}
        self.variation: dict[str, VariationEntry] = {}
        self.geometry: dict | None = None
        self.relations_cfg: dict[str, dict] = {}
        self.alts_applied: dict[str, str] = {}
        self.overrides_applied: dict[str, Any] = {}
        self.sources: set[str] | None = None
        self.data_root: Path = DATA_ROOT
        self.meta: dict = {}
        self.warnings: list[str] = []

    # access
    # return whether the path is explicitly stored.
    # schema defaults do not count.
    def has(self, path: str) -> bool:
        return path in self.leaves or path in self.settings or path in self.open_values

    # true if a physical leaf is present with a value (not null, not `derived`).
    def is_given(self, path: str) -> bool:
        leaf = self.leaves.get(path)
        return leaf is not None and not leaf.is_free

    # return a stored value in config units, or its schema default.
    # lookup order is physical leaf, setting, open value, then schema default.
    # an open subtree can also be read as a mapping.
    # return `default` if absent.
    def get(self, path: str, default: Any = None) -> Any:
        if path in self.leaves:
            return self.leaves[path].value
        if path in self.settings:
            return self.settings[path]
        if path in self.open_values:
            return self.open_values[path]
        key = schema.lookup(path)
        if key is not None and key.default is not None:
            return key.default
        prefix = path + "."
        subtree = {k[len(prefix):]: v for k, v in self.open_values.items() if k.startswith(prefix)}
        if subtree:
            return subtree
        return default

    # the Leaf at `path` (KeyError if absent).
    def leaf(self, path: str) -> Leaf:
        return self.leaves[path]

    # return an SI conversion of the stored value.
    # leave the config unchanged.
    def si(self, path: str, default: Any = None):
        value = self.get(path, None)
        if value is None:
            return default
        return to_si(path, value)

    # provenance word of a leaf.
    def provenance(self, path: str) -> str:
        return self.leaves[path].provenance

    # number of rings N (array.n_rings).
    @property
    def n_rings(self) -> int:
        return int(self.get("array.n_rings"))

    # number of laser lines L (channel_plan.lines table or channel_plan.n_lines).
    @property
    def n_lines(self) -> int:
        lines = self.get("channel_plan.lines")
        if lines:
            return len(lines)
        return int(self.get("channel_plan.n_lines"))

    # return an alternative with its resolved value and provenance metadata.
    # resolve artefacts into a copy.
    # keep the stored reference unchanged so that reading an alternative does not change the config hash.
    def alt_value(self, path: str, name: str) -> dict:
        leaf = self.leaves[path]
        if name not in leaf.alternatives:
            raise ConfigError(f"{path}: no alternative {name!r}; known: {sorted(leaf.alternatives)}")
        alt = leaf.alternatives[name]
        if "from" in alt or (isinstance(alt.get("value"), dict) and "from" in alt["value"]):
            spec = alt.get("from", alt.get("value", {}).get("from") if isinstance(alt.get("value"), dict) else None)
            at = alt.get("at")
            if isinstance(alt.get("value"), dict):
                at = alt["value"].get("at", at)
            value, info = io_read_solver_value(spec, at, self.data_root)      # reuse a decoded table only after verifying its bytes
            # keep the stored artefact reference.
            # resolving this copy must not change the config hash.
            alt = dict(alt, value=value, provenance=alt.get("provenance") or info["provenance"], artefact=info)
        return {"value": alt.get("value"), "provenance": alt.get("provenance", leaf.provenance),
                "generation": alt.get("generation", leaf.generation), "source": alt.get("source", leaf.source),
                "artefact": alt.get("artefact") or alt.get("_resolved_artefact")}

    # export
    # return a nested, serializable tree of values and provenance.
    # include alternatives and uncertainty because they can change a simulated world.
    # this tree defines the config hash.
    # omit file-loading history.
    def resolved_tree(self) -> dict:
        out: dict = {}

        def put(path, v):
            node = out
            parts = path.split(".")
            for p in parts[:-1]:
                node = node.setdefault(p, {})
            node[parts[-1]] = v

        for p, leaf in sorted(self.leaves.items()):
            d = {"value": _plain(leaf.value), "provenance": leaf.provenance}
            for f in ("generation", "source", "range", "note", "textbook", "disagrees", "targets"):
                v = getattr(leaf, f)
                if v is not None:
                    d[f] = _plain(v)
            if leaf.selected_alt:
                d["selected_alt"] = leaf.selected_alt
            if leaf.artefact:
                d["artefact"] = {k: leaf.artefact[k] for k in ("file", "key", "sha256") if k in leaf.artefact}
            if leaf.alternatives:
                # alternatives reach the plant through hypothesis draws, so they belong to the resolved config and its hash.
                # configs that produce different worlds must have different hashes.
                alts = {}
                for an, a in sorted(leaf.alternatives.items()):
                    ad = {k: _plain(a[k]) for k in ("value", "from", "at", "provenance", "generation", "source")
                          if a.get(k) is not None}
                    art = a.get("artefact") or a.get("_resolved_artefact")
                    if art:
                        ad["artefact"] = {k: art[k] for k in ("file", "key", "sha256") if k in art}
                    alts[an] = ad
                d["alternatives"] = alts
            put(p, d)
        for p, v in sorted(self.settings.items()):
            put(p, _plain(v))
        for p, v in sorted(self.open_values.items()):
            put(p, _plain(v))
        if self.uncertainty:
            out["uncertainty"] = {n: dict(_plain(e.fields), **({"pinned": e.pinned} if e.pinned is not None else {}))
                                  for n, e in sorted(self.uncertainty.items())}
        if self.variation or self.geometry:
            var = {p: _plain(e.fields) for p, e in sorted(self.variation.items())}
            if self.geometry:
                var["geometry"] = _plain(self.geometry)
            out["variation"] = var
        if self.relations_cfg:
            out["relations"] = _plain(self.relations_cfg)
        return out

    # yAML text of `resolved_tree` (written as experiment.resolved.yaml in a run directory).
    def dump_yaml(self) -> str:
        return yaml.safe_dump(self.resolved_tree(), sort_keys=True, default_flow_style=None, width=120)

    # sha256 hex digest of the canonical resolved tree (for run manifests).
    def hash(self) -> str:
        blob = json.dumps(self.resolved_tree(), sort_keys=True, default=str).encode()
        return hashlib.sha256(blob).hexdigest()

    # alias of `hash` (used by mrm.control.api.ControllerSpec.fingerprint).
    def fingerprint(self) -> str:
        return self.hash()

    # alias of `resolved_tree`.
    def to_dict(self) -> dict:
        return self.resolved_tree()

    # return a shallow view with the requested path prefixes removed.
    # paths in `keep` remain.
    # leaf objects and the uncertainty, variation, geometry, and relation tables are shared.
    # treat them as read-only.
    # controllers use this view to exclude experiment settings, including random seeds.
    def without(self, prefixes, keep=()) -> "Config":
        prefixes = tuple(prefixes)
        keep = frozenset(keep)

        def kept(path: str) -> bool:
            return path in keep or not path.startswith(prefixes)
        view = copy.copy(self)
        view.leaves = {p: v for p, v in self.leaves.items() if kept(p)}
        view.settings = {p: v for p, v in self.settings.items() if kept(p)}
        view.open_values = {p: v for p, v in self.open_values.items() if kept(p)}
        view.setting_leaves = {p: v for p, v in self.setting_leaves.items() if kept(p)}
        view.overrides_applied = {p: v for p, v in self.overrides_applied.items() if kept(p)}
        return view

    def __repr__(self) -> str:
        return f"Config({self.name!r}, {len(self.leaves)} leaves, {len(self.uncertainty)} uncertainty entries)"


# make a value YAML/JSON-friendly (numpy -> python, tuples -> lists).
def _plain(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, tuple):
        return [_plain(x) for x in v]
    if isinstance(v, list):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        # YAML weights can have numeric keys.
        # use strings so the config hash can sort all keys.
        return {str(k): _plain(x) for k, x in v.items()}
    return v
