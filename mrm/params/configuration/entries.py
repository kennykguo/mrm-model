# The physical value, uncertainty and manufacturing spread declared for a device input.
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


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
    inherited_evidence: dict = field(default_factory=dict, repr=False, kw_only=True)  # source fields shared by alternatives that omit them
    base_provenance: str | None = None   # provenance before an override replaced it

    # true when a relation must compute this leaf (value null or provenance `derived`).
    @property
    def helper_needs_relation(
        self: Leaf,  # self = input (field units) - physical value and its declared source - type Leaf
    ) -> (
        bool  # return = free (1) - whether a physical relation must supply this input - type bool scalar
    ):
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

    # return the leader hypothesis name, or None for an independent entry.
    @property
    def helper_leader_name(
        self: UncertaintyEntry,  # self = entry (1) - one hypothesis, interval or distribution for a single physical world - type UncertaintyEntry
    ) -> (
        str | None  # return = leader (1) - independent hypothesis providing this label, if present - type str | None
    ):
        leader = self.fields.get("follows")
        # A standalone hypothesis has no leader and supplies its own world draw.
        return str(leader) if leader is not None else None

    # return the label implied by the leader hypothesis choice.
    def helper_label_for_choice(
        self: UncertaintyEntry,  # self = entry (1) - one hypothesis, interval or distribution for a single physical world - type UncertaintyEntry
        leader_choice: str,  # leader_choice = choice (1) - named outcome of the hypothesis that determines this label - type str scalar
    ) -> (
        str  # return = label (1) - saved category implied by the specified leader choice - type str scalar
    ):
        # Use the declared mapping so a label adds no independent random draw.
        return str((self.fields.get("map") or {})[str(leader_choice)])


# one per-device variation entry, keyed by the config path it varies.
@dataclass
class VariationEntry:
    path: str
    fields: dict
    origin: list[str] = field(default_factory=list)
