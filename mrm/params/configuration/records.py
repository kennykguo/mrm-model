# Represent a resolved parameter, its alternatives and the configuration in preset units.
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import yaml

from mrm.params.configuration.entries import Leaf, UncertaintyEntry, VariationEntry
from mrm.params.configuration.serialization import (_packing_physical_leaf, _packing_uncertainty_record,
                                                  _packing_device_value, _packing_insert_device_field)
from mrm.params import schema
from mrm.params.configuration.artifacts import (
    io_read_solver_value,
)
from mrm.params.configuration.definitions import (
    DATA_ROOT,
    ConfigError,
)
from mrm.params.units import helper_to_si


# a validated config with values in config units and metadata for each physical leaf.
class Config:

    # Create the empty device into which the loader merges the preset chain.
    def __init__(
        self: Config,  # self = device (mixed units) - resolved physical leaves, settings, source records and world declarations - type Config
    ) -> (
        None  # return = None - initialize empty registries for one resolved device - type None
    ):
        self.name: str = ""
        self.kind: str = "preset"
        self.files: list[str] = []
        # Keep fixed settings separate from source-labelled physical quantities.
        self.leaves: dict[str, Leaf] = {}
        self.settings: dict[str, Any] = {}
        self.open_values: dict[str, Any] = {}
        self.setting_leaves: dict[str, Leaf] = {}     # settings that were written as provenance mappings
        # Draw uncertainty once per world and manufacturing variation across that world’s components.
        self.uncertainty: dict[str, UncertaintyEntry] = {}
        self.variation: dict[str, VariationEntry] = {}
        self.geometry: dict | None = None
        self.relations_cfg: dict[str, dict] = {}
        # Retain applied choices and overrides so a run can account for changes to the parent device.
        self.alts_applied: dict[str, str] = {}
        self.overrides_applied: dict[str, Any] = {}
        self.sources: set[str] | None = None
        self.data_root: Path = DATA_ROOT
        # Keep the preset’s own metadata and any warnings attached to this resolved device.
        self.meta: dict = {}
        self.warnings: list[str] = []

    # access
    # return whether the path is explicitly stored.
    # schema defaults do not count.
    def validation_contains_input(
        self: Config,  # self = device (mixed units) - resolved physical leaves, settings, source records and world declarations - type Config
        path: str,  # path = key (1) - dotted device input name in the preset - type str scalar
    ) -> (
        bool  # return = present (1) - whether the input has an explicit declaration in this device - type bool scalar
    ):
        return path in self.leaves or path in self.settings or path in self.open_values

    # true if a physical leaf is present with a value (not null, not `derived`).
    def validation_input_is_given(
        self: Config,  # self = device (mixed units) - resolved physical leaves, settings, source records and world declarations - type Config
        path: str,  # path = key (1) - dotted device input name in the preset - type str scalar
    ) -> (
        bool  # return = given (1) - whether the relation solver already has a physical input - type bool scalar
    ):
        leaf = self.leaves.get(path)
        return leaf is not None and not leaf.helper_needs_relation

    # return a stored value in config units, or its schema default.
    # lookup order is physical leaf, setting, open value, then schema default.
    # an open subtree can also be read as a mapping.
    # return `default` if absent.
    def helper_device_value(
        self: Config,  # self = device (mixed units) - resolved physical leaves, settings, source records and world declarations - type Config
        path: str,  # path = key (1) - dotted device input name in the preset - type str scalar
        default: Any = None,  # default = fallback (requested units) - value supplied by the caller for a missing input - type Any
    ) -> (
        Any  # return = value (preset units) - selected physical input, setting, open subtree or fallback - type Any
    ):
        # Physical values keep their native unit until the plant realization converts them to SI.
        if path in self.leaves:
            return self.leaves[path].value
        # Fixed run settings store their values directly.
        if path in self.settings:
            return self.settings[path]
        # An open key can hold controller or scenario data outside the physical schema.
        if path in self.open_values:
            return self.open_values[path]
        key = schema.SCHEMA.get(path)
        # An omitted schema input can have a documented default.
        if key is not None and key.default is not None:
            return key.default
        # A full dotted prefix selects only descendants in this open subtree.
        prefix = path + "."
        # Strip the shared prefix so the caller sees the keys within the chosen group.
        subtree = {k[len(prefix):]: v for k, v in self.open_values.items() if k.startswith(prefix)}
        # Return the whole open group when its descendants supplied the requested data.
        if subtree:
            return subtree
        return default

    # return an SI conversion of the stored value.
    # leave the config unchanged.
    def helper_value_in_si(
        self: Config,  # self = device (mixed units) - resolved physical leaves, settings, source records and world declarations - type Config
        path: str,  # path = key (1) - dotted device input name in the preset - type str scalar
        default: Any = None,  # default = fallback (requested units) - value supplied by the caller for a missing input - type Any
    ) -> (
        Any  # return = value (SI units) - input converted from its preset units or the caller’s fallback - type Any
    ):
        value = self.helper_device_value(path, None)
        # A missing physical value has no unit conversion to apply.
        if value is None:
            return default
        # The schema’s unit suffix sets the SI conversion for this physical field.
        return helper_to_si(path, value)

    # number of rings N (array.n_rings).
    @property
    def helper_ring_count(
        self: Config,  # self = device (mixed units) - resolved physical leaves, settings, source records and world declarations - type Config
    ) -> (
        int  # return = count (1) - number of rings sharing the device bus - type int scalar
    ):
        # The preset stores the ring count in the array group.
        return int(self.helper_device_value("array.n_rings"))

    # number of laser lines L (channel_plan.lines table or channel_plan.n_lines).
    @property
    def helper_line_count(
        self: Config,  # self = device (mixed units) - resolved physical leaves, settings, source records and world declarations - type Config
    ) -> (
        int  # return = count (1) - number of wavelengths in the device channel plan - type int scalar
    ):
        lines = self.helper_device_value("channel_plan.lines")
        # An explicit line table gives the number of simulated wavelengths directly.
        if lines:
            return len(lines)
        return int(self.helper_device_value("channel_plan.n_lines"))

    # return an alternative with its resolved value and provenance metadata.
    # resolve artefacts into a copy.
    # keep the stored reference unchanged so that reading an alternative does not change the config hash.
    def packing_input_alternative(
        self: Config,  # self = device (mixed units) - resolved physical leaves, settings, source records and world declarations - type Config
        path: str,  # path = key (1) - dotted device input name in the preset - type str scalar
        name: str,  # name = choice (1) - name of the alternative declared on this property - type str scalar
    ) -> (
        dict  # return = input (field units) - chosen value and source metadata independent of any earlier selection - type dict
    ):
        leaf = self.leaves[path]
        # Only an alternative declared on this physical input can replace it.
        if name not in leaf.alternatives:
            raise ConfigError(f"{path}: no alternative {name!r}; known: {sorted(leaf.alternatives)}")
        alt = leaf.alternatives[name]
        # A solver reference can live directly on the alternative or inside its value record.
        if "from" in alt or (isinstance(alt.get("value"), dict) and "from" in alt["value"]):
            # Choose the spelling used by the producer of this device input.
            spec = alt.get("from", alt.get("value", {}).get("from") if isinstance(alt.get("value"), dict) else None)
            at = alt.get("at")
            # A coordinate attached to the nested table reference overrides the outer coordinate.
            if isinstance(alt.get("value"), dict):
                at = alt["value"].get("at", at)
            # Verify the actual solver output before attributing a value to it.
            value, info = io_read_solver_value(spec, at, self.data_root)      # reuse a decoded table only after verifying its bytes
            # keep the stored artefact reference.
            # resolving this copy must not change the config hash.
            alt = dict(alt, value=value, provenance=alt.get("provenance") or info["provenance"], artefact=info)
        # Each alternative inherits from the original declaration, even after another alternative was selected.
        defaults = leaf.inherited_evidence
        return {"value": alt.get("value"),
                "provenance": alt.get("provenance", defaults.get("provenance", leaf.provenance)),
                "generation": alt.get("generation", defaults.get("generation", leaf.generation)),
                "source": alt.get("source", defaults.get("source", leaf.source)),
                "artefact": alt.get("artefact") or alt.get("_resolved_artefact")}

    # export
    # return a nested, serializable tree of values and provenance.
    # include alternatives and uncertainty because they can change a simulated world.
    # this tree defines the config hash.
    # omit file-loading history.
    def packing_device_tree(
        self: Config,  # self = device (mixed units) - resolved physical leaves, settings, source records and world declarations - type Config
    ) -> (
        dict  # return = device (mixed units) - plain nested configuration in the units used by the preset - type dict
    ):
        out: dict = {}

        # Keep the source of a physical value next to its number in the experiment record.
        for path, leaf in sorted(self.leaves.items()):
            _packing_insert_device_field(out, path, _packing_physical_leaf(leaf))
        # Fixed settings and open settings are both recorded under their original YAML keys.
        for p, v in sorted(self.settings.items()):
            _packing_insert_device_field(out, p, _packing_device_value(v))
        # Open values can affect the disturbance or controller selected by an experiment.
        for p, v in sorted(self.open_values.items()):
            _packing_insert_device_field(out, p, _packing_device_value(v))
        # Record the possible world draws only when the device declares uncertainty.
        if self.uncertainty:
            out["uncertainty"] = {n: _packing_uncertainty_record(e)
                                  for n, e in sorted(self.uncertainty.items())}
        # A run can vary individual physical fields or draw spatial geometry errors.
        if self.variation or self.geometry:
            var = {p: _packing_device_value(e.fields) for p, e in sorted(self.variation.items())}
            # Keep geometry correlations beside the other manufacturing variation.
            if self.geometry:
                var["geometry"] = _packing_device_value(self.geometry)
            out["variation"] = var
        # Tolerance settings affect which input the relation solver can recompute.
        if self.relations_cfg:
            out["relations"] = _packing_device_value(self.relations_cfg)
        return out

    # yAML text of `packing_device_tree` (written as experiment.resolved.yaml in a run directory).
    def packing_device_yaml(
        self: Config,  # self = device (mixed units) - resolved physical leaves, settings, source records and world declarations - type Config
    ) -> (
        str  # return = document (1) - resolved device as YAML text in the input units - type str scalar
    ):
        # Sorted keys keep the resolved YAML stable across equivalent declarations.
        return yaml.safe_dump(self.packing_device_tree(), sort_keys=True, default_flow_style=None, width=120)

    # sha256 hex digest of the canonical resolved tree (for run manifests).
    def helper_device_fingerprint(
        self: Config,  # self = device (mixed units) - resolved physical leaves, settings, source records and world declarations - type Config
    ) -> (
        str  # return = digest (1) - hexadecimal SHA-256 of resolved device values, choices and evidence - type str scalar
    ):
        # Sort the nested keys so dictionary insertion order cannot change an otherwise identical device’s identity.
        blob = json.dumps(self.packing_device_tree(), sort_keys=True, default=str).encode()
        # The same serialized device yields the same run input fingerprint.
        return hashlib.sha256(blob).hexdigest()

    # return a shallow view with the requested path prefixes removed.
    # paths in `keep` remain.
    # leaf objects and the uncertainty, variation, geometry, and relation tables are shared.
    # treat them as read-only.
    # controllers use this view to exclude experiment settings, including random seeds.
    def packing_filtered_device(
        self: Config,  # self = device (mixed units) - resolved physical leaves, settings, source records and world declarations - type Config
        prefixes: Iterable[str],  # prefixes = groups (1) - prefixes hidden from the filtered device view - type Iterable[str]
        keep: Iterable[str] = (),  # keep = exceptions (1) - exact device keys that remain visible even under a hidden group - type Iterable[str]
    ) -> (
        'Config'  # return = device (mixed units) - shallow view containing the permitted subset of fields - type Config
    ):
        prefixes = tuple(prefixes)
        keep = frozenset(keep)

        # Share physical records but give the controller fresh mappings that hide the requested groups.
        view = copy.copy(self)
        view.leaves = {p: v for p, v in self.leaves.items() if p in keep or not p.startswith(prefixes)}
        view.settings = {p: v for p, v in self.settings.items() if p in keep or not p.startswith(prefixes)}
        view.open_values = {p: v for p, v in self.open_values.items() if p in keep or not p.startswith(prefixes)}
        # Filter the evidence and override history by the same rule as the values.
        view.setting_leaves = {p: v for p, v in self.setting_leaves.items() if p in keep or not p.startswith(prefixes)}
        view.overrides_applied = {p: v for p, v in self.overrides_applied.items() if p in keep or not p.startswith(prefixes)}
        return view

    # Identify the device and its size in interactive output.
    def __repr__(
        self: Config,  # self = device (mixed units) - resolved physical leaves, settings, source records and world declarations - type Config
    ) -> (
        str  # return = description (1) - short device name and sizes of its physical and uncertainty registries - type str scalar
    ):
        return f"Config({self.name!r}, {len(self.leaves)} leaves, {len(self.uncertainty)} uncertainty entries)"
