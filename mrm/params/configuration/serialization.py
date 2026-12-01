# Build the plain data saved with a run so each physical input can be traced to its source.
from __future__ import annotations

from typing import Any
import numpy as np

from mrm.params.configuration.entries import Leaf, UncertaintyEntry


# Put a device property back under its original YAML headings.
def _packing_insert_device_field(
    tree: dict,  # tree = document (mixed units) - nested mapping under construction - type dict
    path: str,  # path = field (1) - dotted device key in the input schema - type str scalar
    value: Any,  # value = input (field units) - serialized setting or physical value with evidence - type Any
) -> (
    None  # return = None - insert the value at its nested location in the supplied document - type None
):
    parts = path.split(".")
    parent = tree
    # Each prefix is a group. Sibling fields share that group in the saved YAML document.
    for group in parts[:-1]:
        parent = parent.setdefault(group, {})
    parent[parts[-1]] = value


# Convert device values to the scalar, sequence and mapping types used in YAML and JSON.
def _packing_device_value(
    value: Any,  # value = input (field units) - device value in its original units or a group of such values - type Any
) -> (
    Any  # return = input (field units) - value encoded with native Python scalars and containers - type Any
):
    # Numerical arrays retain their ordered coordinates in the saved sequence.
    if isinstance(value, np.ndarray):
        return value.tolist()
    # A NumPy scalar represents one native numeric value.
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    # YAML uses the same sequence representation for a list or an immutable tuple.
    if isinstance(value, (tuple, list)):
        return [_packing_device_value(item) for item in value]
    # Named uncertainty weights can use numeric YAML keys. A string key makes their sort order well-defined.
    if isinstance(value, dict):
        return {str(key): _packing_device_value(item) for key, item in value.items()}
    return value


# Preserve both the distribution and the set of outcomes that the experiment actually permits.
def _packing_uncertainty_record(
    entry: UncertaintyEntry,  # entry = uncertainty (mixed units) - distribution, pin and permitted choices for this input - type UncertaintyEntry
) -> (
    dict  # return = distribution (mixed units) - serializable specification of the draws available to each world - type dict
):
    record = _packing_device_value(entry.fields)
    # A pin replaces the draw with a single value or choice.
    if entry.pinned is not None:
        record["pinned"] = entry.pinned
    # Restricting to two of three choices can change a distribution without pinning it to a single choice.
    if entry.restrict is not None:
        record["restrict"] = list(entry.restrict)
    return record


# Record the active input, its evidence and all alternatives that later world draws can select.
def _packing_physical_leaf(
    leaf: Leaf,  # leaf = input (field units) - selected device property with source, range and candidate alternatives - type Leaf
) -> (
    dict  # return = record (field units) - physical input saved with the experiment and included in its fingerprint - type dict
):
    record = {"value": _packing_device_value(leaf.value), "provenance": leaf.provenance}
    # Attach the dimensional range and available citations to the specific physical value they describe.
    for field in ("generation", "source", "range", "note", "textbook", "disagrees", "targets"):
        value = getattr(leaf, field)
        # A missing field conveys no evidence in the resolved document.
        if value is not None:
            record[field] = _packing_device_value(value)
    # A pinned choice explains why the active input can differ from the parent preset.
    if leaf.selected_alt:
        record["selected_alt"] = leaf.selected_alt
    # A solver-backed input must identify the file, quantity and exact bytes used by the run.
    if leaf.artefact:
        record["artefact"] = {key: leaf.artefact[key] for key in ("file", "key", "sha256") if key in leaf.artefact}
    # A different alternative can change the physical inputs of a later Monte Carlo world.
    if leaf.alternatives:
        alternatives = {}
        # Sorting names keeps serialization reproducible across equivalent device documents.
        for name, choice in sorted(leaf.alternatives.items()):
            item = {key: _packing_device_value(choice[key]) for key in ("value", "from", "at", "provenance", "generation", "source")
                    if choice.get(key) is not None}
            source = choice.get("artefact") or choice.get("_resolved_artefact")
            # When this alternative has been resolved, preserve its evidence beside its value.
            if source:
                item["artefact"] = {key: source[key] for key in ("file", "key", "sha256") if key in source}
            alternatives[name] = item
        record["alternatives"] = alternatives
    return record
