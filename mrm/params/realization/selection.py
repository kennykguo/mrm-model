# Take one device from a batch while preserving its physical data, evidence and common bank layout.
from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass, replace
from typing import Any

import numpy as np

from mrm.params.realization.properties import PlantParams, ThermalInputs, _packing_readonly_array


@dataclass(frozen=True)
class WorldSelection:
    index: int
    count: int

    # Batched arrays keep a leading singleton world axis for use in the same plant equations.
    def packing_world_row(
        self: WorldSelection,  # self = slice (1) - selected world index and original number of devices - type WorldSelection
        value: Any,  # value = field (SI units) - component datum whose first axis may index simulated devices - type Any
        minimum_axes: int = 2,  # minimum_axes = rank (1) - fewest axes that identify a batched field in this component - type int scalar
    ) -> (
        Any  # return = field (SI units) - selected array with its world axis retained or its shared value - type Any
    ):
        # The leading dimension identifies worlds only for fields declared with a world axis.
        if isinstance(value, np.ndarray) and value.ndim >= minimum_axes and value.shape[0] == self.count:
            return _packing_readonly_array(value[self.index:self.index + 1].copy())
        # Layout indices and scalar settings are common to the bank.
        return value

    # Slice the numeric fields of a physical component, including its nested thermal data.
    def assembly_component(
        self: WorldSelection,  # self = slice (1) - selected world index and original number of devices - type WorldSelection
        group: Any,  # group = component (mixed units) - device record or output of a custom thermal assembly - type Any
        nested: bool = False,  # nested = nested flag (1) - whether this is a component inside the thermal record - type bool scalar
    ) -> (
        Any  # return = component (mixed units) - a device record with only the selected world’s fields - type Any
    ):
        # A custom thermal hook may return a plain opaque object that has no device fields to slice.
        if isinstance(group, type) or not is_dataclass(group):
            return group
        selected = {}
        # Rebuild the same component type so the plant can use its usual API.
        for member in fields(group):
            value = getattr(group, member.name)
            # The thermal system and its assembly inputs have their own arrays inside the thermal record.
            if is_dataclass(value) and not isinstance(value, type):
                selected[member.name] = self.assembly_component(value, nested=True)
            # A nested thermal record can carry one floating-point transport delay per device.
            elif nested and isinstance(value, np.ndarray) and value.ndim == 1 and value.dtype.kind == "f":
                selected[member.name] = self.packing_world_row(value, 1)
            else:
                # Integer vectors identify thermal paths shared by the entire bank.
                selected[member.name] = self.packing_world_row(value)
        # The thermal inputs also keep named dictionaries of gains, times and uncertainty multipliers.
        if isinstance(group, ThermalInputs):
            selected["scales"] = {k: self.packing_world_row(np.asarray(v), 1) for k, v in group.scales.items()}
            selected["interim"] = {k: self.packing_world_row(np.asarray(v)) for k, v in group.interim.items()}
            # Each world can resolve a different thermal scaling hypothesis.
            if len(group.scaling_hypothesis) == self.count:
                selected["scaling_hypothesis"] = (group.scaling_hypothesis[self.index],)
        return replace(group, **selected)

    # Preserve batch diagnostics and extract the evidence and fabrication draws available for this world.
    def helper_world_diagnostics(
        self: WorldSelection,  # self = slice (1) - selected world index and original number of devices - type WorldSelection
        source: dict,  # source = diagnostics (mixed units) - original batch checks and fabrication draws - type dict
    ) -> (
        dict  # return = diagnostics (mixed units) - selected device evidence alongside shared batch summaries - type dict
    ):
        selected = dict(source)
        # A world-specific physical constraint can select a different input for the same relation.
        if "relation_notes_by_world" in selected:
            selected["relation_notes"] = selected.pop("relation_notes_by_world")[self.index]
        # Older extraction results can carry one absolute heat-gain correction for each world.
        if "rom_dc_scale" in selected:
            selected["rom_dc_scale"] = self.packing_world_row(np.asarray(selected["rom_dc_scale"]), 1)
        # Each geometry tolerance has a separate bank of per-ring draws.
        if "geometry_draws_nm" in selected:
            selected["geometry_draws_nm"] = {k: self.packing_world_row(v) for k, v in selected["geometry_draws_nm"].items()}
        # Geometry-induced resonance shifts are stored alongside the original width and gap errors.
        if "geometry_dlambda_res_nm" in selected:
            selected["geometry_dlambda_res_nm"] = self.packing_world_row(np.asarray(selected["geometry_dlambda_res_nm"]))
        return selected

    # Combine sliced components with shared layout and the equation record of this particular device.
    def assembly_device(
        self: WorldSelection,  # self = slice (1) - selected world index and original number of devices - type WorldSelection
        source: PlantParams,  # source = batch (SI units) - complete banks, draw records and shared layout - type PlantParams
    ) -> (
        PlantParams  # return = device (SI units) - one complete ring bank and evidence for its inputs - type PlantParams
    ):
        groups = {}
        # Only physical components carry arrays to reshape for this device.
        for member in fields(source):
            value = getattr(source, member.name)
            # Every world shares the same ring positions, even when the ring count happens to equal the batch size.
            if member.name == "layout":
                continue
            # Named parameter records keep their field order and physical meaning.
            if is_dataclass(value) and not isinstance(value, type):
                groups[member.name] = self.assembly_component(value)
        # The batch flag means any ring splits. A selected bank reports only its own resonances.
        groups["flags"] = replace(source.flags, backscatter=int(np.any(groups["optics"].backscatter_splitting_hz)))
        thermal = groups["thermal"]
        system = thermal.system
        # Thermal metadata summarizes every hypothesis in the original batch.
        if thermal.inputs and thermal.inputs.scaling_hypothesis and hasattr(system, "meta") and is_dataclass(system):
            meta = dict(system.meta)
            # Replace that summary with the hypothesis responsible for this world’s thermal time constants.
            if "scaling_hypothesis" in meta:
                meta["scaling_hypothesis"] = list(thermal.inputs.scaling_hypothesis)
                groups["thermal"] = replace(thermal, system=replace(system, meta=meta))
        # Other devices can resolve a relation from different evidence, so use this world’s record when available.
        return replace(
            source, **groups, batch=1,
            world={k: self.packing_world_row(v, 1) for k, v in source.world.items()},
            seeds={k: self.packing_world_row(v, 1) for k, v in source.seeds.items()},
            values={k: self.packing_world_row(v) for k, v in source.values.items()},
            derivations=source.derivations_by_world[self.index] if source.derivations_by_world else source.derivations,
            derivations_by_world=(), diagnostics=self.helper_world_diagnostics(source.diagnostics),
        )
