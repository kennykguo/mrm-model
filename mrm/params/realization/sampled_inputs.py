# Resolve the physical inputs of each world before drawing local manufacturing errors.
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from mrm.params import schema
from mrm.params.config import Config, UncertaintyEntry
from mrm.params.configuration.choices import _assembly_hypothesis_choices, packing_hypothesis_input
from mrm.params.realization.distributions import helper_uncertainty_quantile
from mrm.params.realization.properties import RealizeError
from mrm.params.realization.world_design import assembly_latin_hypercube_columns
from mrm.params.realization.world_draws import (
    _helper_broadcast_device_input,
    _helper_nominal_draw,
    _helper_uncertainty_uniforms,
)


@dataclass
class SampledInputs:
    # Numbers remain in preset units until the relation solver receives them.
    values: dict[str, np.ndarray] = field(default_factory=dict)
    tables: dict[str, list] = field(default_factory=dict)
    switches: dict[str, np.ndarray] = field(default_factory=dict)
    # An alternative can carry different evidence for the same quantity in different worlds.
    provenance: dict[str, str] = field(default_factory=dict)
    world_evidence: dict[str, np.ndarray] = field(default_factory=dict)
    # Numeric entries record values. Hypotheses record indices into their named choices.
    world: dict[str, np.ndarray] = field(default_factory=dict)
    world_choices: dict[str, tuple] = field(default_factory=dict)


# Start every world at the nominal preset, retaining the evidence used to resolve dependent inputs.
def _assembly_nominal_inputs(
    cfg: Config,  # cfg = device (declared units) - validated device with its independently supplied values - type Config
    count: int,  # count = worlds (1) - number of devices in this batch - type int scalar
) -> (
    SampledInputs  # return = inputs (declared units) - mutable device inputs before drawing any unknowns - type SampledInputs
):
    samples = SampledInputs(provenance={path: leaf.provenance for path, leaf in cfg.leaves.items()})
    # The schema distinguishes die-wide values, per-ring inputs and per-line inputs.
    for path, leaf in cfg.leaves.items():
        key = schema.SCHEMA.get(path)
        # Derived quantities acquire a value only after their independent inputs have been sampled.
        if key is None or leaf.helper_needs_relation:
            continue
        # Give each world writable numbers in the shape required by this physical quantity.
        if key.type == "float" and key.level in ("die", "ring", "line"):
            samples.values[path] = _helper_broadcast_device_input(
                leaf.value, key.level, count, cfg.helper_ring_count, cfg.helper_line_count, path)
        # Each world may select its own set of geometry sensitivities from a solver study.
        elif key.type == "table" and path.startswith("ring.geometry.jacobian"):
            # The nominal tables can share an object because a hypothesis replaces the reference for each affected world.
            samples.tables[path] = [leaf.value] * count
    # Quantities such as the physical heater drive mode use a compact integer code per die.
    for key in schema.SCHEMA.values():
        # Global settings are shared by the run and have no world-specific code.
        if key.per_world:
            samples.switches[key.path] = np.full(
                (count, 1), schema.helper_enum_code(key.path, cfg.helper_device_value(key.path)), dtype=np.int64)
    return samples


# Choose one of the allowed physical hypotheses for every world, using its assigned probability rank when sampled.
def _helper_hypothesis_indices(
    entry: UncertaintyEntry,  # entry = hypothesis (1) - allowed labels, nominal label, optional pin and weights - type UncertaintyEntry
    choices: list[str],  # choices = labels (1) - ordered hypothesis names used to decode the saved integer indices - type list[str]
    mode: str,  # mode = design (1) - nominal, independent sampling or Latin hypercube sampling - type str scalar
    seeds: np.ndarray,  # seeds = seeds (1) - one uncertainty seed per world, shape equal to world count - type np.ndarray
    ranks: dict[str, np.ndarray],  # ranks = probabilities (1) - Latin hypercube ranks by entry, shape equal to world count - type dict[str, np.ndarray]
) -> (
    np.ndarray  # return = indices (1) - chosen member of the hypothesis for each device, shape equal to world count - type np.ndarray
):
    allowed = entry.restrict or choices
    # A pinned alternative describes all worlds even when other quantities are sampled.
    if entry.pinned is not None:
        return np.full(len(seeds), choices.index(str(entry.pinned)), dtype=np.int64)
    # A nominal device uses its advertised choice when the experiment permits it.
    if mode == "nominal":
        nominal = str(entry.fields.get("nominal"))
        # A restriction excluding that label makes the first permitted label the nominal choice.
        choice = nominal if nominal in allowed else allowed[0]
        # One repeated index keeps the hypothesis nominal across the whole batch.
        return np.full(len(seeds), choices.index(choice), dtype=np.int64)
    # YAML can encode numeric-looking label names as numbers in the weights mapping.
    weights_by_choice = {str(label): weight for label, weight in (entry.fields.get("weights") or {}).items()}
    # Excluded choices receive zero mass. An allowed label without a weight receives unit weight.
    weights = np.array([float(weights_by_choice.get(label, 1.0)) if label in allowed else 0.0 for label in choices])
    # A distribution needs at least one reachable choice with positive weight.
    if weights.sum() <= 0:
        raise RealizeError(f"uncertainty.{entry.name}: weights sum to zero")
    # The cumulative probability partitions the unit interval in the same order as the saved labels.
    cdf = np.cumsum(weights / weights.sum())
    u = _helper_uncertainty_uniforms(entry.name, mode, seeds, ranks)
    # Right search skips zero-probability labels, and the last index absorbs rounding at the upper endpoint.
    return np.minimum(np.searchsorted(cdf, u, side="right"), len(choices) - 1).astype(np.int64)


# Install the physical values and evidence selected by one joint hypothesis.
def _assembly_hypothesis_inputs(
    cfg: Config,  # cfg = device (declared units) - device with its alternative physical inputs - type Config
    samples: SampledInputs,  # samples = inputs (declared units) - per-world independent values, switches, tables and evidence - type SampledInputs
    entry: UncertaintyEntry,  # entry = hypothesis (1) - joint assignment of one or more device inputs - type UncertaintyEntry
    assignments: dict[str, dict[str, Any]],  # assignments = alternatives (declared units) - affected fields for each hypothesis label - type dict
    indices: np.ndarray,  # indices = choices (1) - one selected alternative per world, shape equal to world count - type np.ndarray
) -> (
    None  # return = None - apply the chosen values and record their evidence and labels in the sample - type None
):
    choices = tuple(assignments)
    samples.world[entry.name] = indices
    samples.world_choices[entry.name] = choices
    overridden = set(entry.fields.get("_override_paths", []))
    # Worlds sharing a label acquire the same set of physical assumptions.
    for number, choice in enumerate(choices):
        mask = indices == number
        # An unused alternative contributes neither a value nor evidence to these devices.
        if not mask.any():
            continue
        # A joint hypothesis can select several properties of one physical device together.
        for path, assignment in assignments[choice].items():
            # Explicit setup overrides own their inputs even when this alternative also names them.
            if path in overridden:
                continue
            key = schema.SCHEMA[path]
            # Categorical device settings store their schema code separately from numerical quantities.
            if not key.physical:
                samples.switches[path][mask, 0] = schema.helper_enum_code(path, assignment)
                # The enum code fully represents this physical setting.
                continue
            # A named choice refers to a record on the leaf. An inline value inherits the hypothesis evidence.
            if isinstance(assignment, str):
                alternative = cfg.packing_input_alternative(path, assignment)
            else:
                # An inline record supplies both the physical value and the evidence supporting it.
                alternative = packing_hypothesis_input(assignment, entry)
            selected = alternative["value"]
            # Tables remain complete solver records until the geometry variation uses them.
            if key.type == "table":
                # Start unselected worlds at the original table and replace just the chosen rows.
                rows = samples.tables.setdefault(path, [cfg.helper_device_value(path)] * len(indices))
                # Only the worlds assigned this label receive its table.
                for world in np.flatnonzero(mask):
                    rows[world] = selected
                # Solver records have no numeric ring array to update.
                continue
            # A relation supplies its own output. Only an independent numeric input can be assigned here.
            if path not in samples.values:
                raise RealizeError(f"uncertainty.{entry.name}: {path} is not a realizable numeric leaf")
            # The leading dimension equals the number of worlds receiving this alternative.
            samples.values[path][mask] = _helper_broadcast_device_input(
                selected, key.level, int(mask.sum()), cfg.helper_ring_count, cfg.helper_line_count, path)
            # All other worlds retain the original input's evidence unless their own alternative changes it.
            if path not in samples.world_evidence:
                samples.world_evidence[path] = np.full(len(indices), samples.provenance[path], dtype=object)
            samples.world_evidence[path][mask] = alternative["provenance"]


# Draw a shared numerical uncertainty and apply it to the target property of every ring or line in the same world.
def _assembly_numeric_uncertainty(
    samples: SampledInputs,  # samples = inputs (declared units) - mutable device fields and world record - type SampledInputs
    entry: UncertaintyEntry,  # entry = uncertainty (field units) - numerical law with optional target and pin - type UncertaintyEntry
    mode: str,  # mode = design (1) - nominal, independent sampling or Latin hypercube sampling - type str scalar
    seeds: np.ndarray,  # seeds = seeds (1) - uncertainty seed for each world, shape equal to world count - type np.ndarray
    ranks: dict[str, np.ndarray],  # ranks = probabilities (1) - Latin hypercube ranks by entry, shape equal to world count - type dict[str, np.ndarray]
) -> (
    None  # return = None - record the draw and update the independent target if it has one - type None
):
    target = entry.fields.get("target")
    application = entry.fields.get("mode", "absolute")
    # A setup override already fixes this property independently of its uncertainty entry.
    if entry.pinned == "override":
        return
    # A nominal world or explicitly nominal pin takes the central value or neutral scale/offset.
    if entry.pinned == "nominal" or (entry.pinned is None and mode == "nominal"):
        center = _helper_nominal_draw(entry, application)
        # An absolute law without a nominal value keeps the field supplied by the preset.
        if center is None:
            # Record the first component of an unchanged target. An absent target has no numerical base to report.
            samples.world[entry.name] = samples.values[target][:, 0].copy() if target in samples.values else np.full(len(seeds), np.nan)
            # Retaining the existing base completes this nominal entry.
            return
        x = np.full(len(seeds), center)
    # A numeric pin fixes the uncertainty coordinate in every world.
    elif entry.pinned is not None:
        x = np.full(len(seeds), float(entry.pinned))
    else:
        # A probability rank selects the corresponding quantile of the declared distribution.
        u = _helper_uncertainty_uniforms(entry.name, mode, seeds, ranks)
        x = helper_uncertainty_quantile(entry.fields, entry.fields["kind"], u)
    samples.world[entry.name] = x
    # Untargeted draws such as a thermal scale are consumed directly by their physical subsystem.
    if target is None:
        return
    # A target must already have an independently set numerical value.
    if target not in samples.values:
        raise RealizeError(f"uncertainty.{entry.name}: target {target} is not a realizable numeric leaf")
    # The extra axis applies each world's single design value to all of its elements.
    if application == "absolute":
        samples.values[target][...] = x[:, None]
    # A relative uncertainty preserves the ratios between the elements of a device.
    elif application == "scale":
        samples.values[target] *= x[:, None]
    else:
        # An offset preserves the differences between elements and has the target's declared unit.
        samples.values[target] += x[:, None]


# Apply world uncertainty before explicit sweep inputs so the same setup can support both experiment designs.
def assembly_sampled_inputs(
    cfg: Config,  # cfg = device (declared units) - validated input parameters and uncertainty definitions - type Config
    mode: str,  # mode = design (1) - nominal, independent sampling or Latin hypercube sampling - type str scalar
    seeds: np.ndarray,  # seeds = seeds (1) - uncertainty seed for each simulated device, shape equal to world count - type np.ndarray
    grid: dict | None,  # grid = sweep (declared units) - explicit value per world for each swept input - type dict | None
) -> (
    SampledInputs  # return = devices (declared units) - physical fields, selected hypotheses, recorded draws and evidence - type SampledInputs
):
    count = len(seeds)
    samples = _assembly_nominal_inputs(cfg, count)
    names = sorted(cfg.uncertainty)
    ranks = {}
    # A Latin hypercube spreads a named coordinate across the whole batch using the first uncertainty seed.
    if mode == "lhs" and names:
        ranks = assembly_latin_hypercube_columns(names, count, int(seeds[0]))
    # Independent coordinates are drawn before labels that are determined by another hypothesis.
    for name in names:
        entry = cfg.uncertainty[name]
        # Each hypothesis chooses a named set of physical assignments.
        if entry.fields["kind"] == "hypothesis":
            # A dependent label follows its leader after that leader's choice is known in every world.
            if entry.helper_leader_name is None:
                assignments = _assembly_hypothesis_choices(entry)
                indices = _helper_hypothesis_indices(entry, list(assignments), mode, seeds, ranks)
                _assembly_hypothesis_inputs(cfg, samples, entry, assignments, indices)
        else:
            # Numerical coordinates are independent of categorical labels unless an explicit override owns the target.
            _assembly_numeric_uncertainty(samples, entry, mode, seeds, ranks)
    # Linked labels report a second characteristic of the same device choice.
    for name in names:
        entry = cfg.uncertainty[name]
        leader = entry.helper_leader_name
        # Independent draws have already been recorded.
        if entry.fields["kind"] != "hypothesis" or leader is None:
            continue
        choices = list(_assembly_hypothesis_choices(entry))
        leader_choices = samples.world_choices[leader]
        indices = np.array([choices.index(entry.helper_label_for_choice(leader_choices[i])) for i in samples.world[leader]], dtype=np.int64)
        # A pinned reporting label must agree with the leader in every simulated device.
        if entry.pinned is not None and np.any(indices != choices.index(str(entry.pinned))):
            raise RealizeError(f"uncertainty.{name} is pinned to {entry.pinned!r} but uncertainty.{leader} drew a choice that implies another label")
        samples.world[name] = indices
        samples.world_choices[name] = tuple(choices)
    # A sweep explicitly fixes one native-unit input per device before manufacturing variation is applied.
    for path, column in (grid or {}).items():
        # A sweep cannot overwrite an output calculated by a physical relation.
        if path not in samples.values:
            raise RealizeError(f"grid: {path} is not a realizable numeric leaf")
        values = np.asarray(column, dtype=float).reshape(-1)
        # Exactly one coordinate belongs to each world along this sweep axis.
        if len(values) != count:
            raise RealizeError(f"grid: {path} needs {count} values, got {len(values)}")
        samples.values[path][...] = values[:, None]
        samples.provenance[path] = "override"
        samples.world_evidence.pop(path, None)
    return samples
