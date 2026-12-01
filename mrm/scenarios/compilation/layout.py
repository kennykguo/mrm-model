# Connect component selections to the physical rings, laser lines and heater sites in one bank.
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from operator import attrgetter

import numpy as np

from ..components import Component
from ..definition import Scenario
from ..signals import SIGNALS, ScenarioError


SignalLayout = dict[str, tuple[int, int]]


# One contiguous range of elements in a compiled component. Positions refer to the author's original table order.
@dataclass(frozen=True)
class ComponentRun:
    component: Component
    first: int
    stop: int
    positions: list[int]
    selection_count: int


# Assign one flat output range to each physical quantity, preserving the kernel signal order.
def assembly_signal_layout(
    widths: Mapping[str, int],  # widths = widths (elements) - counts for die, ring, laser-line and local-heater signals - type Mapping[str, int]
) -> (
    SignalLayout  # return = layout (elements) - first output column and count for every named physical signal - type SignalLayout
):
    layout = {}
    offset = 0
    # The signal catalogue has a fixed order. Each signal takes as many consecutive output columns as its physical level requires.
    for signal in SIGNALS:
        width = widths[signal.level]
        layout[signal.name] = (offset, width)
        offset += width
    return layout


# Start from the scenario's defaults for each quantity, filling in unspecified values from the signal catalogue.
def packing_signal_defaults(
    scenario: Scenario,  # scenario = scenario (mixed units) - experiment disturbance definitions, physical defaults and compression factor - type Scenario
    layout: SignalLayout,  # layout = layout (elements) - starting column and width of each named signal in the output vector - type SignalLayout
) -> (
    np.ndarray  # return = defaults (signal units) - baseline vector of shape (elements,) where elements counts all output columns - type np.ndarray
):
    # Summing the group widths gives the total number of scalar inputs to the bank.
    defaults = np.zeros(sum(width for _, width in layout.values()))
    # Fill each group using the same fixed physical ordering as the kernel reads.
    for signal in SIGNALS:
        offset, width = layout[signal.name]
        value = np.asarray(scenario.defaults.get(signal.name, signal.default), dtype=np.float64)
        # A single setting broadcasts across the group. A vector must contain one value for every physical element.
        if value.ndim and value.shape != (width,):
            # Reject a short vector before it can shift one ring's default onto another ring.
            raise ScenarioError(f"default of {signal.name} must be a scalar or ({width},), got shape {value.shape}")
        # The signal's width limits the write to its own group of physical elements.
        defaults[offset:offset + width] = value
    return defaults


# Group adjacent device indices without changing which sample table belongs to each addressed element.
def _packing_contiguous_runs(
    component: Component,  # component = waveform (signal units) - shape, physical signal, samples and timing of this disturbance - type Component
    indices: Sequence[int],  # indices = indices (1) - original order of the device indices named by this component - type Sequence[int]
) -> (
    list[ComponentRun]  # return = runs (elements) - sorted index ranges with their original table positions - type list[ComponentRun]
):
    runs = []
    first_position = 0
    positions = sorted(range(len(indices)), key=indices.__getitem__)
    # Walk the device indices in sorted order while retaining their original table-row positions.
    for position, table_row in enumerate(positions):
        index = indices[table_row]
        # Equal neighbors in the sorted list would make one waveform address the same element twice.
        if position and index == indices[positions[position - 1]]:
            # Applying a duplicate would double an additive drive or duplicate an absolute command.
            raise ScenarioError(f"element {index} listed twice")
        # A gap in the physical indices ends the current range. The last selected index also closes a range.
        if position + 1 == len(positions) or indices[positions[position + 1]] != index + 1:
            # Include the current index and preserve the corresponding positions from the author's original table.
            selected = positions[first_position:position + 1]
            runs.append(ComponentRun(component, indices[selected[0]], index + 1, selected, len(indices)))
            first_position = position + 1
    return runs


# Give each component its requested addresses and make all rows for one signal adjacent.
def assembly_component_runs(
    scenario: Scenario,  # scenario = scenario (mixed units) - experiment disturbance definitions, physical defaults and compression factor - type Scenario
    layout: SignalLayout,  # layout = layout (elements) - starting column and width of each named signal in the output vector - type SignalLayout
    sites: Sequence[str],  # sites = sites (1) - ordered names of heat-source columns in the thermal model - type Sequence[str]
) -> (
    list[ComponentRun]  # return = runs (elements) - addresses and table rows for every active disturbance, grouped by signal - type list[ComponentRun]
):
    runs = []
    random_slots = {}
    # A scenario can contain ordinary disturbances as well as calibrated heat-source waveforms.
    for component in scenario.helper_all_disturbances:
        _, width = layout[component.signal]
        # A site name addresses the thermal plant's named heat-source columns.
        if component.site is not None:
            # The engine can apply heat only at one of the sites present in its layout.
            if component.site not in sites:
                # An absent site has no thermal input column.
                raise ScenarioError(f"aggressor site {component.site!r} is not among the engine's aggressor sites {list(sites)}")
            indices = [sites.index(component.site)]
        # Without an explicit element selection the waveform addresses the complete signal.
        elif component.elements is None:
            indices = range(width)
        else:
            # A supplied index list preserves the correspondence with the waveform's per-element samples.
            indices = component.elements
        # A selection containing no elements changes no physical input.
        if not indices:
            # Omit the empty range so it consumes neither a kernel row nor a random draw.
            continue
        bad = [index for index in indices if not 0 <= index < width]
        # Negative indices and indices beyond the group width have no corresponding element in this layout.
        if bad:
            # Report the offending selection alongside the valid physical range.
            raise ScenarioError(f"{component.label or component.kind} on {component.signal}: elements {bad} out of range 0..{width - 1}")
        # Stochastic components must have distinct draw identities on the same physical signal.
        if component.helper_uses_random_draws:
            slot = (component.signal, component.stream, component.helper_draw_slot)
            # The combination of signal, stream and slot fixes the random sequence.
            if slot in random_slots:
                # Reusing it would give identical draws to what the author declared as two disturbances.
                raise ScenarioError(f"components {random_slots[slot]!r} and {component.label or component.kind!r} on "
                                    f"{component.signal} share stream {slot[1]} and slot {slot[2]} (identical draws): "
                                    "give them different labels or links")
            random_slots[slot] = component.label or component.kind
        # Split selected addresses only where a gap would otherwise drive an unrequested device.
        runs.extend(_packing_contiguous_runs(component, indices))
    # Grouping by signal lets the kernel traverse one contiguous block of waveform rows.
    runs.sort(key=attrgetter("component.helper_signal_spec.id"))
    return runs


# Set the additive baseline to zero for an absolute command, and check that each other drive has a finite baseline.
def assembly_absolute_defaults(
    runs: Sequence[ComponentRun],  # runs = runs (1) - component records with contiguous physical addresses sorted by signal - type Sequence[ComponentRun]
    layout: SignalLayout,  # layout = layout (elements) - starting column and width of each named signal in the output vector - type SignalLayout
    defaults: np.ndarray,  # defaults = baseline (signal units) - writable shape (elements,) where elements counts all physical signal output columns - type np.ndarray
) -> (
    None  # return = None - update the writable baseline for the elements that receive absolute commands - type None
):
    owners = {}
    # Establish every absolute owner before checking the baseline of additive disturbances.
    for run in runs:
        component = run.component
        # An absolute command replaces the signal's stored default on its addressed elements.
        if component.absolute:
            offset, _ = layout[component.signal]
            # Ownership can differ from one ring to the next.
            for index in range(run.first, run.stop):
                key = (component.signal, index)
                # Two absolute commands would both enter the additive kernel sum for this one element.
                if key in owners:
                    # Even two references to the same 1.5 V waveform would incorrectly produce 3 V.
                    raise ScenarioError(f"{component.signal}[{index}] is set absolutely by both {owners[key]!r} and "
                                        f"{component.label or component.kind!r}; one absolute definition per element")
                owners[key] = component.label or component.kind
                # With one absolute owner, a zero baseline makes its command enter the sum exactly once.
                defaults[offset + index] = 0.0
    # After absolute owners have supplied their baselines, check every additional contribution.
    for run in runs:
        component = run.component
        # An additive drive needs a defined starting value on each addressed element.
        if not component.absolute:
            offset, _ = layout[component.signal]
            # Locate unset baselines and convert their local indices to the actual physical indices for the diagnostic.
            missing = np.flatnonzero(np.isnan(defaults[offset + run.first:offset + run.stop])) + run.first
            # NaN on an addressed element means the actuator has no baseline command.
            if missing.size:
                # Adding a finite offset to an unset baseline would leave the physical command undefined.
                raise ScenarioError(f"{component.label or component.kind} adds to {component.signal}{missing.tolist()}, "
                                    "whose default is NaN (not driven); make it absolute or set the signal default "
                                    "(e.g. scenario.bias_v)")


# Share a single table row until at least one waveform has a distinct value for each world.
def helper_world_rows(
    runs: Sequence[ComponentRun],  # runs = runs (1) - component records with contiguous physical addresses sorted by signal - type Sequence[ComponentRun]
    batch: int,  # batch = worlds (1) - number of independently simulated physical banks - type int scalar
) -> (
    int  # return = rows (worlds) - number of distinct waveform data rows that must be stored - type int scalar
):
    rows = 1
    # Each component's amplitude, offset and optional table contribute to its number of distinct world rows.
    for run in runs:
        count = run.component.helper_world_count()
        # Inputs must either be common to all devices or supply one complete value for each world.
        if count not in (1, batch):
            # A partially populated world axis cannot be assigned unambiguously to the batch.
            raise ScenarioError(f"per-world arrays have {count} rows but the batch is {batch}")
        rows = max(rows, count)
    return rows
