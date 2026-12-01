# Translate an ordered list of events into the values applied at the plant clock.
from __future__ import annotations

import math
from collections.abc import Sequence
from mrm.scenarios import generators


# build an absolute piecewise-constant signal from edges and interval states.
# start with states[0].
# each edge switches to the next state.
# duplicate times represent a right-continuous jump.
# all edge times are seconds and must be nonnegative and nondecreasing.
def assembly_event_schedule(
    signal: str,  # signal = signal (1) - physical input to receive this absolute level schedule - type str scalar
    edges_s: Sequence[float],  # edges_s = times (s) - ordered instants at which the signal changes - type Sequence[float]
    states: Sequence[float],  # states = levels (signal units) - initial value followed by one new value per edge - type Sequence[float]
    *,
    label: str,  # label = label (1) - readable component name in the experiment record - type str scalar
    elements: int | Sequence[int] | None = None,  # elements = selection (1) - indices addressed by this component or None for every element - type int | Sequence[int] | None
    stream: str,  # stream = stream (1) - random-stream identifier included in the component record - type str scalar
    provenance: str,  # provenance = evidence (1) - how the scenario author obtained the selected input - type str scalar
    source: str,  # source = source (1) - identifier of the study behind the scheduled values - type str scalar
    note: str,  # note = note (1) - evidence, assumptions or physical circumstances to retain with the disturbance - type str scalar
) -> (
    generators.Component  # return = component (signal units) - right-continuous levels before, between and after the switches - type generators.Component
):
    # The initial value applies before the first edge and every edge installs one additional state.
    if len(states) != len(edges_s) + 1:
        # An unmatched state or edge would leave the physical input undefined on one interval.
        raise generators.ScenarioError("state machine needs len(states) == len(edges) + 1")
    edges = [float(x) for x in edges_s]
    # Events must have a place on the forward-running experiment clock. Equal times can describe successive instantaneous updates.
    if any(not math.isfinite(t) or t < 0 for t in edges) or any(b < a for a, b in zip(edges, edges[1:])):
        # A negative, decreasing or nonfinite time cannot define the next state on that clock.
        raise generators.ScenarioError("state edges must be finite, >= 0 and non-decreasing")
    times_s = [0.0]
    values = [float(states[0])]
    # Insert the levels just before and just after each switch at the same instant.
    for i, edge_s in enumerate(edges):
        times_s += [edge_s, edge_s]
        # The next state is one position after the old state because element zero describes the initial value.
        values += [float(states[i]), float(states[i + 1])]
    # With no switches, two points at the same level give the interpolator a constant signal for all time.
    if len(times_s) == 1:
        times_s, values = [0.0, 1.0], [values[0], values[0]]
    return generators.assembly_linear_table(
        signal,
        times_s,
        values,
        absolute=True,
        elements=elements,
        label=label,
        stream=stream,
        provenance=provenance,
        source=source,
        note=note,
    )
