# Solve redundant physical inputs using the evidence selected for each simulated device.
from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from mrm.params import relations


# Keep the leading world axis when taking a single device out of a relation input.
def _packing_world_value(
    value: Any,  # value = input (SI units of its path) - a shared scalar or an array whose first axis identifies the device - type Any
    world: int,  # world = index (1) - position of the selected device in the batch - type int scalar
) -> (
    Any  # return = input (SI units of its path) - shared value or one row in the shape expected by the solver - type Any
):
    # Scalars include shared global parameters. Every array with an axis here comes from device realization.
    if np.ndim(value) == 0:
        return value
    # Keep the world axis so ring and line coordinates retain their original positions.
    return value[world:world + 1]


# Restore the batch axis after different devices have solved the same physical quantity independently.
def _packing_relation_values(
    rows: list[Any],  # rows = values (SI units of one quantity) - one physical solver result per world in run order - type list[Any]
) -> (
    Any  # return = values (SI units of one quantity) - a common scalar or an array indexed by world - type Any
):
    # Global parameters remain scalars when every solve returned the same scalar.
    if np.ndim(rows[0]) == 0 and all(np.array_equal(row, rows[0]) for row in rows):
        return rows[0]
    # A given die-wide value can be replaced by a ring-resolved calculation in another world.
    # Broadcast those trailing coordinates before joining the one-world rows on their leading axis.
    arrays = np.broadcast_arrays(*(np.atleast_2d(row) for row in rows))
    return np.concatenate(arrays, axis=0)


# Reconcile redundant device measurements separately whenever their evidence differs between worlds.
def solver_world_relations(
    ctx: relations.RelationContext,  # ctx = system (mixed SI units) - batch inputs, geometry anchors and accepted tolerances - type RelationContext
    labels: dict[str, np.ndarray],  # labels = evidence (1) - source categories by physical path - type dict[str, ndarray], shape (world_count,) per path
) -> (
    list[relations.RelationContext]  # return = solutions (mixed SI units) - individual records when worlds need different evidence, otherwise empty - type list[RelationContext]
):
    # Only a tolerance on a redundant equation permits the solver to replace the weakest input.
    members = {path for relation in relations.RELATIONS if relation.name in ctx.tolerance for path in relation.members}
    world_count = next((evidence.size for path, evidence in labels.items()
                        if path in members and np.any(evidence != evidence[0])), 0)
    # With the same evidence, the vectorized solver makes the same choice for the entire batch.
    if not world_count:
        # Each equation sees one evidence ranking for all its device rows.
        relations.solver_device_relations(ctx)
        # The batch context already contains the complete derivation and its diagnostics.
        return []
    solutions = []
    # Every device needs its own measured inputs, geometry anchors and latency scale when the redundancy is resolved.
    for world in range(world_count):
        values = {path: _packing_world_value(value, world) for path, value in ctx.vals.items()}
        evidence = dict(ctx.prov)
        evidence.update({path: str(categories[world]) for path, categories in labels.items()})
        anchor = ctx.coupling_anchor
        # The geometry study supplies one anchor per world and ring only when known mask geometry is held fixed.
        if anchor is not None:
            anchor = {path: _packing_world_value(value, world) for path, value in anchor.items()}
        one = replace(ctx, vals=values, prov=evidence, given=set(ctx.given), notes={}, derivations=dict(ctx.derivations),
                      latency_scale=_packing_world_value(ctx.latency_scale, world), coupling_anchor=anchor,
                      radius_hold=_packing_world_value(ctx.radius_hold, world), order_hold=_packing_world_value(ctx.order_hold, world))
        # Resolve radius, linewidth and thermal relations with the source labels belonging to this device.
        solutions.append(relations.solver_device_relations(one))
    # Restore the original world order. Physical quantities can be given in one device and derived in another.
    for path in solutions[0].vals:
        ctx.vals[path] = _packing_relation_values([one.vals[path] for one in solutions])
    ctx.given.update(solutions[0].given)
    # The batch-wide explanation includes only equations that hold for every member with identical inputs and notes.
    ctx.derivations = {path: record for path, record in solutions[0].derivations.items()
                       if all(one.derivations.get(path) == record for one in solutions)}
    # Retain common conclusions here. The caller saves the actual decision for every world separately.
    ctx.notes = {name: note for name, note in solutions[0].notes.items() if all(one.notes.get(name) == note for one in solutions)}
    return solutions
