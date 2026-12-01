# solve the algebraic relations that keep the ring parameters consistent.
# `solver_device_relations` updates a `RelationContext` in dependency order.
# `validation_relation_residuals` checks the resulting equations over the batch.
# all values are SI, even when their config path ends in nm, um, or mW.
# arrays broadcast over worlds and rings.
# the relation groups connect geometry and free spectral range, temperature and resonance, heater power and tuning, optical loss and Q, then I/O latency.
# an anchor is an input value.
# a free member is an absent value or one marked for derivation.
# each solver needs enough anchors to compute its free members.
# too few inputs raise `UnderdeterminedError`.
# conflicting inputs raise `OverdeterminedError`.
# an explicit relative tolerance permits recomputing the member with the weakest provenance.
# without a stated tolerance, fully specified inputs must agree within 1e-9.
# `realize` separately requires final closure residuals at or below 1e-12.
from __future__ import annotations

from mrm.params.device_relations.latency import (
    RELATIONS,
)
from mrm.params.device_relations.quantities import (
    _TWO_PI,
    LATENCY_OWNERS,
    LOSS_COMPONENTS,
    P_A_FCA,
    P_A_OTH,
    P_A_RAD,
    P_A_SCA,
    P_ALPHA_L,
    P_ALPHA_L_SLOPE,
    P_BETA,
    P_DNDT,
    P_EFF,
    P_ETA,
    P_FSR_NM,
    P_FSR_THZ,
    P_NEFF,
    P_NG,
    P_OFFSET,
    P_OFFSET_T,
    P_ORDER,
    P_PFSR,
    P_PFSR_LAM,
    P_PFSR_T,
    P_QD,
    P_QI,
    P_QL,
    P_QT,
    P_RADIUS,
    P_S0,
    P_T0,
    P_TLOCK,
    P_XD,
    P_Z,
    Derivation,
    OverdeterminedError,
    Relation,
    RelationContext,
    UnderdeterminedError,
)
from mrm.params.device_relations.temperature import (
    P_FSR_SPAN,
    integral_s,
    solve_t_for_shift,
)

__all__ = [
    'Derivation',
    'LATENCY_OWNERS',
    'LOSS_COMPONENTS',
    'OverdeterminedError',
    'P_ALPHA_L',
    'P_ALPHA_L_SLOPE',
    'P_A_FCA',
    'P_A_OTH',
    'P_A_RAD',
    'P_A_SCA',
    'P_BETA',
    'P_DNDT',
    'P_EFF',
    'P_ETA',
    'P_FSR_NM',
    'P_FSR_SPAN',
    'P_FSR_THZ',
    'P_NEFF',
    'P_NG',
    'P_OFFSET',
    'P_OFFSET_T',
    'P_ORDER',
    'P_PFSR',
    'P_PFSR_LAM',
    'P_PFSR_T',
    'P_QD',
    'P_QI',
    'P_QL',
    'P_QT',
    'P_RADIUS',
    'P_S0',
    'P_T0',
    'P_TLOCK',
    'P_XD',
    'P_Z',
    'RELATIONS',
    'RELATION_NAMES',
    'Relation',
    'RelationContext',
    'UnderdeterminedError',
    '_TWO_PI',
    'integral_s',
    'validation_relation_residuals',
    'solver_device_relations',
    'solve_t_for_shift',
]


RELATION_NAMES = [r.name for r in RELATIONS]


# run every relation in dependency order on the context (in place) and return it.
def solver_device_relations(
    ctx: RelationContext,  # ctx = context (mixed SI units) - supplied anchors, value arrays and evidence for this batch - type RelationContext
) -> (
    RelationContext  # return = solved (mixed SI units) - same context holding consistent values and their derivations - type RelationContext
):
    # Geometry supplies the free spectral range needed by the later tuning and heater equations.
    for relation in RELATIONS:
        relation.solver(ctx)
    return ctx


# return each relation's largest relative residual after solving.
# `realize` requires residuals at or below 1e-12.
# a missing required value produces NaN so that the closure check rejects the incomplete result.
def validation_relation_residuals(
    vals: dict,  # vals = values (mixed SI units) - realized quantities indexed by full preset or derived path - type dict
) -> (
    dict[str, float]  # return = residuals (1) - maximum relative error per relation, NaN for a missing required value - type dict
):
    out = {}
    # A different relation can fail in each world, so save a separate worst-case error for each equation.
    for relation in RELATIONS:
        # The residual uses the solved values and the equation of this relation.
        try:
            out[relation.name] = float(relation.residual(vals))
        except KeyError:
            # optional members are handled inside each residual.
            # a missing required member must fail the closure check.
            out[relation.name] = float("nan")
    return out
