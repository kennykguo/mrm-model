# Relate controller delays in seconds to integral clock ticks.
from __future__ import annotations

import numpy as np

from mrm.params.device_relations.geometry import (
    _residual_r3_geometry,
    _solve_r3_geometry,
)
from mrm.params.device_relations.linewidth import (
    _residual_r4_q,
    _solve_r4_heat_fraction,
    _solve_r4_loss_budget,
    _solve_r4_q,
)
from mrm.params.device_relations.quantities import (
    LATENCY_OWNERS,
    LOSS_COMPONENTS,
    P_BETA,
    P_DNDT,
    P_EFF,
    P_ETA,
    P_FSR_NM,
    P_FSR_THZ,
    P_NEFF,
    P_NG,
    P_OFFSET,
    P_ORDER,
    P_PFSR,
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
    OverdeterminedError,
    Relation,
    RelationContext,
    UnderdeterminedError,
)
from mrm.params.device_relations.temperature import (
    _residual_r1_thermo_optic,
    _residual_r2_heater,
    _solve_r1_thermo_optic,
    _solve_r2_heater_efficiency,
    _solve_r2_heater_z,
)


# convert each owned I/O latency from seconds to integer plant ticks.
# apply the world's latency scale before rounding.
# a config key cannot own two channels.
# temperature-sensor and controller latency are handled separately.
def _solve_r5_latency(ctx: RelationContext) -> None:
    name = "R5_latency"
    if ctx.dt is None:
        raise UnderdeterminedError(f"{name}: sim.dt_plant_s is required")
    owners: dict[str, str] = {}
    for channel, key in LATENCY_OWNERS.items():
        if key in owners:
            raise OverdeterminedError(f"{name}: {key} owns two channels ({owners[key]}, {channel})")
        owners[key] = channel
        if ctx.known(key):
            ticks = np.rint(np.asarray(ctx.vals[key]) * ctx.latency_scale / ctx.dt).astype(np.int64)
            if np.any(ticks < 0):
                raise ValueError(f"{name}: negative latency for {channel}")
            ctx.set(f"derived.timing.{channel}.latency_ticks", ticks, name, (key, "uncertainty: latency scale"),
                    "round(latency_s * latency_scale / dt_plant_s)",
                    tex=r"\mathrm{round}\!\left(\frac{\text{latency} \times \text{latency scale}}{\Delta t}\right)")


# return zero because latency conversion has no separate closure equation.
def _residual_r5_latency(v: dict) -> float:
    return 0.0


RELATIONS: tuple[Relation, ...] = (
    Relation("R3_geometry", (P_RADIUS, P_NG, P_FSR_NM, P_FSR_THZ, P_NEFF, P_OFFSET, P_ORDER), _solve_r3_geometry,
             _residual_r3_geometry, "FSR = c/(n_g 2 pi R); m = round(n_eff L/lambda_res)"),
    Relation("R1_thermo_optic", (P_S0, P_T0, P_DNDT, P_NG, P_BETA), _solve_r1_thermo_optic, _residual_r1_thermo_optic,
             "dlambda/dT(T) = (lambda/n_g)(dn_eff/dT(T) + n_eff alpha_L(T)) = s0 (1 + beta (T - T0))"),
    Relation("R2_heater_efficiency", (P_PFSR, P_EFF), _solve_r2_heater_efficiency, lambda v: 0.0,
             "efficiency = FSR/P_FSR"),
    Relation("R2_heater_z", (P_Z, P_EFF, P_S0, P_TLOCK), _solve_r2_heater_z, _residual_r2_heater,
             "Z_heater->ring(0) = dT_FSR/P_FSR, integrating the measured thermal tuning curve"),
    Relation("R4_loss_budget", LOSS_COMPONENTS + (P_QI, P_ETA), _solve_r4_loss_budget, lambda v: 0.0,
             "alpha_i = sum of components; Q_i = 2 pi n_g/(lambda alpha_i); eta = (fca + other)/alpha_i"),
    Relation("R4_q", (P_QL, P_QI, P_QT, P_QD, P_XD), _solve_r4_q, _residual_r4_q, "1/Q_L = 1/Q_i + 1/Q_t + 1/Q_d"),
    Relation("R4_heat_fraction", (P_ETA, P_QI), _solve_r4_heat_fraction, lambda v: 0.0,
             "alpha_heat = eta alpha_i when no budget component is given"),
    Relation("R5_latency", tuple(LATENCY_OWNERS.values()), _solve_r5_latency, _residual_r5_latency,
             "one owner per I/O channel; ticks"),
)
