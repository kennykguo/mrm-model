"""Run device constraints in dependency order. Geometry supplies the FSR needed by the thermal and linewidth solves."""
from mrm.params.device_relations.geometry import (
    validation_geometry_residual,
    solver_ring_geometry,
)
from mrm.params.device_relations.linewidth import (
    validation_linewidth_residual,
    solver_absorbed_loss,
    validation_absorbed_loss,
    solver_ring_linewidth,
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
    Relation,
)
from mrm.params.device_relations.temperature import (
    validation_tuning_residual,
    validation_heater_residual,
    solver_thermo_optic_slopes,
    solver_heater_efficiency,
    validation_heater_efficiency,
    solver_heater_resistance,
)


from mrm.params.device_relations.loss_budget import solver_optical_loss_budget, validation_loss_budget
from mrm.params.device_relations.latency import assembly_channel_delays, validation_latency_residual


RELATIONS: tuple[Relation, ...] = (
    Relation("R3_geometry", (P_RADIUS, P_NG, P_FSR_NM, P_FSR_THZ, P_NEFF, P_OFFSET, P_ORDER), solver_ring_geometry,
             validation_geometry_residual, "FSR = c/(n_g 2 pi R); m = round(n_eff L/lambda_res)"),
    Relation("R1_thermo_optic", (P_S0, P_T0, P_DNDT, P_NG, P_BETA), solver_thermo_optic_slopes, validation_tuning_residual,
             "dlambda/dT(T) = (lambda/n_g)(dn_eff/dT(T) + n_eff alpha_L(T)) = s0 (1 + beta (T - T0))"),
    Relation("R2_heater_efficiency", (P_PFSR, P_EFF), solver_heater_efficiency, validation_heater_efficiency,
             "efficiency = FSR/P_FSR"),
    Relation("R2_heater_z", (P_Z, P_EFF, P_S0, P_TLOCK), solver_heater_resistance, validation_heater_residual,
             "Z_heater->ring(0) = dT_FSR/P_FSR, integrating the measured thermal tuning curve"),
    Relation("R4_loss_budget", LOSS_COMPONENTS + (P_QI, P_ETA), solver_optical_loss_budget, validation_loss_budget,
             "alpha_i = sum of components; Q_i = 2 pi n_g/(lambda alpha_i); eta = (fca + other)/alpha_i"),
    Relation("R4_q", (P_QL, P_QI, P_QT, P_QD, P_XD), solver_ring_linewidth, validation_linewidth_residual, "1/Q_L = 1/Q_i + 1/Q_t + 1/Q_d"),
    Relation("R4_heat_fraction", (P_ETA, P_QI), solver_absorbed_loss, validation_absorbed_loss,
             "alpha_heat = eta alpha_i when no budget component is given"),
    Relation("R5_latency", tuple(LATENCY_OWNERS.values()), assembly_channel_delays, validation_latency_residual,
             "one owner per I/O channel; ticks"),
)
