# Reconcile optical loss, coupling, absorption and the measured loaded linewidth.
from __future__ import annotations

from functools import partial

import numpy as np

from mrm.params.device_relations.quantities import (
    _EXACT_RTOL,
    _LAMBDA_RES_COLD,
    _TEX_OMEGA,
    _TEX_QI,
    _TEX_QL,
    _TWO_PI,
    P_ETA,
    P_NG,
    P_QD,
    P_QI,
    P_QL,
    P_QT,
    P_RADIUS,
    P_XD,
    OverdeterminedError,
    RelationContext,
    UnderdeterminedError,
    validation_relative_difference,
    solver_redundant_relation,
)
from mrm.params.symbols import SYMBOLS
from mrm.units import C0


# angular frequency of the cold resonance, omega = 2 pi c / lambda_res (rad/s).
def physics_cold_angular_frequency(
    values: dict,  # values = values (mixed SI units) - derived optical quantities keyed by their full parameter paths - type dict
) -> (
    np.ndarray  # return = omega (rad/s) - cold resonance frequency with the same shape as the stored ring wavelengths - type np.ndarray
):
    # Angular frequency omega = 2*pi*c/lambda_cold in rad/s follows the actual unheated resonance of this ring.
    return _TWO_PI * C0 / values["derived.optics.lambda_res_cold_m"]


# split intrinsic loss into heating and non-heating parts using the given fraction.
# run after the Q solve has produced intrinsic loss.
# skip this step when the loss-budget solve has already supplied both parts.
def solver_absorbed_loss(
    ctx: RelationContext,  # ctx = device (mixed SI units) - known measurements, solved values and their provenance for the current devices - type RelationContext
) -> (
    None  # return = None - populate absorbing and escaping attenuation using the device heat fraction - type None
):
    name = "R4_heat_fraction"
    # A component budget already separates absorbed power from scattered or radiated power.
    if "derived.optics.alpha_heat_per_m" in ctx.vals:
        # Reusing its split retains the evidence of the individual loss measurements.
        return
    # Without individual losses an independently supplied heat fraction is needed.
    if not ctx.helper_has_value(P_ETA):
        # Intrinsic Q determines total loss but cannot determine where that loss goes.
        raise UnderdeterminedError(f"{name}: give the loss budget (four components) or ring.optics.heat_fraction "
                                   f"(the heat fraction comes from a loss budget)")
    alpha_i = ctx.vals["derived.optics.alpha_i_per_m"]
    eta = ctx.vals[P_ETA]
    # Multiply total attenuation by the absorbed fraction to obtain heat-producing attenuation.
    ctx.packing_derived_value("derived.optics.alpha_heat_per_m", eta * alpha_i, name, (P_ETA, P_QI), "eta alpha_i",
            tex=r"\alpha_{\mathrm{heat}} = \eta_{\mathrm{heat}}\,\alpha_{\mathrm{int}}")
    # The complementary fraction accounts for the remaining optical loss.
    ctx.packing_derived_value("derived.optics.alpha_nonheat_per_m", (1.0 - eta) * alpha_i, name, (P_ETA, P_QI), "(1 - eta) alpha_i",
            tex=r"\alpha_{\mathrm{nonheat}} = (1 - \eta_{\mathrm{heat}})\,\alpha_{\mathrm{int}}")


# solve Q values and convert decay rates to exact per-pass couplings.
# use given anchors or geometry-adjusted couplers.
# the energy fraction coupled per pass is `1 - exp(-omega*T_rt/Q_port)`.
# intrinsic round-trip amplitude is `exp(-omega*T_rt/(2*Q_i))`.
# these exponential forms keep the rate sum consistent between the Airy ring and temporal coupled-mode models.
def solver_ring_linewidth(
    ctx: RelationContext,  # ctx = device (mixed SI units) - known measurements, solved values and their provenance for the current devices - type RelationContext
) -> (
    None  # return = None - store quality factors, intrinsic attenuation and power couplings for one optical round trip - type None
):
    name = "R4_q"
    # A fabricated geometry has port-specific shifts relative to its nominal couplers.
    if ctx.coupling_anchor is not None:
        solver_fabricated_couplers(ctx, name, ctx.coupling_anchor)
    else:
        # A nominal device instead gets its couplings from its supplied Q or drop-share measurements.
        solver_linewidth_from_anchors(ctx, name)
    # convert continuous decay rates to the exact energy loss in one round trip.
    values = ctx.vals
    round_trip_s = values["derived.optics.round_trip_time_s"]
    omega_rad_per_s = physics_cold_angular_frequency(values)
    inputs = (P_NG, P_RADIUS, _LAMBDA_RES_COLD)
    ctx.packing_derived_value("derived.optics.kappa2_through", -np.expm1(-omega_rad_per_s * round_trip_s / values[P_QT]), name, (P_QT,
        ) + inputs,
            "K_t^2 = 1 - exp(-omega T_rt/Q_t)",
            tex=r"\kappa_t^2 = 1 - \exp\!\left(-\frac{\omega\,\tau_{\mathrm{rt}}}{Q_t}\right),\quad " + _TEX_OMEGA)
    ctx.packing_derived_value("derived.optics.kappa2_drop", -np.expm1(-omega_rad_per_s * round_trip_s / values[P_QD]), name, (P_QD,
        ) + inputs,
            "K_d^2 = 1 - exp(-omega T_rt/Q_d)",
            tex=r"\kappa_d^2 = 1 - \exp\!\left(-\frac{\omega\,\tau_{\mathrm{rt}}}{Q_d}\right),\quad " + _TEX_OMEGA)
    # Intrinsic Q gives an energy decay rate. Field amplitude decays at half that rate.
    ctx.packing_derived_value("derived.optics.round_trip_amplitude", np.exp(-0.5 * omega_rad_per_s * round_trip_s / values[P_QI]),
        name, (P_QI,) + inputs,
            "a = exp(-omega T_rt/(2 Q_i))",
            tex=r"a = \exp\!\left(-\frac{\omega\,\tau_{\mathrm{rt}}}{2\,Q_{\mathrm{int}}}\right) = "
                r"e^{-\alpha_{\mathrm{int}} L/2},\quad " + _TEX_OMEGA, eq="3.46, 5.2")
    ctx.packing_derived_value("derived.optics.alpha_i_per_m", _TWO_PI * values[P_NG] / (values["derived.optics.lambda_res_cold_m"] * values[P_QI]),
            name, (P_QI, P_NG, _LAMBDA_RES_COLD), "alpha_i = 2 pi n_g/(lambda Q_i)",
            tex=r"\alpha_{\mathrm{int}} = \frac{2\pi\, n_g}{\lambda_{r0}\, Q_{\mathrm{int}}}", eq="5.24, 3.46")


# apply a device's geometry errors to the nominal couplers, then derive its Q.
# the anchor contains per-pass couplings solved at nominal geometry.
# multiply each by `exp(dln_kappa2)` for the device's geometry.
# convert these couplings back to Q using the device's frequency and round-trip time.
# combine them with intrinsic loss to obtain loaded Q and drop share.
# a loss or group-index change changes Q without changing the coupler's per-pass fraction.
def solver_fabricated_couplers(
    ctx: RelationContext,  # ctx = device (mixed SI units) - known measurements, solved values and their provenance for the current devices - type RelationContext
    name: str,  # name = relation (1) - constraint identifier used by tolerances and the saved explanation - type str scalar
    anchor: dict,  # anchor = geometry (mixed SI units) - nominal coupling and loss arrays and logarithmic coupling shifts for the sampled device - type dict
) -> (
    None  # return = None - store the Q values of the perturbed device while preserving the nominal mask reference - type None
):
    values = ctx.vals
    round_trip_s = values["derived.optics.round_trip_time_s"]
    omega_rad_per_s = physics_cold_angular_frequency(values)
    anchors = tuple(p for p in (P_QL, P_XD, P_QT, P_QD, P_QI) if p in ctx.prov)
    if not ctx.helper_has_value(P_QI):
        # without a loss budget or given intrinsic Q, keep the nominal loss per length.
        ctx.packing_derived_value(P_QI, _TWO_PI * values[P_NG] / (values[_LAMBDA_RES_COLD] * anchor["alpha_i_per_m"]), name,
                anchors + (P_NG, _LAMBDA_RES_COLD),
                "Q_i = 2 pi n_g/(lambda_res alpha_i) with the alpha_i of the nominal-geometry device",
                tex=_TEX_QI + r"\ \text{(}\alpha_{\mathrm{int}}\text{ of the nominal-geometry device)}",
                eq="5.24, 3.46")
    port_q = {}
    # The through and drop couplers can have different gap errors and different nominal strengths.
    for port, q_path in (("through", P_QT), ("drop", P_QD)):
        # A change in log coupling becomes a multiplicative correction to the reference power fraction.
        coupling_fraction = np.asarray(anchor[f"kappa2_{port}"],
            float) * np.exp(np.asarray(anchor[f"dln_kappa2_{port}"], float))
        # non-finite inputs fail the later finite-value check.
        invalid_coupling = (np.isfinite(coupling_fraction)
                            & ((coupling_fraction <= 0.0) | (coupling_fraction >= 1.0)))
        # Passive finite couplers must leave a positive transmitted fraction and a positive coupled fraction.
        if np.any(invalid_coupling):
            # An out-of-range fraction cannot correspond to the finite positive port Q used by this device model.
            raise ValueError(f"{name}: a sampled geometry moves the {port} per-pass coupling outside (0, 1) (worst "
                             f"{float(coupling_fraction[invalid_coupling].flat[0]):.3g}); check the coupling Jacobian and the gap sigmas")
        # Take the logarithm of the surviving power to recover the decay rate per round trip.
        port_q[q_path] = omega_rad_per_s * round_trip_s / (-np.log1p(-coupling_fraction))
        # Keep the through or drop subscript in the equation shown for this port.
        port_letter = "t" if port == "through" else "d"
        ctx.packing_derived_value(q_path, port_q[q_path], name, anchors + ("derived.geometry.dln_kappa2_" + port, P_NG, P_RADIUS,
                                                    _LAMBDA_RES_COLD),
                f"Q = omega T_rt/(-ln(1 - K^2)), K^2 = K_a^2 exp(dln_kappa2_{port}): the nominal-geometry device's "
                f"{port} coupler moved by the device's geometry",
                tex=(r"Q_%s = \frac{\omega\,\tau_{\mathrm{rt}}}{-\ln(1 - \kappa_%s^2)},\quad \kappa_%s^2 = "
                     r"\kappa_{%s,\mathrm{nom}}^2\, e^{\Delta\ln\kappa_%s^2}") % ((port_letter,) * 5))
    # Independent intrinsic, through and drop decay rates add as inverse quality factors.
    loaded_q = 1.0 / (1.0 / values[P_QI] + 1.0 / port_q[P_QT] + 1.0 / port_q[P_QD])
    ctx.packing_derived_value(P_QL, loaded_q, name, (P_QI, P_QT, P_QD), "1/Q_L = 1/Q_i + 1/Q_t + 1/Q_d (the device's couplers and loss)",
            tex=_TEX_QL, eq="5.24")
    ctx.packing_derived_value(P_XD, loaded_q / port_q[P_QD], name, (P_QL, P_QD),
        "kappa_d/kappa = Q_L/Q_d (the device's couplers and loss)",
            tex=r"x_d = \frac{Q_L}{Q_d}")


# check the extra equation when drop Q and drop share are both given.
def validation_drop_share(
    ctx: RelationContext,  # ctx = device (mixed SI units) - known measurements, solved values and their provenance for the current devices - type RelationContext
    name: str,  # name = relation (1) - constraint identifier used by tolerances and the saved explanation - type str scalar
) -> (
    None  # return = None - reject incompatible drop-port linewidth and fractional decay measurements - type None
):
    values = ctx.vals
    # The drop share is the drop decay rate divided by the total decay rate, equal to loaded Q over drop Q.
    residual = validation_relative_difference(values[P_QL] / values[P_QD], values[P_XD])
    # Compare the two measured descriptions of the drop port within their declared precision.
    if residual > max(ctx.tolerance.get(name, 0.0), _EXACT_RTOL):
        # Incompatible measurements cannot describe a single loaded resonance.
        raise OverdeterminedError(f"{name}: q_drop and kappa_d_over_kappa are both given and disagree "
                                  f"({residual:.3g})")



# solve the free Q using the sum of intrinsic and coupling decay rates.
# with a given drop share, leave one of loaded, intrinsic, or through Q free.
# derive drop Q from the share.
# without that share, leave one of the four Q values free.
# check the extra constraint if both drop Q and drop share are given.
def solver_linewidth_from_anchors(
    ctx: RelationContext,  # ctx = device (mixed SI units) - known measurements, solved values and their provenance for the current devices - type RelationContext
    name: str,  # name = relation (1) - constraint identifier used by tolerances and the saved explanation - type str scalar
) -> (
    None  # return = None - derive the missing quality factors from the supplied linewidth or port measurements - type None
):
    have_q = {p: ctx.helper_has_value(p) for p in (P_QL, P_QI, P_QT, P_QD)}
    use_drop_share = ctx.helper_has_value(P_XD)
    values = ctx.vals

    check_drop_share_after_solve = False
    # A drop Q and a drop fraction describe the same port once loaded Q is known.
    if use_drop_share and have_q[P_QD]:
        # If loaded Q is free, solve the rest of the linewidth before checking the extra share.
        if have_q[P_QL]:
            validation_drop_share(ctx, name)
        else:
            check_drop_share_after_solve = True     # Q_L comes from the rate sum below
        use_drop_share = False
    # A drop share can stand in for the otherwise unknown drop quality factor.
    if use_drop_share:
        x = values[P_XD]
        free = [p for p in (P_QL, P_QI, P_QT) if not have_q[p]]
        # After the drop share is given there is one rate equation for the three remaining Q values.
        if len(free) != 1:
            # Distinguish multiple unknowns from an extra measurement so the preset author knows which input to change.
            raise (UnderdeterminedError if len(free) > 1 else OverdeterminedError)(
                f"{name}: with kappa_d_over_kappa given, exactly one of q_loaded, q_intrinsic, q_through must be free "
                f"(free: {free})")
        f = free[0]  # config path of the one free Q member
        # When loaded Q is free the two known partial decay rates determine the total rate.
        if f == P_QL:
            # The intrinsic and through rates make up the fraction one minus x of the loaded rate.
            loaded_q = (1.0 - x) / (1.0 / values[P_QI] + 1.0 / values[P_QT])
            ctx.packing_derived_value(P_QL, loaded_q, name, (P_QI, P_QT, P_XD), "(1 - x_d)/Q_L = 1/Q_i + 1/Q_t",
                    tex=r"\frac{1 - x_d}{Q_L} = \frac{1}{Q_{\mathrm{int}}} + \frac{1}{Q_t}", eq="5.24")
        else:
            # The remaining known partial Q belongs to the other non-drop loss channel.
            other = P_QT if f == P_QI else P_QI
            # Subtract its rate from the non-drop share of the total rate.
            inverse_q = (1.0 - x) / values[P_QL] - 1.0 / values[other]
            # Passive finite loss requires a strictly positive rate for the unknown channel.
            if np.any(inverse_q <= 0):
                # The other channels already consume the total linewidth if the inferred rate is zero or negative.
                raise ValueError(f"{name}: inconsistent Q: (1 - x_d)/Q_L <= 1/{other.rsplit('.', 1)[1]} "
                                 f"(min {float(np.min(inverse_q)):.3g}); the coupling and loss cannot be solved")
            # Invert that positive rate to obtain the missing quality factor.
            ctx.packing_derived_value(f, 1.0 / inverse_q, name, (P_QL, other, P_XD), "1/Q = (1 - x_d)/Q_L - 1/Q_other",
                    tex=r"\frac{1}{%s} = \frac{1 - x_d}{Q_L} - \frac{1}{%s}" % (SYMBOLS[f], SYMBOLS[other]),
                        eq="5.24")
        # Divide the loaded Q by the drop-port fraction to find its partial Q.
        ctx.packing_derived_value(P_QD, values[P_QL] / x, name, (P_QL, P_XD), "Q_d = Q_L / x_d", tex=r"Q_d = \frac{Q_L}{x_d}")
    else:
        # Without a separate drop share the four Q values obey just the rate sum.
        free = [p for p, h in have_q.items() if not h]
        # Several free quality factors cannot be inferred from one measured total linewidth.
        if len(free) > 1:
            # Name the missing inputs so the device author can supply another measurement.
            raise UnderdeterminedError(f"{name}: {len(free)} of q_loaded, q_intrinsic, q_through, q_drop are free "
                                       f"({free}); give all but one (or kappa_d_over_kappa)")
        # Four supplied Q values provide a consistency measurement as well as a solution.
        if not free:
            # Compare the full decay rate with the sum of the three partial rates.
            residual = validation_relative_difference(1.0 / values[P_QL], 1.0 / values[P_QI] + 1.0 / values[P_QT] + 1.0 / values[P_QD])

            solver_redundant_relation(ctx, name, residual, [P_QL, P_QI, P_QT, P_QD], partial(solver_missing_quality_factor, ctx, name=name))
        else:
            # With exactly one unknown the other three Q values determine it.
            solver_missing_quality_factor(ctx, free[0], name)
        # A previously unknown loaded Q is now available to test the independently supplied drop share.
        if check_drop_share_after_solve:
            validation_drop_share(ctx, name)


# solve the rate sum 1/Q_L = 1/Q_i + 1/Q_t + 1/Q_d for the one free Q at path `f`.
def solver_missing_quality_factor(
    ctx: RelationContext,  # ctx = device (mixed SI units) - known measurements, solved values and their provenance for the current devices - type RelationContext
    f: str,  # f = missing (1) - preset path of the one unknown loaded, intrinsic, through or drop quality factor - type str scalar
    name: str,  # name = relation (1) - constraint identifier used by tolerances and the saved explanation - type str scalar
) -> (
    None  # return = None - record the quality factor required by the sum of the three decay rates - type None
):
    values = ctx.vals
    others = [p for p in (P_QI, P_QT, P_QD) if p != f]
    # The total linewidth uses the sum of all three independently measured partial rates.
    if f == P_QL:
        # Invert the sum of inverse Q values to get loaded Q.
        ctx.packing_derived_value(P_QL, 1.0 / (1.0 / values[P_QI] + 1.0 / values[P_QT] + 1.0 / values[P_QD]), name, (P_QI, P_QT, P_QD),
                "1/Q_L = 1/Q_i + 1/Q_t + 1/Q_d", tex=_TEX_QL, eq="5.24")
        # The loaded-Q case uses every partial rate and has no residual channel to infer.
        return
    # Subtract the known partial decay rates from the total rate to isolate the missing channel.
    inverse_q = 1.0 / values[P_QL] - sum(1.0 / values[p] for p in others if p != P_QL)
    # The inferred rate must be positive for a passive loss channel with a finite Q.
    if np.any(inverse_q <= 0):
        # A nonpositive remainder means the independently supplied Q values are inconsistent.
        raise ValueError(f"{name}: inconsistent Q: 1/Q_L <= sum of the other 1/Q (min {float(np.min(inverse_q)):.3g}); "
                         f"{f} cannot be solved")
    # Invert the remaining decay rate and retain its contributing measurements.
    ctx.packing_derived_value(f, 1.0 / inverse_q, name, tuple([P_QL] + [p for p in others if p != P_QL]), "1/Q = 1/Q_L - sum(other 1/Q)",
            tex=(r"\frac{1}{%s} = \frac{1}{Q_L} - " % SYMBOLS[f]
                 + " - ".join(r"\frac{1}{%s}" % SYMBOLS[p] for p in others)),
            eq="5.24")


# check decay rates, per-pass couplings, intrinsic amplitude, and loss partition.
# return the largest relative closure error across these equations and the batch.
def validation_linewidth_residual(
    v: dict,  # v = values (mixed SI units) - supplied and derived arrays keyed by their physical parameter paths - type dict
) -> (
    float  # return = closure (1) - largest error in the saved decay rates, power coupling or amplitude transmission - type float scalar
):
    # The linewidth observed at the output is the sum of the rates of all three loss paths.
    r_rate_sum = validation_relative_difference(1.0 / v[P_QL], 1.0 / v[P_QI] + 1.0 / v[P_QT] + 1.0 / v[P_QD])
    omega_rad_per_s = physics_cold_angular_frequency(v)
    round_trip_s = v["derived.optics.round_trip_time_s"]
    r_k2_through = validation_relative_difference(-np.log1p(-v["derived.optics.kappa2_through"]),
        omega_rad_per_s * round_trip_s / v[P_QT])
    r_k2_drop = validation_relative_difference(-np.log1p(-v["derived.optics.kappa2_drop"]), omega_rad_per_s * round_trip_s / v[P_QD])
    r_amplitude = validation_relative_difference(-2.0 * np.log(v["derived.optics.round_trip_amplitude"]),
        omega_rad_per_s * round_trip_s / v[P_QI])
    # The worst discrepancy covers rate closure, both couplers and the surviving intrinsic field.
    return max(r_rate_sum, r_k2_through, r_k2_drop, r_amplitude)


# Compare the absorbing and escaping loss with their assigned shares of intrinsic attenuation.
def validation_absorbed_loss(
    v: dict,  # v = values (mixed SI units) - supplied and derived arrays keyed by their physical parameter paths - type dict
) -> (
    float  # return = closure (1) - largest mismatch in the heating or escaping share of intrinsic attenuation - type float scalar
):
    total = v["derived.optics.alpha_i_per_m"]
    fraction = v[P_ETA]
    # Compare each loss channel with its expected share of the same total attenuation.
    absorbed = v["derived.optics.alpha_heat_per_m"] / total
    escaping = v["derived.optics.alpha_nonheat_per_m"] / total
    # Scale both errors by total attenuation to keep a nearly nonabsorbing or fully absorbing ring well conditioned.
    return float(np.maximum(np.max(np.abs(absorbed - fraction)), np.max(np.abs(escaping - (1.0 - fraction)))))
