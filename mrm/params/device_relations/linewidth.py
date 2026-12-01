# Reconcile optical loss, coupling, absorption and the measured loaded linewidth.
from __future__ import annotations

import numpy as np

from mrm.params.device_relations.quantities import (
    _EXACT_RTOL,
    _LAMBDA_RES_COLD,
    _TEX_ETA,
    _TEX_OMEGA,
    _TEX_QI,
    _TEX_QL,
    _TWO_PI,
    LOSS_COMPONENTS,
    P_A_FCA,
    P_A_OTH,
    P_A_RAD,
    P_A_SCA,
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
    _max_rel_diff,
    _resolve_overdetermined,
)
from mrm.params.symbols import SYMBOLS
from mrm.units import C0


# angular frequency of the cold resonance, omega = 2 pi c / lambda_res (rad/s).
def _cold_resonance_omega(ctx_or_vals) -> np.ndarray:
    values = ctx_or_vals.vals if isinstance(ctx_or_vals, RelationContext) else ctx_or_vals
    return _TWO_PI * C0 / values["derived.optics.lambda_res_cold_m"]


# derive intrinsic Q and heating fraction from the four loss components.
# all loss coefficients are power attenuation in 1/m.
# sum absorption, scattering, and radiation for total loss.
# only free-carrier and other absorption heat the ring.
# require all four components when any is present.
# otherwise skip this solve.
def _solve_r4_loss_budget(ctx: RelationContext) -> None:
    name = "R4_loss_budget"
    known_components = [ctx.known(p) for p in LOSS_COMPONENTS]
    if not any(known_components):
        return
    if not all(known_components):
        missing = [p for p, h in zip(LOSS_COMPONENTS, known_components) if not h]
        raise UnderdeterminedError(f"{name}: give all four loss-budget components or none (missing {missing})")
    wavelength_m = ctx.vals["derived.optics.lambda_res_cold_m"]
    ng = ctx.vals[P_NG]
    loss_components = [ctx.vals[p] for p in LOSS_COMPONENTS]         # alpha_fca, alpha_other_abs, alpha_scatter, alpha_rad (1/m)
    alpha_i = loss_components[0] + loss_components[1] + loss_components[2] + loss_components[3]
    if np.any(alpha_i <= 0):
        raise ValueError(f"{name}: total intrinsic loss must be > 0")
    qi = _TWO_PI * ng / (wavelength_m * alpha_i)
    eta = (loss_components[0] + loss_components[1]) / alpha_i
    if ctx.known(P_QI):
        residual = _max_rel_diff(ctx.vals[P_QI], qi)
        _resolve_overdetermined(ctx, name, residual, [P_QI] + list(LOSS_COMPONENTS),
                                lambda m: ctx.set(P_QI, qi, name, LOSS_COMPONENTS + (P_NG, _LAMBDA_RES_COLD),
                                                  "Q_i = 2 pi n_g/(lambda alpha_i)", tex=_TEX_QI, eq="5.24, 3.46"))
        qi = ctx.vals[P_QI]
    else:
        ctx.set(P_QI, qi, name, LOSS_COMPONENTS + (P_NG, _LAMBDA_RES_COLD),
                "Q_i = 2 pi n_g/(lambda_res alpha_i), alpha_i = sum",
                tex=_TEX_QI + r",\quad \alpha_{\mathrm{int}} = \alpha_{\mathrm{FCA}} + \alpha_{\mathrm{other}} + "
                r"\alpha_{\mathrm{scat}} + \alpha_{\mathrm{rad}}", eq="5.24, 3.46")
    if ctx.known(P_ETA):
        residual = _max_rel_diff(ctx.vals[P_ETA], eta)
        _resolve_overdetermined(ctx, name, residual, [P_ETA] + list(LOSS_COMPONENTS),
                                lambda m: ctx.set(P_ETA, eta, name, LOSS_COMPONENTS, "eta = (fca + other)/alpha_i",
                                                  tex=_TEX_ETA))
    else:
        ctx.set(P_ETA, eta, name, LOSS_COMPONENTS,
                "eta = (alpha_fca + alpha_other_abs)/alpha_i (the heat fraction comes from the loss budget)",
                tex=_TEX_ETA)
    ctx.set("derived.optics.alpha_heat_per_m", loss_components[0] + loss_components[1], name, (P_A_FCA, P_A_OTH),
        "alpha_fca + alpha_other_abs",
            tex=r"\alpha_{\mathrm{heat}} = \alpha_{\mathrm{FCA}} + \alpha_{\mathrm{other}}")
    ctx.set("derived.optics.alpha_nonheat_per_m", loss_components[2] + loss_components[3], name, (P_A_SCA, P_A_RAD),
        "alpha_scatter + alpha_rad",
            tex=r"\alpha_{\mathrm{nonheat}} = \alpha_{\mathrm{scat}} + \alpha_{\mathrm{rad}}")


# split intrinsic loss into heating and non-heating parts using the given fraction.
# run after the Q solve has produced intrinsic loss.
# skip this step when the loss-budget solve has already supplied both parts.
def _solve_r4_heat_fraction(ctx: RelationContext) -> None:
    name = "R4_heat_fraction"
    if "derived.optics.alpha_heat_per_m" in ctx.vals:
        return
    if not ctx.known(P_ETA):
        raise UnderdeterminedError(f"{name}: give the loss budget (four components) or ring.optics.heat_fraction "
                                   f"(the heat fraction comes from a loss budget)")
    alpha_i = ctx.vals["derived.optics.alpha_i_per_m"]
    eta = ctx.vals[P_ETA]
    ctx.set("derived.optics.alpha_heat_per_m", eta * alpha_i, name, (P_ETA, P_QI), "eta alpha_i",
            tex=r"\alpha_{\mathrm{heat}} = \eta_{\mathrm{heat}}\,\alpha_{\mathrm{int}}")
    ctx.set("derived.optics.alpha_nonheat_per_m", (1.0 - eta) * alpha_i, name, (P_ETA, P_QI), "(1 - eta) alpha_i",
            tex=r"\alpha_{\mathrm{nonheat}} = (1 - \eta_{\mathrm{heat}})\,\alpha_{\mathrm{int}}")


# solve Q values and convert decay rates to exact per-pass couplings.
# use given anchors or geometry-adjusted couplers.
# the energy fraction coupled per pass is `1 - exp(-omega*T_rt/Q_port)`.
# intrinsic round-trip amplitude is `exp(-omega*T_rt/(2*Q_i))`.
# these exponential forms keep the rate sum consistent between the Airy ring and temporal coupled-mode models.
def _solve_r4_q(ctx: RelationContext) -> None:
    name = "R4_q"
    if ctx.coupling_anchor is not None:
        _solve_r4_q_sampled_geometry(ctx, name, ctx.coupling_anchor)
    else:
        _solve_r4_q_from_anchors(ctx, name)
    # convert continuous decay rates to the exact energy loss in one round trip.
    values = ctx.vals
    round_trip_s = values["derived.optics.round_trip_time_s"]
    omega_rad_per_s = _cold_resonance_omega(ctx)
    inputs = (P_NG, P_RADIUS, _LAMBDA_RES_COLD)
    ctx.set("derived.optics.kappa2_through", -np.expm1(-omega_rad_per_s * round_trip_s / values[P_QT]), name, (P_QT,
        ) + inputs,
            "K_t^2 = 1 - exp(-omega T_rt/Q_t)",
            tex=r"\kappa_t^2 = 1 - \exp\!\left(-\frac{\omega\,\tau_{\mathrm{rt}}}{Q_t}\right),\quad " + _TEX_OMEGA)
    ctx.set("derived.optics.kappa2_drop", -np.expm1(-omega_rad_per_s * round_trip_s / values[P_QD]), name, (P_QD,
        ) + inputs,
            "K_d^2 = 1 - exp(-omega T_rt/Q_d)",
            tex=r"\kappa_d^2 = 1 - \exp\!\left(-\frac{\omega\,\tau_{\mathrm{rt}}}{Q_d}\right),\quad " + _TEX_OMEGA)
    ctx.set("derived.optics.round_trip_amplitude", np.exp(-0.5 * omega_rad_per_s * round_trip_s / values[P_QI]),
        name, (P_QI,) + inputs,
            "a = exp(-omega T_rt/(2 Q_i))",
            tex=r"a = \exp\!\left(-\frac{\omega\,\tau_{\mathrm{rt}}}{2\,Q_{\mathrm{int}}}\right) = "
                r"e^{-\alpha_{\mathrm{int}} L/2},\quad " + _TEX_OMEGA, eq="3.46, 5.2")
    ctx.set("derived.optics.alpha_i_per_m", _TWO_PI * values[P_NG] / (values["derived.optics.lambda_res_cold_m"] * values[P_QI]),
            name, (P_QI, P_NG, _LAMBDA_RES_COLD), "alpha_i = 2 pi n_g/(lambda Q_i)",
            tex=r"\alpha_{\mathrm{int}} = \frac{2\pi\, n_g}{\lambda_{r0}\, Q_{\mathrm{int}}}", eq="5.24, 3.46")


# apply a device's geometry errors to the nominal couplers, then derive its Q.
# the anchor contains per-pass couplings solved at nominal geometry.
# multiply each by `exp(dln_kappa2)` for the device's geometry.
# convert these couplings back to Q using the device's frequency and round-trip time.
# combine them with intrinsic loss to obtain loaded Q and drop share.
# a loss or group-index change changes Q without changing the coupler's per-pass fraction.
def _solve_r4_q_sampled_geometry(ctx: RelationContext, name: str, anchor: dict) -> None:
    values = ctx.vals
    round_trip_s = values["derived.optics.round_trip_time_s"]
    omega_rad_per_s = _cold_resonance_omega(ctx)
    anchors = tuple(p for p in (P_QL, P_XD, P_QT, P_QD, P_QI) if p in ctx.prov)
    if not ctx.known(P_QI):
        # without a loss budget or given intrinsic Q, keep the nominal loss per length.
        ctx.set(P_QI, _TWO_PI * values[P_NG] / (values[_LAMBDA_RES_COLD] * anchor["alpha_i_per_m"]), name,
                anchors + (P_NG, _LAMBDA_RES_COLD),
                "Q_i = 2 pi n_g/(lambda_res alpha_i) with the alpha_i of the nominal-geometry device",
                tex=_TEX_QI + r"\ \text{(}\alpha_{\mathrm{int}}\text{ of the nominal-geometry device)}",
                eq="5.24, 3.46")
    port_q = {}
    for port, q_path in (("through", P_QT), ("drop", P_QD)):
        coupling_fraction = np.asarray(anchor[f"kappa2_{port}"],
            float) * np.exp(np.asarray(anchor[f"dln_kappa2_{port}"], float))
        # non-finite inputs fail the later finite-value check.
        invalid_coupling = (np.isfinite(coupling_fraction)
                            & ((coupling_fraction <= 0.0) | (coupling_fraction >= 1.0)))
        if np.any(invalid_coupling):
            raise ValueError(f"{name}: a sampled geometry moves the {port} per-pass coupling outside (0, 1) (worst "
                             f"{float(coupling_fraction[invalid_coupling].flat[0]):.3g}); check the coupling Jacobian and the gap sigmas")
        port_q[q_path] = omega_rad_per_s * round_trip_s / (-np.log1p(-coupling_fraction))
        port_letter = "t" if port == "through" else "d"
        ctx.set(q_path, port_q[q_path], name, anchors + ("derived.geometry.dln_kappa2_" + port, P_NG, P_RADIUS,
                                                    _LAMBDA_RES_COLD),
                f"Q = omega T_rt/(-ln(1 - K^2)), K^2 = K_a^2 exp(dln_kappa2_{port}): the nominal-geometry device's "
                f"{port} coupler moved by the device's geometry",
                tex=(r"Q_%s = \frac{\omega\,\tau_{\mathrm{rt}}}{-\ln(1 - \kappa_%s^2)},\quad \kappa_%s^2 = "
                     r"\kappa_{%s,\mathrm{nom}}^2\, e^{\Delta\ln\kappa_%s^2}") % ((port_letter,) * 5))
    loaded_q = 1.0 / (1.0 / values[P_QI] + 1.0 / port_q[P_QT] + 1.0 / port_q[P_QD])
    ctx.set(P_QL, loaded_q, name, (P_QI, P_QT, P_QD), "1/Q_L = 1/Q_i + 1/Q_t + 1/Q_d (the device's couplers and loss)",
            tex=_TEX_QL, eq="5.24")
    ctx.set(P_XD, loaded_q / port_q[P_QD], name, (P_QL, P_QD),
        "kappa_d/kappa = Q_L/Q_d (the device's couplers and loss)",
            tex=r"x_d = \frac{Q_L}{Q_d}")


# solve the free Q using the sum of intrinsic and coupling decay rates.
# with a given drop share, leave one of loaded, intrinsic, or through Q free.
# derive drop Q from the share.
# without that share, leave one of the four Q values free.
# check the extra constraint if both drop Q and drop share are given.
def _solve_r4_q_from_anchors(ctx: RelationContext, name: str) -> None:
    have_q = {p: ctx.known(p) for p in (P_QL, P_QI, P_QT, P_QD)}
    use_drop_share = ctx.known(P_XD)
    values = ctx.vals

    # check the extra equation when drop Q and drop share are both given.
    def check_drop_share() -> None:
        residual = _max_rel_diff(values[P_QL] / values[P_QD], values[P_XD])
        if residual > max(ctx.tolerance.get(name, 0.0), _EXACT_RTOL):
            raise OverdeterminedError(f"{name}: q_drop and kappa_d_over_kappa are both given and disagree "
                                      f"({residual:.3g})")

    check_drop_share_after_solve = False
    if use_drop_share and have_q[P_QD]:
        if have_q[P_QL]:
            check_drop_share()
        else:
            check_drop_share_after_solve = True     # Q_L comes from the rate sum below
        use_drop_share = False
    if use_drop_share:
        x = values[P_XD]
        free = [p for p in (P_QL, P_QI, P_QT) if not have_q[p]]
        if len(free) != 1:
            raise (UnderdeterminedError if len(free) > 1 else OverdeterminedError)(
                f"{name}: with kappa_d_over_kappa given, exactly one of q_loaded, q_intrinsic, q_through must be free "
                f"(free: {free})")
        f = free[0]  # config path of the one free Q member
        if f == P_QL:
            loaded_q = (1.0 - x) / (1.0 / values[P_QI] + 1.0 / values[P_QT])
            ctx.set(P_QL, loaded_q, name, (P_QI, P_QT, P_XD), "(1 - x_d)/Q_L = 1/Q_i + 1/Q_t",
                    tex=r"\frac{1 - x_d}{Q_L} = \frac{1}{Q_{\mathrm{int}}} + \frac{1}{Q_t}", eq="5.24")
        else:
            other = P_QT if f == P_QI else P_QI
            inverse_q = (1.0 - x) / values[P_QL] - 1.0 / values[other]
            if np.any(inverse_q <= 0):
                raise ValueError(f"{name}: inconsistent Q: (1 - x_d)/Q_L <= 1/{other.rsplit('.', 1)[1]} "
                                 f"(min {float(np.min(inverse_q)):.3g}); the coupling and loss cannot be solved")
            ctx.set(f, 1.0 / inverse_q, name, (P_QL, other, P_XD), "1/Q = (1 - x_d)/Q_L - 1/Q_other",
                    tex=r"\frac{1}{%s} = \frac{1 - x_d}{Q_L} - \frac{1}{%s}" % (SYMBOLS[f], SYMBOLS[other]),
                        eq="5.24")
        ctx.set(P_QD, values[P_QL] / x, name, (P_QL, P_XD), "Q_d = Q_L / x_d", tex=r"Q_d = \frac{Q_L}{x_d}")
    else:
        free = [p for p, h in have_q.items() if not h]
        if len(free) > 1:
            raise UnderdeterminedError(f"{name}: {len(free)} of q_loaded, q_intrinsic, q_through, q_drop are free "
                                       f"({free}); give all but one (or kappa_d_over_kappa)")
        if not free:
            residual = _max_rel_diff(1.0 / values[P_QL], 1.0 / values[P_QI] + 1.0 / values[P_QT] + 1.0 / values[P_QD])

            def recompute(m):
                _solve_one_free_q(ctx, m, name)
            _resolve_overdetermined(ctx, name, residual, [P_QL, P_QI, P_QT, P_QD], recompute)
        else:
            _solve_one_free_q(ctx, free[0], name)
        if check_drop_share_after_solve:
            check_drop_share()


# solve the rate sum 1/Q_L = 1/Q_i + 1/Q_t + 1/Q_d for the one free Q at path `f`.
def _solve_one_free_q(ctx: RelationContext, f: str, name: str) -> None:
    values = ctx.vals
    others = [p for p in (P_QI, P_QT, P_QD) if p != f]
    if f == P_QL:
        ctx.set(P_QL, 1.0 / (1.0 / values[P_QI] + 1.0 / values[P_QT] + 1.0 / values[P_QD]), name, (P_QI, P_QT, P_QD),
                "1/Q_L = 1/Q_i + 1/Q_t + 1/Q_d", tex=_TEX_QL, eq="5.24")
        return
    inverse_q = 1.0 / values[P_QL] - sum(1.0 / values[p] for p in others if p != P_QL)
    if np.any(inverse_q <= 0):
        raise ValueError(f"{name}: inconsistent Q: 1/Q_L <= sum of the other 1/Q (min {float(np.min(inverse_q)):.3g}); "
                         f"{f} cannot be solved")
    ctx.set(f, 1.0 / inverse_q, name, tuple([P_QL] + [p for p in others if p != P_QL]), "1/Q = 1/Q_L - sum(other 1/Q)",
            tex=(r"\frac{1}{%s} = \frac{1}{Q_L} - " % SYMBOLS[f]
                 + " - ".join(r"\frac{1}{%s}" % SYMBOLS[p] for p in others)),
            eq="5.24")


# check decay rates, per-pass couplings, intrinsic amplitude, and loss partition.
# return the largest relative closure error across these equations and the batch.
def _residual_r4_q(v: dict) -> float:
    r_rate_sum = _max_rel_diff(1.0 / v[P_QL], 1.0 / v[P_QI] + 1.0 / v[P_QT] + 1.0 / v[P_QD])
    omega_rad_per_s = _cold_resonance_omega(v)
    round_trip_s = v["derived.optics.round_trip_time_s"]
    r_k2_through = _max_rel_diff(-np.log1p(-v["derived.optics.kappa2_through"]),
        omega_rad_per_s * round_trip_s / v[P_QT])
    r_k2_drop = _max_rel_diff(-np.log1p(-v["derived.optics.kappa2_drop"]), omega_rad_per_s * round_trip_s / v[P_QD])
    r_amplitude = _max_rel_diff(-2.0 * np.log(v["derived.optics.round_trip_amplitude"]),
        omega_rad_per_s * round_trip_s / v[P_QI])
    r_budget = 0.0
    if all(p in v for p in LOSS_COMPONENTS):
        total_loss = sum(v[p] for p in LOSS_COMPONENTS)
        r_budget = max(_max_rel_diff(v[P_QI], _TWO_PI * v[P_NG] / (v["derived.optics.lambda_res_cold_m"] * total_loss)),
                       _max_rel_diff(v[P_ETA], (v[P_A_FCA] + v[P_A_OTH]) / total_loss))
    r_heat_split = _max_rel_diff(v["derived.optics.alpha_heat_per_m"] + v["derived.optics.alpha_nonheat_per_m"],
                                 v["derived.optics.alpha_i_per_m"])
    return max(r_rate_sum, r_k2_through, r_k2_drop, r_amplitude, r_budget, r_heat_split)
