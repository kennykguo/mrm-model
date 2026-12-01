# Relate thermo-optic slope and curvature to the measured power for one free spectral range.
from __future__ import annotations

import numpy as np

from mrm.params.device_relations.quantities import (
    _LAMBDA_LINE,
    _TEX_EFF,
    _TEX_PFSR,
    P_ALPHA_L,
    P_ALPHA_L_SLOPE,
    P_BETA,
    P_DNDT,
    P_EFF,
    P_NEFF,
    P_NG,
    P_OFFSET,
    P_OFFSET_T,
    P_PFSR,
    P_PFSR_LAM,
    P_PFSR_T,
    P_S0,
    P_T0,
    P_TLOCK,
    P_Z,
    RelationContext,
    UnderdeterminedError,
    _max_rel_diff,
    _resolve_overdetermined,
)
from mrm.units import C0


# return resonance shift in m from reference temperature t0 to t.
# integrate `s(T) = s0 * (1 + beta * (T - t0))` analytically.
# temperatures are in K, s0 is in m/K, and beta is in 1/K.
def integral_s(t, t0, s0, beta):
    x = t - t0
    return s0 * (x + 0.5 * beta * x * x)


# return the temperature in K that produces the requested wavelength shift in m.
# integrate the linear temperature sensitivity from `t_start`.
# writing `x = T - t0` gives `beta*x*x/2 + x = c`.
# use the root `x = 2*c / (1 + sqrt(1 + 2*beta*c))` to avoid subtracting nearly equal numbers when beta is small.
# reject shifts with a negative discriminant.
def solve_t_for_shift(t_start, shift, t0, s0, beta):
    c = (integral_s(t_start, t0, s0, beta) + shift) / s0
    discriminant = 1.0 + 2.0 * beta * c
    if np.any(discriminant < 0):
        raise ValueError("no temperature reaches the requested shift: s(T) changes sign first (check beta)")
    return t0 + 2.0 * c / (1.0 + np.sqrt(discriminant))


# read the fractional change in resonance slope per kelvin.
def _thermo_optic_beta(ctx: RelationContext):
    if not ctx.known(P_BETA):
        raise UnderdeterminedError("R1_thermo_optic: thermo_optic_order 2 needs ring.thermal.dlambda_dt_beta_per_k")
    return ctx.vals[P_BETA]


# derive effective-index temperature slopes from the measured resonance slope.
# the anchor s0 is `d(lambda)/dT` at t0.
# resonance shifts through both index change and length expansion.
# subtract the expansion contribution to solve `dn_eff/dT = s0*n_g/lambda - n_eff*alpha_L`.
# second order uses beta and the expansion slope to derive `d2n_eff/dT2`.
def _solve_r1_thermo_optic(ctx: RelationContext) -> None:
    name = "R1_thermo_optic"
    wavelength_m = ctx.vals["derived.optics.lambda_line_m"]
    ng = ctx.vals[P_NG]
    neff = ctx.vals["derived.optics.n_eff_phase"]
    alpha_l = ctx.vals[P_ALPHA_L]
    if not ctx.known(P_T0):
        raise UnderdeterminedError(f"{name}: ring.thermal.dlambda_dt_ref_ring_temp_c (T0) is required")
    beta = _thermo_optic_beta(ctx)
    ctx.set(
        "derived.thermal.beta_eff_per_k",
        beta,
        name,
        (P_BETA,),
        "fractional change in resonance slope per kelvin",
        tex=r"\beta_T",
    )
    have_s, have_dn = ctx.known(P_S0), ctx.known(P_DNDT)
    if have_s and have_dn:
        residual = _max_rel_diff((wavelength_m / ng) * (ctx.vals[P_DNDT] + neff * alpha_l), ctx.vals[P_S0])

        def recompute(m):
            if m == P_S0:
                ctx.set(
                    P_S0,
                    (wavelength_m / ng) * (ctx.vals[P_DNDT] + neff * alpha_l),
                    name,
                    (P_DNDT, P_NG, P_ALPHA_L),
                    "s0 = (lambda/n_g)(dn_eff/dT + n_eff alpha_L)",
                    tex=r"s_0 = \frac{\lambda_L}{n_g}\left(\frac{\partial n_{\mathrm{eff}}}{\partial T} + "
                    r"n_{\mathrm{eff}}\,\alpha_L\right)",
                    eq="3.43",
                )
            else:
                ctx.set(
                    P_DNDT,
                    ctx.vals[P_S0] * ng / wavelength_m - neff * alpha_l,
                    name,
                    (P_S0, P_NG, P_ALPHA_L),
                    "dn_eff/dT = s0 n_g/lambda - n_eff alpha_L",
                    tex=r"\partial n_{\mathrm{eff}}/\partial T = \frac{n_g}{\lambda_L}\,s_0 - "
                    r"n_{\mathrm{eff}}\,\alpha_L",
                    eq="3.43",
                )

        _resolve_overdetermined(ctx, name, residual, [P_S0, P_DNDT], recompute)
    elif have_s:
        ctx.set(
            P_DNDT,
            ctx.vals[P_S0] * ng / wavelength_m - neff * alpha_l,
            name,
            (P_S0, P_NG, P_NEFF, P_ALPHA_L, _LAMBDA_LINE),
            "dn_eff/dT(T0) = s0 n_g/lambda - n_eff alpha_L(T0)",
            tex=r"\partial n_{\mathrm{eff}}/\partial T\,(T_0) = \frac{n_g}{\lambda_L}\,s_0 - "
            r"n_{\mathrm{eff}}\,\alpha_L(T_0)",
            eq="3.43",
        )
    else:
        raise UnderdeterminedError(
            f"{name}: ring.thermal.dlambda_dt_pm_per_k is the single thermo-optic anchor and "
            f"must be given (setting dn_eff_dt_per_k is a load error)"
        )
    d_expansion_coefficient_dtemp_per_k2 = ctx.vals[P_ALPHA_L_SLOPE]
    ctx.set(
        "derived.optics.alpha_l_slope_eff_per_k2",
        np.asarray(d_expansion_coefficient_dtemp_per_k2, float),
        name,
        (P_ALPHA_L_SLOPE,),
        "temperature derivative of the length expansion coefficient",
        tex=r"\mathrm{d}\alpha_L/\mathrm{d}T",
    )
    ctx.set(
        "derived.optics.d2n_eff_dt2_per_k2",
        ctx.vals[P_S0] * beta * ng / wavelength_m - neff * d_expansion_coefficient_dtemp_per_k2,
        name,
        (P_S0, P_BETA, P_NG, P_ALPHA_L_SLOPE, _LAMBDA_LINE),
        "d2n_eff/dT2 = s0 beta n_g/lambda - n_eff dalpha_L/dT",
        tex=r"\partial^2 n_{\mathrm{eff}}/\partial T^2 = \frac{n_g}{\lambda_L}\,s_0\,\beta_T - "
        r"n_{\mathrm{eff}}\,\frac{\mathrm{d}\alpha_L}{\mathrm{d}T}",
    )


# check the first- and second-order thermo-optic identities over the batch.
def _residual_r1_thermo_optic(v: dict) -> float:
    lam = v["derived.optics.lambda_line_m"]
    s = (lam / v[P_NG]) * (v[P_DNDT] + v["derived.optics.n_eff_phase"] * v[P_ALPHA_L])
    r_first = _max_rel_diff(s, v[P_S0])
    beta = v["derived.thermal.beta_eff_per_k"]
    d_expansion_coefficient_dtemp_per_k2 = v["derived.optics.alpha_l_slope_eff_per_k2"]
    # second-order identity — (lambda/n_g)(d2n_eff/dT2 + n_eff dalpha_L/dT) = s0 beta, relative to |s0|*max(|beta|, 1e-6)
    ds = (lam / v[P_NG]) * (
        v["derived.optics.d2n_eff_dt2_per_k2"]
        + v["derived.optics.n_eff_phase"] * d_expansion_coefficient_dtemp_per_k2
    )
    scale = np.abs(v[P_S0]) * np.maximum(np.abs(beta), 1e-6)
    r_second = float(np.max(np.abs(ds - v[P_S0] * beta) / scale))
    return max(r_first, r_second)


P_FSR_SPAN = "derived.heater.p_fsr_span_m"      # FSR_lambda of the P_FSR measurement (m)


# return the wavelength FSR in m at the heater measurement wavelength.
# use the stated reference wavelength when present.
# this removes the line's wavelength-squared scaling from the heater anchor.
# otherwise use each ring's assigned line.
# record the span for the heater efficiency and integral solve.
def _p_fsr_span(ctx: RelationContext):
    if ctx.known(P_PFSR_LAM):
        wavelength_m = ctx.vals[P_PFSR_LAM]
        span = wavelength_m * wavelength_m * ctx.vals["derived.optics.fsr_hz"] / C0
        ctx.set(P_FSR_SPAN, span, "R2_heater_efficiency", ("derived.optics.fsr_hz", P_PFSR_LAM),
                "FSR_lambda at the P_FSR reference wavelength = lambda_ref^2 FSR/c",
                tex=r"\Delta\lambda_{\mathrm{FSR,meas}} = \frac{\lambda_{\mathrm{meas}}^2}{c}\,\Delta f_{\mathrm{FSR}}",
                eq="0.2")
    else:
        span = ctx.vals["derived.optics.fsr_m"]
        ctx.set(P_FSR_SPAN, span, "R2_heater_efficiency", ("derived.optics.fsr_m",),
                "FSR_lambda at the ring's line (no ring.heater.p_fsr_ref_wavelength_nm)",
                tex=r"\Delta\lambda_{\mathrm{FSR,meas}} = \Delta\lambda_{\mathrm{FSR}}\ \text{(at the ring's line)}")
    return span


# connect heater power per FSR with tuning efficiency in m/W.
# `efficiency = FSR_span_m / P_FSR`.
# use the FSR span at the measurement wavelength.
# solve the missing member or check a fully specified pair.
def _solve_r2_heater_efficiency(ctx: RelationContext) -> None:
    name = "R2_heater_efficiency"
    span_m = _p_fsr_span(ctx)
    span_path = P_FSR_SPAN
    have_power, have_efficiency = ctx.known(P_PFSR), ctx.known(P_EFF)
    if have_power and have_efficiency:
        residual = _max_rel_diff(ctx.vals[P_EFF] * ctx.vals[P_PFSR], span_m)

        def recompute(m):
            if m == P_EFF:
                ctx.set(P_EFF, span_m / ctx.vals[P_PFSR], name, (span_path, P_PFSR), "eff = FSR/P_FSR", tex=_TEX_EFF)
            else:
                ctx.set(P_PFSR, span_m / ctx.vals[P_EFF], name, (span_path, P_EFF), "P_FSR = FSR/eff", tex=_TEX_PFSR)
        _resolve_overdetermined(ctx, name, residual, [P_PFSR, P_EFF], recompute)
    elif have_power:
        ctx.set(P_EFF, span_m / ctx.vals[P_PFSR], name, (span_path, P_PFSR),
                "efficiency = FSR_lambda / P_FSR (P_FSR is the anchor; FSR_lambda of the P_FSR measurement)",
                tex=_TEX_EFF)
    elif have_efficiency:
        ctx.set(P_PFSR, span_m / ctx.vals[P_EFF], name, (span_path, P_EFF), "P_FSR = FSR_lambda/efficiency",
                tex=_TEX_PFSR)
    else:
        raise UnderdeterminedError(f"{name}: ring.heater.p_fsr_mw (the heater anchor) is required")


# derive the lock temperature and heater-to-ring thermal resistance in K/W.
# heating red-shifts resonance.
# take the cold offset modulo one FSR to select the nearest resonance that heating can reach.
# integrate the temperature sensitivity from the offset reference temperature to find the lock temperature.
# `lock_slope` sets resistance to efficiency divided by sensitivity at lock.
# `fsr_integral` instead finds the temperature rise for one full FSR at the measurement temperature, then divides by the measured heater power per FSR.
# at a fixed measurement wavelength, this removes the assigned line's scaling.
def _solve_r2_heater_z(ctx: RelationContext) -> None:
    name = "R2_heater_z"
    s0, t0 = ctx.vals[P_S0], ctx.vals[P_T0]
    beta = ctx.vals["derived.thermal.beta_eff_per_k"]
    t_ref = ctx.vals[P_OFFSET_T]
    # heating red-shifts resonance.
    # modulo one FSR selects the nearest reachable order when the sampled offset is negative or exceeds an FSR.
    offset_mod_fsr = np.mod(ctx.vals[P_OFFSET], ctx.vals["derived.optics.fsr_m"])
    ctx.set("derived.optics.lock_offset_m", offset_mod_fsr, name, (P_OFFSET, "derived.optics.fsr_m"),
            "resonance_offset mod FSR_lambda (heater-reachable order)",
            tex=r"\delta_0 \bmod \Delta\lambda_{\mathrm{FSR}}\ \text{(heater-reachable order)}")
    try:
        t_lock = solve_t_for_shift(t_ref, offset_mod_fsr, t0, s0, beta)
    except ValueError as e:
        raise ValueError(f"{name}: T_lock: {e}") from None
    ctx.set(P_TLOCK, t_lock, name, ("derived.optics.lock_offset_m", P_OFFSET_T, P_S0, P_T0, P_BETA),
            "int_{T_ref}^{T_lock} s(T) dT = resonance_offset mod FSR_lambda",
            tex=r"\int_{T_{\mathrm{ref}}}^{T_{\mathrm{lock}}} s(T)\,\mathrm{d}T = "
                r"\delta_0 \bmod \Delta\lambda_{\mathrm{FSR}}")
    s_lock = s0 * (1.0 + beta * (t_lock - t0))
    ctx.set("derived.thermal.s_lock_m_per_k", s_lock, name, (P_S0, P_T0, P_BETA, P_TLOCK), "s(T_lock)",
            tex=r"s(T_{\mathrm{lock}}) = s_0\,\bigl(1 + \beta_T\,(T_{\mathrm{lock}} - T_0)\bigr)")
    # P_FSR spans a full resonance order. Integrating the slope over that sweep gives its temperature rise.
    if not ctx.known(P_PFSR_T):
        raise UnderdeterminedError(f"{name}: fsr_integral needs ring.heater.p_fsr_ref_temp_c")
    t_meas = ctx.vals[P_PFSR_T]
    t_hot = solve_t_for_shift(t_meas, ctx.vals[P_FSR_SPAN], t0, s0, beta)
    ctx.set("derived.thermal.dt_fsr_k", t_hot - t_meas, name, (P_FSR_SPAN, P_PFSR_T, P_S0, P_T0, P_BETA),
            "int_{T_meas}^{T_meas+dT} s dT = FSR_lambda of the P_FSR measurement",
            tex=r"\int_{T_{\mathrm{meas}}}^{T_{\mathrm{meas}} + \Delta T_{\mathrm{FSR}}} s(T)\,\mathrm{d}T = "
                r"\Delta\lambda_{\mathrm{FSR,meas}}")
    resistance_k_per_w = (t_hot - t_meas) / ctx.vals[P_PFSR]
    formula = "Z_heater->ring(0) = dT_FSR / P_FSR"
    formula_tex, eq = r"R_{\mathrm{th}} = \frac{\Delta T_{\mathrm{FSR}}}{P_{\mathrm{FSR}}}", "2.12"
    inputs = ("derived.thermal.dt_fsr_k", P_PFSR)
    if ctx.known(P_Z):
        residual = _max_rel_diff(ctx.vals[P_Z], resistance_k_per_w)
        _resolve_overdetermined(ctx, name, residual, [P_Z],
                                lambda m: ctx.set(P_Z, resistance_k_per_w, name, inputs, formula, tex=formula_tex,
                                    eq=eq))
    else:
        ctx.set(P_Z, resistance_k_per_w, name, inputs, formula, tex=formula_tex, eq=eq)


# check heater efficiency, lock temperature, and thermal resistance closure.
def _residual_r2_heater(v: dict) -> float:
    span = v.get(P_FSR_SPAN, v["derived.optics.fsr_m"])
    r_eff = _max_rel_diff(v[P_EFF] * v[P_PFSR], span)
    s0, t0, beta = v[P_S0], v[P_T0], v["derived.thermal.beta_eff_per_k"]
    shift = integral_s(v[P_TLOCK], t0, s0, beta) - integral_s(v[P_OFFSET_T], t0, s0, beta)
    r_lock = float(np.max(np.abs(shift - np.mod(v[P_OFFSET], v["derived.optics.fsr_m"])) / v["derived.optics.fsr_m"]))
    t_meas = v[P_PFSR_T]
    shift = integral_s(t_meas + v[P_Z] * v[P_PFSR], t0, s0, beta) - integral_s(t_meas, t0, s0, beta)
    r_z = _max_rel_diff(shift, span)
    return max(r_eff, r_lock, r_z)
