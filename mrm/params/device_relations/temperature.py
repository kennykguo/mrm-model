# Relate thermo-optic slope and curvature to the measured power for one free spectral range.
from __future__ import annotations

from functools import partial

import numpy as np
from numpy.typing import ArrayLike

from mrm.params.device_relations.quantities import (
    _LAMBDA_LINE,
    _TEX_EFF,
    _TEX_PFSR,
    P_ALPHA_L,
    P_ALPHA_L_SLOPE,
    P_BETA,
    P_DNDT,
    P_EFF,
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
    validation_relative_difference,
    solver_redundant_relation,
)
from mrm.units import C0
from mrm.params.device_relations.tuning_curve import physics_shift_from_ring_rise, solver_ring_rise_from_shift


# Add the rise on the measured positive-slope tuning curve to the starting ring temperature.
def solver_temperature_for_shift(
    t_start: ArrayLike,  # t_start = start (K) - absolute ring temperature before the shift, broadcast with the tuning coefficients - type ArrayLike
    shift: ArrayLike,  # shift = displacement (m) - requested resonance shift relative to the starting state - type ArrayLike
    t0: ArrayLike,  # t0 = reference (K) - temperature of the measured tuning slope, broadcast per device - type ArrayLike
    s0: ArrayLike,  # s0 = slope (m/K) - resonance tuning slope at the reference temperature - type ArrayLike
    beta: ArrayLike,  # beta = curvature (1/K) - fractional change in the tuning slope per kelvin - type ArrayLike
) -> (
    np.ndarray | np.float64  # return = temperature (K) - absolute endpoint on the positive tuning branch, with the broadcast input shape - type np.ndarray | np.float64
):
    rise = solver_ring_rise_from_shift(shift, s0_m_per_k=s0, beta_per_k=beta, t_ref_k=t0, t_base_k=t_start)
    # The root is a temperature difference. Device records store the absolute temperature in kelvin.
    return np.asarray(t_start) + rise


# read the fractional change in resonance slope per kelvin.
def helper_tuning_curvature(
    ctx: RelationContext,  # ctx = device (mixed SI units) - known measurements, solved values and their provenance for the current devices - type RelationContext
) -> (
    np.ndarray  # return = curvature (1/K) - fractional change of slope per kelvin with the device broadcast shape - type np.ndarray
):
    # The production tuning curve needs its slope change per kelvin to extrapolate from the reference temperature.
    if not ctx.helper_has_value(P_BETA):
        # An absent curvature cannot distinguish a flat slope from an unmeasured one.
        raise UnderdeterminedError("R1_thermo_optic: the curvature of the tuning law requires ring.thermal.dlambda_dt_beta_per_k")
    return ctx.vals[P_BETA]


# Derive the slope whose measurement is absent or has the weakest evidence.
def solver_tuning_anchor(
    ctx: RelationContext,  # ctx = device (mixed SI units) - known measurements, solved values and their provenance for the current devices - type RelationContext
    m: str,  # m = member (1) - path of the supplied quantity that must be replaced or the missing quantity to derive - type str scalar
) -> (
    None  # return = None - record either the measured resonance slope or its implied effective-index derivative - type None
):
    name = "R1_thermo_optic"
    wavelength_m = ctx.vals[_LAMBDA_LINE]
    ng = ctx.vals[P_NG]
    neff = ctx.vals["derived.optics.n_eff_phase"]
    alpha_l = ctx.vals[P_ALPHA_L]
    # Given an index derivative, reconstruct the measured wavelength slope.
    if m == P_S0:
        # Multiply the index and expansion contributions by wavelength divided by group index.
        ctx.packing_derived_value(
            P_S0,
            (wavelength_m / ng) * (ctx.vals[P_DNDT] + neff * alpha_l),
            name,
            (P_DNDT, P_NG, P_ALPHA_L, _LAMBDA_LINE, "derived.optics.n_eff_phase"),
            "s0 = (lambda/n_g)(dn_eff/dT + n_eff alpha_L)",
            tex=r"s_0 = \frac{\lambda_L}{n_g}\left(\frac{\partial n_{\mathrm{eff}}}{\partial T} + "
            r"n_{\mathrm{eff}}\,\alpha_L\right)",
            eq="3.43",
        )
    else:
        # The measured tuning slope includes expansion, so subtract that term to recover the index derivative.
        ctx.packing_derived_value(
            P_DNDT,
            ctx.vals[P_S0] * ng / wavelength_m - neff * alpha_l,
            name,
            (P_S0, P_NG, P_ALPHA_L, _LAMBDA_LINE, "derived.optics.n_eff_phase"),
            "dn_eff/dT = s0 n_g/lambda - n_eff alpha_L",
            tex=r"\partial n_{\mathrm{eff}}/\partial T = \frac{n_g}{\lambda_L}\,s_0 - "
            r"n_{\mathrm{eff}}\,\alpha_L",
            eq="3.43",
        )



# derive effective-index temperature slopes from the measured resonance slope.
# the anchor s0 is `d(lambda)/dT` at t0.
# resonance shifts through both index change and length expansion.
# subtract the expansion contribution to solve `dn_eff/dT = s0*n_g/lambda - n_eff*alpha_L`.
# second order uses beta and the expansion slope to derive `d2n_eff/dT2`.
def solver_thermo_optic_slopes(
    ctx: RelationContext,  # ctx = device (mixed SI units) - known measurements, solved values and their provenance for the current devices - type RelationContext
) -> (
    None  # return = None - store the index derivatives consistent with the measured tuning and thermal expansion - type None
):
    name = "R1_thermo_optic"
    wavelength_m = ctx.vals["derived.optics.lambda_line_m"]
    ng = ctx.vals[P_NG]
    neff = ctx.vals["derived.optics.n_eff_phase"]
    alpha_l = ctx.vals[P_ALPHA_L]
    # The measured slope applies at a stated ring temperature.
    if not ctx.helper_has_value(P_T0):
        # Without that temperature the curve has no defined origin.
        raise UnderdeterminedError(f"{name}: ring.thermal.dlambda_dt_ref_ring_temp_c (T0) is required")
    # Read the fractional slope change before deriving the second index derivative.
    beta = helper_tuning_curvature(ctx)
    ctx.packing_derived_value(
        "derived.thermal.beta_eff_per_k",
        beta,
        name,
        (P_BETA,),
        "fractional change in resonance slope per kelvin",
        tex=r"\beta_T",
    )
    have_s, have_dn = ctx.helper_has_value(P_S0), ctx.helper_has_value(P_DNDT)
    # Two slope measurements overdetermine the first-order resonance equation.
    if have_s and have_dn:
        # Compute the wavelength shift predicted by the index and compare it in metres per kelvin.
        residual = validation_relative_difference((wavelength_m / ng) * (ctx.vals[P_DNDT] + neff * alpha_l), ctx.vals[P_S0])

        solver_redundant_relation(ctx, name, residual, [P_S0, P_DNDT], partial(solver_tuning_anchor, ctx))
    # The measured wavelength slope supplies the anchor for the usual device preset.
    elif have_s:
        solver_tuning_anchor(ctx, P_DNDT)
    else:
        # Neither contribution alone supplies the required measured tuning curve.
        raise UnderdeterminedError(
            f"{name}: ring.thermal.dlambda_dt_pm_per_k is the single thermo-optic anchor and "
            f"must be given (setting dn_eff_dt_per_k is a load error)"
        )
    d_expansion_coefficient_dtemp_per_k2 = ctx.vals[P_ALPHA_L_SLOPE]
    ctx.packing_derived_value(
        "derived.optics.alpha_l_slope_eff_per_k2",
        np.asarray(d_expansion_coefficient_dtemp_per_k2, float),
        name,
        (P_ALPHA_L_SLOPE,),
        "temperature derivative of the length expansion coefficient",
        tex=r"\mathrm{d}\alpha_L/\mathrm{d}T",
    )
    # Match the measured change of tuning slope after subtracting the change from length expansion.
    ctx.packing_derived_value(
        "derived.optics.d2n_eff_dt2_per_k2",
        ctx.vals[P_S0] * beta * ng / wavelength_m - neff * d_expansion_coefficient_dtemp_per_k2,
        name,
        (P_S0, P_BETA, P_NG, P_ALPHA_L_SLOPE, _LAMBDA_LINE, "derived.optics.n_eff_phase"),
        "d2n_eff/dT2 = s0 beta n_g/lambda - n_eff dalpha_L/dT",
        tex=r"\partial^2 n_{\mathrm{eff}}/\partial T^2 = \frac{n_g}{\lambda_L}\,s_0\,\beta_T - "
        r"n_{\mathrm{eff}}\,\frac{\mathrm{d}\alpha_L}{\mathrm{d}T}",
    )


# check the first- and second-order thermo-optic identities over the batch.
def validation_tuning_residual(
    v: dict,  # v = values (mixed SI units) - supplied and derived arrays keyed by their physical parameter paths - type dict
) -> (
    float  # return = closure (1) - largest first- or second-order thermo-optic discrepancy - type float scalar
):
    lam = v["derived.optics.lambda_line_m"]
    # Reconstruct the wavelength slope from the solved index slope and measured length expansion.
    s = (lam / v[P_NG]) * (v[P_DNDT] + v["derived.optics.n_eff_phase"] * v[P_ALPHA_L])
    r_first = validation_relative_difference(s, v[P_S0])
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
def assembly_measured_fsr_span(
    ctx: RelationContext,  # ctx = device (mixed SI units) - known measurements, solved values and their provenance for the current devices - type RelationContext
) -> (
    np.ndarray  # return = span (m) - wavelength interval covered by the measured heater power, with the ring and world broadcast shape - type np.ndarray
):
    # A heater measurement taken at a stated wavelength fixes the span there for all assigned lines.
    if ctx.helper_has_value(P_PFSR_LAM):
        wavelength_m = ctx.vals[P_PFSR_LAM]
        # Convert the ring's frequency spacing to a wavelength span with lambda²/c at the measurement wavelength.
        span = wavelength_m * wavelength_m * ctx.vals["derived.optics.fsr_hz"] / C0
        ctx.packing_derived_value(P_FSR_SPAN, span, "R2_heater_efficiency", ("derived.optics.fsr_hz", P_PFSR_LAM),
                "FSR_lambda at the P_FSR reference wavelength = lambda_ref^2 FSR/c",
                tex=r"\Delta\lambda_{\mathrm{FSR,meas}} = \frac{\lambda_{\mathrm{meas}}^2}{c}\,\Delta f_{\mathrm{FSR}}",
                eq="0.2")
    else:
        # Without a separate measurement wavelength use the span of each ring's assigned laser line.
        span = ctx.vals["derived.optics.fsr_m"]
        ctx.packing_derived_value(P_FSR_SPAN, span, "R2_heater_efficiency", ("derived.optics.fsr_m",),
                "FSR_lambda at the ring's line (no ring.heater.p_fsr_ref_wavelength_nm)",
                tex=r"\Delta\lambda_{\mathrm{FSR,meas}} = \Delta\lambda_{\mathrm{FSR}}\ \text{(at the ring's line)}")
    return span


# Use the measured full-FSR wavelength span to relate watts per FSR to metres per watt.
def solver_heater_anchor(
    ctx: RelationContext,  # ctx = device (mixed SI units) - known measurements, solved values and their provenance for the current devices - type RelationContext
    m: str,  # m = member (1) - path of the supplied quantity that must be replaced or the missing quantity to derive - type str scalar
) -> (
    None  # return = None - record heater watts per FSR or metres of tuning per watt - type None
):
    name = "R2_heater_efficiency"
    span_m = ctx.vals[P_FSR_SPAN]
    # Full-FSR power fixes tuning efficiency when the latter quantity is free.
    if m == P_EFF:
        # The wavelength moved divided by the watts required gives metres per watt.
        ctx.packing_derived_value(P_EFF, span_m / ctx.vals[P_PFSR], name, (P_FSR_SPAN, P_PFSR), "eff = FSR/P_FSR", tex=_TEX_EFF)
    else:
        # When efficiency is given, divide the target span by that efficiency to recover the watts required.
        ctx.packing_derived_value(P_PFSR, span_m / ctx.vals[P_EFF], name, (P_FSR_SPAN, P_EFF), "P_FSR = FSR/eff", tex=_TEX_PFSR)


# connect heater power per FSR with tuning efficiency in m/W.
# `efficiency = FSR_span_m / P_FSR`.
# use the FSR span at the measurement wavelength.
# solve the missing member or check a fully specified pair.
def solver_heater_efficiency(
    ctx: RelationContext,  # ctx = device (mixed SI units) - known measurements, solved values and their provenance for the current devices - type RelationContext
) -> (
    None  # return = None - solve the full-FSR power and efficiency pair for the measured wavelength span - type None
):
    name = "R2_heater_efficiency"
    span_m = assembly_measured_fsr_span(ctx)
    have_power, have_efficiency = ctx.helper_has_value(P_PFSR), ctx.helper_has_value(P_EFF)
    # Two heater measurements must describe the same wavelength sweep.
    if have_power and have_efficiency:
        # Efficiency times measured full-FSR power predicts the measured wavelength span.
        residual = validation_relative_difference(ctx.vals[P_EFF] * ctx.vals[P_PFSR], span_m)

        solver_redundant_relation(ctx, name, residual, [P_PFSR, P_EFF], partial(solver_heater_anchor, ctx))
    # Full-FSR power supplies the missing efficiency.
    elif have_power:
        solver_heater_anchor(ctx, P_EFF)
    # A supplied tuning efficiency determines the missing full-FSR power.
    elif have_efficiency:
        solver_heater_anchor(ctx, P_PFSR)
    else:
        # The wavelength span alone cannot determine the required heater power.
        raise UnderdeterminedError(f"{name}: ring.heater.p_fsr_mw (the heater anchor) is required")


# derive the lock temperature and heater-to-ring thermal resistance in K/W.
# heating red-shifts resonance.
# take the cold offset modulo one FSR to select the nearest resonance that heating can reach.
# integrate the temperature sensitivity from the offset reference temperature to find the lock temperature.
# Integrating the tuning curve finds the temperature rise for one full FSR at the measurement temperature, then divides by the measured heater power per FSR.
# at a fixed measurement wavelength, this removes the assigned line's scaling.
def solver_heater_resistance(
    ctx: RelationContext,  # ctx = device (mixed SI units) - known measurements, solved values and their provenance for the current devices - type RelationContext
) -> (
    None  # return = None - store the heating needed for lock and the thermal resistance implied by the measured full-FSR sweep - type None
):
    name = "R2_heater_z"
    s0, t0 = ctx.vals[P_S0], ctx.vals[P_T0]
    beta = ctx.vals["derived.thermal.beta_eff_per_k"]
    t_ref = ctx.vals[P_OFFSET_T]
    # heating red-shifts resonance.
    # modulo one FSR selects the nearest reachable order when the sampled offset is negative or exceeds an FSR.
    offset_mod_fsr = np.mod(ctx.vals[P_OFFSET], ctx.vals["derived.optics.fsr_m"])
    ctx.packing_derived_value("derived.optics.lock_offset_m", offset_mod_fsr, name, (P_OFFSET, "derived.optics.fsr_m"),
            "resonance_offset mod FSR_lambda (heater-reachable order)",
            tex=r"\delta_0 \bmod \Delta\lambda_{\mathrm{FSR}}\ \text{(heater-reachable order)}")
    # Find the lock temperature on the positive-slope branch reached by heating.
    try:
        t_lock = solver_temperature_for_shift(t_ref, offset_mod_fsr, t0, s0, beta)
    except ValueError as e:
        # Identify the lock calculation in the diagnostic for an unreachable shift.
        raise ValueError(f"{name}: T_lock: {e}") from None
    ctx.packing_derived_value(P_TLOCK, t_lock, name, ("derived.optics.lock_offset_m", P_OFFSET_T, P_S0, P_T0, P_BETA),
            "int_{T_ref}^{T_lock} s(T) dT = resonance_offset mod FSR_lambda",
            tex=r"\int_{T_{\mathrm{ref}}}^{T_{\mathrm{lock}}} s(T)\,\mathrm{d}T = "
                r"\delta_0 \bmod \Delta\lambda_{\mathrm{FSR}}")
    # Evaluate the measured tuning slope at the absolute temperature where this ring locks.
    s_lock = s0 * (1.0 + beta * (t_lock - t0))
    ctx.packing_derived_value("derived.thermal.s_lock_m_per_k", s_lock, name, (P_S0, P_T0, P_BETA, P_TLOCK), "s(T_lock)",
            tex=r"s(T_{\mathrm{lock}}) = s_0\,\bigl(1 + \beta_T\,(T_{\mathrm{lock}} - T_0)\bigr)")
    # P_FSR spans a full resonance order. Integrating the slope over that sweep gives its temperature rise.
    if not ctx.helper_has_value(P_PFSR_T):
        raise UnderdeterminedError(f"{name}: the full-FSR heater measurement needs ring.heater.p_fsr_ref_temp_c")
    t_meas = ctx.vals[P_PFSR_T]
    temperature_rise = solver_ring_rise_from_shift(ctx.vals[P_FSR_SPAN], s0_m_per_k=s0, beta_per_k=beta, t_ref_k=t0, t_base_k=t_meas)
    ctx.packing_derived_value("derived.thermal.dt_fsr_k", temperature_rise, name, (P_FSR_SPAN, P_PFSR_T, P_S0, P_T0, P_BETA),
            "int_{T_meas}^{T_meas+dT} s dT = FSR_lambda of the P_FSR measurement",
            tex=r"\int_{T_{\mathrm{meas}}}^{T_{\mathrm{meas}} + \Delta T_{\mathrm{FSR}}} s(T)\,\mathrm{d}T = "
                r"\Delta\lambda_{\mathrm{FSR,meas}}")
    # Divide the integrated full-FSR rise in kelvin by its measured heater power in watts.
    resistance_k_per_w = temperature_rise / ctx.vals[P_PFSR]
    formula = "Z_heater->ring(0) = dT_FSR / P_FSR"
    # Attach the thermal-resistance equation to the number shown by the parameter inspector.
    formula_tex, eq = r"R_{\mathrm{th}} = \frac{\Delta T_{\mathrm{FSR}}}{P_{\mathrm{FSR}}}", "2.12"
    inputs = ("derived.thermal.dt_fsr_k", P_PFSR)
    # A separately supplied thermal resistance makes the full-FSR measurement a consistency check.
    if ctx.helper_has_value(P_Z):
        residual = validation_relative_difference(ctx.vals[P_Z], resistance_k_per_w)
        solver_redundant_relation(ctx, name, residual, [P_Z],
                                partial(ctx.packing_derived_value, value=resistance_k_per_w, relation=name, inputs=inputs,
                                        formula=formula, tex=formula_tex, eq=eq))
    else:
        # With resistance free, the full-FSR heating experiment fixes it directly.
        ctx.packing_derived_value(P_Z, resistance_k_per_w, name, inputs, formula, tex=formula_tex, eq=eq)


# check heater efficiency, lock temperature, and thermal resistance closure.
def validation_heater_residual(
    v: dict,  # v = values (mixed SI units) - supplied and derived arrays keyed by their physical parameter paths - type dict
) -> (
    float  # return = closure (1) - largest error in the lock displacement or full-FSR thermal tuning - type float scalar
):
    span = v.get(P_FSR_SPAN, v["derived.optics.fsr_m"])
    # The independently stored efficiency and power should predict the measured wavelength span.
    r_eff = validation_relative_difference(v[P_EFF] * v[P_PFSR], span)
    s0, t0, beta = v[P_S0], v[P_T0], v["derived.thermal.beta_eff_per_k"]
    shift = physics_shift_from_ring_rise(v[P_TLOCK] - v[P_OFFSET_T], s0_m_per_k=s0, beta_per_k=beta, t_ref_k=t0, t_base_k=v[P_OFFSET_T])
    r_lock = float(np.max(np.abs(shift - np.mod(v[P_OFFSET], v["derived.optics.fsr_m"])) / v["derived.optics.fsr_m"]))
    t_meas = v[P_PFSR_T]
    # Evaluate the shift produced by the saved thermal resistance over one full-FSR power sweep.
    shift = physics_shift_from_ring_rise(v[P_Z] * v[P_PFSR], s0_m_per_k=s0, beta_per_k=beta, t_ref_k=t0, t_base_k=t_meas)
    r_z = validation_relative_difference(shift, span)
    return max(r_eff, r_lock, r_z)

# Compare the full-FSR wavelength span with heater watts times the tuning efficiency.
def validation_heater_efficiency(
    v: dict,  # v = values (mixed SI units) - supplied and derived arrays keyed by their physical parameter paths - type dict
) -> (
    float  # return = closure (1) - relative error in the product of full-FSR power and heater efficiency - type float scalar
):
    # Full-FSR heater watts times metres per watt should reproduce the measured span in metres.
    return validation_relative_difference(v[P_EFF] * v[P_PFSR], v[P_FSR_SPAN])
