# Use resonance order and free spectral range to determine the nominal ring geometry.
from __future__ import annotations

from functools import partial

import numpy as np

from mrm.params.device_relations.quantities import (
    _EXACT_RTOL,
    _TEX_FSR,
    _TEX_NG,
    _TEX_R,
    _TWO_PI,
    P_FSR_NM,
    P_FSR_THZ,
    P_NEFF,
    P_NG,
    P_ORDER,
    P_RADIUS,
    OverdeterminedError,
    RelationContext,
    UnderdeterminedError,
    validation_relative_difference,
    helper_weakest_anchor,
    solver_redundant_relation,
)
from mrm.units import C0


# return the given FSR in Hz and its config path, or two None values.
# Choose the stronger measurement, preferring frequency if the two have equal evidence.
# convert a wavelength FSR at the assigned laser line using `FSR_hz = c * FSR_m / wavelength_m**2`.
def helper_frequency_anchor(
    ctx: RelationContext,  # ctx = device (mixed SI units) - known measurements, solved values and their provenance for the current devices - type RelationContext
) -> tuple[
    np.ndarray | None,  # return[0] = spacing (Hz) - selected measurement with the device broadcast shape, absent if neither FSR is given - type np.ndarray | None
    str | None,  # return[1] = source (1) - path of that measurement or None when geometry supplies the FSR - type str | None
]:
    measured_hz = ctx.helper_has_value(P_FSR_THZ)
    measured_m = ctx.helper_has_value(P_FSR_NM)
    # The same spacing can be specified in either unit. Keep the more reliable source when both are present.
    if measured_hz and measured_m:
        # A tie retains the direct frequency measurement, which needs no reference wavelength to interpret it.
        measured_hz = helper_weakest_anchor(ctx, (P_FSR_NM, P_FSR_THZ)) == P_FSR_NM
    # The optical round-trip equation consumes frequency spacing in hertz.
    if measured_hz:
        # Preserve the selected source path alongside the value used in the solver.
        return (
            ctx.vals[P_FSR_THZ],
            P_FSR_THZ,
        )
    # A wavelength interval measures the same local frequency spacing at its reference line.
    if measured_m:
        wavelength_m = ctx.vals["derived.optics.lambda_line_m"]
        # The magnitude of the local derivative df/dlambda is c/lambda².
        return (
            C0 * ctx.vals[P_FSR_NM] / (wavelength_m * wavelength_m),
            P_FSR_NM,
        )
    return (
        None,
        None,
    )


# Solve the circumference equation for the missing value or the input with the weakest evidence.
def solver_geometry_anchor(
    ctx: RelationContext,  # ctx = device (mixed SI units) - known measurements, solved values and their provenance for the current devices - type RelationContext
    fsr: np.ndarray,  # fsr = spacing (Hz) - free spectral range from the selected measurement, with the world and ring broadcast shape - type np.ndarray
    fsr_key: str,  # fsr_key = source (1) - preset path recording the selected FSR measurement and its units - type str scalar
    m: str,  # m = member (1) - path of the supplied quantity that must be replaced or the missing quantity to derive - type str scalar
) -> (
    None  # return = None - store the missing geometry value with the equation and its input measurements - type None
):
    name = "R3_geometry"
    # Solving for the mask radius requires a group index and a frequency spacing.
    if m == P_RADIUS:
        # Divide the round-trip optical length c/FSR by group index and by one circumference in radians.
        ctx.packing_derived_value(P_RADIUS, C0 / (ctx.vals[P_NG] * fsr * _TWO_PI), name, (P_NG, fsr_key), "R = c/(2 pi n_g FSR)",
                tex=_TEX_R, eq="5.14")
    # With a measured radius, the group index is the remaining unknown.
    elif m == P_NG:
        # Divide the light travel distance in one round trip by the physical circumference.
        ctx.packing_derived_value(P_NG, C0 / (fsr * _TWO_PI * ctx.vals[P_RADIUS]), name, (P_RADIUS, fsr_key), "n_g = c/(FSR * 2 pi R)",
            tex=_TEX_NG,
                eq="5.14")
    else:
        # Given radius and group index, the reciprocal of the round-trip time is the frequency spacing.
        recomputed_fsr_hz = C0 / (ctx.vals[P_NG] * (_TWO_PI * ctx.vals[P_RADIUS]))
        # Retain the units of the FSR that the preset actually supplied.
        if fsr_key == P_FSR_THZ:
            ctx.packing_derived_value(P_FSR_THZ, recomputed_fsr_hz, name, (P_NG, P_RADIUS), "FSR = c/(n_g 2 pi R)",
                    tex=r"\Delta f_{\mathrm{FSR}} = \frac{c}{n_g\, 2\pi R}", eq="5.14")
        else:
            # The wavelength equivalent is frequency spacing times lambda²/c at the assigned line.
            ctx.packing_derived_value(P_FSR_NM, recomputed_fsr_hz * ctx.vals["derived.optics.lambda_line_m"] ** 2 / C0, name, (P_NG, P_RADIUS),
                    "FSR_lambda = lambda^2/(n_g 2 pi R)",
                    tex=r"\Delta\lambda_{\mathrm{FSR}} = \frac{\lambda_L^2}{n_g\, 2\pi R}", eq="5.13")


# solve geometry and FSR, then derive length, mode order, and phase index.
# `FSR_hz = c / (n_g * 2*pi*R)` leaves one of radius, group index, or FSR free.
# with sampled geometry, hold the nominal mask radius.
# each device's FSR then follows its own group index.
# the cold resonance is line wavelength minus offset.
# round `n_eff * L / lambda_res` to get the nominal integer mode order.
# set `n_eff_phase = order * lambda_res / L` so this order resonates exactly at the configured cold resonance.
# the nominal correction is at most `lambda_res / (2*L)`, about 0.016.
# sampled devices keep the nominal order because their geometry Jacobians use a fixed reference radius and order.
def solver_ring_geometry(
    ctx: RelationContext,  # ctx = device (mixed SI units) - known measurements, solved values and their provenance for the current devices - type RelationContext
) -> (
    None  # return = None - save radius, circumference, mode order, corrected phase index and both forms of FSR - type None
):
    name = "R3_geometry"
    line_wavelength_m = ctx.vals["derived.optics.lambda_line_m"]
    # Two descriptions of one spacing must agree at the same reference wavelength.
    if ctx.helper_has_value(P_FSR_THZ) and ctx.helper_has_value(P_FSR_NM):
        fsr_frequency_hz = ctx.vals[P_FSR_THZ]
        # Convert the measured wavelength interval into frequency units before comparing it with the THz input.
        fsr_wavelength_hz = C0 * ctx.vals[P_FSR_NM] / (line_wavelength_m * line_wavelength_m)
        fsr_disagreement = validation_relative_difference(fsr_frequency_hz, fsr_wavelength_hz)
        # Use the preset's relative tolerance or the numerical comparison floor for the two measurements.
        if fsr_disagreement > max(ctx.tolerance.get(name, 0.0), _EXACT_RTOL):
            # A mismatch beyond that bound gives incompatible cold geometries.
            raise OverdeterminedError(f"{name}: fsr_thz and fsr_nm are both given and disagree by {fsr_disagreement:.3g}")
    fsr, fsr_key = helper_frequency_anchor(ctx)
    have_r, have_ng = ctx.helper_has_value(P_RADIUS), ctx.helper_has_value(P_NG)
    free = [m for m, h in ((P_RADIUS, have_r), (P_NG, have_ng), ("fsr", fsr is not None)) if not h]
    # One round-trip equation fixes one unknown among radius, group index and spacing.
    if len(free) > 1:
        # More free members leave a family of possible device geometries.
        raise UnderdeterminedError(f"{name}: {len(free)} of radius, n_g, FSR are free ({free}); give all but one")
    held = ctx.radius_hold is not None and free == [P_RADIUS]
    if held:
        # hold the nominal mask radius within each world.
        # let the device's FSR follow its own group index.
        ctx.packing_derived_value(P_RADIUS, np.asarray(ctx.radius_hold, float), name, (P_NG, fsr_key),
                "R = c/(2 pi n_g FSR) of the nominal-geometry device, held for every device of the world",
                "a geometry error moves n_g at a fixed mask radius, so the FSR follows the device's n_g",
                tex=_TEX_R + r"\ \text{(nominal-geometry device, held for the world)}",
                eq="5.14")
    # A fully specified ring supplies an additional check on the measurement consistency.
    elif not free:
        # The measured circumference times group index gives the optical path for that check.
        L = _TWO_PI * ctx.vals[P_RADIUS]
        residual = validation_relative_difference(fsr * ctx.vals[P_NG] * L / C0, 1.0)

        solver_redundant_relation(ctx, name, residual, [P_RADIUS, P_NG, fsr_key], partial(solver_geometry_anchor, ctx, fsr, fsr_key))
        fsr, fsr_key = helper_frequency_anchor(ctx)
    # With FSR given, the remaining unknown is radius or group index.
    elif free[0] != "fsr":
        solver_geometry_anchor(ctx, fsr, fsr_key, free[0])
    # A tolerance can reconcile two readings of one FSR. Preserve the preferred reading and expose the weaker one's solved value.
    if name in ctx.tolerance and ctx.helper_has_value(P_FSR_NM) and ctx.helper_has_value(P_FSR_THZ):
        if fsr_key == P_FSR_THZ:
            # Converting hertz to a wavelength span depends on the actual channel wavelength.
            ctx.packing_derived_value(P_FSR_NM, fsr * line_wavelength_m**2 / C0, name,
                (P_FSR_THZ, "derived.optics.lambda_line_m"), "FSR_lambda = FSR_frequency times lambda²/c",
                "the frequency measurement anchors the redundant wavelength span",
                tex=r"\Delta\lambda_{\mathrm{FSR}}=\Delta f_{\mathrm{FSR}}\lambda_L^2/c")
        else:
            # The selected wavelength span fixes the frequency using the slope of c/lambda at the laser line.
            ctx.packing_derived_value(P_FSR_THZ, fsr, name, (P_FSR_NM, "derived.optics.lambda_line_m"),
                "FSR_frequency = c times FSR_lambda / lambda²", "the wavelength measurement anchors the redundant frequency",
                tex=r"\Delta f_{\mathrm{FSR}}=c\Delta\lambda_{\mathrm{FSR}}/\lambda_L^2")
    R = ctx.vals[P_RADIUS]
    ng = ctx.vals[P_NG]
    # Circumference is the physical distance traversed on a round trip.
    L = _TWO_PI * R
    fsr_hz = C0 / (ng * L)
    # inherit the given FSR provenance because it anchors the geometry solve.
    # a held radius also needs the device's group-index provenance.
    inputs = (fsr_key, P_NG) if held else ((fsr_key,) if fsr is not None else (P_NG, P_RADIUS))
    # A wavelength anchor requires the channel-plan wavelength to determine a spacing in hertz.
    if fsr_key == P_FSR_NM:
        inputs += ("derived.optics.lambda_line_m",)
    ctx.packing_derived_value("derived.optics.length_m", L, name, (P_RADIUS,), "L = 2 pi R", tex=r"L = 2\pi R")
    ctx.packing_derived_value("derived.optics.fsr_hz", fsr_hz, name, inputs, "FSR = c/(n_g L)", tex=_TEX_FSR, eq="5.14")
    # Express the local mode spacing at the assigned laser line using the slope of wavelength versus frequency.
    ctx.packing_derived_value("derived.optics.fsr_m", fsr_hz * line_wavelength_m ** 2 / C0, name,
            ("derived.optics.fsr_hz", "derived.optics.lambda_line_m"), "FSR_lambda = lambda_line^2 FSR/c",
            tex=r"\Delta\lambda_{\mathrm{FSR}} = \frac{\lambda_L^2}{c}\,\Delta f_{\mathrm{FSR}}", eq="0.2, 5.13")
    # A preset without a measured FSR needs the solved value exposed under the usual frequency key.
    if fsr is None:
        ctx.packing_derived_value(P_FSR_THZ, fsr_hz, name, inputs, "FSR = c/(n_g L)", tex=_TEX_FSR, eq="5.14")
    # Group index times circumference divided by light speed gives the travel time in seconds.
    ctx.packing_derived_value("derived.optics.round_trip_time_s", ng * L / C0, name, inputs, "T_rt = n_g L/c = 1/FSR",
            tex=r"\tau_{\mathrm{rt}} = \frac{n_g L}{c} = \frac{1}{\Delta f_{\mathrm{FSR}}}", eq="3.31")
    # the order m, and the n_eff that puts order m exactly on the cold resonance
    if not ctx.helper_has_value(P_NEFF):
        raise UnderdeterminedError(f"{name}: ring.optics.n_eff is required")
    lam_res = ctx.vals["derived.optics.lambda_res_cold_m"]
    neff = ctx.vals[P_NEFF]
    if ctx.order_hold is not None:
        # keep the nominal order used by the geometry Jacobians.
        # adjust the phase index at this resonance.
        m = np.broadcast_to(np.asarray(ctx.order_hold, float), np.broadcast_shapes(np.shape(neff), np.shape(L)))
        m_formula, m_note = "m of the nominal-geometry device (fixed order)", \
            "a geometry error moves the resonance of the same mode order"
        m_tex, m_eq = r"m = m_{\text{nominal-geometry device}}\ \text{(fixed order)}", ""
    else:
        # The closest integer mode minimizes the nominal correction to the measured phase index.
        m = np.rint(neff * L / lam_res)
        m_formula, m_note = "m = round(n_eff L / lambda_res)", ""
        m_tex, m_eq = r"m = \mathrm{round}\!\left(\frac{n_{\mathrm{eff}} L}{\lambda_{r0}}\right)", "5.9"
    # A positive-wavelength travelling ring mode needs a positive integer order.
    if np.any(m < 1):
        # Report the smallest unrounded order so the conflicting radius or index can be traced.
        raise ValueError(f"{name}: resonance order below 1 (n_eff*L/lambda = {np.min(neff * L / lam_res):.3g})")
    ctx.packing_derived_value(P_ORDER, np.asarray(m).astype(np.int64), name, (P_NEFF, "derived.optics.length_m", "derived.optics.lambda_res_cold_m"), m_formula, m_note,
            tex=m_tex, eq=m_eq)
    # Choose the phase index that fits exactly m wavelengths into the circumference.
    neff_phase = m * lam_res / L
    ctx.packing_derived_value("derived.optics.n_eff_phase", neff_phase, name, (P_ORDER, "derived.optics.length_m", "derived.optics.lambda_res_cold_m"),
            "n_eff_phase = m lambda_res / L (exact cold resonance at the configured offset)",
            tex=r"n_{\mathrm{eff,phase}} = \frac{m\,\lambda_{r0}}{L}", eq="5.9")
    ctx.packing_derived_value("derived.optics.n_eff_correction", neff_phase - neff, name, ("derived.optics.n_eff_phase", P_NEFF), "n_eff_phase - n_eff",
            "absorbs the order rounding; |x| <= lambda/(2L) for the nominal-geometry device (a device of a sampled "
            "geometry keeps that order, so its correction also holds the n_eff Jacobian's fixed-wavelength term)",
            tex=r"n_{\mathrm{eff,phase}} - n_{\mathrm{eff}}")


# return the largest FSR, phase-order, or circumference closure error.
def validation_geometry_residual(
    v: dict,  # v = values (mixed SI units) - supplied and derived arrays keyed by their physical parameter paths - type dict
) -> (
    float  # return = closure (1) - worst discrepancy in circumference, frequency spacing or phase closure - type float scalar
):
    L = v["derived.optics.length_m"]
    # A closed round trip has FSR times group-delay equal to one.
    r_fsr = validation_relative_difference(v["derived.optics.fsr_hz"] * v[P_NG] * L / C0, 1.0)
    r_order = validation_relative_difference(v["derived.optics.n_eff_phase"] * L, v[P_ORDER] * v["derived.optics.lambda_res_cold_m"])
    r_length = validation_relative_difference(L, _TWO_PI * v[P_RADIUS])
    return max(r_fsr, r_order, r_length)
