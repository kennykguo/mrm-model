# Use resonance order and free spectral range to determine the nominal ring geometry.
from __future__ import annotations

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
    P_OFFSET,
    P_ORDER,
    P_RADIUS,
    OverdeterminedError,
    RelationContext,
    UnderdeterminedError,
    _max_rel_diff,
    _resolve_overdetermined,
)
from mrm.units import C0


# return the given FSR in Hz and its config path, or two None values.
# prefer the frequency input.
# convert a wavelength FSR at the assigned laser line using `FSR_hz = c * FSR_m / wavelength_m**2`.
def _fsr_hz_from_given(ctx: RelationContext):
    wavelength_m = ctx.vals["derived.optics.lambda_line_m"]
    if ctx.known(P_FSR_THZ):
        return ctx.vals[P_FSR_THZ], P_FSR_THZ
    if ctx.known(P_FSR_NM):
        return C0 * ctx.vals[P_FSR_NM] / (wavelength_m * wavelength_m), P_FSR_NM
    return None, None


# solve geometry and FSR, then derive length, mode order, and phase index.
# `FSR_hz = c / (n_g * 2*pi*R)` leaves one of radius, group index, or FSR free.
# with sampled geometry, hold the nominal mask radius.
# each device's FSR then follows its own group index.
# the cold resonance is line wavelength minus offset.
# round `n_eff * L / lambda_res` to get the nominal integer mode order.
# set `n_eff_phase = order * lambda_res / L` so this order resonates exactly at the configured cold resonance.
# the nominal correction is at most `lambda_res / (2*L)`, about 0.016.
# sampled devices keep the nominal order because their geometry Jacobians use a fixed reference radius and order.
def _solve_r3_geometry(ctx: RelationContext) -> None:
    name = "R3_geometry"
    line_wavelength_m = ctx.vals["derived.optics.lambda_line_m"]
    if ctx.known(P_FSR_THZ) and ctx.known(P_FSR_NM):
        fsr_frequency_hz = ctx.vals[P_FSR_THZ]
        fsr_wavelength_hz = C0 * ctx.vals[P_FSR_NM] / (line_wavelength_m * line_wavelength_m)
        fsr_disagreement = _max_rel_diff(fsr_frequency_hz, fsr_wavelength_hz)
        if fsr_disagreement > max(ctx.tolerance.get(name, 0.0), _EXACT_RTOL):
            raise OverdeterminedError(f"{name}: fsr_thz and fsr_nm are both given and disagree by {fsr_disagreement:.3g}")
    fsr, fsr_key = _fsr_hz_from_given(ctx)
    have_r, have_ng = ctx.known(P_RADIUS), ctx.known(P_NG)
    free = [m for m, h in ((P_RADIUS, have_r), (P_NG, have_ng), ("fsr", fsr is not None)) if not h]
    if len(free) > 1:
        raise UnderdeterminedError(f"{name}: {len(free)} of radius, n_g, FSR are free ({free}); give all but one")
    held = ctx.radius_hold is not None and free == [P_RADIUS]
    if held:
        # hold the nominal mask radius within each world.
        # let the device's FSR follow its own group index.
        ctx.set(P_RADIUS, np.asarray(ctx.radius_hold, float), name, (P_NG, fsr_key),
                "R = c/(2 pi n_g FSR) of the nominal-geometry device, held for every device of the world",
                "a geometry error moves n_g at a fixed mask radius, so the FSR follows the device's n_g",
                tex=_TEX_R + r"\ \text{(nominal-geometry device, held for the world)}",
                eq="5.14")
    elif not free:
        L = _TWO_PI * ctx.vals[P_RADIUS]
        residual = _max_rel_diff(fsr * ctx.vals[P_NG] * L / C0, 1.0)

        def recompute(m):
            current_length_m = _TWO_PI * ctx.vals[P_RADIUS]
            if m == P_RADIUS:
                ctx.set(P_RADIUS, C0 / (ctx.vals[P_NG] * fsr * _TWO_PI), name, (P_NG, fsr_key), "R = c/(2 pi n_g FSR)",
                        tex=_TEX_R, eq="5.14")
            elif m == P_NG:
                ctx.set(P_NG, C0 / (fsr * current_length_m), name, (P_RADIUS, fsr_key), "n_g = c/(FSR * 2 pi R)",
                    tex=_TEX_NG,
                        eq="5.14")
            else:
                recomputed_fsr_hz = C0 / (ctx.vals[P_NG] * current_length_m)
                if fsr_key == P_FSR_THZ:
                    ctx.set(P_FSR_THZ, recomputed_fsr_hz, name, (P_NG, P_RADIUS), "FSR = c/(n_g 2 pi R)",
                            tex=r"\Delta f_{\mathrm{FSR}} = \frac{c}{n_g\, 2\pi R}", eq="5.14")
                else:
                    ctx.set(P_FSR_NM, recomputed_fsr_hz * line_wavelength_m ** 2 / C0, name, (P_NG, P_RADIUS),
                            "FSR_lambda = lambda^2/(n_g 2 pi R)",
                            tex=r"\Delta\lambda_{\mathrm{FSR}} = \frac{\lambda_L^2}{n_g\, 2\pi R}", eq="5.13")
        _resolve_overdetermined(ctx, name, residual, [P_RADIUS, P_NG, fsr_key], recompute)
        fsr, fsr_key = _fsr_hz_from_given(ctx)
    elif free[0] == P_RADIUS:
        ctx.set(P_RADIUS, C0 / (ctx.vals[P_NG] * fsr * _TWO_PI), name, (P_NG, fsr_key), "R = c/(2 pi n_g FSR)",
                tex=_TEX_R, eq="5.14")
    elif free[0] == P_NG:
        ctx.set(P_NG, C0 / (fsr * _TWO_PI * ctx.vals[P_RADIUS]), name, (P_RADIUS, fsr_key), "n_g = c/(FSR 2 pi R)",
                tex=_TEX_NG, eq="5.14")
    R = ctx.vals[P_RADIUS]
    ng = ctx.vals[P_NG]
    L = _TWO_PI * R
    fsr_hz = np.broadcast_to(C0 / (ng * L), np.broadcast_shapes(np.shape(ng), np.shape(L))).copy()
    # inherit the given FSR provenance because it anchors the geometry solve.
    # a held radius also needs the device's group-index provenance.
    inputs = (fsr_key, P_NG) if held else ((fsr_key,) if fsr is not None else (P_NG, P_RADIUS))
    ctx.set("derived.optics.length_m", L, name, (P_RADIUS,), "L = 2 pi R", tex=r"L = 2\pi R")
    ctx.set("derived.optics.fsr_hz", fsr_hz, name, inputs, "FSR = c/(n_g L)", tex=_TEX_FSR, eq="5.14")
    ctx.set("derived.optics.fsr_m", fsr_hz * line_wavelength_m ** 2 / C0, name,
            ("derived.optics.fsr_hz", "derived.optics.lambda_line_m"), "FSR_lambda = lambda_line^2 FSR/c",
            tex=r"\Delta\lambda_{\mathrm{FSR}} = \frac{\lambda_L^2}{c}\,\Delta f_{\mathrm{FSR}}", eq="0.2, 5.13")
    if fsr is None:
        ctx.set(P_FSR_THZ, fsr_hz, name, inputs, "FSR = c/(n_g L)", tex=_TEX_FSR, eq="5.14")
    ctx.set("derived.optics.round_trip_time_s", ng * L / C0, name, inputs, "T_rt = n_g L/c = 1/FSR",
            tex=r"\tau_{\mathrm{rt}} = \frac{n_g L}{c} = \frac{1}{\Delta f_{\mathrm{FSR}}}", eq="3.31")
    # the order m, and the n_eff that puts order m exactly on the cold resonance
    if not ctx.known(P_NEFF):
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
        m = np.rint(neff * L / lam_res)
        m_formula, m_note = "m = round(n_eff L / lambda_res)", ""
        m_tex, m_eq = r"m = \mathrm{round}\!\left(\frac{n_{\mathrm{eff}} L}{\lambda_{r0}}\right)", "5.9"
    if np.any(m < 1):
        raise ValueError(f"{name}: resonance order below 1 (n_eff*L/lambda = {np.min(neff * L / lam_res):.3g})")
    ctx.set(P_ORDER, np.asarray(m).astype(np.int64), name, (P_NEFF, P_RADIUS, P_OFFSET), m_formula, m_note,
            tex=m_tex, eq=m_eq)
    neff_phase = m * lam_res / L
    ctx.set("derived.optics.n_eff_phase", neff_phase, name, (P_ORDER, P_OFFSET, P_RADIUS),
            "n_eff_phase = m lambda_res / L (exact cold resonance at the configured offset)",
            tex=r"n_{\mathrm{eff,phase}} = \frac{m\,\lambda_{r0}}{L}", eq="5.9")
    ctx.set("derived.optics.n_eff_correction", neff_phase - neff, name, (P_NEFF,), "n_eff_phase - n_eff",
            "absorbs the order rounding; |x| <= lambda/(2L) for the nominal-geometry device (a device of a sampled "
            "geometry keeps that order, so its correction also holds the n_eff Jacobian's fixed-wavelength term)",
            tex=r"n_{\mathrm{eff,phase}} - n_{\mathrm{eff}}")


# return the largest FSR, phase-order, or circumference closure error.
def _residual_r3_geometry(v: dict) -> float:
    L = v["derived.optics.length_m"]
    r_fsr = _max_rel_diff(v["derived.optics.fsr_hz"] * v[P_NG] * L / C0, 1.0)
    r_order = _max_rel_diff(v["derived.optics.n_eff_phase"] * L, v[P_ORDER] * v["derived.optics.lambda_res_cold_m"])
    r_length = _max_rel_diff(L, _TWO_PI * v[P_RADIUS])
    return max(r_fsr, r_order, r_length)
