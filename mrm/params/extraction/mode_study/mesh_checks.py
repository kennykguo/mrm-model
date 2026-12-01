# Solve for the reference radius and measure uncertainty from the mesh and independent solver.
from __future__ import annotations

import functools
import time

import numpy as np

from mrm.params.extraction import common
from mrm.params.extraction.mode_study.extractor import Extractor
from mrm.params.extraction.mode_study.settings import CONV_QUANTITIES


# self-consistent radius (um) for the design FSR — r = c / (2 pi n_g,bent(r) FSR).
# it starts from the straight n_g and iterates with the bent n_g at the current radius (at most 6 passes, until the radius moves by less than 2e-5 um).
# returns r_ref_um and the iteration history.
def solver_reference_radius(
    ex: Extractor,  # ex = extractor (mixed units) - mode solver of the cross-section - type Extractor
    fsr_hz: float = common.FSR_DESIGN_HZ,  # fsr_hz = FSR (Hz) - design free spectral range - type float scalar
) -> (
    dict  # return = radius (mixed units) - r_ref_um in um, the iteration history and fsr_hz in Hz - type dict
):
    # start from the radius that the straight n_g gives.
    _, ng_straight, _ = ex.physics_group_index()
    radius_um = common.physics_radius_for_fsr_um(ng_straight, fsr_hz)
    history = [{"r_um": radius_um, "n_g_used": ng_straight, "from": "straight"}]
    # at most 6 passes with the bent n_g at the current radius.
    for _ in range(6):
        _, ng_bent, _ = ex.physics_group_index(R=radius_um)
        next_radius_um = common.physics_radius_for_fsr_um(ng_bent, fsr_hz)
        history.append({"r_um": next_radius_um, "n_g_used": ng_bent, "from": f"bent at {radius_um:.5f}"})
        # stop once the radius moves by less than 2e-5 um.
        if abs(next_radius_um - radius_um) < 2e-5:
            radius_um = next_radius_um
            # the radius has converged.
            break
        radius_um = next_radius_um
    return {"r_ref_um": radius_um, "iterations": history, "fsr_hz": fsr_hz}


# n_eff (straight, bent exact, bent isotropic), n_g, dn_eff/dT and the Si index weight on each mesh of the convergence series (settings.conv_scales), with a Richardson extrapolation of each quantity.
def validation_mesh_convergence(
    ex: Extractor,  # ex = extractor (mixed units) - mode solver with the convergence mesh scales - type Extractor
    R: float,  # R = R (um) - bend radius - type float scalar
) -> (
    dict  # return = convergence (mixed units) - rows per mesh scale and a Richardson record per quantity - type dict
):
    rows = []
    # solve every quantity on each mesh of the series.
    for scale in ex.settings.conv_scales:
        started = time.time()
        bent = ex.solver_mode(R=R, scale=scale)
        # h_core = 10 nm x scale, and w_si adds the slab weight only for a rib.
        row = {"scale": scale, "h_core_nm": 10.0 * scale, "ntri": ex.cache_problem(ex.xs, ex.assembly_window(bent=True), scale).ntri,
               "n_eff_straight": ex.physics_effective_index(scale=scale), "n_eff_bent": float(np.real(bent.n_eff)),
               "n_eff_bent_isotropic": ex.physics_effective_index(R=R, scale=scale, form="isotropic"),
               "n_g_bent": ex.physics_group_index(R=R, scale=scale)[1], "dneff_dt_bent": ex.physics_thermo_optic_slope(R=R, scale=scale),
               "w_si_pert": bent.physics_index_weight("core") + (bent.physics_index_weight("slab") if ex.xs.validation_is_rib else 0.0)}
        row["seconds"] = round(time.time() - started, 1)
        rows.append(row)
        common.io_log_progress(f"  conv scale {scale}: {row}")
    convergence = {"rows": rows}
    # extrapolate each quantity against h_core.
    for k in CONV_QUANTITIES:
        convergence[k] = common.validation_richardson_extrapolation([r["h_core_nm"] for r in rows], [r[k] for r in rows])
    return convergence


# distance of convergence level j from the production core element size.
def helper_level_distance(
    j: int,  # j = level (1) - index of the convergence level - type int scalar
    *,
    hs: list[float],  # hs = h_core (nm) - core element size of each convergence level - type list of float
    h_prod: float,  # h_prod = h_core (nm) - production core element size - type float scalar
) -> (
    float  # return = distance (nm) - |h_j - h_prod| - type float scalar
):
    # |h_j - h_prod|.
    return abs(hs[j] - h_prod)


# compare the production-mesh value with the extrapolated zero-mesh-size limit.
# bias = production value - Richardson limit.
# this is arithmetic on stored solves.
# `discretization_error` instead estimates the error of the finest mesh.
# the default production mesh is coarser, so these are different error measures.
# if no convergence order can be fitted, the limit falls back to the finest value.
# the production bias then measures its difference from that value.
# `finest_level_error` retains the separate estimate for the finest mesh.
def validation_production_mesh_bias(
    conv: dict,  # conv = convergence (mixed units) - record of validation_mesh_convergence - type dict
    production_scale: float,  # production_scale = mesh scale (1) - production mesh scale - type float scalar
    lam0_nm: float,  # lam0_nm = lambda_0 (nm) - design wavelength - type float scalar
    n_g: float,  # n_g = n_g (1) - bent group index at r_ref - type float scalar
) -> (
    dict  # return = bias (mixed units) - bias of each quantity, the resonance bias in nm and the relative r_ref bias - type dict
):
    # production h_core = 10 nm x scale.
    h_prod = 10.0 * production_scale
    rows = conv["rows"]
    out: dict = {"production_h_core_nm": h_prod, "finest_h_core_nm": min(r["h_core_nm"] for r in rows),
                 "quantities": {}}
    # compare each quantity at the production level with its limit.
    for k in CONV_QUANTITIES:
        r = conv.get(k)
        # a quantity without a convergence record is skipped.
        if not r:
            continue
        # i is the level closest to the production h_core.
        hs = [float(h) for h in r["h"]]
        i = min(range(len(hs)), key=functools.partial(helper_level_distance, hs=hs, h_prod=h_prod))
        # the production mesh must be one of the levels.
        if abs(hs[i] - h_prod) > 1e-6:
            raise ValueError(f"production h_core {h_prod} nm is not a level of the convergence series {hs}")
        # bias = production value - Richardson limit.
        bias = float(r["f"][i] - r["f0"])
        err = r.get("err")
        # the bias ratio to the finest-level error is None without that error.
        out["quantities"][k] = {"production_value": float(r["f"][i]), "richardson_f0": float(r["f0"]),
                                "order_p": r.get("p"), "monotone": r.get("monotone"), "bias": bias,
                                "finest_level_error": err,
                                "bias_over_finest_level_error": (abs(bias) / err) if err else None}
    nb = out["quantities"].get("n_eff_bent")
    # convert the n_eff bias to a resonance bias when it exists.
    if nb is not None:
        # lambda_res bias = lambda0 * bias(n_eff_bent) / n_g at fixed r_ref.
        out["lambda_res_bias_nm"] = lam0_nm * nb["bias"] / n_g
    ng = out["quantities"].get("n_g_bent")
    # convert the n_g bias to a relative r_ref bias when it exists.
    if ng is not None:
        out["r_ref_relative_bias"] = -ng["bias"] / n_g          # r_ref ~ 1/n_g at the fixed design FSR
    out["note"] = ("bias = f(production mesh) - f0 for the values reported in the data file; discretization_error "
                   "there is |f(finest) - f0|. lambda_res_bias_nm = lambda0 * bias(n_eff_bent) / n_g at fixed r_ref.")
    return out


# uncertainty of the Tidy3D n_eff cross-check (pure arithmetic on the `crosscheck` block of the data file).
# `crosscheck.delta` compares the FEM value with Tidy3D's Richardson limit.
# Tidy3D converges at about first order here (p 1.0-1.2 over 10 / 5 / 2.5 nm), so its finest grid is still 2e-3 to 4e-3 from that limit, and the limit depends on the fitted order.
# this function records, in the convention of the FEM's `discretization_error` — the distance of Tidy3D's finest grid to its limit, the limit of a first-order fit of the two finest grids, and the range of delta that follows.
# the bend SHIFT (bent - straight on the same grid) converges much faster and is the sharper check (`femwell_exact_bend_shift` against `tidy3d_bend_shift`).
# None without a Tidy3D block.
def validation_tidy3d_crosscheck_uncertainty(
    cc: dict | None,  # cc = cross-check (mixed units) - crosscheck block of the data file, or None - type dict | None
    lam0_nm: float,  # lam0_nm = lambda_0 (nm) - design wavelength - type float scalar
    n_g: float,  # n_g = n_g (1) - bent group index at r_ref - type float scalar
    fem_f0: float | None = None,  # fem_f0 = f0_FEM (1) - Richardson limit of the FEM bent n_eff, or None - type float | None
) -> (
    dict | None  # return = uncertainty (mixed units) - Tidy3D limits, delta range, order sensitivity and resonance equivalents in nm, or None without a Tidy3D block - type dict | None
):
    be = (cc or {}).get("bent_extrapolated")
    # without a Tidy3D block of at least two grids there is nothing to estimate.
    if not be or cc.get("tidy3d_n_eff") is None or len(be.get("f", [])) < 2:
        return None
    h, f = [float(v) for v in be["h"]], [float(v) for v in be["f"]]
    # first-order limit of the two finest grids - f0 = f1 - (f2 - f1) h1 / (h2 - h1).
    f0_p1 = f[0] - (f[1] - f[0]) * h[0] / (h[1] - h[0])
    # delta = FEM - Tidy3D limit for the fitted order and for first order.
    fem = float(cc["femwell_n_eff"])
    d_fit, d_p1 = fem - float(be["f0"]), fem - f0_p1
    # the order sensitivity is the distance between the two limits.
    spread = abs(float(be["f0"]) - f0_p1)
    shift_t = (cc.get("tidy3d_bend_shift") or [None])[-1]
    shift_f = cc.get("femwell_exact_bend_shift")
    # resonance equivalents are lambda0 * dn / n_g, and the bend-shift ratio needs both shifts.
    return {"tidy3d_grids_nm": h, "tidy3d_order_p": be.get("p"), "tidy3d_f0": float(be["f0"]),
            "tidy3d_finest_minus_f0": f[0] - float(be["f0"]), "tidy3d_f0_first_order": f0_p1,
            "delta_fitted_order": d_fit, "delta_first_order": d_p1,
            "delta_range": [min(d_fit, d_p1), max(d_fit, d_p1)],
            "order_sensitivity": spread,
            "delta_fem_richardson_f0": (float(fem_f0) - float(be["f0"])) if fem_f0 is not None else None,
            "lambda_res_equiv_nm": {"delta_fitted_order": lam0_nm * d_fit / n_g,
                                    "order_sensitivity": lam0_nm * spread / n_g,
                                    "tidy3d_finest_minus_f0": lam0_nm * (f[0] - float(be["f0"])) / n_g},
            "bend_shift_rel_diff": (shift_f / shift_t - 1.0) if (shift_t and shift_f) else None,
            "note": "delta = FEM - Tidy3D limit; the FEM matches Tidy3D within the Tidy3D extrapolation uncertainty "
                    "(order sensitivity; |finest - f0| is the conservative bound in the FEM's discretization_error "
                    "convention), not to |delta|. The bend shift is the sharper cross-check."}
