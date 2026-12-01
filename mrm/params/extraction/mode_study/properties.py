# Derive dispersion, temperature sensitivity, confinement and loss from the fields.
from __future__ import annotations

import math
import time

import numpy as np

from mrm.params.extraction import common
from mrm.params.extraction.mode_study.extractor import Extractor, solver_slab_neff
from mrm.units import T0_K


# bent n_eff over the wavelength grid (nm) at radius R (um) and T_ref, with polynomial fits about lambda0.
# poly2 holds c0, c1, c2 of n_eff = c0 + c1 d + c2 d^2 with d = lambda - lambda0 in nm (poly3 to third order), and the largest residuals of the quadratic fit.
def physics_wavelength_sweep(
    ex: Extractor,
    R: float,
) -> dict:
    lam_nm = np.array(ex.settings.lam_grid_nm, float)
    if ex.xs.lam0_um != common.LAM0_UM:                    # de Cea - +-50 nm about its own lambda0
        lam_nm = np.round(ex.xs.lam0_um * 1e3 + (lam_nm - 1310.0), 3)
    n_eff = np.array([ex.physics_effective_index(lam=l * 1e-3, R=R) for l in lam_nm])
    dlam_nm = lam_nm - ex.lam0_um * 1e3
    poly2 = np.polyfit(dlam_nm, n_eff, 2)[::-1]                    # c0 + c1 d + c2 d^2
    poly3 = np.polyfit(dlam_nm, n_eff, 3)[::-1]
    fit = poly2[0] + poly2[1] * dlam_nm + poly2[2] * dlam_nm ** 2
    within_20nm = np.abs(dlam_nm) <= 20.0
    return {"lambda_nm": lam_nm.tolist(), "n_eff": n_eff.tolist(), "poly2": poly2.tolist(), "poly3": poly3.tolist(),
            "poly2_max_residual": float(np.max(np.abs(fit - n_eff))),
            "poly2_max_residual_within_20nm": (float(np.max(np.abs((fit - n_eff)[within_20nm])))
                                               if within_20nm.any() else None)}


# at each temperature of settings.t_list_c (C), at radius R (um) — n_eff, n_g, dn_eff/dT and dlambda/dT.
# dlambda/dT = (lambda / n_g) (dn_eff/dT + n_eff alpha_L), pm/K, with the substrate-clamped alpha_L of Si.
# the thermo-optic part alone is reported too.
# Also an n_eff(lambda, T) table on five wavelengths (one with --quick).
def physics_thermal_sweep(
    ex: Extractor,
    R: float,
) -> dict:
    from mrm import materials
    rows = []
    for tc in ex.settings.t_list_c:
        t_k = tc + T0_K
        n0, n_g, n_g_err = ex.physics_group_index(t_k=t_k, R=R)
        dndt = ex.physics_thermo_optic_slope(t_k=t_k, R=R)
        alpha_l = float(materials.physics_silicon_expansion_coefficient(t_k))
        dlam_dt_pm = ex.lam0_um * 1e3 / n_g * (dndt + n0 * alpha_l) * 1e3          # pm/K
        dlam_dt_to_pm = ex.lam0_um * 1e3 / n_g * dndt * 1e3
        sigma_si = float(materials.physics_silicon_slope_uncertainty(t_k))
        rows.append({"t_c": tc, "n_eff": n0, "n_g": n_g, "dneff_dt_per_k": dndt, "alpha_l_per_k": alpha_l,
                     "dlambda_dt_pm_per_k": dlam_dt_pm, "dlambda_dt_thermo_optic_only_pm_per_k": dlam_dt_to_pm,
                     "sigma_dn_si_dt_per_k": sigma_si})
        common.io_log_progress(f"  T={tc} C: n_eff {n0:.6f} n_g {n_g:.5f} dn/dT {dndt:.4e} dl/dT {dlam_dt_pm:.3f} pm/K")
    lam_table_nm = [1260.0, 1285.0, 1310.0, 1335.0, 1360.0] if not ex.settings.quick else [1310.0]
    if ex.xs.lam0_um != common.LAM0_UM:
        lam_table_nm = [round(ex.xs.lam0_um * 1e3 + (l - 1310.0), 3) for l in lam_table_nm]
    table = [[ex.physics_effective_index(lam=l * 1e-3, t_k=tc + T0_K, R=R) for tc in ex.settings.t_list_c] for l in lam_table_nm]
    return {"rows": rows, "table": {"lambda_nm": lam_table_nm, "t_c": list(ex.settings.t_list_c), "n_eff": table}}


# index weights dn_eff/dn_i at radius R (um, None = straight) and t_k (K), with their checks.
# `fd` — central differences (the reported values).
# `perturbation` — the first-order overlap of the same mode.
# the identity sum_i n_g,i dn_eff/dn_i = n_g (material group indices n_g,i) checks the weights against the FD
# group index.
# `identity_residual` is the difference.
def physics_index_weight_block(
    ex: Extractor,
    R: float | None,
    t_k: float | None = None,
) -> dict:
    t_k = ex.t_ref_k if t_k is None else t_k
    weights = ex.physics_index_weights_fd(R=R, t_k=t_k)
    ng_material = common.physics_material_group_indices(ex.xs, ex.lam0_um, t_k)
    n0, ng, ngerr = ex.physics_group_index(R=R, t_k=t_k, rich=True)
    sum_ng_w = sum(ng_material[k] * weights[k] for k in weights)
    sol = ex.solver_mode(R=R, t_k=t_k)
    pert = {"si": sol.physics_index_weight("core") + (sol.physics_index_weight("slab") if ex.xs.validation_is_rib else 0.0),
            "box": sol.physics_index_weight("box"), "clad": sol.physics_index_weight("clad")}
    if "air" in sol.regions:
        pert["air"] = sol.physics_index_weight("air")
    # Euler identity without dispersion - sum n_i w_i = n_eff - lambda dn_eff/dlambda|_n
    n_material = common.physics_material_indices(ex.xs, ex.lam0_um, t_k)
    sum_n_w = sum(n_material[k] * weights[k] for k in weights)
    return {"fd": weights, "perturbation": pert, "n_g_material": {k: ng_material[k] for k in weights},
            "sum_ng_i_w_i": sum_ng_w,
            "n_g": ng, "identity_residual": sum_ng_w - ng, "n_g_fd_error": ngerr, "sum_n_i_w_i": sum_n_w,
            "fd_step": ex.settings.dn_idx}


# poynting power and electric-energy fractions per material, the Poynting mode area (um^2), the TE fraction
# and the power centroid x (um, positive = outer side) of one mode.
def physics_fractions_block(
    m: common.ModeSol,
    xs: common.XSec,
) -> dict:
    regs = ["core"] + (["slab"] if xs.validation_is_rib else []) + ["box", "clad"] + (["air"] if "air" in m.regions else [])
    power_fractions = {r: m.physics_power_fraction(r) for r in regs}
    energy_fractions = {r: m.physics_energy_fraction(r) for r in regs}
    out = {"power_fraction": {"si": power_fractions["core"] + power_fractions.get("slab", 0.0),
        "si_rib": power_fractions["core"],
                              "si_slab": power_fractions.get("slab", 0.0), "box": power_fractions["box"],
                                  "clad": power_fractions["clad"]},
           "energy_fraction": {"si": energy_fractions["core"] + energy_fractions.get("slab", 0.0),
               "box": energy_fractions["box"], "clad": energy_fractions["clad"]},
           "mode_area_um2": m.physics_mode_area_um2(), "te_fraction": m.physics_te_fraction(),
           "power_centroid_x_um": m.physics_centroid_x_um()}
    if "air" in m.regions:
        out["power_fraction"]["air"] = power_fractions["air"]
        out["energy_fraction"]["air"] = energy_fractions["air"]
    return out


# estimate bend and slab radiation loss in dB/cm using an absorbing PML.
# report the first successful configuration.
# with `full`, four more choices of PML strength, thickness, and window estimate the spread.
# loss below 1e-6 dB/cm is treated as numerical noise and reported as zero with an upper bound.
def physics_radiation_loss(
    ex: Extractor,
    R: float,
    *,
    family: str = "TE0",
    full: bool = True,
    n_guess: float | None = None,
    near: float | None = None,
) -> dict:
    cfgs = [(1.0, 2.0, 0.0)]
    if full:
        cfgs += [(1.0, 4.0, 0.0), (1.5, 2.0, 0.0), (1.0, 2.0, 1.0), (2.0, 3.0, 1.0)]
    rows = []
    for pml_um, a, extra in cfgs:
        try:
            m = ex.solver_mode(R=R, pml=True, pml_um=pml_um, pml_strength=a, extra_um=extra, family=family,
                        n_guess=n_guess, near=near, near_tol=0.03 if family != "TE0" else 0.005,
                        num_modes=10 if family != "TE0" else None)
            rows.append({"pml_um": pml_um, "strength": a, "extra_window_um": extra,
                         "n_eff_re": float(np.real(m.n_eff)), "n_eff_im": float(np.imag(m.n_eff)),
                         "alpha_db_per_cm": m.physics_loss_db_per_cm,
                         "x_max_um": ex.assembly_window(bent=True, pml=True, R=R, pml_um=pml_um, extra_um=extra).x_max})
        except RuntimeError as e:
            rows.append({"pml_um": pml_um, "strength": a, "extra_window_um": extra, "error": str(e)[:300]})
        common.io_log_progress(f"  PML {family} R={R:.3f}: {rows[-1]}")
    al = [r["alpha_db_per_cm"] for r in rows if "alpha_db_per_cm" in r]
    out = {"fem_pml": rows}
    floor = 1e-6     # dB/cm - below this the PML result is numerical noise (|Im n_eff| < 2e-12)
    if al:
        out["alpha_rad_db_per_cm"] = max(al[0], 0.0) if abs(al[0]) > floor else 0.0
        out["alpha_rad_upper_bound_db_per_cm"] = (float(max(abs(a) for a in al)) if max(abs(a) for a in al) < floor
                                                  else None)
        out["alpha_rad_spread_db_per_cm"] = float(max(al) - min(al)) if len(al) > 1 else None
        out["alpha_rad_rel_spread"] = (float((max(al) - min(al)) / abs(al[0])) if len(al) > 1 and abs(al[0]) > floor
                                       else None)
    return out


# tidy3D local-solver cross-check of n_eff at the same r_ref (um), straight and bent (the mean of +R and -R), on three grids with Richardson extrapolation.
# compared with the FEM values (exact and isotropic bend).
def validation_tidy3d_block(
    ex: Extractor,
    R: float,
    fem_bent: float,
    fem_straight: float,
    fem_iso: float,
) -> dict:
    rows = []
    for dl in ex.settings.tidy3d_dl:
        t0 = time.time()
        s = common.solver_tidy3d_mode(ex.xs, ex.lam0_um, ex.t_ref_k, dl_fine_um=dl,
                               half_width_um=max(2.0, ex.xs.width_nm * 5e-4 + 1.5), target_neff=fem_straight)
        b = common.solver_tidy3d_mode(ex.xs, ex.lam0_um, ex.t_ref_k, radius_um=R, dl_fine_um=dl,
                               half_width_um=max(2.0, ex.xs.width_nm * 5e-4 + 1.5), target_neff=fem_bent)
        rows.append({"dl_nm": dl * 1e3, "n_eff_straight": float(np.real(s["n_eff"])),
                     "n_eff_bent_mean": float(np.real(b["n_eff"])), "n_eff_bent_plusR": float(np.real(b["n_eff_plus"])),
                     "n_eff_bent_minusR": float(np.real(b["n_eff_minus"])), "cells": b["grid_cells"],
                     "seconds": round(time.time() - t0, 1)})
        common.io_log_progress(f"  tidy3d dl={dl}: {rows[-1]}")
    h = [r["dl_nm"] for r in rows]
    rs = common.validation_richardson_extrapolation(h, [r["n_eff_straight"] for r in rows])
    rb = common.validation_richardson_extrapolation(h, [r["n_eff_bent_mean"] for r in rows])
    shift_t = [r["n_eff_bent_mean"] - r["n_eff_straight"] for r in rows]
    return {"rows": rows, "straight_extrapolated": rs, "bent_extrapolated": rb,
            "tidy3d_bend_shift": shift_t, "femwell_exact_bend_shift": fem_bent - fem_straight,
            "femwell_isotropic_bend_shift": fem_iso - fem_straight,
            "tidy3d_n_eff": rb["f0"], "femwell_n_eff": fem_bent, "delta": fem_bent - rb["f0"],
            "delta_finest": fem_bent - rows[-1]["n_eff_bent_mean"], "same_r_ref": True,
            "r_ref_um": R}


# check whether TM0 and TE1 could produce additional ring resonances.
# solve straight and bent modes, then record confinement and radiation loss.
# a family that fails the guidance checks cannot provide a useful high-Q dip.
def validation_mode_families(
    ex: Extractor,
    R: float,
) -> dict:
    n = common.physics_material_indices(ex.xs, ex.lam0_um, ex.t_ref_k)
    n_slab = {p: solver_slab_neff(n["box"], n["si"], n["clad"], ex.xs.slab_nm * 1e-3, ex.lam0_um, p) if ex.xs.validation_is_rib else None
              for p in ("TE", "TM")}
    n_clad = max(n["clad"], n["box"])
    out = {"slab_te0_n_eff": n_slab["TE"], "slab_tm0_n_eff": n_slab["TM"], "cladding_index": n_clad}
    te0 = ex.physics_effective_index()
    mid = 0.5 * (te0 + n_clad)
    for fam in ("TM0", "TE1"):
        block = {}
        n_straight = None
        try:
            m = ex.solver_mode(family=fam, num_modes=12, n_guess=mid)
            n_straight = float(np.real(m.n_eff))
            block["straight"] = {"n_eff": n_straight, "n_g": ex.physics_group_index(family=fam, num_modes=12, n_guess=mid)[1],
                                 "te_fraction": m.physics_te_fraction(), "core_power_fraction": m.physics_power_fraction("core")}
        except RuntimeError as e:
            block["straight"] = {"found": False, "note": str(e)[:300]}
        if n_straight is not None:
            try:
                m = ex.solver_mode(family=fam, R=R, num_modes=12, n_guess=n_straight, near=n_straight, near_tol=0.03)
                n_bent = float(np.real(m.n_eff))
                rad_loss = physics_radiation_loss(ex, R, family=fam, full=False, n_guess=n_bent, near=n_bent)
                block["bent"] = {"n_eff": n_bent,
                                 "n_g": ex.physics_group_index(family=fam, R=R, num_modes=12, n_guess=n_bent, near=n_bent,
                                              near_tol=0.03)[1],
                                 "te_fraction": m.physics_te_fraction(), "core_power_fraction": m.physics_power_fraction("core"),
                                 "alpha_rad_db_per_cm": rad_loss.get("alpha_rad_db_per_cm"),
                                 "pml": rad_loss["fem_pml"]}
            except RuntimeError as e:
                block["bent"] = {"found": False, "note": str(e)[:300]}
        # guidance - straight, n_eff above the lateral radiation channel (the TE slab mode for a rib - TM0 and TE1 both leak into it below its index - the cladding for a strip) - bent, PML loss below 100 dB/cm
        n_channel = n_slab["TE"] if ex.xs.validation_is_rib else n_clad
        block["guided_straight"] = bool(n_straight is not None and n_straight > n_channel)
        a = block.get("bent", {}).get("alpha_rad_db_per_cm")
        block["guided_bent"] = bool(a is not None and a < 100.0)
        block["criterion"] = ("straight: n_eff above the lateral radiation channel (TE slab mode of a rib, cladding "
                              "of a strip); bent: FEM-PML radiation loss < 100 dB/cm (about the intrinsic loss of the "
                              "doped ring). A family that is not guided cannot form a resonance dip of useful Q.")
        out[fam] = block
    return out


# geometry Jacobian by central differences at fixed r_ref and T_ref, per nm of width, film and slab.
# outputs — n_eff, lambda_res (at fixed order and radius — (lambda0 / n_g) dn_eff/dp), n_g, dlambda/dT and alpha_rad (from the first PML configuration).
# `base` holds the nominal n_g.
def physics_jacobian_block(
    ex: Extractor,
    R: float,
    base: dict,
) -> dict:
    from mrm import materials
    d_names, rows = [], {}
    outs = {"n_eff_per_nm": [], "lambda_res_nm_per_nm": [], "n_g_per_nm": [], "dlambda_dt_pm_per_k_per_nm": [],
            "alpha_rad_db_per_cm_per_nm": []}
    alpha_l = float(materials.physics_silicon_expansion_coefficient(ex.t_ref_k))
    for name, step in ex.settings.jac_steps_nm:
        if name == "slab_nm" and not ex.xs.validation_is_rib:
            continue
        vals = {}
        for sign in (+1, -1):
            xs_step = ex.xs.assembly_modified_section(**{name: getattr(ex.xs, name) + sign * step})
            n0, n_g, _ = ex.physics_group_index(xs=xs_step, R=R)
            dndt = ex.physics_thermo_optic_slope(xs=xs_step, R=R)
            dlam_dt_pm = ex.lam0_um * 1e3 / n_g * (dndt + n0 * alpha_l) * 1e3
            a = None
            if ex.settings.pml:
                try:
                    a = ex.solver_mode(xs=xs_step, R=R, pml=True).physics_loss_db_per_cm
                except RuntimeError:
                    a = None
            vals[sign] = {"n_eff": n0, "n_g": n_g, "dlambda_dt": dlam_dt_pm, "alpha_rad": a}
            common.io_log_progress(f"  jac {name} {sign * step:+}: {vals[sign]}")
        d_names.append(name)
        rows[name] = {"step_nm": step, "plus": vals[1], "minus": vals[-1]}
        dn = (vals[1]["n_eff"] - vals[-1]["n_eff"]) / (2 * step)
        outs["n_eff_per_nm"].append(dn)
        outs["lambda_res_nm_per_nm"].append(ex.lam0_um * 1e3 / base["n_g"] * dn)
        outs["n_g_per_nm"].append((vals[1]["n_g"] - vals[-1]["n_g"]) / (2 * step))
        outs["dlambda_dt_pm_per_k_per_nm"].append((vals[1]["dlambda_dt"] - vals[-1]["dlambda_dt"]) / (2 * step))
        if vals[1]["alpha_rad"] is not None and vals[-1]["alpha_rad"] is not None:
            outs["alpha_rad_db_per_cm_per_nm"].append((vals[1]["alpha_rad"] - vals[-1]["alpha_rad"]) / (2 * step))
        else:
            outs["alpha_rad_db_per_cm_per_nm"].append(0.0)
    if not ex.settings.pml:
        outs.pop("alpha_rad_db_per_cm_per_nm")
    return {"d": d_names, "of": outs, "evaluations": rows,
            "note": "central differences at fixed r_ref and fixed order; lambda_res_nm_per_nm = (lambda0/n_g) "
                    "dn_eff/dp; evaluated at T_ref; alpha_rad from the FEM PML (first configuration)"}


# n_eff, n_g and the PML radiation loss for several slab thicknesses (nm) at radius R (um).
def physics_slab_sweep(
    ex: Extractor,
    R: float,
    slabs_nm=(40.0, 50.0, 60.0, 80.0, 100.0),
) -> dict:
    rows = []
    for s in slabs_nm:
        xs2 = ex.xs.assembly_modified_section(slab_nm=s)
        n0, ngv, _ = ex.physics_group_index(xs=xs2, R=R)
        try:
            a = ex.solver_mode(xs=xs2, R=R, pml=True).physics_loss_db_per_cm
        except RuntimeError:
            a = None
        rows.append({"slab_nm": s, "n_eff": n0, "n_g": ngv, "alpha_rad_db_per_cm": a})
        common.io_log_progress(f"  slab sweep {s}: {rows[-1]}")
    return {"r_um": R, "rows": rows}


# vAL-7 — compare the model with the printed ring of de Cea et al. 2019 (Table 1).
# printed — n_g = 2.73 from the FSR.
# Gamma_ring = 0.6515 (FEM, Poynting normalized. the Robinson 2008 definition, which is dn_eff/dn_Si).
# n_Si = 3.485 at 1545.2 nm.
# the film is "roughly 100 nm", so the model is also swept over 80-120 nm.
# `weights` and `fractions` are the index-weight and fraction blocks of the bent mode.
def validation_decea_comparison(
    ex: Extractor,
    R: float,
    n_b: float,
    ng_b: float,
    weights: dict,
    fractions: dict,
) -> dict:
    R_out = 10.0
    lam = ex.lam0_um
    gamma_rob = weights["perturbation"]["si"]
    # n_g referenced to the outer radius gives the same FSR - n_g(R_out) = n_g(R) * R / R_out
    rows = {}
    for t_nm in (80.0, 90.0, 100.0, 110.0, 120.0):
        xs_film = ex.xs.assembly_modified_section(film_nm=t_nm)
        n0, n_g, _ = ex.physics_group_index(xs=xs_film, R=R)
        m = ex.solver_mode(xs=xs_film, R=R)
        rows[str(t_nm)] = {"n_eff": n0, "n_g_centreline": n_g, "n_g_outer": n_g * R / R_out,
                           "gamma_robinson": m.physics_index_weight("core"), "energy_fraction_si": m.physics_energy_fraction("core")}
        common.io_log_progress(f"  de Cea t={t_nm}: {rows[str(t_nm)]}")
    printed = {"n_g": 2.73, "n_g_source": "free spectral range (measured)", "gamma_ring": 0.6515,
               "gamma_definition": "FEM, Poynting-normalized (Robinson et al. 2008) = dn_eff/dn_Si",
               "lambda0_nm": 1545.2, "n_si": 3.485, "outer_radius_um": 10.0, "width_um": 1.7,
               "thickness": "roughly 100 nm", "source": "de Cea, Atabaki, Ram, Opt. Express 27, 24274 (2019), "
                                                     "Table 1 and section 3"}
    return {"printed": printed, "r_centreline_um": R,
            "model_nominal": {"n_g_centreline": ng_b, "n_g_outer": ng_b * R / R_out, "gamma_robinson": gamma_rob,
                              "energy_fraction_si": fractions["energy_fraction"]["si"],
                              "fsr_nm": (lam * 1e-6) ** 2 / (ng_b * 2 * math.pi * R * 1e-6) * 1e9},
            "printed_fsr_nm_if_outer_radius": (1.5452e-6) ** 2 / (2.73 * 2 * math.pi * 10e-6) * 1e9,
            "thickness_sweep": rows,
            "tolerance": {"n_g_rel": 0.03, "gamma_abs": 0.05}}
