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
    ex: Extractor,  # ex = extractor (mixed units) - mode solver with the wavelength grid in nm - type Extractor
    R: float,  # R = R (um) - bend radius - type float scalar
) -> (
    dict  # return = sweep (mixed units) - wavelengths in nm, n_eff, poly2 and poly3 coefficients per nm and residuals - type dict
):
    lam_nm = np.array(ex.settings.lam_grid_nm, float)
    # a cross-section with its own lambda0 moves the grid to the same offsets about that lambda0.
    if ex.xs.lam0_um != common.LAM0_UM:                    # de Cea - +-50 nm about its own lambda0
        # lambda = lambda0 + (grid - 1310 nm), rounded to 1e-3 nm.
        lam_nm = np.round(ex.xs.lam0_um * 1e3 + (lam_nm - 1310.0), 3)
    # bent n_eff at each wavelength, converted from nm to um for the solver.
    n_eff = np.array([ex.physics_effective_index(lam=l * 1e-3, R=R) for l in lam_nm])
    # d = lambda - lambda0 in nm.
    dlam_nm = lam_nm - ex.lam0_um * 1e3
    poly2 = np.polyfit(dlam_nm, n_eff, 2)[::-1]                    # c0 + c1 d + c2 d^2
    # c0 + c1 d + c2 d^2 + c3 d^3, lowest order first.
    poly3 = np.polyfit(dlam_nm, n_eff, 3)[::-1]
    # the quadratic fit evaluated on the grid.
    fit = poly2[0] + poly2[1] * dlam_nm + poly2[2] * dlam_nm ** 2
    # points within 20 nm of lambda0.
    within_20nm = np.abs(dlam_nm) <= 20.0
    # largest |fit - n_eff| over the grid and within 20 nm, None when no point is that close.
    return {"lambda_nm": lam_nm.tolist(), "n_eff": n_eff.tolist(), "poly2": poly2.tolist(), "poly3": poly3.tolist(),
            "poly2_max_residual": float(np.max(np.abs(fit - n_eff))),
            "poly2_max_residual_within_20nm": (float(np.max(np.abs((fit - n_eff)[within_20nm])))
                                               if within_20nm.any() else None)}


# at each temperature of settings.t_list_c (C), at radius R (um) — n_eff, n_g, dn_eff/dT and dlambda/dT.
# dlambda/dT = (lambda / n_g) (dn_eff/dT + n_eff alpha_L), pm/K, with the substrate-clamped alpha_L of Si.
# the thermo-optic part alone is reported too.
# Also an n_eff(lambda, T) table on five wavelengths (one with --quick).
def physics_thermal_sweep(
    ex: Extractor,  # ex = extractor (mixed units) - mode solver with the temperature list in C - type Extractor
    R: float,  # R = R (um) - bend radius - type float scalar
) -> (
    dict  # return = sweep (mixed units) - rows per temperature and the n_eff(lambda, T) table - type dict
):
    from mrm import materials
    rows = []
    # one row per temperature.
    for tc in ex.settings.t_list_c:
        # temperature converted from C to K.
        t_k = tc + T0_K
        n0, n_g, n_g_err = ex.physics_group_index(t_k=t_k, R=R)
        dndt = ex.physics_thermo_optic_slope(t_k=t_k, R=R)
        # alpha_L is the substrate-clamped linear expansion of Si in 1/K.
        alpha_l = float(materials.physics_silicon_expansion_coefficient(t_k))
        # dlambda/dT = (lambda / n_g) (dn_eff/dT + n_eff alpha_L), with lambda in nm and the result in pm/K.
        dlam_dt_pm = ex.lam0_um * 1e3 / n_g * (dndt + n0 * alpha_l) * 1e3          # pm/K
        # the thermo-optic part (lambda / n_g) dn_eff/dT alone, in pm/K.
        dlam_dt_to_pm = ex.lam0_um * 1e3 / n_g * dndt * 1e3
        sigma_si = float(materials.physics_silicon_slope_uncertainty(t_k))
        rows.append({"t_c": tc, "n_eff": n0, "n_g": n_g, "dneff_dt_per_k": dndt, "alpha_l_per_k": alpha_l,
                     "dlambda_dt_pm_per_k": dlam_dt_pm, "dlambda_dt_thermo_optic_only_pm_per_k": dlam_dt_to_pm,
                     "sigma_dn_si_dt_per_k": sigma_si})
        common.io_log_progress(f"  T={tc} C: n_eff {n0:.6f} n_g {n_g:.5f} dn/dT {dndt:.4e} dl/dT {dlam_dt_pm:.3f} pm/K")
    # five table wavelengths in nm, one with --quick.
    lam_table_nm = [1260.0, 1285.0, 1310.0, 1335.0, 1360.0] if not ex.settings.quick else [1310.0]
    # a cross-section with its own lambda0 moves the table to the same offsets about it.
    if ex.xs.lam0_um != common.LAM0_UM:
        # lambda = lambda0 + (table - 1310 nm), rounded to 1e-3 nm.
        lam_table_nm = [round(ex.xs.lam0_um * 1e3 + (l - 1310.0), 3) for l in lam_table_nm]
    # n_eff at each wavelength (rows, converted to um) and temperature (columns, converted to K).
    table = [[ex.physics_effective_index(lam=l * 1e-3, t_k=tc + T0_K, R=R) for tc in ex.settings.t_list_c] for l in lam_table_nm]
    return {"rows": rows, "table": {"lambda_nm": lam_table_nm, "t_c": list(ex.settings.t_list_c), "n_eff": table}}


# index weights dn_eff/dn_i at radius R (um, None = straight) and t_k (K), with their checks.
# `fd` — central differences (the reported values).
# `perturbation` — the first-order overlap of the same mode.
# the identity sum_i n_g,i dn_eff/dn_i = n_g (material group indices n_g,i) checks the weights against the FD
# group index.
# `identity_residual` is the difference.
def physics_index_weight_block(
    ex: Extractor,  # ex = extractor (mixed units) - mode solver - type Extractor
    R: float | None,  # R = R (um) - bend radius, or None for a straight guide - type float | None
    t_k: float | None = None,  # t_k = T (K) - temperature, or None for T_ref - type float | None
) -> (
    dict  # return = weights (1) - FD and perturbation weights, material group indices, identity sums and residual - type dict
):
    # an unset temperature takes T_ref.
    t_k = ex.t_ref_k if t_k is None else t_k
    weights = ex.physics_index_weights_fd(R=R, t_k=t_k)
    ng_material = common.physics_material_group_indices(ex.xs, ex.lam0_um, t_k)
    n0, ng, ngerr = ex.physics_group_index(R=R, t_k=t_k, rich=True)
    # sum_i n_g,i dn_eff/dn_i, which should equal n_g.
    sum_ng_w = sum(ng_material[k] * weights[k] for k in weights)
    sol = ex.solver_mode(R=R, t_k=t_k)
    # perturbation weights - Si is the core plus the slab of a rib.
    pert = {"si": sol.physics_index_weight("core") + (sol.physics_index_weight("slab") if ex.xs.validation_is_rib else 0.0),
            "box": sol.physics_index_weight("box"), "clad": sol.physics_index_weight("clad")}
    # an air region adds its own weight.
    if "air" in sol.regions:
        pert["air"] = sol.physics_index_weight("air")
    # Euler identity without dispersion - sum n_i w_i = n_eff - lambda dn_eff/dlambda|_n
    n_material = common.physics_material_indices(ex.xs, ex.lam0_um, t_k)
    # sum_i n_i dn_eff/dn_i.
    sum_n_w = sum(n_material[k] * weights[k] for k in weights)
    # identity_residual = sum n_g,i w_i - n_g.
    return {"fd": weights, "perturbation": pert, "n_g_material": {k: ng_material[k] for k in weights},
            "sum_ng_i_w_i": sum_ng_w,
            "n_g": ng, "identity_residual": sum_ng_w - ng, "n_g_fd_error": ngerr, "sum_n_i_w_i": sum_n_w,
            "fd_step": ex.settings.dn_idx}


# poynting power and electric-energy fractions per material, the Poynting mode area (um^2), the TE fraction
# and the power centroid x (um, positive = outer side) of one mode.
def physics_fractions_block(
    m: common.ModeSol,  # m = mode (mixed units) - solved eigenmode - type common.ModeSol
    xs: common.XSec,  # xs = cross-section (mixed units) - geometry that decides whether a slab exists - type common.XSec
) -> (
    dict  # return = fractions (mixed units) - power and energy fractions per material, mode area in um^2, TE fraction and centroid in um - type dict
):
    # the core, the slab of a rib, the BOX, the cladding and any air region.
    regs = ["core"] + (["slab"] if xs.validation_is_rib else []) + ["box", "clad"] + (["air"] if "air" in m.regions else [])
    power_fractions = {r: m.physics_power_fraction(r) for r in regs}
    energy_fractions = {r: m.physics_energy_fraction(r) for r in regs}
    # the Si fraction is the core plus the slab.
    out = {"power_fraction": {"si": power_fractions["core"] + power_fractions.get("slab", 0.0),
        "si_rib": power_fractions["core"],
                              "si_slab": power_fractions.get("slab", 0.0), "box": power_fractions["box"],
                                  "clad": power_fractions["clad"]},
           "energy_fraction": {"si": energy_fractions["core"] + energy_fractions.get("slab", 0.0),
               "box": energy_fractions["box"], "clad": energy_fractions["clad"]},
           "mode_area_um2": m.physics_mode_area_um2(), "te_fraction": m.physics_te_fraction(),
           "power_centroid_x_um": m.physics_centroid_x_um()}
    # an air region adds its own fractions.
    if "air" in m.regions:
        out["power_fraction"]["air"] = power_fractions["air"]
        out["energy_fraction"]["air"] = energy_fractions["air"]
    return out


# estimate bend and slab radiation loss in dB/cm using an absorbing PML.
# report the first successful configuration.
# with `full`, four more choices of PML strength, thickness, and window estimate the spread.
# loss below 1e-6 dB/cm is treated as numerical noise and reported as zero with an upper bound.
def physics_radiation_loss(
    ex: Extractor,  # ex = extractor (mixed units) - mode solver - type Extractor
    R: float,  # R = R (um) - bend radius - type float scalar
    *,
    family: str = "TE0",  # family = family (1) - mode family TE0, TM0 or TE1 - type str
    full: bool = True,  # full = full flag (1) - True adds four more PML configurations - type bool
    n_guess: float | None = None,  # n_guess = n_guess (1) - shift-invert guess, or None - type float | None
    near: float | None = None,  # near = n_near (1) - index to pick near, or None - type float | None
) -> (
    dict  # return = loss (mixed units) - PML rows and the radiation loss, bound and spread in dB/cm - type dict
):
    # (PML thickness in um, strength a, extra window in um) of the first configuration.
    cfgs = [(1.0, 2.0, 0.0)]
    # a full run adds four more configurations.
    if full:
        # four more (thickness, strength, extra window) choices to estimate the spread.
        cfgs += [(1.0, 4.0, 0.0), (1.5, 2.0, 0.0), (1.0, 2.0, 1.0), (2.0, 3.0, 1.0)]
    rows = []
    # solve the mode with each PML configuration.
    for pml_um, a, extra in cfgs:
        # a missing mode is recorded instead of stopping the sweep.
        try:
            # m is the PML mode - other families use a 0.03 tolerance and 10 modes, TE0 0.005 and the default count.
            m = ex.solver_mode(R=R, pml=True, pml_um=pml_um, pml_strength=a, extra_um=extra, family=family,
                        n_guess=n_guess, near=near, near_tol=0.03 if family != "TE0" else 0.005,
                        num_modes=10 if family != "TE0" else None)
            rows.append({"pml_um": pml_um, "strength": a, "extra_window_um": extra,
                         "n_eff_re": float(np.real(m.n_eff)), "n_eff_im": float(np.imag(m.n_eff)),
                         "alpha_db_per_cm": m.physics_loss_db_per_cm,
                         "x_max_um": ex.assembly_window(bent=True, pml=True, R=R, pml_um=pml_um, extra_um=extra).x_max})
        except RuntimeError as e:
            # store the first 300 characters of the error.
            rows.append({"pml_um": pml_um, "strength": a, "extra_window_um": extra, "error": str(e)[:300]})
        common.io_log_progress(f"  PML {family} R={R:.3f}: {rows[-1]}")
    # al holds the losses of the configurations that found the mode.
    al = [r["alpha_db_per_cm"] for r in rows if "alpha_db_per_cm" in r]
    out = {"fem_pml": rows}
    floor = 1e-6     # dB/cm - below this the PML result is numerical noise (|Im n_eff| < 2e-12)
    # summarize only when some configuration succeeded.
    if al:
        # report the first configuration, clipped at zero, and zero below the noise floor.
        out["alpha_rad_db_per_cm"] = max(al[0], 0.0) if abs(al[0]) > floor else 0.0
        # when every |loss| is below the floor, the largest one is the upper bound.
        out["alpha_rad_upper_bound_db_per_cm"] = (float(max(abs(a) for a in al)) if max(abs(a) for a in al) < floor
                                                  else None)
        # spread = max - min over the configurations, None for one configuration.
        out["alpha_rad_spread_db_per_cm"] = float(max(al) - min(al)) if len(al) > 1 else None
        # relative spread = spread / |first loss|, None for one configuration or a loss below the floor.
        out["alpha_rad_rel_spread"] = (float((max(al) - min(al)) / abs(al[0])) if len(al) > 1 and abs(al[0]) > floor
                                       else None)
    return out


# tidy3D local-solver cross-check of n_eff at the same r_ref (um), straight and bent (the mean of +R and -R), on three grids with Richardson extrapolation.
# compared with the FEM values (exact and isotropic bend).
def validation_tidy3d_block(
    ex: Extractor,  # ex = extractor (mixed units) - mode solver with the Tidy3D grid steps in um - type Extractor
    R: float,  # R = r_ref (um) - bend radius - type float scalar
    fem_bent: float,  # fem_bent = n_eff,bent (1) - FEM exact-transform bent n_eff - type float scalar
    fem_straight: float,  # fem_straight = n_eff,straight (1) - FEM straight n_eff - type float scalar
    fem_iso: float,  # fem_iso = n_eff,iso (1) - FEM isotropic-map bent n_eff - type float scalar
) -> (
    dict  # return = cross-check (mixed units) - Tidy3D rows, Richardson limits, bend shifts and FEM - Tidy3D deltas - type dict
):
    rows = []
    # solve straight and bent on each grid step.
    for dl in ex.settings.tidy3d_dl:
        t0 = time.time()
        # the half-width is at least 2 um and 1.5 um beyond the guide edge, with the width converted from nm.
        s = common.solver_tidy3d_mode(ex.xs, ex.lam0_um, ex.t_ref_k, dl_fine_um=dl,
                               half_width_um=max(2.0, ex.xs.width_nm * 5e-4 + 1.5), target_neff=fem_straight)
        # the bent solve on the same window, searched near the FEM bent value.
        b = common.solver_tidy3d_mode(ex.xs, ex.lam0_um, ex.t_ref_k, radius_um=R, dl_fine_um=dl,
                               half_width_um=max(2.0, ex.xs.width_nm * 5e-4 + 1.5), target_neff=fem_bent)
        # record the grid step in nm, the real n_eff values and the wall time.
        rows.append({"dl_nm": dl * 1e3, "n_eff_straight": float(np.real(s["n_eff"])),
                     "n_eff_bent_mean": float(np.real(b["n_eff"])), "n_eff_bent_plusR": float(np.real(b["n_eff_plus"])),
                     "n_eff_bent_minusR": float(np.real(b["n_eff_minus"])), "cells": b["grid_cells"],
                     "seconds": round(time.time() - t0, 1)})
        common.io_log_progress(f"  tidy3d dl={dl}: {rows[-1]}")
    # extrapolate the straight and bent values against the grid step.
    h = [r["dl_nm"] for r in rows]
    rs = common.validation_richardson_extrapolation(h, [r["n_eff_straight"] for r in rows])
    rb = common.validation_richardson_extrapolation(h, [r["n_eff_bent_mean"] for r in rows])
    # Tidy3D bend shift on each grid = bent - straight.
    shift_t = [r["n_eff_bent_mean"] - r["n_eff_straight"] for r in rows]
    # FEM shifts = bent - straight, delta = FEM - Tidy3D limit, and delta_finest against the last row.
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
    ex: Extractor,  # ex = extractor (mixed units) - mode solver - type Extractor
    R: float,  # R = R (um) - bend radius - type float scalar
) -> (
    dict  # return = families (mixed units) - slab and cladding indices and a block per family with guidance flags - type dict
):
    n = common.physics_material_indices(ex.xs, ex.lam0_um, ex.t_ref_k)
    # TE and TM slab indices of a rib, with the slab thickness converted from nm to um, and None for a strip.
    n_slab = {p: solver_slab_neff(n["box"], n["si"], n["clad"], ex.xs.slab_nm * 1e-3, ex.lam0_um, p) if ex.xs.validation_is_rib else None
              for p in ("TE", "TM")}
    # n_clad is the higher cladding index.
    n_clad = max(n["clad"], n["box"])
    out = {"slab_te0_n_eff": n_slab["TE"], "slab_tm0_n_eff": n_slab["TM"], "cladding_index": n_clad}
    te0 = ex.physics_effective_index()
    # mid is the midpoint between the TE0 index and the cladding index, the search guess.
    mid = 0.5 * (te0 + n_clad)
    # check each parasitic family.
    for fam in ("TM0", "TE1"):
        block = {}
        n_straight = None
        # a family that is not found is recorded instead of stopping the check.
        try:
            m = ex.solver_mode(family=fam, num_modes=12, n_guess=mid)
            n_straight = float(np.real(m.n_eff))
            block["straight"] = {"n_eff": n_straight, "n_g": ex.physics_group_index(family=fam, num_modes=12, n_guess=mid)[1],
                                 "te_fraction": m.physics_te_fraction(), "core_power_fraction": m.physics_power_fraction("core")}
        except RuntimeError as e:
            # store the first 300 characters of the error.
            block["straight"] = {"found": False, "note": str(e)[:300]}
        # the bent solve starts from the straight index when it was found.
        if n_straight is not None:
            # a bent mode that is not found is recorded instead of stopping the check.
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
                # store the first 300 characters of the error.
                block["bent"] = {"found": False, "note": str(e)[:300]}
        # guidance - straight, n_eff above the lateral radiation channel (the TE slab mode for a rib - TM0 and TE1 both leak into it below its index - the cladding for a strip) - bent, PML loss below 100 dB/cm
        # the channel is the TE slab mode for a rib and the cladding for a strip.
        n_channel = n_slab["TE"] if ex.xs.validation_is_rib else n_clad
        # guided straight - n_eff above the channel index.
        block["guided_straight"] = bool(n_straight is not None and n_straight > n_channel)
        # a is the bent radiation loss in dB/cm, None when unavailable.
        a = block.get("bent", {}).get("alpha_rad_db_per_cm")
        # guided bent - loss below 100 dB/cm.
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
    ex: Extractor,  # ex = extractor (mixed units) - mode solver with the Jacobian steps in nm - type Extractor
    R: float,  # R = r_ref (um) - bend radius - type float scalar
    base: dict,  # base = nominal (1) - nominal values with the bent group index n_g - type dict
) -> (
    dict  # return = Jacobian (mixed units) - derivative names, derivatives per nm and the evaluations - type dict
):
    from mrm import materials
    d_names, rows = [], {}
    # one list of derivatives per output.
    outs = {"n_eff_per_nm": [], "lambda_res_nm_per_nm": [], "n_g_per_nm": [], "dlambda_dt_pm_per_k_per_nm": [],
            "alpha_rad_db_per_cm_per_nm": []}
    # alpha_L is the Si linear expansion at T_ref in 1/K.
    alpha_l = float(materials.physics_silicon_expansion_coefficient(ex.t_ref_k))
    # differentiate with respect to each geometry field.
    for name, step in ex.settings.jac_steps_nm:
        # a strip has no slab to vary.
        if name == "slab_nm" and not ex.xs.validation_is_rib:
            continue
        vals = {}
        # evaluate at +step and -step.
        for sign in (+1, -1):
            # the cross-section with this field moved by sign * step nm.
            xs_step = ex.xs.assembly_modified_section(**{name: getattr(ex.xs, name) + sign * step})
            n0, n_g, _ = ex.physics_group_index(xs=xs_step, R=R)
            dndt = ex.physics_thermo_optic_slope(xs=xs_step, R=R)
            # dlambda/dT = (lambda / n_g) (dn_eff/dT + n_eff alpha_L) in pm/K.
            dlam_dt_pm = ex.lam0_um * 1e3 / n_g * (dndt + n0 * alpha_l) * 1e3
            # a is the radiation loss in dB/cm, None until a PML solve succeeds.
            a = None
            # the radiation loss needs the PML.
            if ex.settings.pml:
                # a missing PML mode leaves the loss unset.
                try:
                    a = ex.solver_mode(xs=xs_step, R=R, pml=True).physics_loss_db_per_cm
                except RuntimeError:
                    # no loss for this step.
                    a = None
            vals[sign] = {"n_eff": n0, "n_g": n_g, "dlambda_dt": dlam_dt_pm, "alpha_rad": a}
            # log the signed step in nm and its values.
            common.io_log_progress(f"  jac {name} {sign * step:+}: {vals[sign]}")
        d_names.append(name)
        rows[name] = {"step_nm": step, "plus": vals[1], "minus": vals[-1]}
        # dn_eff/dp = (n_eff(+) - n_eff(-)) / (2 step) per nm.
        dn = (vals[1]["n_eff"] - vals[-1]["n_eff"]) / (2 * step)
        outs["n_eff_per_nm"].append(dn)
        # dlambda_res/dp = (lambda0 / n_g) dn_eff/dp at fixed order and radius, in nm per nm.
        outs["lambda_res_nm_per_nm"].append(ex.lam0_um * 1e3 / base["n_g"] * dn)
        # central difference of n_g per nm.
        outs["n_g_per_nm"].append((vals[1]["n_g"] - vals[-1]["n_g"]) / (2 * step))
        # central difference of dlambda/dT in pm/K per nm.
        outs["dlambda_dt_pm_per_k_per_nm"].append((vals[1]["dlambda_dt"] - vals[-1]["dlambda_dt"]) / (2 * step))
        # the loss derivative needs both losses.
        if vals[1]["alpha_rad"] is not None and vals[-1]["alpha_rad"] is not None:
            # central difference of the loss in dB/cm per nm.
            outs["alpha_rad_db_per_cm_per_nm"].append((vals[1]["alpha_rad"] - vals[-1]["alpha_rad"]) / (2 * step))
        else:
            # a missing loss gives a zero derivative.
            outs["alpha_rad_db_per_cm_per_nm"].append(0.0)
    # without the PML there is no loss derivative to report.
    if not ex.settings.pml:
        outs.pop("alpha_rad_db_per_cm_per_nm")
    return {"d": d_names, "of": outs, "evaluations": rows,
            "note": "central differences at fixed r_ref and fixed order; lambda_res_nm_per_nm = (lambda0/n_g) "
                    "dn_eff/dp; evaluated at T_ref; alpha_rad from the FEM PML (first configuration)"}


# n_eff, n_g and the PML radiation loss for several slab thicknesses (nm) at radius R (um).
def physics_slab_sweep(
    ex: Extractor,  # ex = extractor (mixed units) - mode solver - type Extractor
    R: float,  # R = R (um) - bend radius - type float scalar
    slabs_nm: tuple = (40.0, 50.0, 60.0, 80.0, 100.0),  # slabs_nm = t_slab (nm) - slab thicknesses to solve - type tuple of float
) -> (
    dict  # return = sweep (mixed units) - radius in um and n_eff, n_g and loss in dB/cm per slab - type dict
):
    rows = []
    # solve each slab thickness.
    for s in slabs_nm:
        xs2 = ex.xs.assembly_modified_section(slab_nm=s)
        n0, ngv, _ = ex.physics_group_index(xs=xs2, R=R)
        # a is the radiation loss in dB/cm, left unset when the PML mode is missing.
        try:
            a = ex.solver_mode(xs=xs2, R=R, pml=True).physics_loss_db_per_cm
        except RuntimeError:
            # no loss for this slab.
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
    ex: Extractor,  # ex = extractor (mixed units) - mode solver of the de Cea cross-section - type Extractor
    R: float,  # R = R (um) - centreline radius - type float scalar
    n_b: float,  # n_b = n_eff (1) - nominal bent n_eff - type float scalar
    ng_b: float,  # ng_b = n_g (1) - nominal bent group index at the centreline - type float scalar
    weights: dict,  # weights = index weights (1) - index-weight block of the bent mode - type dict
    fractions: dict,  # fractions = fractions (mixed units) - fraction block of the bent mode - type dict
) -> (
    dict  # return = comparison (mixed units) - printed values, model values, thickness sweep and tolerances - type dict
):
    # R_out is the printed 10 um outer radius.
    R_out = 10.0
    lam = ex.lam0_um
    # the Robinson confinement factor is the Si perturbation weight dn_eff/dn_Si.
    gamma_rob = weights["perturbation"]["si"]
    # n_g referenced to the outer radius gives the same FSR - n_g(R_out) = n_g(R) * R / R_out
    rows = {}
    # sweep the "roughly 100 nm" film over 80-120 nm.
    for t_nm in (80.0, 90.0, 100.0, 110.0, 120.0):
        xs_film = ex.xs.assembly_modified_section(film_nm=t_nm)
        n0, n_g, _ = ex.physics_group_index(xs=xs_film, R=R)
        m = ex.solver_mode(xs=xs_film, R=R)
        # n_g at the outer radius = n_g R / R_out.
        rows[str(t_nm)] = {"n_eff": n0, "n_g_centreline": n_g, "n_g_outer": n_g * R / R_out,
                           "gamma_robinson": m.physics_index_weight("core"), "energy_fraction_si": m.physics_energy_fraction("core")}
        common.io_log_progress(f"  de Cea t={t_nm}: {rows[str(t_nm)]}")
    printed = {"n_g": 2.73, "n_g_source": "free spectral range (measured)", "gamma_ring": 0.6515,
               "gamma_definition": "FEM, Poynting-normalized (Robinson et al. 2008) = dn_eff/dn_Si",
               "lambda0_nm": 1545.2, "n_si": 3.485, "outer_radius_um": 10.0, "width_um": 1.7,
               "thickness": "roughly 100 nm", "source": "de Cea, Atabaki, Ram, Opt. Express 27, 24274 (2019), "
                                                     "Table 1 and section 3"}
    # model FSR = lambda^2 / (n_g 2 pi R) and printed FSR = lambda0^2 / (2.73 2 pi R_out), both in nm.
    return {"printed": printed, "r_centreline_um": R,
            "model_nominal": {"n_g_centreline": ng_b, "n_g_outer": ng_b * R / R_out, "gamma_robinson": gamma_rob,
                              "energy_fraction_si": fractions["energy_fraction"]["si"],
                              "fsr_nm": (lam * 1e-6) ** 2 / (ng_b * 2 * math.pi * R * 1e-6) * 1e9},
            "printed_fsr_nm_if_outer_radius": (1.5452e-6) ** 2 / (2.73 * 2 * math.pi * 10e-6) * 1e9,
            "thickness_sweep": rows,
            "tolerance": {"n_g_rel": 0.03, "gamma_abs": 0.05}}
