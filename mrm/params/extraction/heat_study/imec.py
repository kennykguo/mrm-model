# Reproduce the published imec heater and waveguide measurements for VAL-8.
from __future__ import annotations

import dataclasses
import datetime
import json
from operator import itemgetter
import pathlib
from typing import Any
import numpy as np
from mrm import materials
from mrm.params.extraction import mor

from mrm.params.extraction.heat_study.artifacts import _helper_jsonable, io_sha256_file, helper_tool_versions
from mrm.params.extraction.heat_study.device import (
    AIR_RHO_C_J_PER_M3_K, SCHEMA_VAL8, ThermalConfig, io_log_progress, physics_material_table,
)
from mrm.params.extraction.heat_study.diffusion import AxisymFEM
from mrm.params.extraction.heat_study.mesh import Rect, assembly_axisym_mesh, assembly_mesh_spec, assembly_ring_geometry
from mrm.params.extraction.heat_study.observations import ModeWeight, _physics_mode_weight_points, physics_mode_weight
from mrm.params.extraction.heat_study.reduction import F_FIT_HZ
from mrm.params.extraction.heat_study.settings import RunOptions


# VAL-8 - replication of the imec ring
# VAL-8 replicates a published thermal model and measurement of a ring modulator with the machinery of this file.
# Source - Coenen et al., "Thermal modelling of silicon photonic ring modulator with substrate undercut", JLT 40(13), 2022 (author copy, read 2026-10-09. source tag CO22-JLT).
#
# printed in the source -
# the device - a 15 um diameter C-band depletion ring modulator.
# a W metal heater above the Si waveguide, in the oxide below the M1/M2 Cu.
# Table I (k W/(m K), rho kg/m^3, c_p J/(kg K)) - Si 150/2320/700, BOX and SiO2 1/2200/635, W 100/10930/134, Cu 400/8960/390, passivation 10/2200/2300.
# Boundaries - top convection 10 W/(m^2 K), bottom 1e11 W/(m^2 K) (isothermal), adiabatic sides.
# the domain is 16 ring diameters.
# the model has M1, M2 and vias.
# results - heater R_h 5.40 C/mW.
# waveguide eta_h 3.16 C/mW.
# measured 222 +/- 10 pm/mW (2.99 C/mW).
# full UCUT 843 +/- 55 pm/mW. 63 % time constants - heater 4.92 us and waveguide 10.38 us (model), 5 and 10 us (measured) - full UCUT (27 x 45 um^2) 18.1 and 38.1 us (simulated).
# Without Cu in the model, eta_h is 18 % higher (no UCUT).
# CO22-TCPMT - a two-pole fit of a different imec ring (a 14 um double-ring filter, simulated) - 3.18 us (42.7 %) + 13.01 us (57.3 %).
#
# VAL-8a..e freeze the heater/waveguide times, tuning efficiencies and two-pole check in mrm/validation/targets/validation.yaml.
# use mrm.materials for replication.
# imec Table I is a separate variant.
#
# NOT printed (assumed here, and swept) - Si 220 nm, rib 450 nm, slab 70 nm (iSiPP).
# BOX 2 um.
# heater 0.6 um wide (imec CO-EM W heater), 0.1 um thick, 0.45 um above the Si.
# oxide to M1 1.2 um.
# M1-M2 level 1.5 um.
# passivation 1 um.
# substrate 240 um.
# Cu effective fill 0.15 in the M1-M2 level outside a 2 um keep-out.
IMEC_TARGETS = {"VAL-8a_tau_heater_us": 5.0, "VAL-8b_tau_wg_us": 10.0, "VAL-8c_eff_no_ucut_pm_per_mw": 222.0,
                "VAL-8d_eff_full_ucut_pm_per_mw": 843.0,
                "VAL-8e_two_pole": {"tau_us": [3.18, 13.01], "share": [0.427, 0.573]},
                "tolerance": {"VAL-8a": 0.30, "VAL-8b": 0.30, "VAL-8c": 0.25, "VAL-8d": 0.30, "VAL-8e": 0.30},
                "imec_model": {"tau_heater_us": 4.92, "tau_wg_us": 10.38, "eta_h_c_per_mw": 3.16, "r_h_c_per_mw": 5.40,
                               "coupling": 0.584, "ucut_tau_heater_us": 18.1, "ucut_tau_wg_us": 38.1,
                               "ucut_eta_h_c_per_mw": 9.73, "no_cu_eta_ratio": 1.18}}
# (radius, depth) of the full undercut, um - the cylinder with the area of the 27 x 45 um^2 UCUT, 17.5 um deep
IMEC_UCUT = (float(np.sqrt(27.0 * 45.0 / np.pi)), 17.5)


# ThermalConfig of the imec ring (the assumed geometry listed above), with any field overridden by `over`.
def assembly_imec_config(
    **over: Any,  # over = overrides (field units) - ThermalConfig field names and replacement values - type Any
) -> (
    ThermalConfig  # return = cfg (mixed units) - imec ring configuration with the overrides applied - type ThermalConfig
):
    # the printed imec stack and the assumed dimensions listed above.
    base = dict(family="metal_above", film_nm=220.0, lam_m=1.55e-6, width_nm=450.0, slab_nm=70.0, slab_in_um=1.5,
                slab_out_um=1.5, box_um=2.0, sub_um=240.0, die_side_mm=0.24, bottom_bc="dirichlet",
                clad_um=1.2 + 0.22, beol_lo_um=1.5, beol_hi_um=0.5, pass_um=1.0, fill_lo=0.15, fill_hi=0.0,
                via_ratio=0.1, keepout_um=2.0, metal_gap_um=0.45, metal_width_um=0.6, metal_thick_um=0.1,
                metal="w_film", tbr_shell_um=0.0, mode_weight="femwell", undercut_margin_um=0.0)
    # fields named in over replace the imec values.
    base.update(over)
    return ThermalConfig(**base)


# volumetric heat capacity of a Table I material from its density and specific heat.
def _physics_table_heat_capacity(
    rho: float,  # rho = rho (kg/m^3) - density from Table I - type float scalar
    cp: float,  # cp = c_p (J/(kg K)) - specific heat from Table I - type float scalar
) -> (
    float  # return = rho_c (J/(m^3 K)) - volumetric heat capacity - type float scalar
):
    # rho_c (J/(m^3 K)) = rho (kg/m^3) * c_p (J/(kg K)).
    return rho * cp


# the material table from Table I of Coenen 2022 (CO22-JLT), in the form of `physics_material_table`.
# a variant only - the nominal replication uses mrm.materials.
def physics_imec_material_table(
    cfg: ThermalConfig,  # cfg = cfg (mixed units) - imec configuration supplying fill_lo, via_ratio and the air conductivity - type ThermalConfig
) -> (
    dict  # return = table (mixed units) - (k_r W/(m K), k_z W/(m K), rho_c J/(m^3 K)) keyed by material name - type dict of 3-tuples
):
    # rho_c (J/(m^3 K)) = rho (kg/m^3) * c_p (J/(kg K)) from Table I.
    # isotropic Si and oxide as (k, k, rho_c), and Cu as (k, rho_c).
    si = (150.0, 150.0, _physics_table_heat_capacity(2320, 700))
    ox = (1.0, 1.0, _physics_table_heat_capacity(2200, 635))
    cu = (400.0, _physics_table_heat_capacity(8960, 390))
    # f is the in-plane Cu area fraction of the M1-M2 level.
    f = cfg.fill_lo
    # lines in plane - parallel, then vias + dielectric gaps between levels, then rho_c weighted by area fraction.
    beol = (f * cu[0] + (1 - f) * ox[0], cfg.via_ratio * f * cu[0] + ox[0] / max(1 - f, 1e-6),
            f * cu[1] + (1 - f) * ox[2])
    # assign Table I values to the material names of physics_material_table.
    return {"si_sub": si, "box": ox, "clad": ox, "si_film": si, "si_slab": si, "si_heater": si, "si_cmos": si,
            "beol_lo": beol, "beol_hi": ox, "beol_lo_ko": ox, "beol_hi_ko": ox,
            "pass": (10.0, 10.0, _physics_table_heat_capacity(2200, 2300)),
            "air": (cfg.air_k_w_per_m_k, cfg.air_k_w_per_m_k, AIR_RHO_C_J_PER_M3_K),
            "metal": (100.0, 100.0, _physics_table_heat_capacity(10930, 134)), "tbr": ox}


# n_eff of the rib TE0 (bent at R) from femwell with mrm.materials indices at (lambda, T).
def _physics_neff_femwell(
    cfg: ThermalConfig,  # cfg = cfg (mixed units) - ring cross-section and bend radius - type ThermalConfig
    lam_m: float,  # lam_m = lambda (m) - free-space wavelength of the mode solve - type float scalar
    t_k: float,  # t_k = T (K) - material temperature of the mode solve - type float scalar
) -> (
    float  # return = n_eff (1) - effective index of the bent rib TE0 mode - type float scalar
):
    # solve the femwell mode at this wavelength and temperature.
    c2 = dataclasses.replace(cfg, lam_m=lam_m, t_k=t_k, mode_weight="femwell")
    # the mode solver records n_eff in its method information.
    return float(_physics_mode_weight_points(c2).info["n_eff"])


# dlambda/dT of the ring from femwell n_eff by central differences (+/-10 K and +/-5 nm).
# dlambda/dT = (lambda / n_g) (dn_eff/dT + n_eff alpha_L), with n_g = n_eff - lambda dn_eff/dlambda and alpha_L the linear thermal expansion of Si (1/K).
# results in pm/K.
def _physics_dlambda_dt_arrays(
    cfg: ThermalConfig,  # cfg = cfg (mixed units) - ring cross-section, wavelength lam_m in m and temperature t_k in K - type ThermalConfig
) -> (
    dict  # return = dlambda/dT (mixed units) - n_eff, n_g, dn_eff/dT in 1/K, alpha_L in 1/K, dlambda/dT in pm/K and the method - type dict
):
    # lam is the wavelength in m and T is the material temperature in K.
    lam, T = cfg.lam_m, cfg.t_k
    n0 = _physics_neff_femwell(cfg, lam, T)
    # dT is the temperature half-step of 10 K.
    dT = 10.0
    # dn_eff/dT (1/K) by central difference over +/-10 K.
    dn_dT = (_physics_neff_femwell(cfg, lam, T + dT) - _physics_neff_femwell(cfg, lam, T - dT)) / (2 * dT)
    # dl is the wavelength half-step of 5 nm in m.
    dl = 5e-9
    # dn_eff/dlambda (1/m) by central difference over +/-5 nm.
    dn_dl = (_physics_neff_femwell(cfg, lam + dl, T) - _physics_neff_femwell(cfg, lam - dl, T)) / (2 * dl)
    # group index n_g = n_eff - lambda dn_eff/dlambda.
    ng = n0 - lam * dn_dl
    # alpha_L is the linear thermal expansion of Si in 1/K.
    a_l = float(materials.physics_silicon_expansion_coefficient(T))
    # dlambda/dT = (lambda / n_g) (dn_eff/dT + n_eff alpha_L), converted from m/K to pm/K, with and without expansion.
    return {"n_eff": n0, "n_g": ng, "dneff_dt_per_k": dn_dT, "alpha_l_per_k": a_l,
            "dlambda_dt_pm_per_k": lam / ng * (dn_dT + n0 * a_l) * 1e12,
            "dlambda_dt_thermo_optic_only_pm_per_k": lam / ng * dn_dT * 1e12,
            "method": "femwell bent TE0 (R = %.2f um), central differences +/-10 K and +/-5 nm, mrm.materials" %
                      cfg.radius_um}


# Our own dlambda/dT of a ring cross-section (see `_physics_dlambda_dt_arrays`), run in a subprocess so that the femwell memory goes back to the OS.
def physics_mode_dlambda_dt(
    cfg: ThermalConfig,  # cfg = cfg (mixed units) - ring cross-section, wavelength in m and temperature in K - type ThermalConfig
) -> (
    dict  # return = dlambda/dT (mixed units) - record of `_physics_dlambda_dt_arrays`, dlambda/dT in pm/K - type dict
):
    import concurrent.futures as cf
    import multiprocessing as mp
    # a single spawned worker process returns the femwell memory to the OS when it exits.
    with cf.ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as ex:
        # wait for the worker and return its record.
        return ex.submit(_physics_dlambda_dt_arrays, cfg).result()


# one axisymmetric FEM run of the imec ring - the heater source and the VAL-8 observers.
# material_set - "mrm" (mrm.materials) or "imec_table1" (`physics_imec_material_table`).
# undercut - (radius, depth), um, of an air cavity under the ring, or None.
# Observers - the rib volume average (imec's waveguide node), the heater, and with `mw` the mode-weighted ring observer (then that one is the waveguide).
# returns the gains (C/mW), the 63 % times (us), the heater-to-waveguide coupling and, with two_pole, a two-pole Foster fit.
def physics_imec_response(
    cfg: ThermalConfig,  # cfg = cfg (mixed units) - imec ring geometry, boundary condition and materials - type ThermalConfig
    scale: float,  # scale = mesh scale (1) - MeshSpec scale of this run - type float scalar
    material_set: str = "mrm",  # material_set = materials (1) - "mrm" for mrm.materials or "imec_table1" for Table I - type str
    undercut: tuple[float, float] | None = None,  # undercut = (r_uc, depth) (um) - air cavity radius and depth under the BOX, or None for no cavity - type tuple[float, float] | None
    mw: ModeWeight | None = None,  # mw = mode weight (mixed units) - mode-weighted ring observer points in um, or None to use the rib average as the waveguide - type ModeWeight | None
    two_pole: bool = True,  # two_pole = fit flag (1) - True adds the two-pole Foster fit of the waveguide response - type bool
) -> (
    dict  # return = response (mixed units) - gains in C/mW, 63 % times in us, coupling, DOFs, scale and the optional two-pole fit - type dict
):
    rects = assembly_ring_geometry(cfg)
    # an undercut adds an air cavity under the ring.
    if undercut is not None:
        r_uc, depth = undercut
        # the air rectangle spans r = 0 to r_uc and z from depth below the BOX bottom up to the BOX bottom.
        rects.append(Rect("undercut", 0.0, r_uc, -cfg.box_um - depth, -cfg.box_um, "air", 6))
    spec = assembly_mesh_spec(cfg, rects, scale, "ring")
    # p is the node coordinates, t is the triangles and reg the region of each triangle.
    p, t, reg = assembly_axisym_mesh(rects, spec)
    # the imec_table1 variant takes Table I, every other set takes mrm.materials.
    mats = physics_imec_material_table(cfg) if material_set == "imec_table1" else physics_material_table(cfg)
    fem = AxisymFEM(p, t, reg, rects, mats, cfg.helper_substrate_bottom_um, cfg.bottom_bc, cfg.h_bottom_w_per_m2_k)
    # the heater source distributes 1 W over heater0.
    b_heater = fem.helper_restrict_free_dofs(fem.assembly_region_vector({"heater0": 1.0}))
    rows = [fem.assembly_region_vector({"rib": 1.0}), fem.assembly_region_vector({"heater0": 1.0})]   # imec - rib volume average
    # with mw, add the mode-weighted ring observer.
    if mw is not None:
        # its weights w_obs are multiplied by r for the axisymmetric volume element.
        rows.append(fem.assembly_point_vector(np.vstack([mw.r, mw.z]), mw.w_obs * mw.r))
    # C is the observer rows on the free DOFs.
    C = np.vstack([fem.helper_restrict_free_dofs(r) for r in rows])
    # B is the heater source as one free-DOF column.
    B = b_heater[:, None]
    # exact DC gains in K/W, then drop the cached factorization.
    dc = fem.solver_dc_gains(B, C)
    fem.cache_release_dc_factorization()
    # Krylov ROM and the 63 % step-response time of each observer, in s.
    fm = fem.assembly_krylov_rom(B, C, per_decade=3.0)
    t63 = fm.physics_time_to_fraction()
    # gains from K/W to C/mW and times from s to us - row 0 is the rib average and row 1 the heater.
    out = {"eta_h_rib_c_per_mw": dc[0, 0] * 1e-3, "r_h_c_per_mw": dc[1, 0] * 1e-3,
           "tau_wg_rib_us": t63[0, 0] * 1e6, "tau_heater_us": t63[1, 0] * 1e6, "dofs": int(fem.n), "scale": scale,
           "materials": material_set}
    # with mw the mode-weighted observer (row 2) is the waveguide, otherwise the rib average (row 0).
    row_wg = 2 if mw is not None else 0
    # waveguide gain converted from K/W to C/mW.
    out["eta_h_c_per_mw"] = dc[row_wg, 0] * 1e-3
    # waveguide 63 % time converted from s to us.
    out["tau_wg_us"] = t63[row_wg, 0] * 1e6
    # heater-to-waveguide coupling = waveguide DC gain / heater DC gain.
    out["coupling"] = dc[row_wg, 0] / dc[1, 0]
    # the two-pole fit is the VAL-8e cross-check.
    if two_pole:
        # step samples from 10 ns to 10 ms and the fit frequencies up to 10 MHz.
        tt = np.logspace(-8, -2, 241)
        ff = F_FIT_HZ[F_FIT_HZ <= 1e7]
        # y is the waveguide step response in K/W.
        y = fm.physics_step_response(tt)[row_wg, 0]
        # two poles, started log-spaced over [1 us, 100 us], fitted to the waveguide response of this run
        taus2, res2, _ = mor.solver_fit_common_foster(ff, fm.physics_frequency_response(ff)[row_wg], tt, y[None], np.array([dc[row_wg, 0]]), 2,
                                               1e-6, 1e-4, polish=True, vf_iter=20)
        # order the poles fastest first.
        order = np.argsort(taus2)
        # times in us, each share = residue / waveguide DC gain.
        out["two_pole_fit"] = {"tau_us": (taus2[order] * 1e6).tolist(),
                               "share": (res2[0][order] / dc[row_wg, 0]).tolist()}
    return out


# Stage "val8" - replicate the imec metal-heater ring (targets VAL-8a..e) with our materials on the printed stack.
# VAL-8a and VAL-8b - the 63 % times of the heater and the waveguide.
# VAL-8c and VAL-8d - the tuning efficiency without and with the full undercut (FEM gain x our dlambda/dT).
# VAL-8e - the two-pole fit (a cross-check only).
# Full runs add the sweeps of the unprinted geometry and a bounded geometry search.
# Writes thermal_val8_imec.json and its sidecar into `out` and returns the comparison.
def io_stage_val8(
    fams: list,  # fams = families (1) - heater-family names from the command line, unused because VAL-8 runs the imec ring - type list of str
    films: list,  # films = t_film (nm) - film thicknesses from the command line, unused because VAL-8 runs the imec ring - type list of int
    opts: RunOptions,  # opts = settings (mixed units) - study settings, of which only quick is read - type RunOptions
    out: pathlib.Path,  # out = directory (1) - output directory of thermal_val8_imec.json - type pathlib.Path
) -> (
    dict  # return = comparison (mixed units) - predicted, target, rel_err, tolerance and pass for each VAL-8 id, and the mesh change - type dict
):
    # a quick run uses one coarse mesh level instead of three.
    scales = (2.0, 1.414, 1.0) if not opts.quick else (3.0,)
    # a quick run uses the uniform-core observer instead of the femwell mode weight.
    cfg0 = assembly_imec_config(mode_weight="uniform_core" if opts.quick else "femwell")
    # only a full run solves the femwell mode for the ring observer.
    mw = physics_mode_weight(cfg0) if not opts.quick else None
    # a quick run takes the imec 74.2 pm/K in place of the femwell dlambda/dT solve.
    dlambda_dt = (physics_mode_dlambda_dt(cfg0) if not opts.quick
                  else {"dlambda_dt_pm_per_k": 74.2, "method": "quick: imec 74.2"})
    io_log_progress(f"VAL-8 imec rib (our materials): {dlambda_dt}")
    levels = {}
    # solve the nominal ring at each mesh level.
    for sc in scales:
        levels[sc] = physics_imec_response(cfg0, sc, mw=mw)
        io_log_progress(f"VAL-8 nominal scale {sc}: {levels[sc]}")
    # the finest level is nominal, and the full undercut is solved on the same level.
    nominal = levels[scales[-1]]
    ucut = physics_imec_response(cfg0, scales[-1], undercut=IMEC_UCUT, mw=mw)
    pm_per_k = dlambda_dt["dlambda_dt_pm_per_k"]
    # tuning efficiency (pm/mW) = FEM gain (C/mW) x dlambda/dT (pm/K).
    pred = {"VAL-8a_tau_heater_us": nominal["tau_heater_us"], "VAL-8b_tau_wg_us": nominal["tau_wg_us"],
            "VAL-8c_eff_no_ucut_pm_per_mw": nominal["eta_h_c_per_mw"] * pm_per_k,
            "VAL-8d_eff_full_ucut_pm_per_mw": ucut["eta_h_c_per_mw"] * pm_per_k,
            "VAL-8e_two_pole": nominal.get("two_pole_fit")}
    targets = IMEC_TARGETS
    comp = {}
    # compare each of VAL-8a..d with its target and tolerance.
    for k in ("VAL-8a_tau_heater_us", "VAL-8b_tau_wg_us", "VAL-8c_eff_no_ucut_pm_per_mw",
              "VAL-8d_eff_full_ucut_pm_per_mw"):
        tid = k[:6]
        # relative error = predicted / target - 1, passing within the tolerance.
        rel = pred[k] / targets[k] - 1
        comp[tid] = {"predicted": pred[k], "target": targets[k], "rel_err": rel, "tolerance": targets["tolerance"][tid],
                     "pass": bool(abs(rel) <= targets["tolerance"][tid])}
    # VAL-8e is recorded as a cross-check when the two-pole fit exists.
    if pred["VAL-8e_two_pole"]:
        tp = pred["VAL-8e_two_pole"]
        # relative error of each of the two fitted times against the CO22-TCPMT times.
        comp["VAL-8e"] = {"predicted": tp, "target": targets["VAL-8e_two_pole"], "status": "cross_check",
                          "rel_err_tau": [tp["tau_us"][i] / targets["VAL-8e_two_pole"]["tau_us"][i] - 1
                                          for i in range(2)]}
    # relative change between the last two mesh levels, or None for a single level.
    comp["mesh_change_last_level"] = {k: levels[scales[-1]][k] / levels[scales[-2]][k] - 1
                                      for k in ("tau_heater_us", "tau_wg_us", "eta_h_c_per_mw")} \
        if len(scales) > 1 else None
    variants = {"full_ucut": ucut}
    # full runs add the sweeps of the unprinted geometry and the geometry search.
    if not opts.quick:
        sweeps = {"imec_table1_materials": dict(), "heater_gap_0p3um": dict(metal_gap_um=0.3),
                  "heater_gap_0p8um": dict(metal_gap_um=0.8), "heater_width_1p5um": dict(metal_width_um=1.5),
                  "heater_width_3um": dict(metal_width_um=3.0), "substrate_100um": dict(sub_um=100.0),
                  "substrate_750um": dict(sub_um=750.0, die_side_mm=0.75), "no_beol_cu": dict(fill_lo=0.0),
                  "beol_cu_fill_0p3": dict(fill_lo=0.3), "beol_keepout_0p5um": dict(keepout_um=0.5),
                  "with_metal_tbr": dict(tbr_shell_um=0.02), "beol_4um": dict(beol_lo_um=4.0)}
        # solve each sweep variant on the production mesh level.
        for name, over in sweeps.items():
            # the imec_table1_materials variant swaps the materials, every other variant changes geometry.
            mats = "imec_table1" if name == "imec_table1_materials" else "mrm"
            variants[name] = physics_imec_response(assembly_imec_config(**over), scales[-1], material_set=mats, mw=mw, two_pole=False)
            v = variants[name]
            io_log_progress(f"VAL-8 {name}: tau_h {v['tau_heater_us']:.2f} tau_wg {v['tau_wg_us']:.2f} us, "
                f"eta {v['eta_h_c_per_mw']:.2f} C/mW")
        variants["imec_table1_full_ucut"] = physics_imec_response(assembly_imec_config(), scales[-1], material_set="imec_table1",
                                                     undercut=IMEC_UCUT, mw=mw, two_pole=False)
        # search assumed geometry for stacks that reproduce both measured times and tuning efficiency.
        # this diagnostic does not feed the Lightmatter model.
        # score is the RMS log ratio to VAL-8a (heater time), VAL-8b (waveguide time) and VAL-8c (efficiency).
        # zero meets all three exactly.
        grid = []
        # heater widths in um.
        for wh in (0.6, 1.5, 3.0):
            # heater heights above the Si in um.
            for gap in (0.3, 0.8):
                # Cu keep-out radii in um.
                for ko in (0.5, 5.0):
                    # M1-M2 level thicknesses in um.
                    for blo in (1.5, 4.0):
                        over = dict(metal_width_um=wh, metal_gap_um=gap, keepout_um=ko, beol_lo_um=blo,
                                    metal_thick_um=0.15)
                        r = physics_imec_response(assembly_imec_config(**over), 2.0, mw=mw, two_pole=False)
                        r["override"] = over
                        # RMS of the log ratios to VAL-8a, VAL-8b and VAL-8c.
                        r["score"] = float(np.sqrt(np.mean(np.log([
                            r["tau_heater_us"] / targets["VAL-8a_tau_heater_us"],
                            r["tau_wg_us"] / targets["VAL-8b_tau_wg_us"],
                            r["eta_h_c_per_mw"] * pm_per_k / targets["VAL-8c_eff_no_ucut_pm_per_mw"]]) ** 2)))
                        grid.append(r)
        # best score first.
        grid.sort(key=itemgetter("score"))
        # record the ranges over the grid, efficiency in pm/mW, and the five best stacks.
        variants["geometry_search"] = {
            "n": len(grid), "tau_wg_us_range": [min(g["tau_wg_us"] for g in grid), max(g["tau_wg_us"] for g in grid)],
            "tau_heater_us_range": [min(g["tau_heater_us"] for g in grid), max(g["tau_heater_us"] for g in grid)],
            "eff_pm_per_mw_range": [min(g["eta_h_c_per_mw"] for g in grid) * pm_per_k,
                                    max(g["eta_h_c_per_mw"] for g in grid) * pm_per_k],
            "best": [{k: g[k] for k in ("override", "score", "tau_heater_us", "tau_wg_us", "eta_h_c_per_mw",
                                        "r_h_c_per_mw")} for g in grid[:5]]}
        io_log_progress(f"VAL-8 geometry search: {variants['geometry_search']}")
    # the data file holds the comparison, the mesh levels, the variants and the run provenance.
    payload = {"schema": SCHEMA_VAL8, "target_ids": ["VAL-8a", "VAL-8b", "VAL-8c", "VAL-8d", "VAL-8e"],
               "source": "Coenen et al., JLT 40(13) 4357 (2022), Tables I-IV, Figs. 6, 10, 16; CO22-TCPMT Table I",
               "targets": targets, "predicted": pred, "comparison": comp, "nominal": nominal, "mesh_levels": levels,
               "dlambda_dt": dlambda_dt, "variants": variants,
               "assumptions": "replication with mrm.materials on the printed geometry and boundary conditions; the "
                              "unpublished dimensions are assumed in assembly_imec_config and varied in the sweep; tau = 63 % time of "
                              "the step response; heater node = heater_resistor observer, waveguide = femwell TE0 "
                              "mode-weighted ring observer (the rib volume average is also given)",
               "config": assembly_imec_config().packing_config_record(), "tool_versions": helper_tool_versions(),
               "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    # write the data file, then its sidecar from the stored numbers.
    path = pathlib.Path(out) / "thermal_val8_imec.json"
    path.write_text(json.dumps(_helper_jsonable(payload), indent=1))
    io_write_val8_sidecar(path)
    io_log_progress(f"VAL-8: {comp}")
    return comp


# write thermal_val8_imec.sidecar.json and return its path.
# copy the schema, file hash, inputs, solver versions, mesh and validation from the stored data file.
# read current material provenance separately.
# no solver is required.
def io_write_val8_sidecar(
    path: str | pathlib.Path,  # path = data file (1) - path of thermal_val8_imec.json - type str | pathlib.Path
) -> (
    pathlib.Path  # return = sidecar (1) - path of the written thermal_val8_imec.sidecar.json - type pathlib.Path
):
    path = pathlib.Path(path)
    d = json.loads(path.read_text())
    comp = d.get("comparison", {})
    nom = d.get("nominal", {})
    side = {
        "schema": d.get("schema", SCHEMA_VAL8), "data_file": path.name, "sha256": io_sha256_file(path),
        "created_utc": d.get("created_utc"),
        "sidecar_written_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "inputs": {"config": d.get("config"), "assumptions": d.get("assumptions"), "source": d.get("source"),
                   "targets": d.get("targets"), "materials_set": nom.get("materials"),
                   "materials": materials.packing_material_sources(),
                   "materials_note": "the data file does not record the materials sha256: this block is read when "
                                     "the sidecar is written; it describes the run only while mrm/data/materials.json "
                                     "is unchanged since created_utc (check with git log)",
                   "dlambda_dt": d.get("dlambda_dt")},
        "tool_versions": d.get("tool_versions"),
        "mesh": {"element": "P2 triangle, axisymmetric",
                 "levels": {k: {"scale": v.get("scale"), "dofs": v.get("dofs")}
                            for k, v in (d.get("mesh_levels") or {}).items()},
                 "production_scale": nom.get("scale"),
                 "mesh_change_last_level": comp.get("mesh_change_last_level")},
        "validation": {tid: {k: c[k] for k in ("predicted", "target", "rel_err", "rel_err_tau", "tolerance", "pass",
                                               "status") if k in c}
                       for tid, c in comp.items() if tid.startswith("VAL-")},
        "note": "07 VAL-8 replication (validation, not calibration); the data file holds the variants and the bounded "
                "geometry search"}
    # the sidecar sits beside the data file with the .sidecar.json suffix.
    sp = path.with_name(path.stem + ".sidecar.json")
    sp.write_text(json.dumps(_helper_jsonable(side), indent=1) + "\n")
    return sp
