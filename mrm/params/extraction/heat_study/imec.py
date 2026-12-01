# Reproduce the published imec heater and waveguide measurements for VAL-8.
from __future__ import annotations

import dataclasses
import datetime
import json
import pathlib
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
    **over,
) -> ThermalConfig:
    base = dict(family="metal_above", film_nm=220.0, lam_m=1.55e-6, width_nm=450.0, slab_nm=70.0, slab_in_um=1.5,
                slab_out_um=1.5, box_um=2.0, sub_um=240.0, die_side_mm=0.24, bottom_bc="dirichlet",
                clad_um=1.2 + 0.22, beol_lo_um=1.5, beol_hi_um=0.5, pass_um=1.0, fill_lo=0.15, fill_hi=0.0,
                via_ratio=0.1, keepout_um=2.0, metal_gap_um=0.45, metal_width_um=0.6, metal_thick_um=0.1,
                metal="w_film", tbr_shell_um=0.0, mode_weight="femwell", undercut_margin_um=0.0)
    base.update(over)
    return ThermalConfig(**base)


# the material table from Table I of Coenen 2022 (CO22-JLT), in the form of `physics_material_table`.
# a variant only - the nominal replication uses mrm.materials.
def physics_imec_material_table(
    cfg: ThermalConfig,
) -> dict:
    rc = lambda rho, cp: rho * cp  # noqa: E731
    si = (150.0, 150.0, rc(2320, 700))
    ox = (1.0, 1.0, rc(2200, 635))
    cu = (400.0, rc(8960, 390))
    f = cfg.fill_lo
    beol = (f * cu[0] + (1 - f) * ox[0], cfg.via_ratio * f * cu[0] + ox[0] / max(1 - f, 1e-6),
            f * cu[1] + (1 - f) * ox[2])
    return {"si_sub": si, "box": ox, "clad": ox, "si_film": si, "si_slab": si, "si_heater": si, "si_cmos": si,
            "beol_lo": beol, "beol_hi": ox, "beol_lo_ko": ox, "beol_hi_ko": ox, "pass": (10.0, 10.0, rc(2200, 2300)),
            "air": (cfg.air_k_w_per_m_k, cfg.air_k_w_per_m_k, AIR_RHO_C_J_PER_M3_K),
            "metal": (100.0, 100.0, rc(10930, 134)), "tbr": ox}


# n_eff of the rib TE0 (bent at R) from femwell with mrm.materials indices at (lambda, T).
def _physics_neff_femwell(
    cfg: ThermalConfig,
    lam_m: float,
    t_k: float,
) -> float:
    c2 = dataclasses.replace(cfg, lam_m=lam_m, t_k=t_k, mode_weight="femwell")
    return float(_physics_mode_weight_points(c2).info["n_eff"])


# dlambda/dT of the ring from femwell n_eff by central differences (+/-10 K and +/-5 nm).
# dlambda/dT = (lambda / n_g) (dn_eff/dT + n_eff alpha_L), with n_g = n_eff - lambda dn_eff/dlambda and alpha_L the linear thermal expansion of Si (1/K).
# results in pm/K.
def _physics_dlambda_dt_arrays(
    cfg: ThermalConfig,
) -> dict:
    lam, T = cfg.lam_m, cfg.t_k
    n0 = _physics_neff_femwell(cfg, lam, T)
    dT = 10.0
    dn_dT = (_physics_neff_femwell(cfg, lam, T + dT) - _physics_neff_femwell(cfg, lam, T - dT)) / (2 * dT)
    dl = 5e-9
    dn_dl = (_physics_neff_femwell(cfg, lam + dl, T) - _physics_neff_femwell(cfg, lam - dl, T)) / (2 * dl)
    ng = n0 - lam * dn_dl
    a_l = float(materials.physics_silicon_expansion_coefficient(T))
    return {"n_eff": n0, "n_g": ng, "dneff_dt_per_k": dn_dT, "alpha_l_per_k": a_l,
            "dlambda_dt_pm_per_k": lam / ng * (dn_dT + n0 * a_l) * 1e12,
            "dlambda_dt_thermo_optic_only_pm_per_k": lam / ng * dn_dT * 1e12,
            "method": "femwell bent TE0 (R = %.2f um), central differences +/-10 K and +/-5 nm, mrm.materials" %
                      cfg.radius_um}


# Our own dlambda/dT of a ring cross-section (see `_physics_dlambda_dt_arrays`), run in a subprocess so that the femwell memory goes back to the OS.
def physics_mode_dlambda_dt(
    cfg: ThermalConfig,
) -> dict:
    import concurrent.futures as cf
    import multiprocessing as mp
    with cf.ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as ex:
        return ex.submit(_physics_dlambda_dt_arrays, cfg).result()


# one axisymmetric FEM run of the imec ring - the heater source and the VAL-8 observers.
# material_set - "mrm" (mrm.materials) or "imec_table1" (`physics_imec_material_table`).
# undercut - (radius, depth), um, of an air cavity under the ring, or None.
# Observers - the rib volume average (imec's waveguide node), the heater, and with `mw` the mode-weighted ring observer (then that one is the waveguide).
# returns the gains (C/mW), the 63 % times (us), the heater-to-waveguide coupling and, with two_pole, a two-pole Foster fit.
def physics_imec_response(
    cfg: ThermalConfig,
    scale: float,
    material_set: str = "mrm",
    undercut=None,
    mw: ModeWeight | None = None,
    two_pole: bool = True,
) -> dict:
    rects = assembly_ring_geometry(cfg)
    if undercut is not None:
        r_uc, depth = undercut
        rects.append(Rect("undercut", 0.0, r_uc, -cfg.box_um - depth, -cfg.box_um, "air", 6))
    spec = assembly_mesh_spec(cfg, rects, scale, "ring")
    p, t, reg = assembly_axisym_mesh(rects, spec)
    mats = physics_imec_material_table(cfg) if material_set == "imec_table1" else physics_material_table(cfg)
    fem = AxisymFEM(p, t, reg, rects, mats, cfg.helper_substrate_bottom_um, cfg.bottom_bc, cfg.h_bottom_w_per_m2_k)
    b_heater = fem.helper_restrict_free_dofs(fem.assembly_region_vector({"heater0": 1.0}))
    rows = [fem.assembly_region_vector({"rib": 1.0}), fem.assembly_region_vector({"heater0": 1.0})]   # imec - rib volume average
    if mw is not None:
        rows.append(fem.assembly_point_vector(np.vstack([mw.r, mw.z]), mw.w_obs * mw.r))
    C = np.vstack([fem.helper_restrict_free_dofs(r) for r in rows])
    B = b_heater[:, None]
    dc = fem.solver_dc_gains(B, C)
    fem.cache_release_dc_factorization()
    fm = fem.assembly_krylov_rom(B, C, per_decade=3.0)
    t63 = fm.physics_time_to_fraction()
    out = {"eta_h_rib_c_per_mw": dc[0, 0] * 1e-3, "r_h_c_per_mw": dc[1, 0] * 1e-3,
           "tau_wg_rib_us": t63[0, 0] * 1e6, "tau_heater_us": t63[1, 0] * 1e6, "dofs": int(fem.n), "scale": scale,
           "materials": material_set}
    row_wg = 2 if mw is not None else 0
    out["eta_h_c_per_mw"] = dc[row_wg, 0] * 1e-3
    out["tau_wg_us"] = t63[row_wg, 0] * 1e6
    out["coupling"] = dc[row_wg, 0] / dc[1, 0]
    if two_pole:
        tt = np.logspace(-8, -2, 241)
        ff = F_FIT_HZ[F_FIT_HZ <= 1e7]
        y = fm.physics_step_response(tt)[row_wg, 0]
        # two poles, started log-spaced over [1 us, 100 us], fitted to the waveguide response of this run
        taus2, res2, _ = mor.solver_fit_common_foster(ff, fm.physics_frequency_response(ff)[row_wg], tt, y[None], np.array([dc[row_wg, 0]]), 2,
                                               1e-6, 1e-4, polish=True, vf_iter=20)
        order = np.argsort(taus2)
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
    fams,
    films,
    opts,
    out,
):
    scales = (2.0, 1.414, 1.0) if not opts.quick else (3.0,)
    cfg0 = assembly_imec_config(mode_weight="uniform_core" if opts.quick else "femwell")
    mw = physics_mode_weight(cfg0) if not opts.quick else None
    dlambda_dt = (physics_mode_dlambda_dt(cfg0) if not opts.quick
                  else {"dlambda_dt_pm_per_k": 74.2, "method": "quick: imec 74.2"})
    io_log_progress(f"VAL-8 imec rib (our materials): {dlambda_dt}")
    levels = {}
    for sc in scales:
        levels[sc] = physics_imec_response(cfg0, sc, mw=mw)
        io_log_progress(f"VAL-8 nominal scale {sc}: {levels[sc]}")
    nominal = levels[scales[-1]]
    ucut = physics_imec_response(cfg0, scales[-1], undercut=IMEC_UCUT, mw=mw)
    pm_per_k = dlambda_dt["dlambda_dt_pm_per_k"]
    pred = {"VAL-8a_tau_heater_us": nominal["tau_heater_us"], "VAL-8b_tau_wg_us": nominal["tau_wg_us"],
            "VAL-8c_eff_no_ucut_pm_per_mw": nominal["eta_h_c_per_mw"] * pm_per_k,
            "VAL-8d_eff_full_ucut_pm_per_mw": ucut["eta_h_c_per_mw"] * pm_per_k,
            "VAL-8e_two_pole": nominal.get("two_pole_fit")}
    targets = IMEC_TARGETS
    comp = {}
    for k in ("VAL-8a_tau_heater_us", "VAL-8b_tau_wg_us", "VAL-8c_eff_no_ucut_pm_per_mw",
              "VAL-8d_eff_full_ucut_pm_per_mw"):
        tid = k[:6]
        rel = pred[k] / targets[k] - 1
        comp[tid] = {"predicted": pred[k], "target": targets[k], "rel_err": rel, "tolerance": targets["tolerance"][tid],
                     "pass": bool(abs(rel) <= targets["tolerance"][tid])}
    if pred["VAL-8e_two_pole"]:
        tp = pred["VAL-8e_two_pole"]
        comp["VAL-8e"] = {"predicted": tp, "target": targets["VAL-8e_two_pole"], "status": "cross_check",
                          "rel_err_tau": [tp["tau_us"][i] / targets["VAL-8e_two_pole"]["tau_us"][i] - 1
                                          for i in range(2)]}
    comp["mesh_change_last_level"] = {k: levels[scales[-1]][k] / levels[scales[-2]][k] - 1
                                      for k in ("tau_heater_us", "tau_wg_us", "eta_h_c_per_mw")} \
        if len(scales) > 1 else None
    variants = {"full_ucut": ucut}
    if not opts.quick:
        sweeps = {"imec_table1_materials": dict(), "heater_gap_0p3um": dict(metal_gap_um=0.3),
                  "heater_gap_0p8um": dict(metal_gap_um=0.8), "heater_width_1p5um": dict(metal_width_um=1.5),
                  "heater_width_3um": dict(metal_width_um=3.0), "substrate_100um": dict(sub_um=100.0),
                  "substrate_750um": dict(sub_um=750.0, die_side_mm=0.75), "no_beol_cu": dict(fill_lo=0.0),
                  "beol_cu_fill_0p3": dict(fill_lo=0.3), "beol_keepout_0p5um": dict(keepout_um=0.5),
                  "with_metal_tbr": dict(tbr_shell_um=0.02), "beol_4um": dict(beol_lo_um=4.0)}
        for name, over in sweeps.items():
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
        for wh in (0.6, 1.5, 3.0):
            for gap in (0.3, 0.8):
                for ko in (0.5, 5.0):
                    for blo in (1.5, 4.0):
                        over = dict(metal_width_um=wh, metal_gap_um=gap, keepout_um=ko, beol_lo_um=blo,
                                    metal_thick_um=0.15)
                        r = physics_imec_response(assembly_imec_config(**over), 2.0, mw=mw, two_pole=False)
                        r["override"] = over
                        r["score"] = float(np.sqrt(np.mean(np.log([
                            r["tau_heater_us"] / targets["VAL-8a_tau_heater_us"],
                            r["tau_wg_us"] / targets["VAL-8b_tau_wg_us"],
                            r["eta_h_c_per_mw"] * pm_per_k / targets["VAL-8c_eff_no_ucut_pm_per_mw"]]) ** 2)))
                        grid.append(r)
        grid.sort(key=lambda r: r["score"])
        variants["geometry_search"] = {
            "n": len(grid), "tau_wg_us_range": [min(g["tau_wg_us"] for g in grid), max(g["tau_wg_us"] for g in grid)],
            "tau_heater_us_range": [min(g["tau_heater_us"] for g in grid), max(g["tau_heater_us"] for g in grid)],
            "eff_pm_per_mw_range": [min(g["eta_h_c_per_mw"] for g in grid) * pm_per_k,
                                    max(g["eta_h_c_per_mw"] for g in grid) * pm_per_k],
            "best": [{k: g[k] for k in ("override", "score", "tau_heater_us", "tau_wg_us", "eta_h_c_per_mw",
                                        "r_h_c_per_mw")} for g in grid[:5]]}
        io_log_progress(f"VAL-8 geometry search: {variants['geometry_search']}")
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
    path,
) -> pathlib.Path:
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
    sp = path.with_name(path.stem + ".sidecar.json")
    sp.write_text(json.dumps(_helper_jsonable(side), indent=1) + "\n")
    return sp
