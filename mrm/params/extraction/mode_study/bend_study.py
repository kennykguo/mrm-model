# Assemble the bend study with the conditions and uncertainties of each comparison.
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from mrm.params.extraction import common
from mrm.params.extraction.mode_study.bend_checks import (
    MEEP_CYL_FEM_PRED_RECORDED_UM,
    MEEP_CYL_M,
    MEEP_CYL_R_UM,
    TIDY3D_T01_JSON,
    TIDY3D_V01_JSON,
    validation_bessel_benchmark,
    validation_meep_check,
    validation_meep_order_sensitivity,
    validation_meep_series_verdict,
    validation_matching_ring_rows,
    validation_pml_benchmark_2d,
)
from mrm.params.extraction.mode_study.extractor import Extractor
from mrm.params.extraction.mode_study.settings import SCHEMA_STUDY, Settings
from mrm.units import T0_K


# the bend-formulation study.
# writes `modes_study_bend.json` and its sidecar into `out_dir`.
# it settles the disagreement of the tool smoke tests — femwell's isotropic map gives a bend shift of +0.0014 at R = 7.5 um, Tidy3D +0.00038.
# the 400 x 200 nm strip is solved at 3, 5 and 7.5 um with the exact and the isotropic map (and Tidy3D), then the analytic 2-D benchmarks (Bessel, PML against Hankel) and, unless `meep=False` or --quick, cylindrical Meep (rows from $MRM_MEEP_CYL_JSON if set).
def io_bend_study(
    st: Settings,  # st = settings (mixed units) - mesh scale, quick flag and Tidy3D flag - type Settings
    out_dir: Path,  # out_dir = directory (1) - output directory of modes_study_bend.json - type Path
    *,
    meep: bool = True,  # meep = Meep flag (1) - False skips the cylindrical Meep check - type bool
) -> (
    dict  # return = study (mixed units) - strip bend shifts, 2-D benchmarks, optional Meep block and verdict - type dict
):
    common.io_log_progress("=== bend formulation study")
    xs = common.XSECS["strip400x200"]
    ex = Extractor(xs, st)
    # reference temperature converted from C to K.
    t_k = common.T_REF_C + T0_K
    rows = []
    # a quick run solves only the 7.5 um radius.
    radii = (3.0, 5.0, 7.5) if not st.quick else (7.5,)
    # solve the strip at each radius.
    for R in radii:
        # straight n_eff and bent n_eff with the exact and the isotropic map.
        r = {"R_um": R, "straight": ex.physics_effective_index(), "exact": ex.physics_effective_index(R=R), "isotropic": ex.physics_effective_index(R=R, form="isotropic")}
        # Tidy3D adds its bent +/-R values and straight n_eff when enabled.
        if st.tidy3d:
            td = common.solver_tidy3d_mode(xs, xs.lam0_um, t_k, radius_um=R, dl_fine_um=0.005)
            ts = common.solver_tidy3d_mode(xs, xs.lam0_um, t_k, dl_fine_um=0.005)
            r.update(tidy3d_straight=float(np.real(ts["n_eff"])), tidy3d_mean=float(np.real(td["n_eff"])),
                     tidy3d_plus=float(np.real(td["n_eff_plus"])), tidy3d_minus=float(np.real(td["n_eff_minus"])))
            # bend shift = bent n_eff - straight n_eff.
            r["tidy3d_shift"] = r["tidy3d_mean"] - r["tidy3d_straight"]
        # bend shifts of the exact and the isotropic map.
        r["exact_shift"] = r["exact"] - r["straight"]
        r["isotropic_shift"] = r["isotropic"] - r["straight"]
        rows.append(r)
        common.io_log_progress(f"  bend {r}")
    out = {"schema": SCHEMA_STUDY,
           "question": "docs/research/05_tools.md, '5. Disagreements found': femwell's isotropic "
           "conformal map gives +0.0014 at R = 7.5 um, Tidy3D's exact transform +0.00038. Which is right?",
           "strip_bend_shift": rows, "bessel_2d": validation_bessel_benchmark(st), "pml_hankel_2d": validation_pml_benchmark_2d(st)}
    # cylindrical Meep runs unless disabled or quick.
    if meep and not st.quick:
        # a failed Meep check is recorded instead of stopping the study.
        try:
            out["meep_cylindrical"] = validation_meep_check(st, precomputed=os.environ.get("MRM_MEEP_CYL_JSON"))
        except Exception as e:
            # store the first 400 characters of the error.
            out["meep_cylindrical"] = {"error": repr(e)[:400]}
    # the verdict uses the Bessel rows of the finest mesh.
    b = out["bessel_2d"]["rows"]
    fin = [r for r in b if r["h_nm"] == min(rr["h_nm"] for rr in b)]
    out["verdict"] = {
        "exact_transform_max_abs_error_vs_bessel": max(abs(r["err_exact"]) for r in fin),
        "isotropic_map_max_abs_error_vs_bessel": max(abs(r["err_isotropic"]) for r in fin),
        "conclusion": "the exact (anisotropic) transform is right: it reproduces the analytic Bessel eigenvalue of "
                      "a 2-D ring to < 1e-7 for both polarizations and Tidy3D's +/-R mean in 3-D; femwell's "
                      "isotropic eps(1+x/R)^2 overestimates the bend shift (x3.7 at R = 7.5 um), because it "
                      "approximates the conformal coordinate ln(r/R) by x/R and drops the mu tensor. modes.py uses "
                      "the exact transform."}
    mc = out.get("meep_cylindrical") or {}
    # the order sensitivity needs a Meep series, otherwise it is None.
    side = {"schema": SCHEMA_STUDY, "inputs": {"materials": common.packing_materials_input(),
                                               "geometry": common.packing_geometry_input(xs)},
            "mesh": common.MeshSpec(scale=st.mesh_scale).packing_artefact_record(),
            "validation": {**out["verdict"], "meep_order_sensitivity": validation_meep_order_sensitivity(
                (mc.get("series") or {}).get("averaging"), mc["fem_pred_lambda_um"]) if mc.get("series") else None}}
    common.io_write_artefact("modes_study_bend", out, side, out_dir=out_dir)
    return out


# the bend-shift row of cross-section x at its r_ref, from the committed modes artefact.
def packing_r_ref_row(
    x: str,  # x = cross-section (1) - name of the committed modes artefact - type str
    arts: dict,  # arts = artefacts (mixed units) - committed modes artefact keyed by cross-section name - type dict
) -> (
    dict  # return = row (1) - n_eff values and bend shifts at r_ref with their source - type dict
):
    # d is the artefact, cc its Tidy3D cross-check and st0 its straight n_eff.
    d = arts[x]
    cc = d["crosscheck"]
    st0 = d["straight"]["n_eff"]
    # extrapolated Tidy3D bend shift = bent f0 - straight f0.
    t3_ext = cc["bent_extrapolated"]["f0"] - cc["straight_extrapolated"]["f0"]
    # isotropic n_eff = straight n_eff + isotropic bend shift.
    return {"xsec": x, "R_um": d["r_ref_um"], "straight": st0, "exact": d["n_eff"],
            "isotropic": st0 + cc["femwell_isotropic_bend_shift"],
            "exact_shift": cc["femwell_exact_bend_shift"], "isotropic_shift": cc["femwell_isotropic_bend_shift"],
            "tidy3d_straight": cc["straight_extrapolated"]["f0"], "tidy3d_mean": cc["bent_extrapolated"]["f0"],
            "tidy3d_shift": cc["tidy3d_bend_shift"][-1],
            "tidy3d_shift_by_grid": {"dl_nm": [r["dl_nm"] for r in cc["rows"]], "shift": cc["tidy3d_bend_shift"]},
            "tidy3d_shift_extrapolated": t3_ext,
            "source": f"modes_{x}.json crosscheck: FEM production mesh (h_core 15 nm, Richardson error of n_eff "
                      f"{d['discretization_error']['n_eff_bent']:.1e}); Tidy3D local solver on interface-aligned "
                      f"10/5/2.5 nm grids, +R/-R mean (tidy3d_shift = finest grid)"}


# combine stored checks into the bend-study schema without running a solver.
# inputs include a quick study, cylindrical Meep runs, committed mode artifacts, the Tidy3D smoke check, and recorded FEM resonance predictions.
# each block names its source.
# the sidecar records input hashes and checks that a full study would add.
# stored results retain their original resolution limits.
def assembly_stored_bend_study(
    quick_study_json: str | Path,  # quick_study_json = quick study (1) - path of a --quick modes_study_bend.json - type str | Path
    meep_cyl_json: str | Path,  # meep_cyl_json = Meep rows (1) - path of the cylindrical Meep run rows - type str | Path
    *,
    out_dir: Path | None = None,  # out_dir = directory (1) - output directory, or None for the default artefact directory - type Path | None
) -> (
    dict  # return = study (mixed units) - bend study assembled from stored results - type dict
):
    qpath, mpath = Path(quick_study_json), Path(meep_cyl_json)
    quick = json.loads(qpath.read_text())
    # the quick study must use the bend-study schema.
    if quick.get("schema") != SCHEMA_STUDY:
        raise ValueError(f"{qpath}: not a {SCHEMA_STUDY} file")
    sources = {"quick_study": {"file": str(qpath), "sha256": common.io_sha256_file(qpath),
                               "what": "python -m mrm.extraction.modes --quick --study only (2026-10-09): bessel_2d, "
                                       "pml_hankel_2d and a coarse-mesh (h_core 30 nm) strip row at R = 7.5 um"},
               "meep_cyl_runs": {"file": str(mpath), "sha256": common.io_sha256_file(mpath),
                                 "what": "python -m mrm.extraction.modes --meep-cyl-only (2026-10-09; 9 runs, peak "
                                         "RSS 0.23 GB)"},
               "tidy3d_v01": {"file": str(TIDY3D_V01_JSON.relative_to(common.ROOT)),
                              "sha256": common.io_sha256_file(TIDY3D_V01_JSON),
                              "what": "Tidy3D local solver, strip 400 x 200 nm, constant n_Si 3.50053 / n_ox 1.44680, "
                                      "uniform 20/10/5 nm grids, +R/-R at 7.5 um (05 verification V1)"},
               "tidy3d_t01": {"file": str(TIDY3D_T01_JSON.relative_to(common.ROOT)),
                              "sha256": common.io_sha256_file(TIDY3D_T01_JSON),
                              "what": "Tidy3D straight strip, constant indices: waveguide-only group index"}}
    arts = {}
    # load each committed modes artefact and record its hash.
    for x in ("strip400x200", "rib160", "rib200"):
        d, side = common.io_load_artefact(f"modes_{x}")
        arts[x] = d
        sources[f"modes_{x}"] = {"file": f"mrm/data/extracted/modes_{x}.json", "sha256": side["sha256"]}

    # 1. 3-D bend shifts - FEM exact / isotropic against Tidy3D's exact transform (+R/-R mean)
    strip = arts["strip400x200"]
    # t3_75 is the Tidy3D mean bend shift at 7.5 um keyed by grid step.
    v01 = json.loads(TIDY3D_V01_JSON.read_text())
    t3_75 = {k: v["mean_shift7p5"] for k, v in v01.items()}
    # q75 is the quick-study row at 7.5 um.
    q75 = [r for r in quick["strip_bend_shift"] if abs(r["R_um"] - 7.5) < 1e-12]
    # the strip at r_ref, then at 7.5 um with the finest Tidy3D grid and grid steps converted to nm.
    rows = [packing_r_ref_row("strip400x200", arts),
            {"xsec": "strip400x200", "R_um": 7.5, "straight": strip["straight"]["n_eff"],
             "exact": strip["alt_radius"]["n_eff"], "isotropic": strip["alt_radius"]["n_eff_isotropic"],
             "exact_shift": strip["alt_radius"]["n_eff"] - strip["straight"]["n_eff"],
             "isotropic_shift": strip["alt_radius"]["n_eff_isotropic"] - strip["straight"]["n_eff"],
             "tidy3d_shift": t3_75[min(t3_75, key=float)],
             "tidy3d_shift_by_grid": {"dl_nm": [float(k) * 1e3 for k in t3_75], "shift": list(t3_75.values())},
             "tidy3d_plus": v01[min(v01, key=float)]["plus7p5"], "tidy3d_minus": v01[min(v01, key=float)]["minus7p5"],
             "source": "FEM: modes_strip400x200.json straight and alt_radius (production mesh, materials indices); "
                       "Tidy3D: 05 verification V1 (constant n_Si 3.50053 / n_ox 1.44680, 0.005 / 0.003 below the "
                       "materials model; the shift is a difference and moves by < 2e-6 over the three grids)"}]
    # append the quick coarse-mesh repeat of the 7.5 um row.
    for r in q75:
        rows.append(dict(r, xsec="strip400x200", source="--quick study (mesh h_core 30 nm): coarse-mesh repeat of "
                                                        "the 7.5 um row, no Tidy3D"))
    rib_rows = [packing_r_ref_row("rib160", arts), packing_r_ref_row("rib200", arts)]
    # the isotropic map's excess shift scales as 1/R^2 (the smoke-test check V1 found the same for Tidy3D's mean shift) - rows[0] is at r_ref, rows[1] at 7.5 um
    ex_ref, ex_75 = (rows[0]["isotropic_shift"] - rows[0]["exact_shift"],
                     rows[1]["isotropic_shift"] - rows[1]["exact_shift"])
    scaling = {"isotropic_excess_shift_r_ref": ex_ref, "isotropic_excess_shift_7p5": ex_75,
               "ratio": ex_ref / ex_75, "ratio_if_1_over_r2": (7.5 / rows[0]["R_um"]) ** 2,
               "isotropic_over_exact_shift_7p5": rows[1]["isotropic_shift"] / rows[1]["exact_shift"]}

    # 2.
    # cylindrical Meep (3-D vectorial ring, one azimuthal order) against the recorded FEM predictions
    # n is the material indices at 1.31 um and the reference temperature in K.
    n = common.physics_material_indices(common.XSECS["strip400x200"], 1.31, common.T_REF_C + T0_K)
    nsi, nox = n["si"], n["clad"]
    allrows = json.loads(mpath.read_text())
    mrows = validation_matching_ring_rows(allrows, MEEP_CYL_R_UM, MEEP_CYL_M, nsi, nox)
    # every Meep row must match the ring radius, order and indices.
    if not mrows or len(mrows) != len(allrows):
        raise ValueError(f"{mpath}: supply Meep rows for the 400 by 200 nm strip with matching radius, order and indices")
    pred = dict(MEEP_CYL_FEM_PRED_RECORDED_UM)
    series, mverdict = validation_meep_series_verdict(mrows, pred)
    # ng_const is the constant-index straight group index from Tidy3D t01.
    t01 = json.loads(TIDY3D_T01_JSON.read_text())
    ng_const = t01["straight"]["n_g"]
    # excess shift at 7.5 um scaled by (7.5/R)^2, converted with d lambda = lambda dn_eff / n_g to nm.
    pred_diff_scaled_nm = ex_75 * (7.5 / MEEP_CYL_R_UM) ** 2 * 1.3075 / ng_const * 1e3
    # predicted isotropic - exact difference in nm and its consistency with the scaled estimate.
    meep = {"R_um": MEEP_CYL_R_UM, "m": MEEP_CYL_M, "n_si": nsi, "n_ox": nox, "geometry": "strip 400 x 200 nm, "
            "oxide all round, constant indices (materials values at 1310 nm, 25 C)",
            "fem_pred_lambda_um": pred,
            "fem_pred_provenance": "recorded: meep_check() of the interrupted run (exact and isotropic maps, h_core "
                                   "10 nm); the numbers are in archive/docs/handoff/extract_modes.md, the output file was not "
                                   "kept. Not recomputed (the resumed task forbids FEM runs)",
            "fem_pred_difference_nm": (pred["isotropic"] - pred["exact"]) * 1e3,
            "fem_pred_difference_consistency": {
                "estimate_nm": pred_diff_scaled_nm,
                "method": "the isotropic map's excess bend shift at 7.5 um (production artefact) scaled by "
                          "(7.5/3)^2 (the 1/R^2 law checked between r_ref and 7.5 um), converted with "
                          "d lambda = lambda dn_eff / n_g, n_g = 4.142 (05 t01, constant indices)",
                "rel_diff_vs_recorded": pred_diff_scaled_nm / ((pred["isotropic"] - pred["exact"]) * 1e3) - 1.0},
            "rows": mrows, "series": series, "verdict": mverdict,
            "note": "subpixel averaging on: monotone, first order (p = 0.97); off: staircasing makes the series "
                    "erratic (not used). No new Meep run was made for this artefact (Kenny, 2026-10-09)."}

    # 3.
    # verdict (the same quantities as io_bend_study)
    # fin is the Bessel rows of the finest mesh and t3 the rows with a Tidy3D shift.
    b = quick["bessel_2d"]["rows"]
    fin = [r for r in b if r["h_nm"] == min(rr["h_nm"] for rr in b)]
    t3 = [r for r in rows + rib_rows if "tidy3d_shift" in r]
    # the Meep distances are None without a Meep verdict.
    verdict = {
        "exact_transform_max_abs_error_vs_bessel": max(abs(r["err_exact"]) for r in fin),
        "isotropic_map_max_abs_error_vs_bessel": max(abs(r["err_isotropic"]) for r in fin),
        "exact_vs_tidy3d_max_rel_diff_of_shift": max(abs(r["exact_shift"] / r["tidy3d_shift"] - 1) for r in t3),
        "isotropic_vs_tidy3d_min_ratio_of_shift": min(r["isotropic_shift"] / r["tidy3d_shift"] for r in t3),
        "meep_distance_to_exact_nm": mverdict["distance_to_exact_nm"] if mverdict else None,
        "meep_distance_to_isotropic_nm": mverdict["distance_to_isotropic_nm"] if mverdict else None,
        "meep_extrapolation_uncertainty_nm": mverdict["extrapolation_uncertainty_nm"] if mverdict else None,
        "pml_vs_hankel_max_rel_err_q": max(abs(r["rel_err_median"]) for r in quick["pml_hankel_2d"]["rows"]),
        "conclusion": "the exact (anisotropic) transform is right: it reproduces the analytic Bessel eigenvalue of "
                      "a 2-D ring to < 1e-7 for both polarizations, Tidy3D's +/-R mean bend shift in 3-D to "
                      "within 2 % at r_ref and 7.5 um (three cross-sections), and the cylindrical Meep resonance "
                      "within the extrapolation range. femwell's isotropic eps(1+x/R)^2 overestimates the bend shift "
                      "(x3.7 at R = 7.5 um; the excess scales as 1/R^2), because it approximates the conformal "
                      "coordinate ln(r/R) by x/R and drops the mu tensor. modes.py uses the exact transform."}
    out = {"schema": SCHEMA_STUDY,
           "question": "docs/research/05_tools.md, '5. Disagreements found': femwell's isotropic conformal map "
                       "gives +0.0014 at R = 7.5 um, Tidy3D's exact transform +0.00038. Which is right?",
           "assembled_from_existing_results": True,
           "strip_bend_shift": rows, "rib_bend_shift": rib_rows, "bend_shift_scaling": scaling,
           "bessel_2d": dict(quick["bessel_2d"], source="--quick study (R = 3 um, h = 20 / 10 nm)"),
           "pml_hankel_2d": dict(quick["pml_hankel_2d"], source="--quick study (R = 4 um only)"),
           "meep_cylindrical": meep, "verdict": verdict}
    not_done = [
        "strip rows at R = 3 and 5 um with Tidy3D (full study); replaced by r_ref and 7.5 um rows from the committed "
        "artefacts and the V1 check of docs/research/05_tools.md",
        "Bessel benchmark at R = 6.5 um and h = 5 nm; R = 3 um at h = 20 / 10 nm is already at the 1e-7 level",
        "PML-Hankel benchmark at R = 3 and 5 um; R = 4 um (Q_rad 2.7e4) is stored",
        "FEM predictions of the Meep resonance re-run and stored (recorded values used)",
        "a finer Meep resolution (160 px/um) to tighten the first-order extrapolation (Meep not run, per Kenny)"]
    # the sidecar records inputs, meshes, validation and how the study was assembled.
    side = {"schema": SCHEMA_STUDY,
            "inputs": {"materials": common.packing_materials_input(),
                       "geometry": common.packing_geometry_input(common.XSECS["strip400x200"]),
                       "sources": sources},
            "mesh": {"bessel_2d_h_nm": sorted({r["h_nm"] for r in b}),
                     "pml_hankel_2d": "core h 10 nm, outside 30 nm; four PML/window settings",
                     "strip_rows": "production FEM mesh h_core 15 nm (modes_<xsec>.json); quick row h_core 30 nm",
                     "tidy3d_grids_nm": {"r_ref": [10.0, 5.0, 2.5], "7.5um": [20.0, 10.0, 5.0]},
                     "meep_resolution_px_per_um": sorted({r["res"] for r in mrows})},
            "validation": {**verdict, "meep_order_sensitivity": validation_meep_order_sensitivity(series.get("averaging"), pred)},
            "assembly": {"method": "assembly_stored_bend_study: calculated from saved solver outputs",
                         "command": "python -m mrm.params.extraction.modes --assemble-study QUICK_STUDY_JSON MEEP_CYL_JSON",
                         "full_study_command": "MRM_MEEP_CYL_JSON=<meep rows> .venv/bin/python tools/memguard.py "
                                               "--heavy -- .venv/bin/python -m mrm.params.extraction.modes --study only "
                                               "[--meep-pred-scale 0.7071]",
                         "not_done": not_done}}
    common.io_write_artefact("modes_study_bend", out, side, out_dir=out_dir)
    return out
