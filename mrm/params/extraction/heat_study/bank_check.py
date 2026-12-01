# Check whether separate single-ring thermal responses predict the full eight-ring bank.
from __future__ import annotations

import hashlib
import json
import pathlib
import tempfile
import numpy as np
from mrm import materials

from mrm.params.extraction.heat_study.artifacts import _helper_jsonable, io_artefact_paths, io_update_sidecar
from mrm.params.extraction.heat_study.convergence import validation_richardson_mesh_error
from mrm.params.extraction.heat_study.device import CROSS_R_UM, FAMILIES, FILMS, assembly_default_config, io_log_progress
from mrm.params.extraction.heat_study.mesh3d import physics_three_d_response
from mrm.params.extraction.heat_study.observations import assembly_ring_model, physics_mode_weight
from mrm.params.extraction.heat_study.results import io_write_comparison
from mrm.params.extraction.heat_study.settings import RunOptions


# Limit on the superposition error of the 8-ring bank - max |y_bank(t) - y_ROM(t)| / y_ROM(inf) of the crosstalk.
SUPERPOSITION_TARGET = 0.10


# the flat sidecar keys (validation.superposition_*) from a crosscheck_3d stage record (the default family's).
# the error is the step metric max_step_err_frac_all (max over 10 ns .. 10 ms of |y_bank - y_ax| / y_ax(inf)) - records written before that metric existed carry max_residue_l1_rel_err_all only (not used - ill-posed).
# y_ax is the axisymmetric single-ring Krylov ROM for the same variant at the exact bank distances.
# this comparison excludes Foster-fit and cross_r_um distance-interpolation errors.
# record those errors separately in validation.all_pairs and stages.crosscheck_3d.distance_interpolation.
def packing_superposition_record(
    c3d: dict,  # c3d = crosscheck_3d (mixed units) - stored 3-D stage record with bank, variant and distance_interpolation - type dict
) -> (
    dict  # return = superposition (mixed units) - superposition_rel_err, _target, _pass and _note sidecar keys - type dict
):
    bank = c3d["bank"]
    err = float(bank["max_step_err_frac_all"])
    h = bank.get("h_ring_um", (bank.get("info") or {}).get("h_ring_um"))
    v = c3d.get("variant", {})
    di = c3d.get("distance_interpolation") or {}
    # largest distance-interpolation error at the bank distances, None without records.
    di_max = max((abs(x.get("rel_err", 0.0)) for x in di.values()), default=None)
    # the note rounds the interpolation error when present and marks the decomposition keys pending in older records.
    return {"superposition_rel_err": err, "superposition_target": SUPERPOSITION_TARGET,
            "superposition_pass": bool(err < SUPERPOSITION_TARGET),
            "superposition_note": (
                f"max over pairs and over t in [10 ns, 10 ms] of |y_bank(t) - y_ax(t)| / y_ax(inf) for the "
                f"{bank['n_rings']}-ring 3-D bank (inring_noundercut 160, pitch {c3d.get('pitch_um')} um, "
                f"{v.get('bottom_bc', 'dirichlet')} bottom under {v.get('sub_um', 200.0)} um substrate, 3-D mesh "
                f"{h} um at the rings); y_ax = the axisymmetric single-ring FEM of the same variant at the exact bank "
                f"distances, so the Foster-fit error (validation.all_pairs) and the distance-interpolation error of "
                f"the cross_r_um grid (log-log, max {di_max if di_max is None else round(di_max, 4)} at the bank "
                f"distances; stages.crosscheck_3d.distance_interpolation of thermal_rom_inring_noundercut_160.json) "
                f"come on top; measured on the default family only; it mixes 3-D discretization error and multibody "
                f"effects (decomposition keys max_discretization_dc_rel_all / max_multibody_step_err_frac_all in "
                f"stages.crosscheck_3d.bank{'' if 'max_multibody_step_err_frac_all' in bank else ' are pending'})")}


# indices of the driven rings in the 3-D bank of n_bank rings - the first ring and ring n_bank // 2 - 1 (one in the middle), each driven once.
# for n_bank <= 3 both are ring 0, so only ring 0 is driven.
def helper_bank_driven_rings(
    n_bank: int,  # n_bank = n (1) - number of rings in the 3-D bank - type int scalar
) -> (
    list  # return = driven (1) - sorted indices of the driven rings - type list of int
):
    # banks of more than two rings drive ring 0 and ring n_bank // 2 - 1, which coincide for three rings.
    return sorted({0, n_bank // 2 - 1}) if n_bank > 2 else [0]


# run the 3-D checks on inring_noundercut with a 160 nm film.
# compare a single ring without leads to the axisymmetric model at opts.h3d_levels.
# add leads and a bus to measure their effect.
# then compare an eight-ring bank with the axisymmetric single-ring responses at exact bank distances.
# report cross_r_um distance-interpolation error separately.
# full runs also compare four silicide resistor arcs with two complete annuli.
# all comparisons use a Dirichlet bottom under 200 um of substrate to limit lateral truncation error.
# save results in crosscheck_3d and copy validation.superposition_* into every artefact sidecar.
def io_stage_three_d(
    fams: list,  # fams = families (1) - heater-family names from the command line, unused because the check runs on the default family - type list of str
    films: list,  # films = t_film (nm) - film thicknesses from the command line, unused because the check runs on 160 nm - type list of int
    opts: RunOptions,  # opts = settings (mixed units) - quick flag and 3-D mesh sizes h3d_levels and h3d_bank in um - type RunOptions
    out: pathlib.Path,  # out = directory (1) - artefact directory - type pathlib.Path
) -> (
    dict  # return = summary (mixed units) - crosscheck_3d record without the per-pair bank records - type dict
):
    fam, film = "inring_noundercut", 160.0
    cfg = assembly_default_config(fam, film, bottom_bc="dirichlet", sub_um=200.0)
    # quick runs use the uniform_core weight instead of the femwell solve.
    if opts.quick:
        cfg.mode_weight = "uniform_core"
    mw = physics_mode_weight(cfg)
    mw_coarse = mw.helper_coarse_weights(0.1)
    pitch = cfg.pitch_um
    # the full check uses an eight-ring bank and the quick run three rings.
    n_bank = 8 if not opts.quick else 3
    # victim distances are whole multiples of the pitch along the bank.
    d_list = [pitch * k for k in range(1, n_bank)]
    # axisymmetric reference with the same physics and exact distances
    ax_scale = 1.0 if not opts.quick else 2.0
    ax_model = assembly_ring_model(cfg, ax_scale, mw, mw_coarse, cross_r=tuple(d_list))
    dc_ax = ax_model.fem.solver_dc_gains(ax_model.B, ax_model.C)
    rom_ax = ax_model.fem.assembly_krylov_rom(ax_model.B, ax_model.C, per_decade=3.0)
    row_ring, row_heater = ax_model.helper_row_index(("self", "ring_mode_weighted")), ax_model.helper_row_index(("self", "heater_resistor"))
    ax_ref = {"z_heater_ring": dc_ax[row_ring, 0], "z_heater_heater": dc_ax[row_heater, 0],
              "xt": {d: dc_ax[ax_model.helper_row_index(("cross", "ring_mode_weighted", d)), 0] for d in d_list}}
    # step responses are sampled from 10 ns to 10 ms, the window of the superposition metric.
    t_grid = np.logspace(-8, -2, 61)
    res = {"variant": {"bottom_bc": "dirichlet", "sub_um": 200.0}, "pitch_um": pitch, "axisym_scale": ax_scale}
    # single-ring DC rows - 0 is the ring observer, 1 the heater, and 2 + k the victim probe k.
    levels = tuple(opts.h3d_levels) if not opts.quick else (0.6,)
    single = []
    victims = [(d, 0.0) for d in d_list]
    # solve the single ring without leads at each mesh level, probing the victim positions.
    for h in levels:
        dc, fm, info = physics_three_d_response(cfg, [(0.0, 0.0)], [0], h, mw_coarse, leads=False, bus=False, victims=victims)
        t63 = fm.physics_time_to_fraction()
        # victim probe k is row 2 + k, and each crosstalk is also compared with the axisymmetric value.
        single.append({"h_ring_um": h, "info": info, "z_heater_ring": dc[0, 0], "z_heater_heater": dc[1, 0],
                       "t63_heater_ring_s": t63[0, 0],
                       "xt_dc": {str(d): float(dc[2 + k, 0]) for k, d in enumerate(d_list)},
                       "xt_dc_rel_to_axisym": {str(d): float(dc[2 + k, 0] / ax_ref["xt"][d] - 1)
                                               for k, d in enumerate(d_list)}})
        fm_single = fm
    t63_ax = rom_ax.physics_time_to_fraction()[row_ring, 0]
    # finest-level differences from the axisymmetric reference, and the change between the last two levels when there are two.
    res["single_ring_no_leads"] = {
        "levels": single, "axisym_z_heater_ring": ax_ref["z_heater_ring"],
        "axisym_z_heater_heater": ax_ref["z_heater_heater"],
        "axisym_t63_heater_ring_s": t63_ax,
        "rel_diff_z_heater_ring": single[-1]["z_heater_ring"] / ax_ref["z_heater_ring"] - 1,
        "rel_diff_z_heater_heater": single[-1]["z_heater_heater"] / ax_ref["z_heater_heater"] - 1,
        "rel_diff_t63": single[-1]["t63_heater_ring_s"] / t63_ax - 1,
        "mesh_change_last_level": (single[-1]["z_heater_ring"] / single[-2]["z_heater_ring"] - 1) if len(single) > 1
        else None}
    if len(single) >= 3:        # three or more levels - Richardson estimate of the 3-D discretization error
        ratio = levels[-2] / levels[-1]
        res["single_ring_no_leads"]["richardson"] = {
            k: validation_richardson_mesh_error([lv[k] for lv in single], ratio) for k in ("z_heater_ring", "z_heater_heater",
                                                                     "t63_heater_ring_s")}
        res["single_ring_no_leads"]["richardson_note"] = (f"refinement ratio taken as {ratio:.3f} (levels "
                                                          f"{list(levels)} um are not exactly geometric)")
    # the bank mesh size comes from opts except in quick runs.
    h_bank = float(opts.h3d_bank) if not opts.quick else 0.6
    dc, fm, info = physics_three_d_response(cfg, [(0.0, 0.0)], [0], h_bank, mw_coarse, leads=True, bus=True, victims=victims)
    # a no-lead level at the bank mesh size isolates the lead effect.
    same = [lv for lv in single if abs(lv["h_ring_um"] - h_bank) < 1e-9]
    ref_nl = same[0] if same else single[-1]      # the lead effect is clean only at equal mesh size
    res["single_ring_with_leads"] = {"info": info, "z_heater_ring": dc[0, 0], "z_heater_heater": dc[1, 0],
                                     "lead_effect_z_heater_ring": dc[0, 0] / ref_nl["z_heater_ring"] - 1,
                                     "lead_effect_z_heater_heater": dc[1, 0] / ref_nl["z_heater_heater"] - 1,
                                     "lead_effect_reference_h_um": ref_nl["h_ring_um"],
                                     "lead_effect_equal_mesh": bool(same),
                                     "xt_dc": {str(d): float(dc[2 + k, 0]) for k, d in enumerate(d_list)}}
    steps_single = fm.physics_step_response(t_grid)        # 3-D single ring with leads, victims probed (no victim structures)
    dc_single = dc
    # bank comparison - place n_bank rings along x and drive the first ring and one near the middle.
    centres = [(pitch * k, 0.0) for k in range(n_bank)]
    driven = helper_bank_driven_rings(n_bank)
    # cache of the bank solve (temp dir) - keyed by everything that enters it, so a changed config, mode weight, materials file or mesh is never served a stale bank result
    cache_key = hashlib.sha256(json.dumps(_helper_jsonable({
        "cfg": cfg.packing_config_record(), "mode": mw_coarse.info, "materials": materials.packing_material_sources(), "n_bank": n_bank,
        "pitch": pitch, "h_b": h_bank, "driven": driven}),
        sort_keys=True).encode()).hexdigest()[:16]
    cache = pathlib.Path(tempfile.gettempdir()) / f"mrm_thermal_bank3d_{cache_key}.npz"
    # reuse a cached bank solve whose key matches every input.
    if cache.exists():
        cached = np.load(cache, allow_pickle=False)
        dc_bank, steps_bank, info_bank = cached["dcB"], cached["yB"], json.loads(str(cached["info"]))
        info_bank["cached"] = True
        io_log_progress(f"3-D bank: reusing {cache.name}")
    else:
        # otherwise solve the bank and cache its DC gains and step responses.
        dc_bank, rom_bank, info_bank = physics_three_d_response(cfg, centres, driven, h_bank, mw_coarse, leads=True, bus=True)
        steps_bank = rom_bank.physics_step_response(t_grid)
        np.savez(cache, dcB=dc_bank, yB=steps_bank, info=np.array(json.dumps(_helper_jsonable(info_bank))))
    steps_ax = rom_ax.physics_step_response(t_grid)
    # every driven ring i to every other ring j - the bank against the axisymmetric ROM at the same distance, split into the 3-D discretization part (single ring vs axisymmetric) and the multibody part (bank vs single ring)
    pairs = []
    # compare every driven ring with every other ring of the bank.
    for jcol, i in enumerate(driven):
        for j in range(n_bank):
            # a driven ring is not its own victim.
            if j == i:
                continue
            # victim distance along the bank.
            d = abs(j - i) * pitch
            row = ax_model.helper_row_index(("cross", "ring_mode_weighted", d))
            y_ax = steps_ax[row, 0]
            y_3d = steps_bank[j, jcol]
            k_s = d_list.index(d)
            y_s = steps_single[2 + k_s, 0]          # 3-D single ring, same victim position, no victim structures
            pairs.append({"driven": i, "victim": j, "d_um": d, "dc_3d_bank": dc_bank[j, jcol],
                          "dc_axisym": dc_ax[row, 0],
                          "dc_3d_single": float(dc_single[2 + k_s, 0]),
                          "dc_rel_err": dc_bank[j, jcol] / dc_ax[row, 0] - 1,
                          "step_max_err_frac_of_dc": float(np.max(np.abs(y_3d - y_ax)) / dc_ax[row, 0]),
                          "multibody_dc_rel": dc_bank[j, jcol] / dc_single[2 + k_s, 0] - 1,
                          "multibody_step_err_frac": float(np.max(np.abs(y_3d - y_s)) / dc_single[2 + k_s, 0]),
                          "discretization_dc_rel": dc_single[2 + k_s, 0] / dc_ax[row, 0] - 1})
    # each driven ring's own gain relative to the axisymmetric and 3-D single-ring values.
    selfs = [{"driven": i, "z_heater_ring_3d_bank": dc_bank[i, jc],
              "rel_to_axisym": dc_bank[i, jc] / ax_ref["z_heater_ring"] - 1,
              "rel_to_3d_single_with_leads": dc_bank[i, jc] / res["single_ring_with_leads"]["z_heater_ring"] - 1}
             for jc, i in enumerate(driven)]
    nearest = [p_ for p_ in pairs if p_["d_um"] == pitch]
    res["bank"] = {"n_rings": n_bank, "driven": driven, "info": info_bank, "pairs": pairs, "self": selfs,
                   "max_dc_rel_err_nearest": max(abs(p_["dc_rel_err"]) for p_ in nearest),
                   "max_dc_rel_err_all": max(abs(p_["dc_rel_err"]) for p_ in pairs),
                   "max_step_err_frac_nearest": max(p_["step_max_err_frac_of_dc"] for p_ in nearest),
                   "max_step_err_frac_all": max(p_["step_max_err_frac_of_dc"] for p_ in pairs),
                   "max_multibody_step_err_frac_all": max(p_["multibody_step_err_frac"] for p_ in pairs),
                   "max_multibody_dc_rel_all": max(abs(p_["multibody_dc_rel"]) for p_ in pairs),
                   "max_discretization_dc_rel_all": max(abs(p_["discretization_dc_rel"]) for p_ in pairs),
                   "metric": "max over t in [10 ns, 10 ms] of |y_bank(t) - y_ROM(t)| / y_ROM(inf) for each crosstalk "
                             "pair; it bounds the error of any output built from the crosstalk residues (a residue-"
                             "by-residue comparison is ill-posed: smooth curves have non-unique real-pole residues)",
                   "decomposition": "dc_rel_err = (1 + discretization_dc_rel)(1 + multibody_dc_rel) - 1: discretization"
                                    " = 3-D single ring (leads, bus, probe-only victim) vs the axisymmetric ROM; "
                                    "multibody = the bank (victim structures, keep-outs, leads, bus) vs that 3-D "
                                    "single ring on the same mesh settings",
                   "target": "superposition error < 10 % on the crosstalk", "h_ring_um": h_bank}
    # the bank passes when the superposition error stays below the 10 % target.
    res["bank"]["pass_target"] = bool(res["bank"]["max_step_err_frac_all"] < 0.10)
    res["bank"]["pass_target_multibody_only"] = bool(res["bank"]["max_multibody_step_err_frac_all"] < 0.10)
    # distance interpolation error of the artefact grid - log-log between grid points, and linear in d (the scheme mrm.plant.thermal uses on the residues. at DC both act on the DC table)
    grid = np.array(CROSS_R_UM)
    grid_model = assembly_ring_model(cfg, ax_scale, mw, mw_coarse, cross_r=tuple(grid))
    dc_grid = grid_model.fem.solver_dc_gains(grid_model.B, grid_model.C)
    gvals = np.array([dc_grid[grid_model.helper_row_index(("cross", "ring_mode_weighted", float(d))), 0] for d in grid])
    interp = {}
    for d in d_list:
        # interpolate the grid table to this bank distance, log-log and linear, and compare with the exact value.
        v = float(np.exp(np.interp(np.log(d), np.log(grid), np.log(gvals))))
        vl = float(np.interp(d, grid, gvals))
        interp[str(d)] = {"interp": v, "exact": ax_ref["xt"][d], "rel_err": v / ax_ref["xt"][d] - 1,
                          "interp_linear_runtime": vl, "rel_err_linear_runtime": vl / ax_ref["xt"][d] - 1}
    res["distance_interpolation"] = interp
    # read the previous crosscheck_3d record of this artefact.
    prev = {}
    _, js_prev = io_artefact_paths(fam, int(film), out)
    # a missing sidecar leaves the previous record empty.
    if js_prev.exists():
        prev = json.loads(js_prev.read_text()).get("stages", {}).get("crosscheck_3d", {})
    prev_arcs_h = (prev.get("silicide_arcs", {}).get("info_full") or {}).get("h_ring_um")
    # io_update_sidecar replaces the stage record - keep the memory-cap record, and the arithmetic derived from the previous levels only when this run used the same 3-D meshes (otherwise it is stale)
    if "memory_cap" in prev:
        res["memory_cap"] = prev["memory_cap"]
    prev_levels = [lv.get("h_ring_um") for lv in (prev.get("single_ring_no_leads") or {}).get("levels", [])]
    prev_hb = ((prev.get("bank") or {}).get("info") or {}).get("h_ring_um")
    # keep the derived equal-mesh values only when this run used the same 3-D meshes.
    if "derived_equal_mesh" in prev and prev_levels == list(levels) and prev_hb == h_bank:
        res["derived_equal_mesh"] = prev["derived_equal_mesh"]
    # reuse the silicide-arc result when its inputs and mesh are unchanged.
    if not opts.quick and "silicide_arcs" in prev and prev_arcs_h is not None and abs(prev_arcs_h - levels[-1]) < 1e-9:
        res["silicide_arcs"] = prev["silicide_arcs"]          # unchanged inputs and mesh - reuse the earlier result
    elif not opts.quick:
        # non-axisymmetric family - four silicide arcs (GF PDK) against two full annuli, same total power
        cfg_sil = assembly_default_config("silicide_undercut", film, bottom_bc="dirichlet", sub_um=200.0)
        mw_sil = physics_mode_weight(cfg_sil).helper_coarse_weights(0.1)
        arcs = [(0.0, np.radians(140.0)), (np.pi, np.radians(140.0))]
        dc_full, rom_full, info_full = physics_three_d_response(cfg_sil, [(0.0, 0.0)], [0], levels[-1], mw_sil, leads=False, bus=False)
        dc_arcs, rom_arcs, info_arcs = physics_three_d_response(cfg_sil, [(0.0, 0.0)], [0], levels[-1], mw_sil, leads=False, bus=False,
                                              arcs=arcs)
        # axisymmetric silicide reference with a cross row at the pitch.
        sil_model = assembly_ring_model(cfg_sil, ax_scale, physics_mode_weight(cfg_sil), mw_sil, cross_r=(pitch,))
        dc_sil = sil_model.fem.solver_dc_gains(sil_model.B, sil_model.C)
        sil_model.fem.cache_release_dc_factorization()
        rom_sil = sil_model.fem.assembly_krylov_rom(sil_model.B, sil_model.C, per_decade=3.0)
        row_sil_ring = sil_model.helper_row_index(("self", "ring_mode_weighted"))
        # arcs against full annuli and full annuli against the axisymmetric model; two 140 deg arcs cover 2*140/360 of the ring.
        res["silicide_arcs"] = {
            "arcs_deg": [[np.degrees(a), np.degrees(b)] for a, b in arcs], "coverage": 2 * 140.0 / 360.0,
            "z_heater_ring_full_3d": dc_full[0, 0], "z_heater_ring_arcs_3d": dc_arcs[0, 0],
            "z_heater_ring_axisym": dc_sil[row_sil_ring, 0],
            "arcs_vs_full_rel": dc_arcs[0, 0] / dc_full[0, 0] - 1,
            "full3d_vs_axisym_rel": dc_full[0, 0] / dc_sil[row_sil_ring, 0] - 1,
            "t63_full_3d_s": float(rom_full.physics_time_to_fraction()[0, 0]), "t63_arcs_3d_s": float(rom_arcs.physics_time_to_fraction()[0, 0]),
            "t63_axisym_s": float(rom_sil.physics_time_to_fraction()[row_sil_ring, 0]),
            "z_heater_heater_arcs_vs_full_rel": dc_arcs[1, 0] / dc_full[1, 0] - 1, "info_full": info_full,
            "info_arcs": info_arcs,
            "note": "the ring observer is the full-ring mode-weighted average; arcs leave the coupler regions free"}
        io_log_progress(f"3-D silicide arcs: {res['silicide_arcs']['arcs_vs_full_rel']:+.3%} vs full annuli")
    io_log_progress(f"3-D: single-ring dZ {res['single_ring_no_leads']['rel_diff_z_heater_ring']:+.3%}, leads "
        f"{res['single_ring_with_leads']['lead_effect_z_heater_ring']:+.3%}, bank step err "
        f"{res['bank']['max_step_err_frac_all']:.3%} (multibody {res['bank']['max_multibody_step_err_frac_all']:.3%})")
    # store the record in this artefact and copy the superposition keys into every sidecar.
    io_update_sidecar(fam, int(film), "crosscheck_3d", res, out)
    sup = packing_superposition_record(res)
    # visit every family and film sidecar.
    for f2 in FAMILIES:
        for fl in FILMS:
            # other sidecars point to the default family's record.
            if (f2, fl) != (fam, int(film)):
                io_update_sidecar(f2, fl, "crosscheck_3d", {"see": f"thermal_rom_{fam}_{int(film)}.json",
                                                          "note": "3-D bank run on the default family only"}, out)
            io_update_sidecar(f2, fl, "validation", sup, out)
    io_write_comparison(out, "crosscheck_3d", res)
    # return the stage summary without the per-pair bank records.
    return {k: v for k, v in res.items() if k != "bank"} | {"bank_summary": {k: v for k, v in res["bank"].items()
                                                                              if k not in ("pairs",)}}
