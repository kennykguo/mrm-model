# Choose a pole count, run the mesh study, and write one heater and film combination.
from __future__ import annotations

from functools import partial
import pathlib
import time
import numpy as np
from mrm import materials
from mrm.params.extraction import mor

from mrm.params.extraction.heat_study.artifacts import _helper_jsonable, physics_rom_dc_scale, helper_tool_versions, io_write_artefact
from mrm.params.extraction.heat_study.convergence import validation_mesh_convergence_study
from mrm.params.extraction.heat_study.device import (
    ASSUMPTIONS, OBSERVERS, OUT_DIR, SOURCES, assembly_default_config, helper_distance_from_pitch, io_log_progress,
    physics_material_table,
)
from mrm.params.extraction.heat_study.observations import assembly_ring_model, assembly_site_model, physics_mode_weight
from mrm.params.extraction.heat_study.reduction import (
    CANCEL_CROSS, CANCEL_SELF, assembly_roms, solver_fit_models, solver_reference_data, validation_rom_against_fem,
)
from mrm.params.extraction.heat_study.reduction import FitResult
from mrm.params.extraction.heat_study.settings import RunOptions
from mrm.params.extraction.heat_study.uncertainty import packing_assumption_ranges


# Saved in the sidecar as rom.taus_note.
TAUS_NOTE = ("taus_vf_s are the vector-fitting poles before the variable-projection polish (rom.varpro) and the "
             "pole separation; the final shared poles are taus_s in the .npz (strictly increasing)")


# Adaptive common-pole fit - try the rungs of `ladder` in order and keep the first one that passes.
# ladder - [(number of poles, minimum pole ratio)].
# a rung passes the accuracy rule when the self and the nearest-neighbour pairs are within < 2 % in time, < 0.3 dB and < 3 deg of the full FEM (verify), and the residues are well conditioned (max |r_k| / |H(0)| <= CANCEL_SELF for self pairs, <= CANCEL_CROSS for cross pairs up to 300 um).
# if no rung passes, the rung with the lowest score is kept.
# the score is the largest ratio of an error or a residue bound to its limit.
# the nearest-neighbour time error is not in it.
# returns (fit, validation, attempts) - the FitResult and the validation_rom_against_fem() report of the kept rung, and one record per rung tried.
def solver_fit_ladder(
    models: list,  # models = models (mixed units) - ring and site ModelSet objects - type list of ModelSet
    ladder: list,  # ladder = rungs (1) - (number of poles, minimum pole ratio) to try in order - type list of (int, float) tuples
    opts: RunOptions,  # opts = settings (mixed units) - study settings supplying polish and cross_r - type RunOptions
    pitch_um: float,  # pitch_um = pitch (um) - ring pitch that selects the nearest-neighbour distance - type float scalar
    ref: dict,  # ref = reference (mixed units) - full-FEM reference responses from solver_reference_data - type dict
    roms: tuple,  # roms = ROMs (mixed units) - (roms, dcs, rom_info) from assembly_roms, shared by every rung - type tuple
) -> tuple[
    FitResult,  # return[0] = fit (mixed units) - Foster fit of the kept rung - type FitResult
    dict,  # return[1] = validation (mixed units) - validation_rom_against_fem report of the kept rung - type dict
    list,  # return[2] = attempts (mixed units) - one record per rung tried - type list of dicts
]:
    attempts, best = [], None
    # try the rungs in order.
    for (n_poles_try, min_ratio_try) in ladder:
        fr_i = solver_fit_models(models, n_poles=n_poles_try, polish=opts.polish, cross_r=opts.cross_r,
                          min_ratio=min_ratio_try, roms=roms)
        val_i = validation_rom_against_fem(fr_i, models, pitch_um, ref=ref)
        cancel = fr_i.fit_info["residue_cancellation"]
        ok = val_i["pass_self"] and val_i["pass_nearest_neighbour"] and cancel["max_self"] <= CANCEL_SELF and \
            cancel["max_cross_d_le_300um"] <= CANCEL_CROSS
        # the score is the largest ratio of an error or residue bound to its limit, without the nearest-neighbour time error.
        score = max(val_i["self"]["max_db"] / 0.3, val_i["self"]["max_deg"] / 3.0,
                    val_i["self"]["max_time_err_frac_of_dc"] / 0.02, val_i["nearest_neighbour"]["max_db"] / 0.3,
                    val_i["nearest_neighbour"]["max_deg"] / 3.0, cancel["max_self"] / CANCEL_SELF,
                    cancel["max_cross_d_le_300um"] / CANCEL_CROSS)
        attempts.append({"n_poles": n_poles_try, "min_ratio": min_ratio_try, "pass": bool(ok), "score": float(score),
                         "self": {k: val_i["self"][k] for k in ("max_db", "max_deg", "max_time_err_frac_of_dc")},
                         "nearest_neighbour": {k: val_i["nearest_neighbour"][k] for k in
                                               ("max_db", "max_deg", "max_time_err_frac_of_dc")},
                         "residue_cancellation": cancel})
        # report this rung's result.
        io_log_progress(f"fit rung K={n_poles_try} ratio={min_ratio_try}: pass {ok}, score {score:.3f}")
        if ok:
            # keep the passing rung even if a failed rung before it scored lower (that can happen - the score leaves out the nearest-neighbour time error)
            best = (fr_i, val_i, score)
            # the first passing rung ends the ladder.
            break
        # until a rung passes, keep the lowest-scoring rung so far.
        if best is None or score < best[2]:
            best = (fr_i, val_i, score)
    return (
        best[0],
        best[1],
        attempts,
    )


# Full extraction of one artefact - mode weight, mesh convergence, production ROM fit, full-FEM verification.
# cfg_over overrides ThermalConfig fields.
# Writes the .npz and its sidecar into out_dir and returns their paths, the summary numbers and the validation record.
def io_extract_thermal_rom(
    family: str,  # family = heater family (1) - heater-family hypothesis - type str
    film_nm: float,  # film_nm = t_film (nm) - Si film thickness hypothesis - type float scalar
    opts: RunOptions,  # opts = settings (mixed units) - mesh levels, fit and time-stepping settings - type RunOptions
    out_dir: str | pathlib.Path = OUT_DIR,  # out_dir = directory (1) - artefact directory, the committed data directory by default - type str | pathlib.Path
    cfg_over: dict | None = None,  # cfg_over = overrides (field units) - ThermalConfig field overrides, or None - type dict | None
) -> (
    dict  # return = result (mixed units) - npz and json paths as str, summary numbers and validation record - type dict
):
    t_start = time.time()
    cfg = assembly_default_config(family, film_nm, **(cfg_over or {}))
    # quick runs use the uniform_core weight instead of the femwell solve.
    if opts.quick:
        cfg.mode_weight = "uniform_core"
    # announce the family, film and run mode.
    io_log_progress(f"=== extract {family} {film_nm} nm ({'quick' if opts.quick else 'full'})")
    mw = physics_mode_weight(cfg)
    mw_coarse = mw.helper_coarse_weights(0.1)
    io_log_progress(f"mode weight: {mw.info.get('method')}, n_eff {mw.info.get('n_eff')}, {mw.r.size} points")
    # build the production ring and site models at prod_scale.
    s_prod = opts.prod_scale
    ring_model = assembly_ring_model(cfg, s_prod, mw, mw_coarse, cross_r=opts.cross_r)
    site_model = assembly_site_model(cfg, s_prod, mw_coarse, cross_r=opts.cross_r)
    io_log_progress(f"production models: ring {ring_model.info['dofs']} dofs, site {site_model.info['dofs']} dofs")
    # reciprocity check - the FEM is symmetric, so Z(heater -> ring observer) must equal Z(a source with the ring-observer weights -> heater observer)
    row_ring, row_heater = ring_model.helper_row_index(("self", "ring_mode_weighted")), ring_model.helper_row_index(("self", "heater_resistor"))
    z_fwd = float(ring_model.fem.solver_dc_gains(ring_model.B[:, :1], ring_model.C[row_ring][None, :])[0, 0])
    z_rev = float(ring_model.fem.solver_dc_gains(ring_model.C[row_ring][:, None], ring_model.C[row_heater][None, :])[0, 0])
    recip = {"z_heater_to_ring_k_per_w": z_fwd, "z_ringweight_to_heater_k_per_w": z_rev,
             "rel_err": abs(z_fwd - z_rev) / abs(z_fwd),
             "heater_source_equals_heater_observer": bool(np.allclose(ring_model.B[:, 0], ring_model.C[row_heater],
                                                                      rtol=1e-12, atol=0))}
    ring_model.fem.cache_release_dc_factorization()
    io_log_progress(f"reciprocity: {recip}")
    # mesh convergence, the Krylov ROMs and the full-FEM reference responses for the fit.
    conv = validation_mesh_convergence_study(cfg, mw, mw_coarse, opts.scales, prod=(ring_model, site_model), prod_scale=s_prod)
    roms = assembly_roms([ring_model, site_model], per_decade=opts.per_decade)
    ref = solver_reference_data([ring_model, site_model], n_per_level=opts.n_per_level,
                         step_error_estimate=opts.step_error_estimate)
    # Adaptive common-pole fit - a ladder of (number of poles, minimum pole ratio), tried in order (solver_fit_ladder)
    ladder = [(opts.n_poles, 1.5)] if opts.quick else [(opts.n_poles, 1.5), (opts.n_poles + 2, 1.5),
                                                        (opts.n_poles + 4, 1.5), (opts.n_poles + 4, 1.4),
                                                        (opts.n_poles + 6, 1.4)]
    fr, val, attempts = solver_fit_ladder([ring_model, site_model], ladder, opts, cfg.pitch_um, ref, roms)
    fr.fit_info["attempts"] = attempts
    io_log_progress(f"Foster fit: {fr.taus.size} poles, tau {fr.taus.min():.3e} .. {fr.taus.max():.3e} s")
    io_log_progress(f"verification: self {val['self']}, nn {val['nearest_neighbour']}")
    per_pair = val.pop("_per_pair")
    # summary numbers (DC gains in K/mW, times in s)
    src_heater, src_wg, src_junction = (SOURCES.index("heater"), SOURCES.index("waveguide_absorption"),
                                        SOURCES.index("junction"))
    obs_ring, obs_heater = OBSERVERS.index("ring_mode_weighted"), OBSERVERS.index("heater_resistor")
    fm_self = mor.Foster(fr.taus, fr.self_res)
    t63 = fm_self.physics_time_to_fraction()
    t10 = fm_self.physics_time_to_fraction(0.1)
    # the tabulated cross distance closest to the ring pitch.
    i_pitch = list(fr.cross_r).index(min(fr.cross_r, key=partial(helper_distance_from_pitch, cfg.pitch_um)))
    fm_xt = mor.Foster(fr.taus, fr.cross_res[:, :, i_pitch])
    summary = {
        "z_heater_ring_k_per_mw": fr.dc_self[src_heater, obs_ring] * 1e-3,
        "z_heater_heater_k_per_mw": fr.dc_self[src_heater, obs_heater] * 1e-3,
        "z_opt_ring_k_per_mw": fr.dc_self[src_wg, obs_ring] * 1e-3,
        "z_junction_ring_k_per_mw": fr.dc_self[src_junction, obs_ring] * 1e-3,
        "z_ratio_opt_heater": fr.dc_self[src_wg, obs_ring] / fr.dc_self[src_heater, obs_ring],
        "heater_to_ring_coupling": fr.dc_self[src_heater, obs_ring] / fr.dc_self[src_heater, obs_heater],
        "t63_heater_ring_s": t63[src_heater, obs_ring], "t10_heater_ring_s": t10[src_heater, obs_ring],
        "t63_heater_heater_s": t63[src_heater, obs_heater], "t63_opt_ring_s": t63[src_wg, obs_ring],
        "t10_opt_ring_s": t10[src_wg, obs_ring],
        "pitch_um": float(fr.cross_r[i_pitch]),
        "xt_frac_heater_ring_at_pitch": fr.dc_cross[src_heater, obs_ring, i_pitch] / fr.dc_self[src_heater, obs_ring],
        "t63_xt_heater_ring_at_pitch_s": fm_xt.physics_time_to_fraction()[src_heater, obs_ring],
        "xt_frac_heater_ring_at_1000um": (fr.dc_cross[src_heater, obs_ring, list(fr.cross_r).index(1000.0)]
                                          / fr.dc_self[src_heater, obs_ring]) if 1000.0 in fr.cross_r else None,
        # the resistance of the bottom contact alone, 1 / (h A_die), K/mW (0 for a Dirichlet bottom)
        "package_floor_k_per_mw": (1.0 / (cfg.h_bottom_w_per_m2_k * np.pi * (cfg.helper_die_radius_um * 1e-6) ** 2) * 1e-3
                                   if cfg.bottom_bc == "robin" else 0.0),
        "share_of_dc_in_poles_below_1us_opt_ring": float(fr.self_res[src_wg, obs_ring][fr.taus < 1e-6].sum()
                                                         / fr.dc_self[src_wg, obs_ring]),
        "share_of_dc_in_poles_above_1ms_heater_ring": float(fr.self_res[src_heater, obs_ring][fr.taus > 1e-3].sum()
                                                            / fr.dc_self[src_heater, obs_ring]),
    }
    side = {
        "family": family, "film_nm": float(film_nm), "quick": bool(opts.quick),
        "description": "Common-pole Foster thermal ROM (ARCHITECTURE 5.3): step response sum_k r_k (1 - exp(-t/tau_k)),"
                       " residues in K/W, sources normalized to 1 W, observers are weighted averages.",
        "units": {"taus_s": "s", "self_res": "K/W", "cross_res": "K/W", "cross_r_um": "um", "site_offsets_um": "um"},
        "conventions": {
            "self": "source of ring i -> observer of ring i; site observers/sources at site_offsets_um",
            "cross_distance": "source centre (ring centre, or site centre for driver/aggressor) to observer centre "
                              "(ring centre for ring_mode_weighted/heater_resistor, site centre for monitor_pd/"
                              "temp_sensor); radially symmetric approximation, valid d > 2R",
            "observer_weights": {"ring_mode_weighted": "n dn/dT |E|^2 of TE0 (femwell) x 2 pi r",
                                 "heater_resistor": "volume average of the heater body",
                                 "monitor_pd": f"disk r = {cfg.pd_radius_um} um at film mid-plane",
                                 "temp_sensor": f"disk r = {cfg.sensor_radius_um} um at film mid-plane"},
            "source_weights": {"heater": "uniform in the heater body",
                               "waveguide_absorption": "|E|^2 of TE0 in Si (free-carrier absorption) x 2 pi r",
                               "junction": f"density ~ 1/t^2 in the rib and the slab within {cfg.contact_offset_um} "
                                           "um of the rib (lateral series-resistance current path)",
                               "driver": f"uniform disk r = {cfg.driver_radius_um} um in the {cfg.cmos_film_nm} nm "
                                         "CMOS film",
                               "aggressor": f"uniform disk r = {cfg.aggressor_radius_um} um in the CMOS film"}},
        "summary": summary,
        "inputs": {"config": cfg.packing_config_record(), "assumptions": ASSUMPTIONS,
                   "assumption_ranges": packing_assumption_ranges(family, film_nm),
                   "materials": materials.packing_material_sources(),
                   "material_values_k_r_k_z_rho_c": physics_material_table(cfg),
                   "material_notes": ["air (undercut) k = 0.026 W/(m K), rho c = 1.2e3 J/(m^3 K): handbook, not in "
                                      "mrm.materials", "slab and CMOS film k clamped to the 150 nm value of "
                                      "k_si_film_w_per_m_k (fit valid 150-300 nm)",
                                      "BEOL effective medium: k_r = f k_Cu + (1-f) k_d, k_z = f_via k_Cu + "
                                      "k_d/(1-f) (assumed)"],
                   "mode_weight": mw.info},
        "tool_versions": helper_tool_versions(),
        "mesh": {"ring_model": ring_model.info, "site_model": site_model.info, "convergence": conv,
                 "production_scale": s_prod},
        "rom": _helper_jsonable(fr.fit_info) | {"taus_note": TAUS_NOTE},
        "validation": val,
        "validation_per_pair_summary": {"n": len(per_pair),
                                        "max_time_err": max(r.get("time_err", 0) for r in per_pair)},
        "rom_dc_scale": physics_rom_dc_scale(fr.dc_self[src_heater, obs_ring], film_nm),
        "reciprocity": recip,
        "runtime_seconds": round(time.time() - t_start, 1),
    }
    npz, js = io_write_artefact(cfg, fr, side, out_dir)
    io_log_progress(f"wrote {npz} and {js.name} in {side['runtime_seconds']} s")
    return {"npz": str(npz), "json": str(js), "summary": summary, "validation": val}


# Stage "extract" - `io_extract_thermal_rom` for every family and film.
def io_stage_extract(
    fams: list,  # fams = families (1) - heater-family names to extract - type list of str
    films: list,  # films = t_film (nm) - Si film thicknesses to extract - type list of int
    opts: RunOptions,  # opts = settings (mixed units) - study settings - type RunOptions
    out: pathlib.Path,  # out = directory (1) - output directory of the artefacts - type pathlib.Path
) -> (
    dict  # return = results (mixed units) - io_extract_thermal_rom result keyed by "<family>_<film>" - type dict
):
    res = {}
    # extract every family and film combination.
    for fam in fams:
        # one artefact per film for this family.
        for film in films:
            res[f"{fam}_{film}"] = io_extract_thermal_rom(fam, film, opts, out)
    return res
