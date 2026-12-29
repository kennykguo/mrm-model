# Repeat the calculation as uncertain geometry, materials and boundaries change.
from __future__ import annotations

import dataclasses
from functools import partial
import pathlib
import numpy as np

from mrm.params.extraction.heat_study.artifacts import (
    HEATER_EFFICIENCY_NM_PER_MW, physics_dlambda_dt_hypotheses, io_update_sidecar,
)
from mrm.params.extraction.heat_study.convergence import physics_key_metrics
from mrm.params.extraction.heat_study.device import (
    ASSUMPTIONS, CROSS_R_UM, ThermalConfig, assembly_default_config, io_log_progress,
)
from mrm.params.extraction.heat_study.observations import assembly_ring_model, assembly_site_model, physics_mode_weight
from mrm.params.extraction.heat_study.observations import ModeWeight
from mrm.params.extraction.heat_study.settings import RunOptions


# uncertainty stage
# Geometry Jacobian - (ThermalConfig field, finite-difference step, assumed 1-sigma), both in the unit of the field.
# the sigmas are assumptions about unpublished geometry.
JAC_COMMON = [("width_nm", 50.0, 30.0), ("slab_nm", 20.0, 20.0), ("slab_out_um", 1.0, 1.0), ("box_um", 0.2, 0.1),
              ("clad_um", 0.5, 0.5), ("fill_lo", 0.10, 0.10), ("fill_hi", 0.10, 0.15), ("via_ratio", 0.10, 0.05),
              ("keepout_um", 5.0, 5.0), ("beol_hi_um", 2.0, 2.0), ("radius_um", -1.0, 0.5),
              ("contact_offset_um", 0.5, 0.5)]
JAC_FAMILY = {
    "inring_noundercut": [("heater_gap_um", -1.0, 0.75), ("heater_width_um", 0.5, 0.5),
                          ("heater_doping_factor", -0.2, 0.15)],
    "silicide_undercut": [("sil_gap_um", -0.5, 0.5), ("sil_width_um", 0.5, 0.5), ("undercut_depth_um", -7.5, 5.0),
                          ("undercut_margin_um", 4.0, 3.0)],
    "metal_above": [("metal_gap_um", -0.3, 0.3), ("metal_width_um", 0.5, 0.5), ("metal_thick_um", 0.1, 0.05)],
}
# Named sweeps of the boundary and stack choices - each variant overrides some ThermalConfig fields.
SWEEPS = {"bottom": [{"bottom_bc": "dirichlet"}, {"h_bottom_w_per_m2_k": 1e5}, {"h_bottom_w_per_m2_k": 5e3}],
          "substrate": [{"sub_um": 100.0}, {"sub_um": 300.0}],
          "die": [{"die_side_mm": 3.0}, {"die_side_mm": 10.0}],
          "beol_metal": [{"fill_lo": 0.0, "fill_hi": 0.0}, {"fill_lo": 0.3, "fill_hi": 0.5}],
          "mode_weight": [{"mode_weight": "uniform_core"}, {"mode_bent": False}],
          "air_k": [{"air_k_w_per_m_k": 1e-4}]}
T_SCALE_K = (300.0, 325.0, 350.0, 375.0, 400.0)     # temperatures of the quasi-static k(T) scaling, K
# assumed values that no Jacobian or sweep explores - a plausible range (labelled, never used in a computation), so every assumption carries one.
# their sensitivity is unknown (archive/docs/handoff/extract_thermal.md, "Not done")
NOT_SWEPT_RANGES = {
    "slab_in_um": ((1.0, 3.0), "slab extent inside the rib (in-ring/undercut families extend it to the heater)"),
    "beol_lo_um": ((1.5, 4.0), "lower (thin-Cu, low-k) BEOL level thickness; 9 levels printed, total not public"),
    "pass_um": ((0.5, 2.0), "passivation thickness"),
    "cmos_film_nm": ((70.0, 100.0), "CMOS SOI film under the driver and aggressor sites"),
    "driver_radius_um": ((2.0, 10.0), "driver heat-source disk radius"),
    "aggressor_radius_um": ((5.0, 20.0), "aggressor heat-source disk radius"),
    "pd_radius_um": ((2.0, 5.0), "monitor-PD observer disk radius"),
    "sensor_radius_um": ((1.0, 5.0), "temperature-sensor observer disk radius"),
}
# ThermalConfig fields that belong to one heater family only (left out of the other families' assumption ranges).
FAMILY_FIELDS = {"inring_noundercut": ("heater_gap_um", "heater_width_um", "heater_doping_factor"),
                 "silicide_undercut": ("sil_gap_um", "sil_width_um", "undercut_margin_um", "undercut_depth_um",
                                       "air_k_w_per_m_k"),
                 "metal_above": ("metal_gap_um", "metal_width_um", "metal_thick_um", "metal", "tbr_shell_um")}


# every geometry, boundary and site value of ThermalConfig, with its provenance, its range and where its sensitivity is recorded.
# Pure bookkeeping (no solver).
# how records the source of each uncertainty value.
# jacobian uses assumed JAC_COMMON or JAC_FAMILY sigma and derivatives in stages.uncertainty.jacobian.
# sweep uses SWEEPS variants and ratios in stages.uncertainty.sweeps.
# table covers pitch and site offsets through the radial cross_res table.
# not swept uses NOT_SWEPT_RANGES where available, with unknown sensitivity.
# numerical marks tbr_shell_um as a numerical shell thickness rather than physical geometry.
def packing_assumption_ranges(
    family: str,  # family = heater family (1) - heater-family hypothesis, one of FAMILIES - type str
    film_nm: float,  # film_nm = t_film (nm) - Si film thickness hypothesis - type float scalar
) -> (
    dict  # return = ranges (field units) - value, provenance, method and range of each ThermalConfig field - type dict
):
    cfg = assembly_default_config(family, film_nm)
    # Jacobian steps and sigmas of the common and family parameters.
    jac = {p: (step, sig) for p, step, sig in JAC_COMMON + JAC_FAMILY[family]}
    sweep_vals: dict = {}
    for name, variants in SWEEPS.items():
        # collect every swept value of each field with the name of its sweep.
        for over in variants:
            # record each field that this variant overrides.
            for p, v in over.items():
                sweep_vals.setdefault(p, {"sweep": name, "values": []})["values"].append(v)
    # fields of the other heater families, left out of this family's ranges.
    other_fam = {f for fam, fs in FAMILY_FIELDS.items() if fam != family for f in fs} - set(FAMILY_FIELDS[family])
    skip = {"family", "t_k", "lam_m", "film_nm", "mode_weight", "mode_bent"}
    # describe each remaining ThermalConfig field.
    out = {}
    for fld in dataclasses.fields(ThermalConfig):
        # each field is recorded under its name.
        p = fld.name
        # skip fixed hypotheses, numerics and the other families' fields.
        if p in skip or p in other_fam:
            continue
        base = getattr(cfg, p)
        prov, note = ASSUMPTIONS.get(p, ("assumed", ""))
        rec = {"value": base, "provenance": prov}
        # keep the provenance note when one exists.
        if note:
            rec["note"] = note
        if p == "bottom_bc":
            # the bottom condition is swept as Dirichlet and as Robin conductances.
            rec.update(how="sweep", sweep="bottom", variants=sweep_vals[p]["values"] + [
                {"h_bottom_w_per_m2_k": v} for v in sweep_vals["h_bottom_w_per_m2_k"]["values"]],
                range=["robin h 5e3 .. 1e5 W/(m^2 K)", "dirichlet"])
        elif p in jac:
            # a Jacobian parameter gets a 1-sigma range around its base value.
            step, sig = jac[p]
            rec.update(how="jacobian", sigma_1=sig, range_1sigma=[round(base - sig, 12), round(base + sig, 12)],
                       fd_step=step)
            # a Jacobian parameter can also appear in a sweep.
            if p in sweep_vals:
                rec.update(sweep=sweep_vals[p]["sweep"], variants=sweep_vals[p]["values"])
        elif p in sweep_vals:
            # a swept field spans its numeric variants and base value.
            vals = sweep_vals[p]["values"]
            num = [v for v in vals + [base] if isinstance(v, (int, float))]
            # non-numeric variants have no numeric range.
            rec.update(how="sweep", sweep=sweep_vals[p]["sweep"], variants=vals,
                       range=[min(num), max(num)] if num else None)
        elif p == "pitch_um":
            # the pitch is covered by the radial cross_res table.
            rec.update(how="table", range=[CROSS_R_UM[0], CROSS_R_UM[-1]],
                       note="unpublished; only the summary and the 3-D bank use it (50 um); the runtime uses the "
                            "radial cross_res table at any distance in this range")
        elif p == "site_offsets_um":
            # site offsets are covered by self_res and the radial cross_res table.
            rec.update(how="table", range=[CROSS_R_UM[0], CROSS_R_UM[-1]],
                       note=note + "; self_res holds the sites at these offsets, any other site position uses the "
                                   "radial cross_res table (d >= 20 um)")
        elif p in NOT_SWEPT_RANGES:
            # an unexplored assumption carries a plausible range with unknown sensitivity.
            rng, why = NOT_SWEPT_RANGES[p]
            rec.update(how="not swept", range=list(rng), note=why + "; plausible range, not explored by any run "
                                                                     "(sensitivity unknown)")
        elif p == "metal":
            # the heater metal is an assumed material that no run varies.
            rec.update(how="not swept", range=["tin_film", "w"], note="metal_above heater material (assumed TiN)")
        elif p == "tbr_shell_um":
            # the shell thickness is numerical, not geometry.
            rec.update(how="numerical", range=None, note="thickness of the shell that carries the metal/dielectric "
                                                         "boundary resistance of mrm.materials (not a geometry)")
        else:
            # any other field has no recorded range, after its provenance note when present.
            rec.update(how="not swept", range=None, note=(note + "; " if note else "") + "no range recorded")
        out[p] = rec
    return {"family": family, "film_nm": float(film_nm), "params": out,
            "note": "1-sigma ranges are the assumed sigmas of the geometry Jacobian (stages.uncertainty.jacobian); sweep "
                    "ranges are the variants of stages.uncertainty.sweeps; 'not swept' ranges are plausible values no "
                    "run has explored (their sensitivity is unknown); 'printed' values carry the Jacobian sigma of the "
                    "reading (radius) or of the process (BOX)"}


# physics_key_metrics of one configuration at mesh level `scale` (a new mode weight unless `mw` is given).
def _physics_metrics_for(
    cfg: ThermalConfig,  # cfg = cfg (mixed units) - configuration to evaluate - type ThermalConfig
    scale: float,  # scale = scale (1) - mesh-convergence level - type float scalar
    t_k: float | None = None,  # t_k = T (K) - material temperature, or None for cfg.t_k - type float | None
    mw: ModeWeight | None = None,  # mw = mode weight (mixed units) - weight to reuse, or None to solve a new one - type ModeWeight | None
) -> (
    dict  # return = metrics (mixed units) - physics_key_metrics with a cross row only at the pitch - type dict of float
):
    mw = mw or physics_mode_weight(cfg)
    mw_coarse = mw.helper_coarse_weights(0.1)
    ring_model = assembly_ring_model(cfg, scale, mw, mw_coarse, cross_r=(cfg.pitch_um,), t_k=t_k)
    site_model = assembly_site_model(cfg, scale, mw_coarse, cross_r=(cfg.pitch_um,), t_k=t_k)
    return physics_key_metrics(ring_model, site_model, cfg.pitch_um)


# contribution of one parameter to one metric, the key that picks the dominant parameter.
def _helper_parameter_contribution(
    contrib: dict,  # contrib = contributions (1) - |d ln(metric)/d param| x sigma keyed by parameter, then by metric - type dict of dicts
    metric: str,  # metric = metric (1) - name of the metric being ranked - type str
    pname: str,  # pname = parameter (1) - name of the parameter to rank - type str
) -> (
    float  # return = share (1) - 1-sigma share in ln of this parameter for this metric, 0 when absent - type float scalar
):
    # a parameter without a contribution to this metric ranks as zero.
    return contrib[pname].get(metric, 0.0)


# estimate geometry sensitivity and material-temperature scaling for one family and film.
# compute finite differences d ln(metric)/d param, boundary and stack sweeps, and the LIGHTMATTER_2025 grid of choices that can reproduce measured heater efficiency.
# recompute DC gains and 63 % times at T_SCALE_K, in K, and store ratios to 300 K.
# this holds material values fixed within each solve.
# use a coarse mesh because ratios converge faster than absolute metrics.
def physics_uncertainty_study(
    family: str,  # family = heater family (1) - heater-family hypothesis, one of FAMILIES - type str
    film_nm: float,  # film_nm = t_film (nm) - Si film thickness hypothesis - type float scalar
    opts: RunOptions,  # opts = settings (mixed units) - study settings, of which only quick is read - type RunOptions
) -> (
    dict  # return = study (mixed units) - Jacobian, sweeps, k(T) scaling, LIGHTMATTER_2025 grid and suggested ranges - type dict
):
    # a coarse mesh suffices for ratios, and quick runs use a coarser one.
    scale = 2.0 if not opts.quick else 3.0
    base_cfg = assembly_default_config(family, film_nm)
    # quick runs use the uniform_core weight instead of the femwell solve.
    if opts.quick:
        base_cfg.mode_weight = "uniform_core"
    mw0 = physics_mode_weight(base_cfg)
    base = _physics_metrics_for(base_cfg, scale, mw=mw0)
    io_log_progress(f"uncertainty {family} {film_nm}: base Z_hr {base['z_heater_ring_k_per_mw']:.4f} K/mW")
    # the common geometry parameters followed by those of this family.
    params = JAC_COMMON + JAC_FAMILY[family]
    # quick runs keep the first two parameters.
    if opts.quick:
        params = params[:2]
    # jac - d ln(metric) / d param per parameter.
    # contrib - |d ln(metric)/d param| x sigma (1-sigma share in ln)
    jac, contrib = {}, {}
    for (pname, step, sig) in params:
        # step one field by its finite-difference step from the base configuration.
        cfg = assembly_default_config(family, film_nm, **{pname: getattr(base_cfg, pname) + step})
        cfg.mode_weight = base_cfg.mode_weight
        mw = mw0 if pname not in ("width_nm", "slab_nm", "radius_um", "slab_out_um") else None   # new mode if moved
        # m is the metric set of the stepped configuration.
        m = _physics_metrics_for(cfg, scale, mw=mw)
        # d is d ln(metric)/d param by forward difference over the step.
        d = {k: (np.log(abs(m[k])) - np.log(abs(base[k]))) / step for k in base if base[k] and m.get(k)}
        jac[pname] = {"step": step, "sigma_assumed": sig, "base_value": getattr(base_cfg, pname), "d_ln_dparam": d}
        # contribution |d ln(metric)/d param| x sigma, the 1-sigma share in ln.
        contrib[pname] = {k: abs(v) * sig for k, v in d.items()}
        io_log_progress(f"  jac {pname}: dlnZ_hr {d['z_heater_ring_k_per_mw']:+.4f}, dln t63 {d['t63_heater_ring_s']:+.4f}")
    sig_tot = {k: float(np.sqrt(sum(c[k] ** 2 for c in contrib.values() if k in c))) for k in base}   # root sum square
    # the parameter with the largest contribution to each metric.
    dominant = {k: max(contrib, key=partial(_helper_parameter_contribution, contrib, k)) for k in base}
    sweeps = {}
    # quick runs keep only the first bottom variant.
    sweep_set = SWEEPS if not opts.quick else {"bottom": SWEEPS["bottom"][:1]}
    # evaluate every variant of every named sweep.
    for name, variants in sweep_set.items():
        recs = []
        # one configuration per variant of this sweep.
        for over in variants:
            cfg = assembly_default_config(family, film_nm, **over)
            # quick runs use the uniform_core weight instead of the femwell solve.
            if opts.quick:
                cfg.mode_weight = "uniform_core"
            m = _physics_metrics_for(cfg, scale)
            # each metric relative to the base configuration.
            recs.append({"override": over, "metrics": m,
                         "ratio_to_base": {k: m[k] / base[k] for k in base if base[k] and m.get(k)}})
            io_log_progress(f"  sweep {over}: Z_hr ratio {recs[-1]['ratio_to_base']['z_heater_ring_k_per_mw']:.4f}")
        sweeps[name] = recs
    # LIGHTMATTER_2025 consistency - which unpublished choices reach the measured heater efficiency, and at what time constants
    lightmatter_2025 = []
    # the LIGHTMATTER_2025 grid runs only in full runs.
    if not opts.quick:
        fam_knob = {"inring_noundercut": ("heater_gap_um", (0.5, 1.0, 2.0)),
                    "silicide_undercut": ("sil_gap_um", (0.5, 1.5)),
                    "metal_above": ("metal_gap_um", (0.3, 0.8))}[family]
        # every combination of the family knob, the BEOL fill pair and the keep-out radius.
        for v in fam_knob[1]:
            # each BEOL fill pair at this knob value.
            for fill in ((0.15, 0.30), (0.0, 0.0)):
                # each keep-out radius at this fill pair.
                for ko in (5.0, 20.0):
                    over = {fam_knob[0]: v, "fill_lo": fill[0], "fill_hi": fill[1], "keepout_um": ko}
                    cfg = assembly_default_config(family, film_nm, **over)
                    m = _physics_metrics_for(cfg, scale, mw=mw0)
                    # the heater-to-ring gain in K/mW that each dlambda/dT hypothesis needs for the window-b efficiency.
                    req = {h: HEATER_EFFICIENCY_NM_PER_MW["fsr_1p80thz_window_b"] * 1e3 / dv["pm_per_k"] for h, dv in
                           physics_dlambda_dt_hypotheses(film_nm).items()}
                    # rom_dc_scale = required gain / Z of this variant.
                    lightmatter_2025.append({"override": over, "z_heater_ring_k_per_mw": m["z_heater_ring_k_per_mw"],
                                "t63_heater_ring_s": m["t63_heater_ring_s"], "xt_frac_at_pitch": m["xt_frac_at_pitch"],
                                "z_opt_ring_k_per_mw": m["z_opt_ring_k_per_mw"],
                                "rom_dc_scale_by_hypothesis": {h: r / m["z_heater_ring_k_per_mw"]
                                                               for h, r in req.items()}})
        # report the range of Z over the grid.
        io_log_progress(f"  LIGHTMATTER_2025 consistency: Z_hr range {min(g['z_heater_ring_k_per_mw'] for g in lightmatter_2025):.3f} .. "
            f"{max(g['z_heater_ring_k_per_mw'] for g in lightmatter_2025):.3f} K/mW")
    # quick runs use only the 300 K and 400 K end points.
    temps = T_SCALE_K if not opts.quick else (300.0, 400.0)
    k_temp_points = []
    for T in temps:
        # 300 K reuses the base metrics; other temperatures recompute them with k(T) and rho c(T).
        m = base if T == 300.0 else _physics_metrics_for(base_cfg, scale, t_k=T, mw=mw0)
        # each metric relative to its 300 K value.
        k_temp_points.append({"t_k": T, "ratio_to_300k": {k: m[k] / base[k] for k in base if base[k] and m.get(k)}})
    # suggested ranges for the preset's uncertainty.thermal block - +/- 2 sigma of the geometry Jacobian propagation
    suggestion = {
        "z_heater_ring_scale_2sigma": [float(np.exp(-2 * sig_tot["z_heater_ring_k_per_mw"])),
                                       float(np.exp(2 * sig_tot["z_heater_ring_k_per_mw"]))],
        "time_scale_fast_2sigma": [float(np.exp(-2 * sig_tot["t63_heater_ring_s"])),
                                   float(np.exp(2 * sig_tot["t63_heater_ring_s"]))],
        "selfheat_tau_scale_2sigma": [float(np.exp(-2 * sig_tot["t10_opt_ring_s"])),
                                      float(np.exp(2 * sig_tot["t10_opt_ring_s"]))],
        "crosstalk_scale_2sigma": [float(np.exp(-2 * sig_tot["xt_frac_at_pitch"])),
                                   float(np.exp(2 * sig_tot["xt_frac_at_pitch"]))],
        "z_ratio_opt_heater_base": base["z_opt_ring_k_per_mw"] / base["z_heater_ring_k_per_mw"],
        "note": "independent Gaussian parameters with the assumed sigmas; bottom/substrate/die choices are in sweeps",
    }
    return {"mesh_scale": scale, "base_metrics": base, "jacobian": jac, "sigma_ln_total": sig_tot,
            "dominant_parameter": dominant, "sweeps": sweeps,
            "k_temp_scaling": {"method": "quasi-static: DC gains and 63 % times recomputed with k(T) and "
                                         "rho c(T) of mrm.materials; the runtime scales residues by the DC ratio "
                                         "and taus by the t63 ratio", "points": k_temp_points},
            "uncertainty_thermal_suggestion": suggestion,
            "lightmatter_2025_consistency": {"efficiency_nm_per_mw": HEATER_EFFICIENCY_NM_PER_MW["fsr_1p80thz_window_b"],
                                "dlambda_dt_hypotheses": physics_dlambda_dt_hypotheses(film_nm),
                                "note": "rom_dc_scale = (FSR/P_FSR) / (Z * dlambda/dT) per variant; 1 means the "
                                        "variant reproduces the LIGHTMATTER_2025 median efficiency under that hypothesis",
                                "variants": lightmatter_2025}}


# Stage "uncertainty" - run `physics_uncertainty_study` for every family and film and merge it into the sidecars.
# it also writes the top-level k_temp_scaling record - per pair, the DC ratio and the tau ratio against T (K).
def io_stage_uncertainty(
    fams: list,  # fams = families (1) - heater-family names to study - type list of str
    films: list,  # films = t_film (nm) - Si film thicknesses to study - type list of int
    opts: RunOptions,  # opts = settings (mixed units) - study settings - type RunOptions
    out: pathlib.Path,  # out = directory (1) - artefact directory - type pathlib.Path
) -> (
    dict  # return = results (mixed units) - total ln sigmas and suggested ranges keyed by "<family>_<film>" - type dict
):
    res = {}
    # study every family and film combination.
    for fam in fams:
        # one study per film for this family.
        for film in films:
            u = physics_uncertainty_study(fam, film, opts)
            io_update_sidecar(fam, film, "uncertainty", u, out)
            pts = u["k_temp_scaling"]["points"]
            # the crosstalk DC ratio is the xt fraction ratio times the own-ring ratio, since xt = Z_cross / Z_self.
            kts = {"t_k": [p_["t_k"] for p_ in pts],
                   "dc_ratio": {"heater->ring_mode_weighted": [p_["ratio_to_300k"]["z_heater_ring_k_per_mw"] for p_ in pts],
                                "heater->heater_resistor": [p_["ratio_to_300k"]["z_heater_heater_k_per_mw"] for p_ in pts],
                                "waveguide_absorption->ring_mode_weighted":
                                    [p_["ratio_to_300k"]["z_opt_ring_k_per_mw"] for p_ in pts],
                                "heater->ring_mode_weighted@pitch":
                                    [p_["ratio_to_300k"]["xt_frac_at_pitch"] * p_["ratio_to_300k"]["z_heater_ring_k_per_mw"]
                                     for p_ in pts]},
                   "tau_ratio": {"heater->ring_mode_weighted": [p_["ratio_to_300k"]["t63_heater_ring_s"] for p_ in pts],
                                 "waveguide_absorption->ring_mode_weighted":
                                     [p_["ratio_to_300k"]["t63_opt_ring_s"] for p_ in pts]},
                   "note": "quasi-static scaling: multiply residues by dc_ratio(T) and taus by tau_ratio(T) "
                           "(T = mean temperature of the conduction path, K); k(T), rho c(T) from mrm.materials"}
            io_update_sidecar(fam, film, "top", {"k_temp_scaling": kts}, out)
            res[f"{fam}_{film}"] = {"sigma_ln_total": u["sigma_ln_total"],
                                    "suggestion": u["uncertainty_thermal_suggestion"]}
    return res
