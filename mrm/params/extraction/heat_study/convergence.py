# Measure how the predicted temperatures change as the mesh is refined.
from __future__ import annotations

import time
import numpy as np

from mrm.params.extraction.heat_study.device import ThermalConfig, io_log_progress
from mrm.params.extraction.heat_study.observations import (
    ModeWeight, ModelSet, assembly_ring_model, assembly_site_model,
)


# mesh convergence
CONV_CROSS = (50.0, 300.0)      # cross distances (um) whose DC gain the convergence study also tracks


# Scalar outputs tracked by the mesh-convergence study and the Jacobians (DC gains in K/mW, times in s).
# t63 and t10 - the times at which a step response reaches 63 % and 10 % of its DC value.
# xt - crosstalk to the ring at the cross distance nearest pitch_um.
def physics_key_metrics(
    ring_model: ModelSet,
    site_model: ModelSet | None,
    pitch_um: float,
    per_decade: float = 2.0,
) -> dict:
    dc_ring = ring_model.fem.solver_dc_gains(ring_model.B, ring_model.C)
    ring_model.fem.cache_release_dc_factorization()
    rom = ring_model.fem.assembly_krylov_rom(ring_model.B, ring_model.C, per_decade=per_decade)
    t63 = rom.physics_time_to_fraction()
    t10 = rom.physics_time_to_fraction(0.1)
    col_heater, col_wg, col_junction = 0, 1, 2          # source columns of the ring model (RING_SOURCES order)
    row_ring, row_heater = ring_model.helper_row_index(("self", "ring_mode_weighted")), ring_model.helper_row_index(("self", "heater_resistor"))
    d_pitch = min([k[2] for k in ring_model.keys if k[0] == "cross"], key=lambda x: abs(x - pitch_um))
    row_xt = ring_model.helper_row_index(("cross", "ring_mode_weighted", d_pitch))
    metrics = {"z_heater_ring_k_per_mw": dc_ring[row_ring, col_heater] * 1e-3,
               "z_heater_heater_k_per_mw": dc_ring[row_heater, col_heater] * 1e-3,
               "z_opt_ring_k_per_mw": dc_ring[row_ring, col_wg] * 1e-3,
               "z_junction_ring_k_per_mw": dc_ring[row_ring, col_junction] * 1e-3,
               "z_heater_pd_k_per_mw": dc_ring[ring_model.helper_row_index(("self", "monitor_pd")), col_heater] * 1e-3,
               "xt_frac_at_pitch": dc_ring[row_xt, col_heater] / dc_ring[row_ring, col_heater],
               "t63_heater_ring_s": t63[row_ring, col_heater], "t63_opt_ring_s": t63[row_ring, col_wg],
               "t63_heater_heater_s": t63[row_heater, col_heater],
               "t10_opt_ring_s": t10[row_ring, col_wg], "t63_xt_at_pitch_s": t63[row_xt, col_heater]}
    for dd in CONV_CROSS:
        key = ("cross", "ring_mode_weighted", dd)
        if key in ring_model.keys:
            metrics[f"z_heater_ring_at_{int(dd)}um_k_per_mw"] = dc_ring[ring_model.helper_row_index(key), col_heater] * 1e-3
    if site_model is not None:
        dc_site = site_model.fem.solver_dc_gains(site_model.B, site_model.C)
        site_model.fem.cache_release_dc_factorization()
        metrics["z_driver_ring_k_per_mw"] = (
            dc_site[site_model.helper_row_index(("self", "driver", "ring_mode_weighted")), 0] * 1e-3)
        metrics["z_aggressor_ring_k_per_mw"] = (
            dc_site[site_model.helper_row_index(("self", "aggressor", "ring_mode_weighted")), 1] * 1e-3)
    return {k: float(v) for k, v in metrics.items()}


# estimate mesh error from the last three coarse-to-fine samples at refinement ratio ratio.
# infer the order p from successive changes, then clamp p to [1, 6] for extrapolation.
# gci_rel is the relative error estimate times a safety factor of 1.25.
# zero or non-finite final changes return without gci_rel.
# validation_mesh_convergence_study supplies that field for its tracked metrics.
def validation_richardson_mesh_error(
    values,
    ratio: float,
) -> dict:
    samples = np.asarray(values, float)
    coarse, medium, fine = samples[-3:]
    coarse_change, fine_change = medium - coarse, fine - medium
    out = {"values": samples.tolist()}
    if fine_change == 0 or not np.isfinite(fine_change):
        out.update(order=None, extrapolated=float(fine), rel_err_est=0.0)
        return out
    change_ratio = coarse_change / fine_change
    if change_ratio > 1.0 + 1e-9:
        order = float(np.log(change_ratio) / np.log(ratio))
        bounded_order = min(max(order, 1.0), 6.0)
        extrapolated = fine + fine_change / (ratio ** bounded_order - 1.0)
        out.update(order=order, extrapolated=float(extrapolated),
                   rel_err_est=float(abs(fine - extrapolated) / abs(extrapolated)),
                   method="richardson")
    else:
        # oscillatory or stalled convergence - take the larger of the last two changes as the error (conservative)
        out.update(order=None, extrapolated=float(fine),
                   rel_err_est=float(max(abs(fine_change), abs(coarse_change)) / abs(fine)),
                   method="last-change")
    out["gci_rel"] = 1.25 * out["rel_err_est"]
    return out


# Key metrics at every mesh level `scales` (the production models `prod` are reused at prod_scale).
# returns the levels, a Richardson estimate per metric (the error of the production level against the extrapolated value) and, with three or more levels, the conservative bound of `validation_conservative_mesh_bound`.
def validation_mesh_convergence_study(
    cfg: ThermalConfig,
    mw: ModeWeight,
    mw_coarse: ModeWeight,
    scales,
    prod: tuple | None = None,
    prod_scale: float | None = None,
) -> dict:
    levels = []
    for i, s in enumerate(scales):
        t0 = time.time()
        if prod is not None and prod_scale is not None and abs(s - prod_scale) < 1e-9:
            ring_model, site_model = prod
        else:
            ring_model = assembly_ring_model(cfg, s, mw, mw_coarse, cross_r=sorted(set(CONV_CROSS + (cfg.pitch_um,))))
            site_model = assembly_site_model(cfg, s, mw_coarse, cross_r=(cfg.pitch_um,))
        metrics = physics_key_metrics(ring_model, site_model, cfg.pitch_um)
        levels.append({"scale": s, "h_core_um": 0.05 * s, "dofs_ring": ring_model.fem.n,
                       "dofs_site": site_model.fem.n, **metrics, "seconds": round(time.time() - t0, 1)})
        io_log_progress(f"convergence level {s}: dofs {ring_model.fem.n}/{site_model.fem.n}, "
            f"Z_hr {metrics['z_heater_ring_k_per_mw']:.5f} K/mW, t63 {metrics['t63_heater_ring_s']:.4e} s")
    ratio = scales[0] / scales[1]
    est = {}
    i_prod = len(scales) - 1 if prod_scale is None else int(np.argmin(np.abs(np.array(scales) - prod_scale)))
    if len(scales) >= 3:
        for k in levels[0]:
            if k in ("scale", "h_core_um", "dofs_ring", "dofs_site", "seconds"):
                continue
            rich = validation_richardson_mesh_error([lv[k] for lv in levels], ratio)
            # error of the PRODUCTION level against the extrapolated value
            f_prod = levels[i_prod][k]
            rich["production_value"] = f_prod
            rich["rel_err_est"] = float(max(abs(f_prod - rich["extrapolated"]) / abs(rich["extrapolated"]),
                                            rich["rel_err_est"] if i_prod == len(scales) - 1 else 0.0))
            rich["gci_rel"] = 1.25 * rich["rel_err_est"]
            est[k] = rich
    worst = max(est.items(), key=lambda kv: kv[1]["rel_err_est"]) if est else (None, {"rel_err_est": None})
    out = {"levels": levels, "refinement_ratio": ratio, "richardson": est, "production_scale": scales[i_prod],
           "max_rel_err_est": worst[1]["rel_err_est"], "worst_metric": worst[0],
           "note": "rel_err_est is |f(production level) - f(Richardson extrapolation)| / |f_extrapolated| from the "
                   "last three levels (or the last change when convergence is not monotone)"}
    if est:
        out["conservative_bound"] = validation_conservative_mesh_bound(out)
    return out


MESH_NOISE_REL = 1e-4      # level-to-level changes below this are gmsh re-meshing noise (4-level studies)


# bound production-mesh error from stored convergence levels without a solver.
# normalize successive changes by the absolute production value.
# if the last two changes have the same sign and shrink above noise, sum their geometric tail.
# add the change already seen between the production and finest levels.
# otherwise use the largest of those three changes.
# never report less than the Richardson estimate.
# Richardson clamps the observed order to at least one, which can understate error when convergence is slower.
# noise is a relative change threshold.
def validation_conservative_mesh_bound(
    conv: dict,
    noise: float = MESH_NOISE_REL,
) -> dict:
    levels = conv["levels"]
    scales = [lv["scale"] for lv in levels]
    i_prod = int(np.argmin(np.abs(np.array(scales) - conv["production_scale"])))
    per_metric = {}
    for k, r in conv["richardson"].items():
        f = np.array([lv[k] for lv in levels], float)
        f_prod_abs = abs(f[i_prod])
        c_prev, c_last = (f[-2] - f[-3]) / f_prod_abs, (f[-1] - f[-2]) / f_prod_abs
        after = (f[-1] - f[i_prod]) / f_prod_abs
        if c_prev * c_last > 0 and abs(c_last) < abs(c_prev) and abs(c_last) > noise:
            q = c_last / c_prev
            b, kind = abs(after + c_last * q / (1 - q)), f"geometric tail, q = {q:.3f}"
        else:
            b, kind = max(abs(c_prev), abs(c_last), abs(after)), "largest of the last two changes"
        per_metric[k] = {"bound": float(max(b, r["rel_err_est"])), "method": kind,
                  "observed_order": r.get("order"), "rel_err_est": r["rel_err_est"]}
    worst = max(per_metric, key=lambda k: per_metric[k]["bound"])
    return {"per_metric": per_metric, "max_bound": per_metric[worst]["bound"], "worst_metric": worst,
            "noise_rel": noise,
            "note": "bound on |f(production) - f(converged)| / |f(production)| from the stored levels: geometric tail "
                    "of the changes when they shrink monotonically above the re-meshing noise, else the largest of "
                    "the last two changes; never below rel_err_est. It exceeds rel_err_est where the observed order "
                    "is < 1 (Richardson clamps the order to >= 1)"}
