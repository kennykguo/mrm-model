# Measure how the predicted temperatures change as the mesh is refined.
from __future__ import annotations

from functools import partial
import time
import numpy as np

from mrm.params.extraction.heat_study.device import ThermalConfig, helper_distance_from_pitch, io_log_progress
from mrm.params.extraction.heat_study.observations import (
    ModeWeight, ModelSet, assembly_ring_model, assembly_site_model,
)


# mesh convergence
CONV_CROSS = (50.0, 300.0)      # cross distances (um) whose DC gain the convergence study also tracks


# Scalar outputs tracked by the mesh-convergence study and the Jacobians (DC gains in K/mW, times in s).
# t63 and t10 - the times at which a step response reaches 63 % and 10 % of its DC value.
# xt - crosstalk to the ring at the cross distance nearest pitch_um.
def physics_key_metrics(
    ring_model: ModelSet,  # ring_model = ring model (mixed units) - ring FEM with heater, absorption and junction columns - type ModelSet
    site_model: ModelSet | None,  # site_model = site model (mixed units) - driver and aggressor FEM, or None to skip their gains - type ModelSet | None
    pitch_um: float,  # pitch_um = pitch (um) - ring pitch that selects the crosstalk distance - type float scalar
    per_decade: float = 2.0,  # per_decade = shifts (1/decade) - Krylov shifts per frequency decade for the time metrics - type float scalar
) -> (
    dict  # return = metrics (mixed units) - DC gains in K/mW, crosstalk fractions and t63/t10 times in s, by name - type dict of float
):
    dc_ring = ring_model.fem.solver_dc_gains(ring_model.B, ring_model.C)
    ring_model.fem.cache_release_dc_factorization()
    rom = ring_model.fem.assembly_krylov_rom(ring_model.B, ring_model.C, per_decade=per_decade)
    t63 = rom.physics_time_to_fraction()
    t10 = rom.physics_time_to_fraction(0.1)
    col_heater, col_wg, col_junction = 0, 1, 2          # source columns of the ring model (RING_SOURCES order)
    row_ring, row_heater = ring_model.helper_row_index(("self", "ring_mode_weighted")), ring_model.helper_row_index(("self", "heater_resistor"))
    # the tabulated cross distance closest to pitch_um is the nearest neighbour.
    d_pitch = min([k[2] for k in ring_model.keys if k[0] == "cross"], key=partial(helper_distance_from_pitch, pitch_um))
    row_xt = ring_model.helper_row_index(("cross", "ring_mode_weighted", d_pitch))
    # convert DC gains from K/W to K/mW; xt is the neighbour gain as a fraction of the own-ring gain.
    metrics = {"z_heater_ring_k_per_mw": dc_ring[row_ring, col_heater] * 1e-3,
               "z_heater_heater_k_per_mw": dc_ring[row_heater, col_heater] * 1e-3,
               "z_opt_ring_k_per_mw": dc_ring[row_ring, col_wg] * 1e-3,
               "z_junction_ring_k_per_mw": dc_ring[row_ring, col_junction] * 1e-3,
               "z_heater_pd_k_per_mw": dc_ring[ring_model.helper_row_index(("self", "monitor_pd")), col_heater] * 1e-3,
               "xt_frac_at_pitch": dc_ring[row_xt, col_heater] / dc_ring[row_ring, col_heater],
               "t63_heater_ring_s": t63[row_ring, col_heater], "t63_opt_ring_s": t63[row_ring, col_wg],
               "t63_heater_heater_s": t63[row_heater, col_heater],
               "t10_opt_ring_s": t10[row_ring, col_wg], "t63_xt_at_pitch_s": t63[row_xt, col_heater]}
    # also track the heater-to-ring gain at the CONV_CROSS distances this model contains.
    for dd in CONV_CROSS:
        key = ("cross", "ring_mode_weighted", dd)
        if key in ring_model.keys:
            # convert this cross gain from K/W to K/mW.
            metrics[f"z_heater_ring_at_{int(dd)}um_k_per_mw"] = dc_ring[ring_model.helper_row_index(key), col_heater] * 1e-3
    # the site model adds the driver and aggressor gains to the ring observer.
    if site_model is not None:
        dc_site = site_model.fem.solver_dc_gains(site_model.B, site_model.C)
        site_model.fem.cache_release_dc_factorization()
        # column 0 is the driver source, converted from K/W to K/mW.
        metrics["z_driver_ring_k_per_mw"] = (
            dc_site[site_model.helper_row_index(("self", "driver", "ring_mode_weighted")), 0] * 1e-3)
        # column 1 is the aggressor source, converted from K/W to K/mW.
        metrics["z_aggressor_ring_k_per_mw"] = (
            dc_site[site_model.helper_row_index(("self", "aggressor", "ring_mode_weighted")), 1] * 1e-3)
    return {k: float(v) for k, v in metrics.items()}


# estimate mesh error from the last three coarse-to-fine samples at refinement ratio ratio.
# infer the order p from successive changes, then clamp p to [1, 6] for extrapolation.
# gci_rel is the relative error estimate times a safety factor of 1.25.
# Three equal finite values give zero observed change. A failed mesh solve cannot establish convergence.
# axes - L = mesh levels, coarse to fine.
def validation_richardson_mesh_error(
    values: list | np.ndarray,  # values = f (metric units) - metric at each mesh level, coarse to fine - type list or float ndarray, length L
    ratio: float,  # ratio = refinement ratio (1) - ratio of successive mesh scales - type float scalar
) -> (
    dict  # return = estimate (mixed units) - values, observed order, extrapolated value, relative error and gci_rel - type dict
):
    samples = np.asarray(values, float)
    # A comparison needs three finite mesh results. A missing solve cannot supply a zero error estimate.
    if samples.ndim != 1 or samples.size < 3 or not np.all(np.isfinite(samples)):
        raise ValueError("mesh convergence needs at least three finite scalar results")
    # The inferred order uses log(ratio), with ratio = coarse spacing / fine spacing greater than one.
    if not np.isfinite(ratio) or ratio <= 1:
        raise ValueError("the coarse-to-fine mesh refinement ratio must exceed one")
    coarse, medium, fine = samples[-3:]
    # successive changes between the coarse, medium and fine levels.
    coarse_change, fine_change = medium - coarse, fine - medium
    out = {"values": samples.tolist()}
    # Three equal, nonzero measurements have zero observed change. Their convergence order is undetermined.
    if coarse_change == 0 and fine_change == 0 and fine != 0:
        out.update(order=None, extrapolated=float(fine), rel_err_est=0.0, gci_rel=0.0)
        # There is no trend to extrapolate.
        return out
    # the ratio of successive changes is ratio^p for an asymptotic order p.
    change_ratio = coarse_change / fine_change if fine_change != 0 else 0.0
    if change_ratio > 1.0 + 1e-9:
        # shrinking changes - p = log(change ratio)/log(ratio), clamped to [1, 6] for the extrapolation.
        order = float(np.log(change_ratio) / np.log(ratio))
        bounded_order = min(max(order, 1.0), 6.0)
        # Richardson extrapolation f_inf = f_fine + change / (ratio^p - 1).
        extrapolated = fine + fine_change / (ratio ** bounded_order - 1.0)
        # Relative error has no finite denominator when extrapolation lands on zero.
        if extrapolated == 0 or not np.isfinite(extrapolated):
            raise ValueError("relative mesh error needs a finite nonzero extrapolated value")
        # Compare the finest result with the estimated zero-spacing limit, as a fraction of that limit.
        out.update(order=order, extrapolated=float(extrapolated),
                   rel_err_est=float(abs(fine - extrapolated) / abs(extrapolated)),
                   method="richardson")
    else:
        # Without a shrinking same-sign trend, the larger of the last two changes estimates the remaining error.
        if fine == 0:
            raise ValueError("relative mesh error needs a nonzero reference value")
        # Normalize by the finest value because this branch has no extrapolated limit.
        out.update(order=None, extrapolated=float(fine),
                   rel_err_est=float(max(abs(fine_change), abs(coarse_change)) / abs(fine)),
                   method="last-change")
    # gci_rel applies the 1.25 safety factor.
    out["gci_rel"] = 1.25 * out["rel_err_est"]
    return out


# relative error estimate of one (metric, Richardson estimate) item, the key that ranks metrics by error.
def _helper_estimate_error(
    item: tuple,  # item = (metric, estimate) (mixed units) - metric name and its Richardson estimate record - type tuple of str and dict
) -> (
    float  # return = rel_err_est (1) - relative error estimate of that metric - type float scalar
):
    # the second element is the estimate record that carries rel_err_est.
    return item[1]["rel_err_est"]


# Key metrics at every mesh level `scales` (the production models `prod` are reused at prod_scale).
# returns the levels, a Richardson estimate per metric (the error of the production level against the extrapolated value) and, with three or more levels, the conservative bound of `validation_conservative_mesh_bound`.
def validation_mesh_convergence_study(
    cfg: ThermalConfig,  # cfg = cfg (mixed units) - geometry, materials and ring pitch - type ThermalConfig
    mw: ModeWeight,  # mw = mode weight (mixed units) - source and own-ring observer weights - type ModeWeight
    mw_coarse: ModeWeight,  # mw_coarse = coarse mode weight (mixed units) - victim-ring observer weights - type ModeWeight
    scales: tuple,  # scales = levels (1) - mesh-convergence scales, coarse to fine - type tuple of floats
    prod: tuple | None = None,  # prod = production models (mixed units) - (ring ModelSet, site ModelSet) built at prod_scale, or None - type tuple | None
    prod_scale: float | None = None,  # prod_scale = production scale (1) - mesh scale of prod, or None for the finest level - type float | None
) -> (
    dict  # return = study (mixed units) - per-level metrics, Richardson estimates, worst metric and conservative bound - type dict
):
    levels = []
    # build or reuse the models at each mesh level and record the key metrics.
    for i, s in enumerate(scales):
        t0 = time.time()
        # reuse the production models at their own level.
        if prod is not None and prod_scale is not None and abs(s - prod_scale) < 1e-9:
            ring_model, site_model = prod
        else:
            # other levels need only the convergence cross distances and the pitch.
            ring_model = assembly_ring_model(cfg, s, mw, mw_coarse, cross_r=sorted(set(CONV_CROSS + (cfg.pitch_um,))))
            site_model = assembly_site_model(cfg, s, mw_coarse, cross_r=(cfg.pitch_um,))
        metrics = physics_key_metrics(ring_model, site_model, cfg.pitch_um)
        # h_core_um is the rib element size at this level, 0.05 um times the scale.
        levels.append({"scale": s, "h_core_um": 0.05 * s, "dofs_ring": ring_model.fem.n,
                       "dofs_site": site_model.fem.n, **metrics, "seconds": round(time.time() - t0, 1)})
        io_log_progress(f"convergence level {s}: dofs {ring_model.fem.n}/{site_model.fem.n}, "
            f"Z_hr {metrics['z_heater_ring_k_per_mw']:.5f} K/mW, t63 {metrics['t63_heater_ring_s']:.4e} s")
    # the refinement ratio between successive levels, taken from the first two.
    ratio = scales[0] / scales[1]
    est = {}
    # the production level is the finest unless prod_scale names another level.
    i_prod = len(scales) - 1 if prod_scale is None else int(np.argmin(np.abs(np.array(scales) - prod_scale)))
    # Richardson estimates need at least three levels.
    if len(scales) >= 3:
        for k in levels[0]:
            # skip the bookkeeping fields; every other key is a tracked metric.
            if k in ("scale", "h_core_um", "dofs_ring", "dofs_site", "seconds"):
                continue
            rich = validation_richardson_mesh_error([lv[k] for lv in levels], ratio)
            # error of the PRODUCTION level against the extrapolated value
            f_prod = levels[i_prod][k]
            rich["production_value"] = f_prod
            # keep the Richardson estimate as a floor only when the production level is the finest.
            rich["rel_err_est"] = float(max(abs(f_prod - rich["extrapolated"]) / abs(rich["extrapolated"]),
                                            rich["rel_err_est"] if i_prod == len(scales) - 1 else 0.0))
            rich["gci_rel"] = 1.25 * rich["rel_err_est"]
            est[k] = rich
    # the metric with the largest relative error, or none without estimates.
    worst = max(est.items(), key=_helper_estimate_error) if est else (None, {"rel_err_est": None})
    out = {"levels": levels, "refinement_ratio": ratio, "richardson": est, "production_scale": scales[i_prod],
           "max_rel_err_est": worst[1]["rel_err_est"], "worst_metric": worst[0],
           "note": "rel_err_est is |f(production level) - f(Richardson extrapolation)| / |f_extrapolated| from the "
                   "last three levels (or the last change when convergence is not monotone)"}
    # the conservative bound needs the Richardson estimates.
    if est:
        out["conservative_bound"] = validation_conservative_mesh_bound(out)
    return out


MESH_NOISE_REL = 1e-4      # level-to-level changes below this are gmsh re-meshing noise (4-level studies)


# conservative bound of one metric, the key that ranks metrics by bound.
def _helper_metric_bound(
    per_metric: dict,  # per_metric = bounds (1) - bound record keyed by metric name - type dict of dicts
    name: str,  # name = metric (1) - name of the metric to rank - type str
) -> (
    float  # return = bound (1) - relative error bound of that metric - type float scalar
):
    # read the bound stored for this metric.
    return per_metric[name]["bound"]


# bound production-mesh error from stored convergence levels without a solver.
# normalize successive changes by the absolute production value.
# if the last two changes have the same sign and shrink above noise, sum their geometric tail.
# add the change already seen between the production and finest levels.
# otherwise use the largest of those three changes.
# never report less than the Richardson estimate.
# Richardson clamps the observed order to at least one, which can understate error when convergence is slower.
# noise is a relative change threshold.
def validation_conservative_mesh_bound(
    conv: dict,  # conv = study (mixed units) - output of validation_mesh_convergence_study with levels and richardson - type dict
    noise: float = MESH_NOISE_REL,  # noise = noise (1) - relative change treated as re-meshing noise - type float scalar
) -> (
    dict  # return = bound (1) - per-metric relative error bounds, the largest bound and its metric - type dict
):
    levels = conv["levels"]
    scales = [lv["scale"] for lv in levels]
    # index of the level closest to the production scale.
    i_prod = int(np.argmin(np.abs(np.array(scales) - conv["production_scale"])))
    per_metric = {}
    for k, r in conv["richardson"].items():
        # normalize the last two changes and the production-to-finest change by |f_production|.
        f = np.array([lv[k] for lv in levels], float)
        f_prod_abs = abs(f[i_prod])
        # A saved study can be read without rerunning FEM. Check its values before ranking relative errors.
        if f.size < 3 or not np.all(np.isfinite(f)) or f_prod_abs == 0 or not np.isfinite(r["rel_err_est"]):
            raise ValueError(f"mesh metric {k} needs three finite levels, a nonzero production value and a finite error")
        # Express both mesh changes as fractions of the value used for the production run.
        c_prev, c_last = (f[-2] - f[-3]) / f_prod_abs, (f[-1] - f[-2]) / f_prod_abs
        after = (f[-1] - f[i_prod]) / f_prod_abs
        if c_prev * c_last > 0 and abs(c_last) < abs(c_prev) and abs(c_last) > noise:
            # same-sign changes shrinking above noise - add the geometric tail c_last q/(1 - q) to the change after production.
            q = c_last / c_prev
            b, kind = abs(after + c_last * q / (1 - q)), f"geometric tail, q = {q:.3f}"
        else:
            # otherwise use the largest of the three changes.
            b, kind = max(abs(c_prev), abs(c_last), abs(after)), "largest of the last two changes"
        # never report less than the Richardson estimate.
        per_metric[k] = {"bound": float(max(b, r["rel_err_est"])), "method": kind,
                  "observed_order": r.get("order"), "rel_err_est": r["rel_err_est"]}
    worst = max(per_metric, key=partial(_helper_metric_bound, per_metric))
    # report the worst metric with the per-metric bounds.
    return {"per_metric": per_metric, "max_bound": per_metric[worst]["bound"], "worst_metric": worst,
            "noise_rel": noise,
            "note": "bound on |f(production) - f(converged)| / |f(production)| from the stored levels: geometric tail "
                    "of the changes when they shrink monotonically above the re-meshing noise, else the largest of "
                    "the last two changes; never below rel_err_est. It exceeds rel_err_est where the observed order "
                    "is < 1 (Richardson clamps the order to >= 1)"}
