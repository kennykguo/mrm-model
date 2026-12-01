"""Summarize ring measurements within one device, then summarize across simulated devices."""
from __future__ import annotations

import warnings
from typing import Mapping, Sequence
import numpy as np

# summaries
# reduce ring metrics to (B,) arrays, with one value per world.
# B is the number of worlds.
# OMA penalties compare each ring with its oracle at the same instant.
# Report the worst ring and the mean over rings in dB.
# Absolute mean_reloma_db and oracle_reloma_db are bank means of OMA / P_in in dB.
# Counts sum over rings.
# Excursion duration, lock error, BER and heater-rail duration use the worst ring.
# time_unlocked_s sums ring durations in s.
# heater_range_used_codes uses the largest ring range.
# time_to_lock_s is the last ring's lock time in s.
# return inf when any ring ends unlocked.
# wrong_line_rings counts rings on a foreign line at the end.
# fsr_hop_events counts re-locks on another order.
# order_changes counts changes to the order nearest the declared line, whether locked or unlocked.
# optional warm-start metrics count rings with no code or a lock one order bluer than the heater-up order.
# warm_start_supply_limited is 1 when the initial lock powers exceed the world's heater supply limit.
# optional monitor metrics use the worst ring's percent error or current deviation in microampere.
def packing_world_scores(
    m: Mapping,  # m = metrics (native units) - one case with per-world, per-ring or survey measurements by name - type Mapping
) -> (
    dict[str, np.ndarray]  # return = devices (metric units) - each named bank score as an array of shape (worlds,) - type dict[str, np.ndarray]
):
    # Some worlds lack an optical reference at every ring. Their all-missing bank scores stay undefined.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        penalty_db = np.asarray(m["oma_penalty_db"]).astype(float)
        # Reduce the ring axis within each device. Counts add across rings, and worst-case errors take the maximum.
        out = {
            "oma_penalty_db_worst": np.nanmax(penalty_db, axis=1),
            "oma_penalty_db_mean": np.nanmean(penalty_db, axis=1),
            "excursion_count": np.asarray(m["excursion_count"]).sum(axis=1).astype(float),
            "excursion_max_s": np.asarray(m["excursion_max_s"]).max(axis=1).astype(float),
            "time_unlocked_s": np.asarray(m["time_unlocked_s"]).sum(axis=1).astype(float),
            "wrong_line_rings": np.asarray(m["wrong_line_final"]).sum(axis=1).astype(float),
            "wrong_line_events": np.asarray(m["wrong_line_events"]).sum(axis=1).astype(float),
            "unlocked_rings": (~np.asarray(m["locked_final"]).astype(bool)).sum(axis=1).astype(float),
            "max_abs_lock_error_pm": np.asarray(m["max_abs_lock_error_pm"]).max(axis=1).astype(float),
            "rms_lock_error_pm": np.asarray(m["rms_lock_error_pm"]).max(axis=1).astype(float),
            "mean_reloma_db": np.nanmean(np.asarray(m["mean_reloma_db"]).astype(float), axis=1),
            "oracle_reloma_db": np.nanmean(np.asarray(m["oracle_reloma_db"]).astype(float), axis=1),
            "fsr_hop_events": np.asarray(m["fsr_hop_events"]).sum(axis=1).astype(float),
            "ber_mean_worst": np.nanmax(np.asarray(m["ber_mean"], float), axis=1),
            "heater_sat_s": np.asarray(m["heater_sat_s"]).max(axis=1).astype(float),
            "heater_low_rail_s": np.asarray(m["heater_low_rail_s"]).max(axis=1).astype(float),
            "heater_range_used_codes": np.asarray(m["heater_range_used_codes"]).max(axis=1).astype(float),
        }
        time_to_lock_s = np.asarray(m["time_to_lock_s"]).astype(float)
        out["time_to_lock_s"] = np.max(np.where(np.isnan(time_to_lock_s), np.inf, time_to_lock_s), axis=1)
    if "order_changes" in m:                            # metrics written before 2026-10-16 have none
        out["order_changes"] = np.asarray(m["order_changes"]).sum(axis=1).astype(float)
    # Newer starts record which rings had no feasible code on their selected order.
    if "warm_start_no_code" in m:
        # Count affected rings per device so one bad channel remains visible in a bank summary.
        out["warm_start_no_code_rings"] = np.asarray(m["warm_start_no_code"], bool).sum(axis=1).astype(float)
    # The shared heater supply limit is already one flag per device.
    if "warm_start_supply_limited" in m:
        out["warm_start_supply_limited"] = np.asarray(m["warm_start_supply_limited"], bool).astype(float)
    # An initialized ring can lock on an adjacent resonance order to obtain a feasible starting power.
    if "warm_start_order_hopped" in m:
        # Count those rings independently of whether they lose lock later.
        out["warm_start_order_hopped_rings"] = np.asarray(m["warm_start_order_hopped"], bool).sum(axis=1).astype(
            float)
    # These monitor metrics exist for experiments with a measured or simulated reference.
    for k in ("monitor_error_pct_min", "monitor_error_pct_max", "monitor_dev_ua_max"):
        # Older runs and open-loop experiments can omit an individual monitor score.
        if k in m:
            x = np.asarray(m[k], float)
            # All missing monitor references leave an undefined bank extreme for that world.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)        # NaN marks a world without a reference
                # Keep the lowest lower bound and the highest upper bound or deviation across rings.
                out[k] = np.nanmin(x, axis=1) if k.endswith("_min") else np.nanmax(x, axis=1)
    return out


# {n, nan, p5, p25, p50, p75, p95, min, max, mean} of the values over the worlds (NaN values counted apart).
def packing_world_quantiles(
    x: np.ndarray,  # x = scores (metric units) - numerical scores of shape (worlds,) for a single metric - type np.ndarray
    qs: Sequence[float] = (0.05, 0.25, 0.5, 0.75, 0.95),  # qs = probabilities (1) - requested cumulative fractions between zero and one - type Sequence[float]
) -> (
    dict  # return = distribution (metric units) - sample counts, empirical quantiles, extremes and means over the simulated devices - type dict
):
    x = np.asarray(x, float)
    non_nan_values = x[~np.isnan(x)]
    # Count missing scores separately so a percentile is accompanied by its actual sample support.
    summary = {"n": int(x.size), "nan": int(np.isnan(x).sum())}
    finite = non_nan_values[np.isfinite(non_nan_values)]
    summary["n_finite"] = int(finite.size)
    # Only defined observations can locate the empirical distribution, including its infinite tails.
    if non_nan_values.size:
        for q in qs:                       # use sample quantiles without interpolation so +inf stays +inf
            summary[f"p{int(round(q * 100))}"] = float(np.quantile(non_nan_values, q, method="inverted_cdf"))
        summary["min"] = float(non_nan_values.min())
        summary["max"] = float(non_nan_values.max())
        # A finite-only mean describes the subset with a finite reading and is undefined if that subset is empty.
        summary["finite_mean"] = float(finite.mean()) if finite.size else float("nan")
        # A world that never locks contributes an infinite locking time. Report the mean over all defined worlds.
        with np.errstate(invalid="ignore", over="ignore"):
            summary["mean"] = float(non_nan_values.mean())
    # With no defined scores the report contains counts only.
    return summary


# compare each world's controller ranking with the nominal ranking using Kendall tau-b.
# `values` maps each controller to a (W,) metric array.
# W is the number of worlds and lower values are better.
# `nominal` maps each controller to its nominal-world value.
# Count NaN as worst and keep ties.
# return tau mean, minimum and median over defined worlds, the fractions with a defined tau or the same order, and the nominal and median orders.
# tau_median_order compares controller medians with nominal values.
# Tau is undefined for all-tied nominal values.
# with fewer than two controllers, return a count and note.
def validation_rank_stability(
    values: Mapping[str, np.ndarray],  # values = scores (metric units) - each controller with an array of shape (worlds,) for the same simulated devices - type Mapping[str, np.ndarray]
    nominal: Mapping[str, float],  # nominal = reference (metric units) - each controller and its score on the nominal device - type Mapping[str, float]
) -> (
    dict  # return = order (1) - nominal and median controller order, rank agreement and fraction of comparable worlds - type dict
):
    from scipy.stats import kendalltau, rankdata
    names = list(values)
    # A ranking comparison needs at least two competing controllers.
    if len(names) < 2:
        # With a single entry there is no relative order to score.
        return {"n_worlds": 0, "note": "fewer than two controllers"}
    metrics_by_controller = np.stack([np.asarray(values[n], float) for n in names])            # (controllers, worlds)
    metrics_by_controller = np.where(np.isnan(metrics_by_controller), np.inf, metrics_by_controller)
    nominal_values = np.array([nominal.get(n, np.nan) for n in names], float)
    # An unavailable reference score takes the worst rank alongside a failed nominal lock.
    nominal_values = np.where(np.isnan(nominal_values), np.inf, nominal_values)
    nominal_ranks = rankdata(nominal_values)
    same_order = []
    taus = []
    # Rankings compare controllers on the same sampled device at each world index.
    for w in range(metrics_by_controller.shape[1]):
        # All tied scores yield an undefined rank correlation. The defined fraction below retains that information.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ranks = rankdata(metrics_by_controller[:, w])
            tau = kendalltau(ranks, nominal_ranks).statistic
        same_order.append(np.array_equal(ranks, nominal_ranks))
        taus.append(tau)
    taus = np.asarray(taus, float)
    # An even population can put opposite infinities at the central pair. Its median is then undefined.
    with np.errstate(invalid="ignore"):
        median_values = np.median(metrics_by_controller, axis=1)
    median_values = np.where(np.isnan(median_values), np.inf, median_values)
    # A tied nominal or median ordering has no defined correlation.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tau_median_order = kendalltau(rankdata(median_values), nominal_ranks).statistic
    defined = np.isfinite(taus)
    # Report agreement among comparable worlds and their fraction of all tested worlds.
    return {"n_worlds": int(metrics_by_controller.shape[1]),
            "frac_defined": float(defined.mean()) if taus.size else float("nan"),
            "tau_mean": float(np.mean(taus[defined])) if defined.any() else float("nan"),
            "tau_median": float(np.median(taus[defined])) if defined.any() else float("nan"),
            "tau_min": float(np.min(taus[defined])) if defined.any() else float("nan"),
            "frac_same_order": float(np.mean(np.asarray(same_order)[defined])) if defined.any() else float("nan"),
            "nominal_order": [names[i] for i in np.argsort(nominal_values, kind="stable")],
            "median_order": [names[i] for i in np.argsort(median_values, kind="stable")],
            "tau_median_order": float(tau_median_order)}
