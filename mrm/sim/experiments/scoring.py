# Select trace windows, judge acceptance criteria and summarize scores across rings and worlds.
from __future__ import annotations

import dataclasses
import math
import warnings
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from mrm.sim.experiments.settings import (
    ExperimentError,
    helper_current_case_label,
)
from mrm.sim.metrics import TR, TRUTH_FIELDS, RecordSpec

# records
# the standard record of a run - (Truth field, reducer)
_STANDARD_RECORDS = (("detuning_m", "mean"), ("detuning_m", "min"), ("detuning_m", "max"), ("reloma", "mean"),
                     ("oracle_reloma", "mean"), ("heater_code", "last"), ("monitor_code", "last"),
                     ("i_monitor_a", "mean"), ("t_ring_k", "mean"), ("line_on", "last"))


# smallest multiple of the controller period that keeps a record at <= max_samples windows.
def _auto_decimation(n_ticks: int, period_ticks: int, max_samples: int = 10_000) -> int:
    controller_period_ticks = max(int(period_ticks), 1)
    return int(max(controller_period_ticks, controller_period_ticks * math.ceil(
        max(n_ticks, 1) / (max_samples * controller_period_ticks))))


# build the standard Truth records for a run.
# record detuning in m with mean, min and max reducers.
# Also record relOMA, oracle relOMA, heater and monitor codes, monitor current in A, ring temperature in K and line identity.
# use a whole number of controller periods per window and keep at most 10 000 windows.
def default_records(n_ticks: int, period_ticks: int) -> list[RecordSpec]:
    dec = _auto_decimation(n_ticks, period_ticks)
    return [RecordSpec(ch, dec, red) for ch, red in _STANDARD_RECORDS]


# convert experiment.record entries to RecordSpec objects.
# accept channel/decimation/reducer mappings or 'field@dec:reducer' strings.
# Decimation is in plant ticks.
# `auto` chooses whole controller periods and at most 10 000 windows.
# `envelope` creates min and max records.
def parse_records(spec, *, n_ticks: int, period_ticks: int) -> list[RecordSpec]:
    out: list[RecordSpec] = []
    for r in spec or []:
        if isinstance(r, Mapping):
            ch, dec, red = r.get("channel"), r.get("decimation", "auto"), r.get("reducer", "mean")
        elif isinstance(r, str):
            ch, _, rest = r.partition("@")
            dec, _, red = rest.partition(":") if rest else ("auto", "", "mean")
            red = red or "mean"
            dec = dec or "auto"
        else:
            raise ExperimentError(f"experiment.record entry {r!r}: a 'field@dec:reducer' string or a mapping")
        if ch not in TR:
            raise ExperimentError(f"experiment.record: {ch!r} is not a Truth field; known: {list(TRUTH_FIELDS)}")
        d = _auto_decimation(n_ticks, period_ticks) if dec in ("auto", None) else int(dec)
        if d < 1:
            raise ExperimentError(f"experiment.record: decimation {dec!r} must be >= 1 tick")
        reds = ("min", "max") if red == "envelope" else (red,)
        for rr in reds:
            if rr not in ("mean", "min", "max", "last"):
                raise ExperimentError(f"experiment.record: reducer {red!r} (mean | min | max | last | envelope)")
            rs = RecordSpec(ch, d, rr)
            if rs.key not in {x.key for x in out}:
                out.append(rs)
    return out


# acceptance criteria
_CRITERION_OPS = ("<=", "<", ">=", ">", "==", "!=", "band", "band_either_sign")


_RING_REDUCTIONS = ("max", "min", "sum", "mean", "all", "any", "none")     # how a criterion reduces over the rings


# define a test that must hold in every world of every selected case.
# apply `reduce` over the selected `rings`, then compare the value with `op`.
# `cases` selects all cases or case-label prefixes.
# Band tests use <metric>_min and <metric>_max with the inclusive limits [lo, hi].
# `band_either_sign` also accepts [-hi, -lo] for BND-3a, whose sign convention is unpublished.
@dataclass(frozen=True)
class Criterion:
    id: str
    metric: str
    op: str
    value: Any
    reduce: str = "max"
    rings: tuple | None = None
    cases: Any = "all"
    source: str = ""
    note: str = ""

    def __post_init__(self):
        if self.op not in _CRITERION_OPS:
            raise ExperimentError(f"criterion {self.id}: op {self.op!r} not in {_CRITERION_OPS}")
        if self.reduce not in _RING_REDUCTIONS:
            raise ExperimentError(f"criterion {self.id}: reduce {self.reduce!r} not in {_RING_REDUCTIONS}")
        if self.op.startswith("band") and (not isinstance(self.value, (list, tuple)) or len(self.value) != 2):
            raise ExperimentError(f"criterion {self.id}: op {self.op} needs value [lo, hi]")


# Criterion objects from the experiment.acceptance entries (checked - ids default to C1, C2, ...).
def _criteria(spec) -> list[Criterion]:
    out = []
    for i, c in enumerate(spec or []):
        if not isinstance(c, Mapping):
            raise ExperimentError(f"experiment.acceptance[{i}] must be a mapping")
        bad = set(c) - {"id", "metric", "op", "value", "reduce", "rings", "cases", "source", "note"}
        if bad:
            raise ExperimentError(f"experiment.acceptance[{i}]: unknown keys {sorted(bad)}")
        for need in ("metric", "op", "value"):
            if need not in c:
                raise ExperimentError(f"experiment.acceptance[{i}]: missing {need!r}")
        rings = c.get("rings")
        cases = c.get("cases", "all")
        if isinstance(cases, str) and cases != "all":
            cases = helper_current_case_label(cases)
        elif isinstance(cases, (list, tuple)):
            cases = [helper_current_case_label(x) for x in cases]
        out.append(Criterion(id=str(c.get("id", f"C{i + 1}")), metric=str(c["metric"]), op=str(c["op"]),
                             value=c["value"], reduce=str(c.get("reduce", "max")),
                             rings=None if rings is None else tuple(int(r) for r in rings),
                             cases=cases, source=str(c.get("source", "")),
                             note=str(c.get("note", ""))))
    ids = [c.id for c in out]
    if len(set(ids)) != len(ids):
        raise ExperimentError(f"experiment.acceptance: duplicate ids {ids}")
    return out


# a metric by name - a key of the metrics dict, a dotted path into it, or a world_summary name.
def _metric_array(m: Mapping, name: str):
    if name in m:
        return m[name]
    cur: Any = m
    for p in name.split("."):
        if isinstance(cur, Mapping) and p in cur:
            cur = cur[p]
        else:
            cur = None
            break
    if cur is not None:
        return cur
    try:
        ws = world_summary(m)
    except KeyError:                       # not an engine metrics dict (e.g. a locked steady-state survey)
        ws = {}
    if name in ws:
        return ws[name]
    raise ExperimentError(f"unknown metric {name!r}")


# reduce a (B, N) metric over rings to one value per world.
# B is the number of worlds and N is the number of rings.
# apply c.rings before c.reduce.
# the `none` reduction keeps the ring axis.
# Scalars become length-one arrays and (B,) arrays pass through unchanged.
def _reduce_rings(a, c: Criterion) -> np.ndarray:
    x = np.asarray(a)
    if x.ndim == 0:
        return x.reshape(1)
    if x.ndim == 1:
        return x
    if c.rings is not None:
        x = x[:, list(c.rings)]
    if c.reduce == "none":
        return x
    if c.reduce == "max":
        return np.max(x, axis=1)
    if c.reduce == "min":
        return np.min(x, axis=1)
    if c.reduce == "sum":
        return np.sum(x, axis=1)
    if c.reduce == "mean":
        return np.mean(x, axis=1)
    if c.reduce == "all":
        return np.all(x, axis=1)
    return np.any(x, axis=1)


# v op ref, element by element (NaN never holds, for every op).
def _holds(v: np.ndarray, op: str, ref) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    with np.errstate(invalid="ignore"):
        if op == "<=":
            return v <= ref
        if op == "<":
            return v < ref
        if op == ">=":
            return v >= ref
        if op == ">":
            return v > ref
        if op == "==":
            return v == ref
        return (v != ref) & ~np.isnan(v)


# test a criterion's case selector against one label.
# accept 'all', an exact label, or a prefix ending in '/' or '*', such as 'locked_steady_state/corner/*'.
def _case_selected(c: Criterion, label: str) -> bool:
    if c.cases == "all" or c.cases is None:
        return True
    sel = [c.cases] if isinstance(c.cases, str) else list(c.cases)
    for s in sel:
        s = str(s)
        if s.endswith("*"):
            if label.startswith(s[:-1]):
                return True
        elif s.endswith("/"):
            if label.startswith(s):
                return True
        elif label == s:
            return True
    return False


# test each criterion in every world of each selected case.
# `cases` maps labels to metrics, including derived metrics.
# a criterion passes only when all selected values pass and at least one case was selected.
# NaN always fails.
# Missing metrics fail the affected case.
# return one dict per criterion with its definition, pass flag, worst value and per-case values or errors.
# `worst` is the adverse extreme for inequalities and a min/max pair for other comparisons.
def evaluate_criteria(criteria: Sequence[Criterion], cases: Mapping[str, Mapping]) -> list[dict]:
    out = []
    for c in criteria:
        per = {}
        allv = []
        ok_all = True
        for label, m in cases.items():
            if not _case_selected(c, label):
                continue
            try:
                if c.op.startswith("band"):
                    lo_v = _reduce_rings(_metric_array(m, c.metric + "_min"), dataclasses.replace(c, reduce="min"))
                    hi_v = _reduce_rings(_metric_array(m, c.metric + "_max"), dataclasses.replace(c, reduce="max"))
                    lo, hi = float(c.value[0]), float(c.value[1])
                    with np.errstate(invalid="ignore"):
                        ok = (lo_v >= lo) & (hi_v <= hi)
                        if c.op == "band_either_sign":
                            ok = ok | ((lo_v >= -hi) & (hi_v <= -lo))
                    vals = np.stack([lo_v, hi_v], axis=-1)
                else:
                    vals = _reduce_rings(_metric_array(m, c.metric), c)
                    ok = _holds(vals, c.op, float(c.value) if not isinstance(c.value, bool) else c.value)
            except ExperimentError as e:
                per[label] = {"error": str(e), "pass": False}
                ok_all = False
                continue
            p = bool(np.all(ok))
            per[label] = {"values": np.asarray(vals).tolist(), "pass": p}
            ok_all = ok_all and p
            allv.append(np.asarray(vals, float).reshape(-1))
        worst = None
        if allv:
            v = np.concatenate(allv)
            if v.size:
                if c.op in ("<=", "<"):
                    worst = float(np.nanmax(v)) if np.any(np.isfinite(v)) else float("nan")
                elif c.op in (">=", ">"):
                    worst = float(np.nanmin(v)) if np.any(np.isfinite(v)) else float("nan")
                else:
                    worst = [float(np.nanmin(v)), float(np.nanmax(v))] if np.any(np.isfinite(v)) else None
                if np.any(np.isnan(v)):
                    worst = float("nan") if not isinstance(worst, list) else worst
        out.append({"id": c.id, "metric": c.metric, "op": c.op, "value": c.value, "reduce": c.reduce,
                    "rings": None if c.rings is None else list(c.rings), "pass": ok_all and bool(per),
                    "worst": worst, "per_case": per, "source": c.source, "note": c.note})
    return out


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
def world_summary(m: Mapping) -> dict[str, np.ndarray]:
    def metric_array(k):
        return np.asarray(m[k])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        penalty_db = metric_array("oma_penalty_db").astype(float)
        out = {
            "oma_penalty_db_worst": np.nanmax(np.where(np.isnan(penalty_db), -np.inf, penalty_db), axis=1),
            "oma_penalty_db_mean": np.nanmean(penalty_db, axis=1),
            "excursion_count": metric_array("excursion_count").sum(axis=1).astype(float),
            "excursion_max_s": metric_array("excursion_max_s").max(axis=1).astype(float),
            "time_unlocked_s": metric_array("time_unlocked_s").sum(axis=1).astype(float),
            "wrong_line_rings": metric_array("wrong_line_final").sum(axis=1).astype(float),
            "wrong_line_events": metric_array("wrong_line_events").sum(axis=1).astype(float),
            "unlocked_rings": (~metric_array("locked_final").astype(bool)).sum(axis=1).astype(float),
            "max_abs_lock_error_pm": metric_array("max_abs_lock_error_pm").max(axis=1).astype(float),
            "rms_lock_error_pm": metric_array("rms_lock_error_pm").max(axis=1).astype(float),
            "mean_reloma_db": np.nanmean(metric_array("mean_reloma_db").astype(float), axis=1),
            "oracle_reloma_db": np.nanmean(metric_array("oracle_reloma_db").astype(float), axis=1),
            "fsr_hop_events": metric_array("fsr_hop_events").sum(axis=1).astype(float),
            "ber_mean_worst": np.nanmax(np.where(np.isnan(metric_array("ber_mean").astype(float)), -np.inf,
                                                 metric_array("ber_mean").astype(float)), axis=1),
            "heater_sat_s": metric_array("heater_sat_s").max(axis=1).astype(float),
            "heater_low_rail_s": metric_array("heater_low_rail_s").max(axis=1).astype(float),
            "heater_range_used_codes": metric_array("heater_range_used_codes").max(axis=1).astype(float),
        }
        time_to_lock_s = metric_array("time_to_lock_s").astype(float)
        out["time_to_lock_s"] = np.where(np.any(np.isnan(time_to_lock_s), axis=1), np.inf,
                                         np.max(np.nan_to_num(time_to_lock_s), axis=1))
    out["oma_penalty_db_worst"] = np.where(np.isneginf(out["oma_penalty_db_worst"]), np.nan,
                                           out["oma_penalty_db_worst"])
    out["ber_mean_worst"] = np.where(np.isneginf(out["ber_mean_worst"]), np.nan, out["ber_mean_worst"])
    if "order_changes" in m:                            # metrics written before 2026-10-16 have none
        out["order_changes"] = np.asarray(m["order_changes"]).sum(axis=1).astype(float)
    if "warm_start_no_code" in m:
        out["warm_start_no_code_rings"] = np.asarray(m["warm_start_no_code"], bool).sum(axis=1).astype(float)
    if "warm_start_supply_limited" in m:
        out["warm_start_supply_limited"] = np.asarray(m["warm_start_supply_limited"], bool).astype(float)
    if "warm_start_order_hopped" in m:
        out["warm_start_order_hopped_rings"] = np.asarray(m["warm_start_order_hopped"], bool).sum(axis=1).astype(
            float)
    for k in ("monitor_error_pct_min", "monitor_error_pct_max", "monitor_dev_ua_max"):
        if k in m:
            x = np.asarray(m[k], float)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)        # NaN marks a world without a reference
                out[k] = np.nanmin(x, axis=1) if k.endswith("_min") else np.nanmax(x, axis=1)
    return out


# {n, nan, p5, p25, p50, p75, p95, min, max, mean} of the values over the worlds (NaN values counted apart).
def _quantiles(x: np.ndarray, qs=(0.05, 0.25, 0.5, 0.75, 0.95)) -> dict:
    x = np.asarray(x, float)
    non_nan_values = x[~np.isnan(x)]
    summary = {"n": int(x.size), "nan": int(np.isnan(x).sum())}
    if non_nan_values.size:
        for q in qs:                       # use sample quantiles without interpolation so +inf stays +inf
            summary[f"p{int(round(q * 100))}"] = float(np.quantile(non_nan_values, q, method="inverted_cdf"))
        summary["min"] = float(non_nan_values.min())
        summary["max"] = float(non_nan_values.max())
        summary["mean"] = (float(non_nan_values[np.isfinite(non_nan_values)].mean())
                           if np.any(np.isfinite(non_nan_values)) else float("nan"))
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
def rank_stability(values: Mapping[str, np.ndarray], nominal: Mapping[str, float]) -> dict:
    from scipy.stats import kendalltau
    names = list(values)
    if len(names) < 2:
        return {"n_worlds": 0, "note": "fewer than two controllers"}
    metrics_by_controller = np.stack([np.asarray(values[n], float) for n in names])            # (controllers, worlds)
    metrics_by_controller = np.where(np.isnan(metrics_by_controller), np.inf, metrics_by_controller)
    nominal_values = np.array([nominal.get(n, np.nan) for n in names], float)
    nominal_values = np.where(np.isnan(nominal_values), np.inf, nominal_values)
    taus = []
    for w in range(metrics_by_controller.shape[1]):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tau = kendalltau(_finite_rank(metrics_by_controller[:, w]), _finite_rank(nominal_values)).statistic
        taus.append(tau)
    taus = np.asarray(taus, float)
    median_values = np.median(np.where(np.isinf(metrics_by_controller), 1e300, metrics_by_controller), axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tau_median_order = kendalltau(_finite_rank(median_values), _finite_rank(nominal_values)).statistic
    defined = np.isfinite(taus)
    return {"n_worlds": int(metrics_by_controller.shape[1]),
            "frac_defined": float(defined.mean()) if taus.size else float("nan"),
            "tau_mean": float(np.mean(taus[defined])) if defined.any() else float("nan"),
            "tau_median": float(np.median(taus[defined])) if defined.any() else float("nan"),
            "tau_min": float(np.min(taus[defined])) if defined.any() else float("nan"),
            "frac_same_order": float(np.mean(taus[defined] == 1.0)) if defined.any() else float("nan"),
            "nominal_order": [names[i] for i in np.argsort(nominal_values, kind="stable")],
            "median_order": [names[i] for i in np.argsort(median_values, kind="stable")],
            "tau_median_order": float(tau_median_order)}


# Ranks with +inf (worst) kept as the largest, so kendalltau sees ties among infinities as ties.
def _finite_rank(x: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata
    return rankdata(np.where(np.isinf(x), np.finfo(float).max, x), method="average")
