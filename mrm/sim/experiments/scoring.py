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
)
from mrm.sim.metrics import TR, TRUTH_FIELDS, RecordSpec

# ================================================================================================ records
_STANDARD_RECORDS = (("detuning_m", "mean"), ("detuning_m", "min"), ("detuning_m", "max"), ("reloma", "mean"),
                     ("oracle_reloma", "mean"), ("heater_code", "last"), ("monitor_code", "last"),
                     ("i_monitor_a", "mean"), ("t_ring_k", "mean"), ("line_on", "last"))


def _auto_decimation(n_ticks: int, period_ticks: int, max_samples: int = 10_000) -> int:
    """Smallest multiple of the controller period that keeps a record at <= max_samples windows."""
    p = max(int(period_ticks), 1)
    return int(max(p, p * math.ceil(max(n_ticks, 1) / (max_samples * p))))


def default_records(n_ticks: int, period_ticks: int) -> list[RecordSpec]:
    """The standard record of a ``run``: detuning (mean and min/max envelope, 07 P0-8), relOMA, oracle relOMA,
    heater and monitor codes, monitor current, ring temperature and the line each ring sits on, at the smallest
    multiple of the controller period that keeps <= 10 000 windows."""
    dec = _auto_decimation(n_ticks, period_ticks)
    return [RecordSpec(ch, dec, red) for ch, red in _STANDARD_RECORDS]


def parse_records(spec, *, n_ticks: int, period_ticks: int) -> list[RecordSpec]:
    """experiment.record entries -> RecordSpec list ('field@dec:reducer', dec 'auto', reducer 'envelope' = min and
    max)."""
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


# ================================================================================================ criteria
_OPS = ("<=", "<", ">=", ">", "==", "!=", "band", "band_either_sign")


_REDUCE = ("max", "min", "sum", "mean", "all", "any", "none")


@dataclass(frozen=True)
class Criterion:
    """One acceptance criterion: ``reduce(metric[rings])`` per world, then ``op value`` in every world of every
    case (``cases``: 'all' or a list of case-label prefixes). band ops take value [lo, hi] and need the metrics
    <metric>_min and <metric>_max; band_either_sign also accepts the mirrored band [-hi, -lo] (an unpublished sign
    convention, BND-3a)."""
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
        if self.op not in _OPS:
            raise ExperimentError(f"criterion {self.id}: op {self.op!r} not in {_OPS}")
        if self.reduce not in _REDUCE:
            raise ExperimentError(f"criterion {self.id}: reduce {self.reduce!r} not in {_REDUCE}")
        if self.op.startswith("band") and (not isinstance(self.value, (list, tuple)) or len(self.value) != 2):
            raise ExperimentError(f"criterion {self.id}: op {self.op} needs value [lo, hi]")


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
        out.append(Criterion(id=str(c.get("id", f"C{i + 1}")), metric=str(c["metric"]), op=str(c["op"]),
                             value=c["value"], reduce=str(c.get("reduce", "max")),
                             rings=None if rings is None else tuple(int(r) for r in rings),
                             cases=c.get("cases", "all"), source=str(c.get("source", "")),
                             note=str(c.get("note", ""))))
    ids = [c.id for c in out]
    if len(set(ids)) != len(ids):
        raise ExperimentError(f"experiment.acceptance: duplicate ids {ids}")
    return out


def _metric_array(m: Mapping, name: str):
    """A metric by name: a key of the metrics dict, a dotted path into it, or a world_summary name."""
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
    except KeyError:                       # not an engine metrics dict (e.g. a quasi-static survey)
        ws = {}
    if name in ws:
        return ws[name]
    raise ExperimentError(f"unknown metric {name!r}")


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
        return v != ref


def _case_selected(c: Criterion, label: str) -> bool:
    """``cases``: 'all' (default), or labels: an exact case label, or a prefix ending in '/' or '*'
    (e.g. 'pi_lock_c/' or 'quasi_static/corner/*')."""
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


def evaluate_criteria(criteria: Sequence[Criterion], cases: Mapping[str, Mapping]) -> list[dict]:
    """Evaluate every criterion on every selected case (metrics dicts, with derived metrics merged in). A criterion
    passes when it holds in every world of every selected case; NaN never holds (e.g. a time to lock of a ring that
    ends unlocked). Returns one dict per criterion: id, metric, op, value, pass, worst (the value furthest on the
    wrong side, or the extreme), per_case {label: {values, pass}}."""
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


# ================================================================================================ summaries
def world_summary(m: Mapping) -> dict[str, np.ndarray]:
    """World-level (B,) values of the 07 4.8 primary metrics and the reported ones, from one summarize() dict.

    oma_penalty_db_worst / _mean (dB, worst lane / mean over rings of the OMA penalty against the oracle at the same
    instant); excursion_count (sum over rings); excursion_max_s (longest excursion of any ring); time_unlocked_s
    (sum over rings); wrong_line_rings (rings on a foreign line at the end) and wrong_line_events (sum);
    time_to_lock_s (the last ring's; inf when any ring ends unlocked); unlocked_rings; max_abs_lock_error_pm and
    rms_lock_error_pm (worst ring); mean_reloma_db and oracle_reloma_db (bank means, dB; absolute relOMA = OMA/P_in,
    07 D9); fsr_hop_events (sum: re-locks on another order) and order_changes (sum: changes of the order nearest
    the declared line, lock-independent); ber_mean_worst; heater_sat_s / heater_low_rail_s (worst ring, s);
    heater_range_used_codes (largest ring range). From the warm start, when the run had one:
    warm_start_no_code_rings (rings that started at code_min), warm_start_order_hopped_rings (rings locked one order
    bluer than the heater-up order) and warm_start_supply_limited (1 when the world's lock powers exceed the array
    heater supply limit at the start, so the bank cannot hold every lock)."""
    def a(k):
        return np.asarray(m[k])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        pen = a("oma_penalty_db").astype(float)
        out = {
            "oma_penalty_db_worst": np.nanmax(np.where(np.isnan(pen), -np.inf, pen), axis=1),
            "oma_penalty_db_mean": np.nanmean(pen, axis=1),
            "excursion_count": a("excursion_count").sum(axis=1).astype(float),
            "excursion_max_s": a("excursion_max_s").max(axis=1).astype(float),
            "time_unlocked_s": a("time_unlocked_s").sum(axis=1).astype(float),
            "wrong_line_rings": a("wrong_line_final").sum(axis=1).astype(float),
            "wrong_line_events": a("wrong_line_events").sum(axis=1).astype(float),
            "unlocked_rings": (~a("locked_final").astype(bool)).sum(axis=1).astype(float),
            "max_abs_lock_error_pm": a("max_abs_lock_error_pm").max(axis=1).astype(float),
            "rms_lock_error_pm": a("rms_lock_error_pm").max(axis=1).astype(float),
            "mean_reloma_db": np.nanmean(a("mean_reloma_db").astype(float), axis=1),
            "oracle_reloma_db": np.nanmean(a("oracle_reloma_db").astype(float), axis=1),
            "fsr_hop_events": a("fsr_hop_events").sum(axis=1).astype(float),
            "ber_mean_worst": np.nanmax(np.where(np.isnan(a("ber_mean").astype(float)), -np.inf,
                                                 a("ber_mean").astype(float)), axis=1),
            "heater_sat_s": a("heater_sat_s").max(axis=1).astype(float),
            "heater_low_rail_s": a("heater_low_rail_s").max(axis=1).astype(float),
            "heater_range_used_codes": a("heater_range_used_codes").max(axis=1).astype(float),
        }
        ttl = a("time_to_lock_s").astype(float)
        out["time_to_lock_s"] = np.where(np.any(np.isnan(ttl), axis=1), np.inf, np.max(np.nan_to_num(ttl), axis=1))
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
                warnings.simplefilter("ignore", category=RuntimeWarning)        # a world with no reference: NaN
                out[k] = np.nanmin(x, axis=1) if k.endswith("_min") else np.nanmax(x, axis=1)
    return out


def _quantiles(x: np.ndarray, qs=(0.05, 0.25, 0.5, 0.75, 0.95)) -> dict:
    x = np.asarray(x, float)
    fin = x[~np.isnan(x)]
    d = {"n": int(x.size), "nan": int(np.isnan(x).sum())}
    if fin.size:
        for q in qs:                       # sample quantiles (no interpolation: +inf values stay +inf)
            d[f"p{int(round(q * 100))}"] = float(np.quantile(fin, q, method="inverted_cdf"))
        d["min"] = float(fin.min())
        d["max"] = float(fin.max())
        d["mean"] = float(fin[np.isfinite(fin)].mean()) if np.any(np.isfinite(fin)) else float("nan")
    return d


def rank_stability(values: Mapping[str, np.ndarray], nominal: Mapping[str, float]) -> dict:
    """Kendall-tau stability of a ranking of controllers across worlds (07 4.8).

    ``values``: {controller: (W,) metric per world (lower is better)}; ``nominal``: {controller: value on the
    nominal world}. For every world w, tau_b(w) = Kendall's tau-b between the world's values and the nominal values
    (scipy.stats.kendalltau; NaN counts as worst, ties allowed). Returns {tau_mean, tau_min, tau_median,
    frac_same_order (tau == 1), frac_defined, n_worlds, nominal_order, median_order, tau_median_order (tau between
    the order of the per-controller medians and the nominal order)}. With fewer than two controllers or a nominal
    with all ties, tau is undefined (NaN)."""
    from scipy.stats import kendalltau
    names = list(values)
    if len(names) < 2:
        return {"n_worlds": 0, "note": "fewer than two controllers"}
    V = np.stack([np.asarray(values[n], float) for n in names])            # (C, W)
    V = np.where(np.isnan(V), np.inf, V)
    nom = np.array([nominal.get(n, np.nan) for n in names], float)
    nom = np.where(np.isnan(nom), np.inf, nom)
    taus = []
    for w in range(V.shape[1]):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t = kendalltau(_finite_rank(V[:, w]), _finite_rank(nom)).statistic
        taus.append(t)
    taus = np.asarray(taus, float)
    med = np.median(np.where(np.isinf(V), 1e300, V), axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tm = kendalltau(_finite_rank(med), _finite_rank(nom)).statistic
    d = np.isfinite(taus)
    return {"n_worlds": int(V.shape[1]), "frac_defined": float(d.mean()) if taus.size else float("nan"),
            "tau_mean": float(np.mean(taus[d])) if d.any() else float("nan"),
            "tau_median": float(np.median(taus[d])) if d.any() else float("nan"),
            "tau_min": float(np.min(taus[d])) if d.any() else float("nan"),
            "frac_same_order": float(np.mean(taus[d] == 1.0)) if d.any() else float("nan"),
            "nominal_order": [names[i] for i in np.argsort(nom, kind="stable")],
            "median_order": [names[i] for i in np.argsort(med, kind="stable")],
            "tau_median_order": float(tm)}


def _finite_rank(x: np.ndarray) -> np.ndarray:
    """Ranks with +inf (worst) kept as the largest, so kendalltau sees ties among infinities as ties."""
    from scipy.stats import rankdata
    return rankdata(np.where(np.isinf(x), np.finfo(float).max, x), method="average")
