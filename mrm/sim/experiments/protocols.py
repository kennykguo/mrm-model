# Run each kind of experiment and turn case results into a report.
from __future__ import annotations

import json
import math
import time
import warnings
from typing import Mapping, Sequence

import numpy as np

from mrm.sim.experiments.case_plan import (
    Case,
    CaseResult,
    _case_config,
    _execute,
    _make_controller,
    _plan,
    _scenario,
    _uncertainty_variation,
)
from mrm.sim.experiments.compression import validation_compressed_case
from mrm.sim.experiments.configuration import (
    Experiment,
    _corners,
)
from mrm.sim.experiments.population import packing_world_quantiles, validation_rank_stability, packing_world_scores
from mrm.sim.experiments.scoring import assembly_criteria, validation_experiment_criteria
from mrm.sim.experiments.settings import (
    Q1_CAVEAT,
    RANK_METRICS,
    ExperimentError,
)


# the kinds
# a number for the report - nd decimals (trailing zeros dropped), or nd significant digits when very small or large - '-' for None.
def _fmt(x, nd=3) -> str:
    if x is None:
        return "-"
    if isinstance(x, (list, tuple)):
        return "[" + ", ".join(_fmt(v, nd) for v in x) + "]"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if math.isnan(v):
        return "nan"
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5):
        return f"{v:.{nd}g}"
    return f"{v:.{nd}f}".rstrip("0").rstrip(".") if "." in f"{v:.{nd}f}" else f"{v:.{nd}f}"


# world_summary metrics in the report tables
_METRIC_LABELS = {
    "oma_penalty_db_worst": "Largest optical modulation penalty across rings (dB)",
    "oma_penalty_db_mean": "Mean optical modulation penalty across rings (dB)",
    "excursion_count": "Lock excursions across all rings",
    "excursion_max_s": "Longest lock excursion (s)",
    "time_unlocked_s": "Time unlocked after first lock, summed across rings (ring-seconds)",
    "wrong_line_rings": "Rings on a foreign line at the end",
    "time_to_lock_s": "Time from scoring start until all rings held their final lock (s)",
    "unlocked_rings": "Rings unlocked at the end",
    "max_abs_lock_error_pm": "Largest absolute lock error (pm)",
    "mean_reloma_db": "Mean relative optical modulation amplitude (dB)",
    "oracle_reloma_db": "Mean achievable relative optical modulation amplitude (dB)",
    "fsr_hop_events": "Resonance order hops across all rings",
    "ber_mean_worst": "Highest mean bit error rate across rings",
    "warm_start_no_code_rings": "Rings without a feasible starting heater code",
    "warm_start_order_hopped_rings": "Rings moved to another order at startup",
    "warm_start_supply_limited": "Warm start exceeded heater supply (1 = yes)",
}


_REPORT_METRICS = tuple(_METRIC_LABELS)


# the first report lines - Q1_CAVEAT (controller reports only), the experiment, its hashes and files.
def _report_header(exp: Experiment, controller_report: bool) -> list[str]:
    lines = [Q1_CAVEAT] if controller_report else []
    lines += [f"experiment {exp.name} (kind {exp.kind}), config {exp.cfg.helper_device_fingerprint()[:12]}, experiment hash "
              f"{exp.hash[:12]}", f"files: {', '.join(exp.cfg.files)}"]
    return lines


# Refuse a time-compressed scenario for a kind with many cases (each case would need its own certificate).
def _refuse_compression(exp: Experiment, kind: str) -> None:
    sc = _scenario(exp.cfg)
    if float(sc.time_compression) != 1.0:
        raise ExperimentError(f"a time-compressed scenario needs a convergence certificate per plant and "
                              f"controller; kind {kind} would need one for every case: use kind run or "
                              f"acceptance (main case only)")


# evaluate experiment.acceptance on the case results (every kind) - appends the table to the report.
def _criteria_step(exp: Experiment, results: Sequence[CaseResult], lines: list[str], summary: dict,
                   title: str = "") -> tuple[bool | None, str]:
    crit = assembly_criteria(exp.option("acceptance")) if exp.option("acceptance") else []
    if not crit:
        return None, "ok"
    ev = validation_experiment_criteria(crit, {r.label: r.metrics for r in results if r.group != "convergence"})
    summary["criteria"] = ev
    passed = all(e["pass"] for e in ev)
    lines.append("")
    lines += _criteria_lines(ev, title)
    return passed, ("ok" if passed else "failed")


# Kind run - the compression gate, the main case, its world table and the criteria.
# every `_kind_*` function returns (summary, case results, report lines, passed, status, extra).
def _kind_run(exp: Experiment, log) -> tuple[dict, list[CaseResult], list[str], bool | None, str, dict]:
    (main,) = _plan(exp)
    lines = _report_header(exp, main.controller is not None)
    ok, results, extra, glines = validation_compressed_case(exp, main, log)
    lines += glines
    if not ok:
        summary = {"status": "refused", "reason": glines[-1], "convergence": extra.get("convergence")}
        return summary, results, lines, None, "refused", extra
    r = _execute(exp, main, log)
    results.append(r)
    ws = packing_world_scores(r.metrics)
    summary = {"status": "ok", "world_summary": {k: v.tolist() for k, v in ws.items()},
               "start": main.start, "batch": main.batch, "duration_s": main.duration_s}
    lines.append(f"start {main.start}; B = {main.batch}; {main.duration_s:g} s simulated; wall {r.wall_s:.1f} s")
    lines += helper_format_world_table({"main": ws})
    passed, status = _criteria_step(exp, [r], lines, summary)
    summary["status"] = status
    return summary, results, lines, passed, status, extra


# validate every case's Config, scenario and controller before running the first case.
# fail early on invalid sweep values, corners or controller entries.
# keep resolved Configs in the cache.
def _prebuild(exp: Experiment, cases: Sequence[Case]) -> None:
    seen = set()
    for c in cases:
        cfg, entry, _, _ = _case_config(exp, c)
        key = (id(cfg), json.dumps(entry, sort_keys=True, default=str))
        if key in seen:
            continue
        seen.add(key)
        if c.scenario is None:
            _scenario(cfg)
        _make_controller(entry)


# compare up to three experiment cases side by side so a long sweep stays readable in a terminal.
def helper_format_world_table(
    rows: Mapping[str, Mapping[str, np.ndarray]],  # rows = cases (1) - world summaries keyed by experiment case and metric - type nested mapping of case labels to per-world arrays
    metrics: Sequence[str] = _REPORT_METRICS,  # metrics = keys (1) - measurements in the requested display order - type sequence of strings
) -> list[str]:  # return = lines (1) - report tables with one measurement per row - type list of strings
    labels = list(rows)
    output = []
    # repeat the metric column for each group so terminal readers can follow a sweep without horizontal scrolling.
    for first in range(0, len(labels), 3):
        # take only the cases that fit across this table.
        group = labels[first:first + 3]
        output.extend(["", "| Measurement | " + " | ".join(group) + " |", "|---" * (len(group) + 1) + "|"])
        # keep the report's metric order, including the units in each label.
        for key in metrics:
            cells = [_METRIC_LABELS.get(key, key)]
            # a single world has one value, while a batch also exposes its spread.
            for label in group:
                values = np.asarray(rows[label].get(key, []), dtype=float).ravel()
                # a one-world result is already the complete measurement.
                if values.size == 1:
                    cells.append(_fmt(values[0]))
                # a missing measurement remains visible when comparing cases.
                elif values.size == 0:
                    cells.append("—")
                # report both extrema because the unfavorable direction depends on the measurement.
                else:  # summarize all worlds in the case
                    # the median is the middle world value and the endpoints are the observed range.
                    cells.append(f"{_fmt(np.median(values))} median ({_fmt(values.min())} to {_fmt(values.max())})")
            # keep a complete measurement and its case values together on one line.
            output.append("| " + " | ".join(cells) + " |")
    return output


# Kind sweep - one case per grid point - one world-table row per point.
def _kind_sweep(exp, log):
    _refuse_compression(exp, "sweep")
    cases = _plan(exp)
    _prebuild(exp, cases)
    results = []
    rows = {}
    pts = []
    for c in cases:
        r = _execute(exp, c, log)
        results.append(r)
        rows[f"{c.label} {json.dumps(c.meta['assignment'], default=str)}"] = packing_world_scores(r.metrics)
        pts.append({"label": c.label, "assignment": c.meta["assignment"],
                    "world_summary": {k: v.tolist() for k, v in packing_world_scores(r.metrics).items()}})
    lines = _report_header(exp, any(c.controller is not None for c in cases)) + helper_format_world_table(rows)
    summary = {"points": pts}
    passed, status = _criteria_step(exp, results, lines, summary, "every point")
    return summary, results, lines, passed, status, {}


# Kind mc - the worlds in chunks - quantiles of every world metric.
def _kind_mc(exp, log):
    _refuse_compression(exp, "mc")
    cases = _plan(exp)
    _prebuild(exp, cases)
    results = [_execute(exp, c, log) for c in cases]
    ws = {}
    for r in results:
        for k, v in packing_world_scores(r.metrics).items():
            ws.setdefault(k, []).append(v)
    ws = {k: np.concatenate(v) for k, v in ws.items()}
    q = {k: packing_world_quantiles(v) for k, v in ws.items()}
    lines = _report_header(exp, any(c.controller is not None for c in cases))
    lines.append(f"{len(ws['excursion_count'])} worlds ({cases[0].uncertainty}, variation {cases[0].variation})")
    lines.append("Each column summarizes the simulated devices. The median is p50. Missing values have their own count.")
    lines.append("| metric | p5 | p25 | p50 | p75 | p95 | maximum | missing |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for k in [k for k in _REPORT_METRICS if k in q]:
        d = q.get(k, {})
        lines.append(f"| {_METRIC_LABELS[k]} | " + " | ".join(_fmt(d.get(x)) for x in ("p5", "p25", "p50", "p75", "p95", "max"))
                     + f" | {d.get('nan', 0)} |")
    summary = {"quantiles": q, "world_summary": {k: v.tolist() for k, v in ws.items()}}
    passed, status = _criteria_step(exp, results, lines, summary, "every world")
    return summary, results, lines, passed, status, {}


# Kinds compare, robust and acceptance - per controller the nominal (or main) case, the corners and the worlds - the worst corner, quantiles, the ranking stability (compare) and the criteria.
def _compare_like(exp, log, kind):
    cases = _plan(exp)
    _prebuild(exp, cases)
    results = []
    extra: dict = {}
    pre_lines: list[str] = []
    if float(_scenario(exp.cfg).time_compression) != 1.0:
        if kind != "acceptance" or len(cases) != 1:
            _refuse_compression(exp, kind if kind != "acceptance" else "acceptance with corners or worlds")
        ok, conv, extra, pre_lines = validation_compressed_case(exp, cases[0], log)
        results.extend(conv)
        if not ok:
            lines = _report_header(exp, any(c.controller is not None for c in cases)) + pre_lines
            return ({"status": "refused", "reason": pre_lines[-1], "convergence": extra.get("convergence")},
                    results, lines, None, "refused", extra)
    by_group: dict[str, dict] = {}
    for c in cases:
        r = _execute(exp, c, log)
        results.append(r)
        g = by_group.setdefault(c.group, {"nominal": None, "corners": {}, "worlds": None, "main": None})
        ws = packing_world_scores(r.metrics)
        s = c.meta.get("set")
        if s == "nominal":
            g["nominal"] = ws
        elif s == "corner":
            g["corners"][c.meta["corner"]] = ws
        elif s == "worlds":
            g["worlds"] = ws
        elif s == "main":
            g["main"] = ws
    lines = _report_header(exp, any(c.controller is not None for c in cases)) + pre_lines
    rank_keys = tuple(exp.option("rank_metrics") or RANK_METRICS)
    summary: dict = {"controllers": {}, "rank_metrics": list(rank_keys)}
    for lab, g in by_group.items():
        d: dict = {}
        if g["nominal"] is not None:
            d["nominal"] = {k: float(v[0]) for k, v in g["nominal"].items()}
        if g["main"] is not None:
            d["main"] = {k: v.tolist() for k, v in g["main"].items()}
        if g["corners"]:
            d["corners"] = {cn: {k: float(v[0]) for k, v in ws.items()} for cn, ws in g["corners"].items()}
            worst = {}
            for k in [k for k in _REPORT_METRICS if all(k in ws for ws in g["corners"].values())]:
                lower_better = k not in ("mean_reloma_db", "oracle_reloma_db")
                vals = {cn: float(ws[k][0]) for cn, ws in g["corners"].items()}
                key = (lambda cn: (-np.inf if np.isnan(vals[cn]) else vals[cn])) if lower_better else (
                    lambda cn: (-np.inf if np.isnan(vals[cn]) else -vals[cn]))
                cn = max(vals, key=key)
                worst[k] = {"corner": cn, "value": vals[cn]}
            d["worst_corner"] = worst
            d["worst_corner_overall"] = _worst_corner_overall(g["corners"])
        if g["worlds"] is not None:
            d["quantiles"] = {k: packing_world_quantiles(v) for k, v in g["worlds"].items()}
        summary["controllers"][lab] = d
    # ranking stability
    if kind == "compare" and len(by_group) >= 2:
        summary["rank_stability"] = {}
        for k in rank_keys:
            vals, nom = {}, {}
            for lab, g in by_group.items():
                parts = []
                if g["worlds"] is not None:
                    parts.append(np.asarray(g["worlds"][k], float))
                for cn in sorted(g["corners"]):
                    parts.append(np.asarray(g["corners"][cn][k], float))
                vals[lab] = np.concatenate(parts) if parts else np.zeros(0)
                nom[lab] = float(g["nominal"][k][0]) if g["nominal"] is not None else np.nan
            if all(v.size for v in vals.values()):
                summary["rank_stability"][k] = validation_rank_stability(vals, nom)
    # report
    for lab, d in summary["controllers"].items():
        lines.append("")
        lines.append(f"## {lab}")
        if "nominal" in d:
            lines.append("nominal world: " + ", ".join(f"{k} {_fmt(d['nominal'][k])}" for k in _REPORT_METRICS
                                                       if k in d["nominal"]))
        if "worst_corner_overall" in d:
            w = d["worst_corner_overall"]
            lines.append(f"worst named corner: {w['corner']} ({w['why']})")
            lines.append("worst corner per metric: " + ", ".join(
                f"{k} {_fmt(v['value'])} ({v['corner']})" for k, v in d["worst_corner"].items()
                if k in RANK_METRICS))
        if "quantiles" in d:
            q = d["quantiles"]
            n = q["excursion_count"]["n"]
            lines.append(f"{n} worlds: median [p5, p95] (max)")
            for k in [k for k in _REPORT_METRICS if k in q]:
                qq = q.get(k, {})
                lines.append(f"  {k}: {_fmt(qq.get('p50'))} [{_fmt(qq.get('p5'))}, {_fmt(qq.get('p95'))}] "
                             f"(max {_fmt(qq.get('max'))}, nan {qq.get('nan', 0)})")
        if "main" in d:
            lines.append("main case (median over its worlds): " + ", ".join(
                f"{k} {_fmt(np.median(d['main'][k]))}" for k in _REPORT_METRICS if k in d["main"]))
    if summary.get("rank_stability"):
        lines.append("")
        lines.append("## Ranking stability (Kendall tau-b of each world's ranking against the nominal ranking)")
        lines.append("| metric | nominal order (best first) | tau mean | tau min | same order | defined |")
        lines.append("|---|---|---|---|---|---|")
        for k, rs in summary["rank_stability"].items():
            lines.append(f"| {k} | {' < '.join(rs['nominal_order'])} | {_fmt(rs['tau_mean'])} | "
                         f"{_fmt(rs['tau_min'])} | {_fmt(rs['frac_same_order'])} | {_fmt(rs['frac_defined'])} |")
    passed, status = _criteria_step(exp, results, lines, summary,
                                    "over the whole set: a claim holds only if it holds in every world"
                                    if kind != "acceptance" else "")
    if "convergence" in extra:
        summary["convergence"] = {k: extra["convergence"].get(k) for k in ("passed", "max_validated_factor",
                                                                             "factors", "from")
                                  if k in extra["convergence"]}
    return summary, results, lines, passed, status, extra


# the worst named corner - most rings on a foreign line, then most rings unlocked at the end, then the largest worst-lane OMA penalty, then the most excursions.
def _worst_corner_overall(corners: Mapping[str, Mapping[str, np.ndarray]]) -> dict:
    def key(cn):
        ws = corners[cn]
        pen = float(ws["oma_penalty_db_worst"][0])
        return (float(ws["wrong_line_rings"][0]), float(ws["unlocked_rings"][0]),
                -np.inf if math.isnan(pen) else pen, float(ws["excursion_count"][0]))
    cn = max(corners, key=key)
    k = key(cn)
    return {"corner": cn, "why": f"wrong-line rings {_fmt(k[0])}, unlocked rings {_fmt(k[1])}, worst-lane OMA "
                                 f"penalty {_fmt(k[2])} dB, excursions {_fmt(k[3])}"}


# the criteria table of the report.
def _criteria_lines(ev: Sequence[dict], title: str) -> list[str]:
    out = ["## Criteria" + (f" ({title})" if title else ""),
           "| id | metric | op | value | worst | pass | source |", "|---|---|---|---|---|---|---|"]
    for e in ev:
        rings = "" if e["rings"] is None else f" rings {e['rings']}"
        out.append(f"| {e['id']} | {e['metric']} ({e['reduce']}{rings}) | {e['op']} | {_fmt(e['value'])} | "
                   f"{_fmt(e['worst'])} | {'PASS' if e['pass'] else 'FAIL'} | {e['source']} |")
    return out


# solve one locked steady-state survey and return its CaseResult, summary and arrays.
# amb contains ambient temperatures in degC.
# bv contains bias voltages in V.
# u and v select uncertainty and variation.
# Ring arrays have axes (ambient, bias, world, ring).
# the bank relOMA mean averages linear powers over rings, then converts to dB.
# BND-4 checks relOMA variation over ambient at a fixed bias.
def _locked_steady_state_case(exp: Experiment, cfg, amb, bv, u, v, label: str, log
                              ) -> tuple[CaseResult, dict, dict]:
    from mrm.sim import runner
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        survey = runner.solve_locked_steady_state(cfg, ambient_c=amb, bias_v=bv, batch=exp.batch, seeds=exp.seeds,
                                                  p_in_w=exp.option("p_in_w"), uncertainty=u, variation=v)
    wall = time.perf_counter() - t0
    log(f"  {label}: {amb.size} ambient x {bv.size} bias x B = {exp.batch}, {wall:.1f} s wall")
    arrays = {k: np.asarray(getattr(survey, k)) for k in ("ambient_c", "bias_v", "detuning_target_m", "reloma_db",
                                                          "reloma_unrestricted_db", "t_ring_k", "p_abs_w",
                                                          "p_heater_w", "heater_code", "code_ok", "fsr_hop_risk",
                                                          "wrong_line_risk", "code_range_coverage",
                                                          "bnd4_reloma_variation_db", "supply_scale",
                                                          "supply_limited")}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        bank = 10 * np.log10(np.nanmean(10 ** (arrays["reloma_db"] / 10), axis=3))          # (A, V, B)
    arrays["oracle_reloma_bank_db"] = bank
    fin = np.isfinite(arrays["heater_code"])
    summary = {
        "code_range_coverage": arrays["code_range_coverage"].tolist(),
        "points_without_code": int((~arrays["code_ok"]).sum()),
        "fsr_hop_risk_points": int(arrays["fsr_hop_risk"].sum()),
        "supply_limited_points": int(arrays["supply_limited"].sum()),
        "supply_scale_min": float(arrays["supply_scale"].min()) if arrays["supply_scale"].size else 1.0,
        "wrong_line_risk_max": int(arrays["wrong_line_risk"].max()) if arrays["wrong_line_risk"].size else 0,
        "wrong_line_risk_mean": float(arrays["wrong_line_risk"].mean()) if arrays["wrong_line_risk"].size else 0.0,
        "bnd4_reloma_variation_db": arrays["bnd4_reloma_variation_db"].tolist(),
        "bnd4_max_db": float(np.nanmax(arrays["bnd4_reloma_variation_db"])),
        "oracle_reloma_bank_db": bank.tolist(),
        "heater_code_min": float(np.nanmin(arrays["heater_code"])) if fin.any() else float("nan"),
        "heater_code_max": float(np.nanmax(arrays["heater_code"])) if fin.any() else float("nan"),
        "notes": list(survey.notes), "wall_s": wall,
        "warnings": sorted({f"{w.category.__name__}: {w.message}" for w in wl}),
    }
    metrics = {"world": {"code_range_coverage": arrays["code_range_coverage"],
                         "bnd4_max_db": np.nanmax(arrays["bnd4_reloma_variation_db"], axis=0)},
               "bnd4_reloma_variation_db": arrays["bnd4_reloma_variation_db"],
               "code_range_coverage": arrays["code_range_coverage"],
               "fsr_hop_risk_points": arrays["fsr_hop_risk"].sum(axis=(0, 1)),
               "supply_limited_points": arrays["supply_limited"].sum(axis=(0, 1)),
               "wrong_line_risk_max": arrays["wrong_line_risk"].max(axis=(0, 1)),
               "no_code_points": (~arrays["code_ok"]).sum(axis=(0, 1))}
    res = CaseResult(label=label, metrics=metrics, trace=None, truth_final={},
                     manifest_inputs={"locked_steady_state": True, "uncertainty": u, "variation": v, "batch": exp.batch,
                                      "seeds": exp.seeds, "p_in_w": exp.option("p_in_w"),
                                      "config_hash": cfg.helper_device_fingerprint(), "case_config_hash": cfg.helper_device_fingerprint()},
                     wall_s=wall, warnings=summary["warnings"], group="locked_steady_state")
    return res, summary, arrays


# survey the main config and each requested corner at locked steady state.
# default to ambient 0..105 degC in 5 K steps and bias 1.0..3.75 V in 0.25 V steps.
# Report code coverage, FSR-hop risk, wrong-line risk and the oracle relOMA map.
# BND-4 asks for less than 1 dB variation over ambient.
def _kind_locked_steady_state(exp, log):
    g = exp.grid
    amb = np.asarray(g.get("ambient_c", np.arange(0.0, 105.0 + 1e-9, 5.0)), float)
    bv = np.asarray(g.get("bias_v", np.arange(1.0, 3.75 + 1e-9, 0.25)), float)
    extra_keys = set(g) - {"ambient_c", "bias_v"}
    if extra_keys:
        raise ExperimentError(f"locked_steady_state grid takes ambient_c and bias_v only, got {sorted(extra_keys)}")
    u, v = _uncertainty_variation(exp, default_unc="nominal", default_var="off")
    cases = [("locked_steady_state", {})] + [(f"locked_steady_state/corner/{cn}", calts)
                                             for cn, calts in _corners(exp, ())]
    results, per, arrays_all = [], {}, {}
    for label, calts in cases:
        cfg = exp.config((), calts) if calts else exp.cfg
        r, sm, ar = _locked_steady_state_case(exp, cfg, amb, bv, u, v, label, log)
        results.append(r)
        per[label] = sm
        arrays_all[label.replace("/", "|")] = ar
    main = per["locked_steady_state"]
    arrays = arrays_all["locked_steady_state"]
    bank = arrays["oracle_reloma_bank_db"]
    summary = {"ambient_c": amb.tolist(), "bias_v": bv.tolist(), "batch": exp.batch, "uncertainty": u,
               "variation": v, **main, "cases": {k: {kk: vv for kk, vv in sm.items() if kk != "oracle_reloma_bank_db"}
                                                 for k, sm in per.items()}}
    lines = _report_header(exp, False)
    lines.append(f"locked steady state (validation bound BND-4): {amb.size} ambient points "
                 f"{_fmt(amb.min())}..{_fmt(amb.max())} degC x {bv.size} bias points {_fmt(bv.min())}..{_fmt(bv.max())}"
                 f" V, B = {exp.batch} ({u}, variation {v})")
    lines.append("| case | code-range coverage | points without a code | FSR-hop risk points | supply-limited points "
                 "(min droop) | wrong-line risk max (mean) | heater codes | BND-4 max (dB) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for lab, sm in per.items():
        lines.append(f"| {lab} | {_fmt(sm['code_range_coverage'])} | {sm['points_without_code']} | "
                     f"{sm['fsr_hop_risk_points']} | {sm['supply_limited_points']} ({_fmt(sm['supply_scale_min'])}) | "
                     f"{sm['wrong_line_risk_max']} ({_fmt(sm['wrong_line_risk_mean'])}) "
                     f"| {_fmt(sm['heater_code_min'])}..{_fmt(sm['heater_code_max'])} | {_fmt(sm['bnd4_max_db'])} |")
    lines.append("code-range coverage: fraction of (ambient, bias) points with every ring reachable within the array "
                 "heater supply limit; points without a code count rings (a supply-limited point counts all of its "
                 "rings); supply-limited: the bank's lock powers exceed the supply, with the smallest "
                 "droop factor; wrong-line risk: foreign lines a heater-up sweep from code_min crosses; BND-4: oracle "
                 "relOMA variation over ambient at a fixed bias (BND-4 asks < 1 dB; only a heater-temperature loss "
                 "mechanism can move it)")
    lines.append("oracle relOMA, bank mean (dB, OMA / P_in), world 0, rows ambient, columns bias:")
    lines.append("| degC | " + " | ".join(_fmt(b) for b in bv) + " |")
    lines.append("|---" * (bv.size + 1) + "|")
    for ia, a in enumerate(amb):
        lines.append(f"| {_fmt(a)} | " + " | ".join(_fmt(bank[ia, iv, 0], 2) for iv in range(bv.size)) + " |")
    passed, status = _criteria_step(exp, results, lines, summary)
    # one layout with or without corners - /locked_steady_state/<case label, '/' -> '|'>/<array>
    extra = {"locked_steady_state": arrays_all}
    return summary, results, lines, passed, status, extra


# experiment.kind -> the function that runs it
_KIND_RUNNERS = {"run": _kind_run, "sweep": _kind_sweep, "mc": _kind_mc,
                 "compare": lambda e, l: _compare_like(e, l, "compare"),
                 "robust": lambda e, l: _compare_like(e, l, "robust"),
                 "acceptance": lambda e, l: _compare_like(e, l, "acceptance"),
                 "locked_steady_state": _kind_locked_steady_state}
