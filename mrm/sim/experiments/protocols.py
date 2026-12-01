# Run each kind of experiment and turn case results into a report.
from __future__ import annotations

import dataclasses
import json
import math
import time
import warnings
from typing import Any, Mapping, Sequence

import numpy as np

from mrm.sim.experiments.case_plan import (
    Case,
    CaseResult,
    _case_config,
    _execute,
    _make_controller,
    _plan,
    _scenario,
    _unc_var,
    _worlds_of,
    load_certificate,
    plant_fingerprint,
)
from mrm.sim.experiments.configuration import (
    Experiment,
    _corners,
)
from mrm.sim.experiments.scoring import (
    _criteria,
    _quantiles,
    evaluate_criteria,
    rank_stability,
    world_summary,
)
from mrm.sim.experiments.settings import (
    Q1_CAVEAT,
    RANK_METRICS,
    ExperimentError,
)


def _convergence(exp: Experiment, main: Case, sc, log, code_fp: str) -> tuple[Any, dict, list[CaseResult]]:
    """The mandatory 07 P0-10 convergence experiment for a compressed scenario: one slow cycle at every factor on
    the same plant, controller, start, worlds and seeds; per world, every factor's CONVERGENCE_METRICS must agree
    with factor 1 (CONVERGENCE_PER_RING ring by ring). ``code_fp``: the code fingerprint the certificate records
    (mrm.sim.manifest.code_fingerprint, taken when the gate started). Returns (certificate or None, report dict,
    case results)."""
    from mrm.scenarios import (
        ConvergenceCertificate,
        assess_convergence,
        convergence_plan,
    )
    from mrm.scenarios.generators import CONVERGENCE_METRICS, CONVERGENCE_PER_RING
    factors = [float(x) for x in exp.option("compression_factors")]
    plan = convergence_plan(sc, factors)
    fp = plant_fingerprint(exp.cfg, main.start, _worlds_of(exp, main))
    results = []
    world = {}
    dt = float(exp.cfg.get("sim.dt_plant_s"))
    for c, (sc_c, dur) in sorted(plan.items()):
        dur = round(float(dur) / dt) * dt                       # one slow cycle, whole ticks
        case = dataclasses.replace(main, label=f"convergence_c{c:g}", scenario=sc_c, duration_s=dur,
                                   record=None, record_default=False, group="convergence", meta={"factor": c})
        r = _execute(exp, case, log)
        results.append(r)
        # (B, N) for the per-ring metrics, else the (B,) world value
        world[c] = {m: np.asarray(r.metrics[m] if m in CONVERGENCE_PER_RING else r.metrics["world"][m], float)
                    for m in CONVERGENCE_METRICS}
    B = main.batch
    reports = []
    max_ok = math.inf
    for b in range(B):
        rep = assess_convergence(sc, {c: {m: (world[c][m][b] if world[c][m].ndim > 1 else float(world[c][m][b]))
                                          for m in CONVERGENCE_METRICS} for c in world},
                                 plant_fingerprint=fp, code_fingerprint=code_fp)
        reports.append({"world": b, "passed": rep.passed, "failures": list(rep.failures),
                        "details": {str(k): v for k, v in rep.details.items()},
                        "max_validated_factor": rep.certificate.max_validated_factor if rep.certificate else 1.0})
        max_ok = min(max_ok, rep.certificate.max_validated_factor if rep.certificate else 1.0)
    cert = None
    if max_ok > 1.0:
        from mrm.scenarios.generators import DEFAULT_CONVERGENCE_TOLERANCES
        cert = ConvergenceCertificate(
            scenario_fingerprint=sc.fingerprint(include_compression=False), plant_fingerprint=fp,
            factors=tuple(sorted(world)), max_validated_factor=float(max_ok),
            metrics={str(c): {m: world[c][m].tolist() for m in CONVERGENCE_METRICS} for c in world},
            tolerances=dict(DEFAULT_CONVERGENCE_TOLERANCES), code_fingerprint=code_fp)
    rep = {"factors": sorted(world), "plant_fingerprint": fp, "code_fingerprint": code_fp,
           "scenario_fingerprint": sc.fingerprint(include_compression=False),
           "passed": all(r["passed"] for r in reports), "max_validated_factor": float(max_ok),
           "worlds": reports, "certificate": cert.to_dict() if cert else None,
           "cycle_s": sc.slow_cycle_s,
           "note": ("07 P0-10: one slow cycle at each factor; per world, max detuning (ring by ring: 0.2 pm or 5 %, "
                    "at most 0.5 pm), "
                    "wrong-line events, FSR-hop events and order changes, heater range used and integrated errors "
                    "must agree with factor 1 (mrm.scenarios.DEFAULT_CONVERGENCE_TOLERANCES, design choices). "
                    "Integrated errors are compared raw (not scaled by the compression). The certificate covers this "
                    "plant fingerprint and this code fingerprint (mrm.sim.manifest.code_fingerprint).")}
    return cert, rep, results


# ================================================================================================ kinds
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


_REPORT_METRICS = ("oma_penalty_db_worst", "oma_penalty_db_mean", "excursion_count", "excursion_max_s",
                   "time_unlocked_s", "wrong_line_rings", "time_to_lock_s", "unlocked_rings", "max_abs_lock_error_pm",
                   "mean_reloma_db", "oracle_reloma_db", "fsr_hop_events", "ber_mean_worst",
                   "warm_start_no_code_rings", "warm_start_order_hopped_rings", "warm_start_supply_limited")


def _header(exp: Experiment, controller_report: bool) -> list[str]:
    lines = [Q1_CAVEAT] if controller_report else []
    lines += [f"experiment {exp.name} (kind {exp.kind}), config {exp.cfg.hash()[:12]}, experiment hash "
              f"{exp.hash[:12]}", f"files: {', '.join(exp.cfg.files)}"]
    return lines


def _compression_gate(exp: Experiment, main: Case, log) -> tuple[bool, list[CaseResult], dict, list[str]]:
    """07 P0-10 gate for a time-compressed scenario: a certificate from experiment.convergence_certificate, or the
    convergence experiment run here on the main case's plant, controller, start, worlds and seeds. The certificate
    must cover the plant fingerprint and the code fingerprint (mrm.sim.manifest.code_fingerprint) of this run. A
    rerun takes a reused certificate from the recorded run's convergence.json (``exp.source['certificate']``), not
    from the recorded path. Returns (allowed, convergence case results, extra {'convergence': report}, report
    lines). An uncompressed scenario passes."""
    from mrm.scenarios import (
        CompressionError,
        ConvergenceCertificate,
        require_compression_validated,
    )
    from mrm.sim import manifest as mf
    sc = main.scenario if main.scenario is not None else _scenario(exp.config(tuple(main.overrides), main.alts))
    if float(sc.time_compression) == 1.0:
        return True, [], {}, []
    fp = plant_fingerprint(exp.cfg, main.start, _worlds_of(exp, main))
    code_fp = mf.code_fingerprint()
    cpath = exp.option("convergence_certificate")
    results: list[CaseResult] = []
    extra: dict = {}
    if cpath:
        copy_d = exp.source.get("certificate")
        cert = ConvergenceCertificate.from_dict(copy_d) if copy_d else load_certificate(cpath)
        extra["convergence"] = {"certificate": cert.to_dict(), "from": str(cpath)}
    else:
        log(f"time compression {sc.time_compression:g}: running the 07 P0-10 convergence experiment "
            f"(one {sc.slow_cycle_s} s cycle at {exp.option('compression_factors')})")
        cert, rep, results = _convergence(exp, main, sc, log, code_fp)
        extra["convergence"] = rep
    try:
        require_compression_validated(sc, cert, plant_fingerprint=fp, code_fingerprint=code_fp)
    except CompressionError as e:
        return False, results, extra, [f"REFUSED: {e}"]
    return True, results, extra, [f"time compression {sc.time_compression:g}: validated up to "
                                  f"{cert.max_validated_factor:g} (07 P0-10 convergence certificate)"]


def _refuse_compression(exp: Experiment, kind: str) -> None:
    sc = _scenario(exp.cfg)
    if float(sc.time_compression) != 1.0:
        raise ExperimentError(f"a time-compressed scenario needs a convergence certificate per plant and "
                              f"controller (07 P0-10); kind {kind} would need one for every case: use kind run or "
                              f"acceptance (main case only)")


def _criteria_step(exp: Experiment, results: Sequence[CaseResult], lines: list[str], summary: dict,
                   title: str = "") -> tuple[bool | None, str]:
    """Evaluate experiment.acceptance on the case results (every kind); appends the table to the report."""
    crit = _criteria(exp.option("acceptance")) if exp.option("acceptance") else []
    if not crit:
        return None, "ok"
    ev = evaluate_criteria(crit, {r.label: r.metrics for r in results if r.group != "convergence"})
    summary["criteria"] = ev
    passed = all(e["pass"] for e in ev)
    lines.append("")
    lines += _criteria_lines(ev, title)
    return passed, ("ok" if passed else "failed")


def _kind_run(exp: Experiment, log) -> tuple[dict, list[CaseResult], list[str], bool | None, str, dict]:
    (main,) = _plan(exp)
    lines = _header(exp, main.controller is not None)
    ok, results, extra, glines = _compression_gate(exp, main, log)
    lines += glines
    if not ok:
        summary = {"status": "refused", "reason": glines[-1], "convergence": extra.get("convergence")}
        return summary, results, lines, None, "refused", extra
    r = _execute(exp, main, log)
    results.append(r)
    ws = world_summary(r.metrics)
    summary = {"status": "ok", "world_summary": {k: v.tolist() for k, v in ws.items()},
               "start": main.start, "batch": main.batch, "duration_s": main.duration_s}
    lines.append(f"start {main.start}; B = {main.batch}; {main.duration_s:g} s simulated; wall {r.wall_s:.1f} s")
    lines += _world_table({"main": ws})
    passed, status = _criteria_step(exp, [r], lines, summary)
    summary["status"] = status
    return summary, results, lines, passed, status, extra


def _prebuild(exp: Experiment, cases: Sequence[Case]) -> None:
    """Build every case's Config, scenario and controller before anything runs, so that a bad sweep value, corner or
    controller entry fails at once instead of after the earlier cases ran (the Configs are cached for the run)."""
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


def _world_table(rows: Mapping[str, Mapping[str, np.ndarray]], metrics=_REPORT_METRICS) -> list[str]:
    """Rows: label -> world_summary; one line per label with the median over worlds (and the worst, when B > 1)."""
    out = ["| case | " + " | ".join(metrics) + " |", "|---" * (len(metrics) + 1) + "|"]
    for lab, ws in rows.items():
        cells = []
        for k in metrics:
            v = np.asarray(ws[k] if k in ws else np.nan, float)
            if v.size > 1:
                cells.append(f"{_fmt(np.median(v))} (max {_fmt(np.max(v))})")
            else:
                cells.append(_fmt(v.reshape(-1)[0] if v.size else np.nan))
        out.append(f"| {lab} | " + " | ".join(cells) + " |")
    return out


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
        rows[f"{c.label} {json.dumps(c.meta['assignment'], default=str)}"] = world_summary(r.metrics)
        pts.append({"label": c.label, "assignment": c.meta["assignment"],
                    "world_summary": {k: v.tolist() for k, v in world_summary(r.metrics).items()}})
    lines = _header(exp, any(c.controller is not None for c in cases)) + _world_table(rows)
    summary = {"points": pts}
    passed, status = _criteria_step(exp, results, lines, summary, "every point")
    return summary, results, lines, passed, status, {}


def _kind_mc(exp, log):
    _refuse_compression(exp, "mc")
    cases = _plan(exp)
    _prebuild(exp, cases)
    results = [_execute(exp, c, log) for c in cases]
    ws = {}
    for r in results:
        for k, v in world_summary(r.metrics).items():
            ws.setdefault(k, []).append(v)
    ws = {k: np.concatenate(v) for k, v in ws.items()}
    q = {k: _quantiles(v) for k, v in ws.items()}
    lines = _header(exp, any(c.controller is not None for c in cases))
    lines.append(f"{len(ws['excursion_count'])} worlds ({cases[0].uncertainty}, variation {cases[0].variation})")
    lines.append("| metric | p5 | p25 | p50 | p75 | p95 | max | nan |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for k in [k for k in _REPORT_METRICS if k in q]:
        d = q.get(k, {})
        lines.append(f"| {k} | " + " | ".join(_fmt(d.get(x)) for x in ("p5", "p25", "p50", "p75", "p95", "max"))
                     + f" | {d.get('nan', 0)} |")
    summary = {"quantiles": q, "world_summary": {k: v.tolist() for k, v in ws.items()}}
    passed, status = _criteria_step(exp, results, lines, summary, "every world")
    return summary, results, lines, passed, status, {}


def _compare_like(exp, log, kind):
    cases = _plan(exp)
    _prebuild(exp, cases)
    results = []
    extra: dict = {}
    pre_lines: list[str] = []
    if float(_scenario(exp.cfg).time_compression) != 1.0:
        if kind != "acceptance" or len(cases) != 1:
            _refuse_compression(exp, kind if kind != "acceptance" else "acceptance with corners or worlds")
        ok, conv, extra, pre_lines = _compression_gate(exp, cases[0], log)
        results.extend(conv)
        if not ok:
            lines = _header(exp, any(c.controller is not None for c in cases)) + pre_lines
            return ({"status": "refused", "reason": pre_lines[-1], "convergence": extra.get("convergence")},
                    results, lines, None, "refused", extra)
    by_group: dict[str, dict] = {}
    for c in cases:
        r = _execute(exp, c, log)
        results.append(r)
        g = by_group.setdefault(c.group, {"nominal": None, "corners": {}, "worlds": None, "main": None})
        ws = world_summary(r.metrics)
        s = c.meta.get("set")
        if s == "nominal":
            g["nominal"] = ws
        elif s == "corner":
            g["corners"][c.meta["corner"]] = ws
        elif s == "worlds":
            g["worlds"] = ws
        elif s == "main":
            g["main"] = ws
    lines = _header(exp, any(c.controller is not None for c in cases)) + pre_lines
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
            d["quantiles"] = {k: _quantiles(v) for k, v in g["worlds"].items()}
        summary["controllers"][lab] = d
    # ranking stability (07 4.8)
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
                summary["rank_stability"][k] = rank_stability(vals, nom)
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
                                    "over the whole set; 07 4.8: a claim holds only if it holds in every world"
                                    if kind != "acceptance" else "")
    if "convergence" in extra:
        summary["convergence"] = {k: extra["convergence"].get(k) for k in ("passed", "max_validated_factor",
                                                                             "factors", "from")
                                  if k in extra["convergence"]}
    return summary, results, lines, passed, status, extra


def _worst_corner_overall(corners: Mapping[str, Mapping[str, np.ndarray]]) -> dict:
    """The worst named corner: most rings on a foreign line, then most rings unlocked at the end, then the largest
    worst-lane OMA penalty, then the most excursions."""
    def key(cn):
        ws = corners[cn]
        pen = float(ws["oma_penalty_db_worst"][0])
        return (float(ws["wrong_line_rings"][0]), float(ws["unlocked_rings"][0]),
                -np.inf if math.isnan(pen) else pen, float(ws["excursion_count"][0]))
    cn = max(corners, key=key)
    k = key(cn)
    return {"corner": cn, "why": f"wrong-line rings {_fmt(k[0])}, unlocked rings {_fmt(k[1])}, worst-lane OMA "
                                 f"penalty {_fmt(k[2])} dB, excursions {_fmt(k[3])}"}


def _criteria_lines(ev: Sequence[dict], title: str) -> list[str]:
    out = ["## Criteria" + (f" ({title})" if title else ""),
           "| id | metric | op | value | worst | pass | source |", "|---|---|---|---|---|---|---|"]
    for e in ev:
        rings = "" if e["rings"] is None else f" rings {e['rings']}"
        out.append(f"| {e['id']} | {e['metric']} ({e['reduce']}{rings}) | {e['op']} | {_fmt(e['value'])} | "
                   f"{_fmt(e['worst'])} | {'PASS' if e['pass'] else 'FAIL'} | {e['source']} |")
    return out


def _qs_one(exp: Experiment, cfg, amb, bv, u, v, label: str, log) -> tuple[CaseResult, dict, dict]:
    """One quasi-static survey (runner.quasi_static) -> (CaseResult, summary, arrays)."""
    from mrm.sim import runner
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        qs = runner.quasi_static(cfg, ambient_c=amb, bias_v=bv, batch=exp.batch, seeds=exp.seeds,
                                 p_in_w=exp.option("p_in_w"), uncertainty=u, variation=v)
    wall = time.perf_counter() - t0
    log(f"  {label}: {amb.size} ambient x {bv.size} bias x B = {exp.batch}, {wall:.1f} s wall")
    arrays = {k: np.asarray(getattr(qs, k)) for k in ("ambient_c", "bias_v", "detuning_target_m", "reloma_db",
                                                       "reloma_unrestricted_db", "t_ring_k", "p_abs_w",
                                                       "p_heater_w", "heater_code", "code_ok", "fsr_hop_risk",
                                                       "wrong_line_risk", "code_range_coverage",
                                                       "bnd4_reloma_variation_db", "supply_scale", "supply_limited")}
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
        "notes": list(qs.notes), "wall_s": wall,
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
                     manifest_inputs={"quasi_static": True, "uncertainty": u, "variation": v, "batch": exp.batch,
                                      "seeds": exp.seeds, "p_in_w": exp.option("p_in_w"),
                                      "config_hash": cfg.hash(), "case_config_hash": cfg.hash()},
                     wall_s=wall, warnings=summary["warnings"], group="quasi_static")
    return res, summary, arrays


def _kind_quasi_static(exp, log):
    g = exp.grid
    amb = np.asarray(g.get("ambient_c", np.arange(0.0, 105.0 + 1e-9, 5.0)), float)
    bv = np.asarray(g.get("bias_v", np.arange(1.0, 3.75 + 1e-9, 0.25)), float)
    extra_keys = set(g) - {"ambient_c", "bias_v"}
    if extra_keys:
        raise ExperimentError(f"quasi_static grid takes ambient_c and bias_v only, got {sorted(extra_keys)}")
    u, v = _unc_var(exp, default_unc="nominal", default_var="off")
    cases = [("quasi_static", {})] + [(f"quasi_static/corner/{cn}", calts) for cn, calts in _corners(exp, ())]
    results, per, arrays_all = [], {}, {}
    for label, calts in cases:
        cfg = exp.config((), calts) if calts else exp.cfg
        r, sm, ar = _qs_one(exp, cfg, amb, bv, u, v, label, log)
        results.append(r)
        per[label] = sm
        arrays_all[label.replace("/", "|")] = ar
    main = per["quasi_static"]
    arrays = arrays_all["quasi_static"]
    bank = arrays["oracle_reloma_bank_db"]
    summary = {"ambient_c": amb.tolist(), "bias_v": bv.tolist(), "batch": exp.batch, "uncertainty": u,
               "variation": v, **main, "cases": {k: {kk: vv for kk, vv in sm.items() if kk != "oracle_reloma_bank_db"}
                                                 for k, sm in per.items()}}
    lines = _header(exp, False)
    lines.append(f"quasi-static locked steady state (07 P0-10, BND-4): {amb.size} ambient points "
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
                 "rings); supply-limited: the bank's lock powers exceed the supply (07 P1-12), with the smallest "
                 "droop factor; wrong-line risk: foreign lines a heater-up sweep from code_min crosses; BND-4: oracle "
                 "relOMA variation over ambient at a fixed bias (BND-4 asks < 1 dB; only a heater-temperature loss "
                 "mechanism can move it, 07 4.5)")
    lines.append("oracle relOMA, bank mean (dB, OMA / P_in, 07 D9), world 0, rows ambient, columns bias:")
    lines.append("| degC | " + " | ".join(_fmt(b) for b in bv) + " |")
    lines.append("|---" * (bv.size + 1) + "|")
    for ia, a in enumerate(amb):
        lines.append(f"| {_fmt(a)} | " + " | ".join(_fmt(bank[ia, iv, 0], 2) for iv in range(bv.size)) + " |")
    passed, status = _criteria_step(exp, results, lines, summary)
    # one layout with or without corners: /quasi_static/<case label, '/' -> '|'>/<array>
    extra = {"quasi_static": arrays_all}
    return summary, results, lines, passed, status, extra


_KINDS = {"run": _kind_run, "sweep": _kind_sweep, "mc": _kind_mc,
          "compare": lambda e, l: _compare_like(e, l, "compare"),
          "robust": lambda e, l: _compare_like(e, l, "robust"),
          "acceptance": lambda e, l: _compare_like(e, l, "acceptance"),
          "quasi_static": _kind_quasi_static}
