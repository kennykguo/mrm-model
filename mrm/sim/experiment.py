# Run an experiment from a file, save its artifacts, reproduce it or estimate its cost.
from __future__ import annotations

import dataclasses
import json
import math
import sys
import time
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from mrm.sim.experiments.case_plan import (
    Case,
    CaseResult,
    ExperimentResult,
    _case_config,
    _make_controller,
    _period_ticks,
    _plan,
    _scenario,
    load_certificate,
    plant_fingerprint,
)
from mrm.sim.experiments.configuration import (
    Experiment,
    _corners,
    _input_copies,
    _plain_override_list,
    _snapshot_corners,
    _validate_options,
    config_hash_without_options,
    from_config,
    load,
)
from mrm.sim.experiments.protocols import (
    _KINDS,
)
from mrm.sim.experiments.scoring import (
    Criterion,
    default_records,
    evaluate_criteria,
    parse_records,
    rank_stability,
    world_summary,
)
from mrm.sim.experiments.settings import (
    _EXT,
    EXTENSION_KEYS,
    KINDS,
    NAMED_CORNERS,
    PERF_REFERENCE,
    Q1_CAVEAT,
    RANK_METRICS,
    RANKABLE,
    STARTS,
    ExperimentError,
    OptionKey,
)

__all__ = [
    "KINDS", "STARTS", "NAMED_CORNERS", "Q1_CAVEAT", "PERF_REFERENCE", "EXTENSION_KEYS", "OptionKey", "RANK_METRICS",
    "ExperimentError", "Experiment", "Criterion", "Case", "CaseResult", "ExperimentResult", "load", "from_config",
    "run", "estimate", "rerun", "world_summary", "rank_stability", "evaluate_criteria", "parse_records",
    "default_records", "plant_fingerprint", "load_certificate", "RANKABLE", "config_hash_without_options",
]


# ================================================================================================ run
def _as_experiment(x, overrides=None, alts=None, options=None) -> Experiment:
    from mrm.params.config import Config
    if isinstance(x, Experiment):
        e = load(x, overrides, alts) if (overrides or alts) else x
    elif isinstance(x, Config):
        if overrides or alts:
            raise ExperimentError("pass a file path to apply overrides; a Config is already resolved")
        e = from_config(x, options)
        options = None
    else:
        e = load(x, overrides, alts)
    if options:
        opts = dict(e.options)
        opts.update(options)
        e = dataclasses.replace(e, options=_validate_options(opts), _cache=e._cache)
    return e


def run(experiment, *, overrides=None, alts=None, options: Mapping | None = None, kind: str | None = None,
        runs_dir: str | Path | None = None, write: bool = True, argv: Sequence[str] | None = None,
        log: Callable[[str], None] | None = None, rerun_of: str | None = None) -> ExperimentResult:
    """Run an experiment and write its run directory ``<runs_dir>/<UTC>_<hash8>/`` (07 P1-17).

    ``experiment``: a YAML path or preset name, a Config (``mrm.run(mrm.params.load('exp.yaml'))``), or an
    Experiment. ``overrides`` ({path: value} or ["path=value"]) and ``alts`` ({path: alternative}) as for
    :func:`load`; ``experiment.<extension>`` overrides set extension options. ``options``: extension options from
    Python (e.g. {"n_threads": 4}). ``kind``: force experiment.kind (``mrm mc file.yaml``). ``runs_dir``: default
    $MRM_RUNS_DIR or ./runs. ``write`` False: no run directory. ``argv``: recorded in the manifest (default
    sys.argv). ``log``: progress lines (default: stderr). ``rerun_of``: the run id a rerun reproduces. Returns an
    :class:`ExperimentResult`.
    """
    log = log or (lambda s: print(s, file=sys.stderr, flush=True))
    ov = list(_plain_override_list(overrides)) if overrides else []
    if kind is not None:
        if kind not in KINDS:
            raise ExperimentError(f"kind {kind!r} not in {KINDS}")
        ov.append(f"experiment.kind={kind}")
    exp = _as_experiment(experiment, ov or None, alts, options)
    t0 = time.perf_counter()
    import datetime as dt
    started = dt.datetime.now(dt.timezone.utc)
    log(f"mrm experiment {exp.name}: kind {exp.kind}, hash {exp.hash[:8]}")
    from mrm.sim import manifest as mf
    state0 = {"git": mf.git_state(), "environment": mf.environment()} if write else {}
    summary, results, lines, passed, status, extra = _KINDS[exp.kind](exp, log)
    wall = time.perf_counter() - t0
    if passed is not None:
        lines.insert(1 if lines and lines[0] == Q1_CAVEAT else 0, f"RESULT: {'PASS' if passed else 'FAIL'}")
    elif status != "ok":
        lines.insert(1 if lines and lines[0] == Q1_CAVEAT else 0, f"RESULT: {status.upper()}")
    lines.append(f"wall time {wall:.1f} s")
    report = "\n".join(lines) + "\n"
    cases = {r.label: r for r in results}
    res = ExperimentResult(kind=exp.kind, name=exp.name, experiment_hash=exp.hash, cases=cases, summary=summary,
                           report=report, passed=passed, status=status, run_dir=None, wall_s=wall, extra=extra)
    if write:
        res.run_dir = _write_run(exp, res, started, argv, rerun_of, runs_dir, state0)
        log(f"run directory: {res.run_dir}")
    return res


# ================================================================================================ writing
def _metrics_for_json(m: Mapping) -> dict:
    out = {}
    for k, v in m.items():
        if k in ("detuning_histogram", "excursion_run_hist_log2"):
            continue
        out[k] = v
    return out


def _artefacts_of_cases(exp: Experiment) -> list[dict]:
    """mrm.sim.manifest.artefacts_used over the experiment's Config and every case Config it built (union by file:
    ``used_by`` merged, ``selected`` when any case selects a value from the file)."""
    from mrm.sim import manifest as mf
    merged: dict[str, dict] = {}
    for cfg in [exp.cfg, *exp._cache.values()]:
        for a in mf.artefacts_used(cfg):
            e = merged.get(a["file"])
            if e is None:
                merged[a["file"]] = dict(a, used_by=list(a["used_by"]))
                continue
            e["selected"] = bool(e["selected"] or a["selected"])
            e["used_by"] += [u for u in a["used_by"] if u not in e["used_by"]]
            if a.get("mismatch"):
                e["mismatch"] = True
    return [merged[k] for k in sorted(merged)]


def _write_run(exp: Experiment, res: ExperimentResult, started, argv, rerun_of, runs_dir,
               state0: Mapping | None = None) -> Path:
    from mrm.sim import manifest as mf
    d = mf.new_run_dir(runs_dir, exp.hash[:8], now=started)
    run_id = d.name
    src = exp.source
    inputs = []
    if src.get("path"):
        copies = src.get("input_copies") or _input_copies(Path(src["path"]))
        for c in copies:
            (d / "inputs" / c["name"]).write_text(c["text"])
            e = {"file": f"inputs/{c['name']}", "original": c["original"], "sha256": c["sha256"]}
            if c.get("corner") is not None:
                e["corner"] = c["corner"]
            inputs.append(e)
    # resolved yaml: the config tree with provenance, the resolved options and the source
    import yaml
    tree = exp.cfg.resolved_tree()
    tree.setdefault("experiment", {})
    for k, v in exp.resolved_options().items():
        tree["experiment"][k] = mf.to_jsonable(v["value"])
    tree["_source"] = {"files": list(exp.cfg.files), "overrides": list(src.get("overrides") or []),
                       "alts": dict(src.get("alts") or {}), "options_given": sorted(
                           k for k, v in exp.resolved_options().items() if v["given"])}
    (d / "experiment.resolved.yaml").write_text(
        "# experiment.resolved.yaml (07 P1-17): every config leaf with its provenance, the resolved experiment\n"
        "# options and the source; written by mrm.sim.experiment\n"
        + yaml.safe_dump(mf.to_jsonable(tree), sort_keys=True, default_flow_style=None, width=120))
    # artefacts: of the experiment's config and of every case config (corners and sweep points select their own
    # alternatives and settings, e.g. a thermal ROM)
    arts = _artefacts_of_cases(exp)
    case_hashes = sorted({r.manifest_inputs.get("case_config_hash") for r in res.cases.values()
                          if r.manifest_inputs.get("case_config_hash")})
    man = {
        "schema": mf.MANIFEST_SCHEMA, "run_id": run_id, "kind": exp.kind, "name": exp.name,
        "status": res.status, "passed": res.passed,
        "experiment_hash": exp.hash, "config_hash": exp.cfg.hash(), "case_config_hashes": case_hashes,
        "created_utc": started.isoformat(), "wall_s": res.wall_s, "rerun_of": rerun_of,
        # captured when the run started: the code and environment that ran (an edit during a long run must not
        # change what the manifest records)
        "git": (state0 or {}).get("git") or mf.git_state(),
        "environment": (state0 or {}).get("environment") or mf.environment(),
        "argv": list(argv) if argv is not None else list(sys.argv),
        "seeds": exp.seeds, "source": {"path": src.get("path"), "overrides": list(src.get("overrides") or []),
                                       "alts": dict(src.get("alts") or {}), "chain": src.get("chain") or [],
                                       "inputs": inputs},
        "options": {k: v["value"] for k, v in exp.resolved_options().items()},
        "artefacts": arts,
        "cases": {lab: {"manifest_inputs": r.manifest_inputs, "wall_s": r.wall_s, "warnings": r.warnings,
                        "group": r.group, "meta": r.meta,
                        "self_reference": None if r.reference is None else {
                            "duration_s": r.reference["duration_s"], "window_s": r.reference["window_s"]}}
                  for lab, r in res.cases.items()},
        "perf_reference": PERF_REFERENCE["source"],
    }
    if "convergence" in res.extra:
        mf.write_json(d / "convergence.json", res.extra["convergence"])
        man["convergence"] = {"file": "convergence.json",
                              "max_validated_factor": res.extra["convergence"].get("max_validated_factor")
                              if "max_validated_factor" in res.extra["convergence"]
                              else (res.extra["convergence"].get("certificate") or {}).get("max_validated_factor")}
    res.manifest = man
    mf.write_json(d / "manifest.json", man)
    mf.write_json(d / "metrics.json", {"kind": exp.kind, "name": exp.name, "status": res.status,
                                       "passed": res.passed, "summary": res.summary,
                                       "cases": {lab: _metrics_for_json(r.metrics) for lab, r in res.cases.items()}})
    groups: dict = {"metrics": {}, "trace": {}, "truth_final": {}, "self_reference": {}}
    for lab, r in res.cases.items():
        key = lab.replace("/", "|")
        mm = {k: v for k, v in r.metrics.items() if k != "settings"}
        if "detuning_histogram" in mm:
            mm["detuning_histogram"] = dict(mm["detuning_histogram"])
        groups["metrics"][key] = mm
        if r.trace:
            groups["trace"][key] = {k: {"t_s": v["t_s"], "value": v["value"]} for k, v in r.trace.items()}
        if r.truth_final:
            groups["truth_final"][key] = r.truth_final
        if r.reference is not None:
            groups["self_reference"][key] = {"d_ref_pm": r.reference["d_ref_pm"],
                                             "i_monitor_ref_a": r.reference["i_monitor_ref_a"]}
    if "quasi_static" in res.extra:
        groups["quasi_static"] = res.extra["quasi_static"]
    mf.write_trace_h5(d / "trace.h5", groups, attrs={"run_id": run_id, "kind": exp.kind,
                                                      "experiment_hash": exp.hash})
    (d / "report.txt").write_text(res.report)
    return d


# ================================================================================================ rerun
def rerun(run_dir: str | Path, *, runs_dir: str | Path | None = None, write: bool = True, compare: bool = True,
          log: Callable[[str], None] | None = None, allow_changed_config: bool = False) -> tuple[ExperimentResult,
                                                                                                dict | None]:
    """Reproduce a run from its directory (07 P1-17 ``mrm rerun runs/<id>``): reload the copied experiment file
    with the recorded overrides, alternatives and options (corner files from their copies in inputs/, a reused
    convergence certificate from the run's own convergence.json, so the directory reruns from any working directory
    and elsewhere), check that the experiment hash is the recorded one (else the presets, corners, artefacts or code
    changed: ExperimentError unless ``allow_changed_config``), run it into a new run directory (``rerun_of`` in its
    manifest) and compare every array of trace.h5 bit for bit (:func:`mrm.sim.manifest.compare_runs`). Warns when
    the git commit, dirty diff or environment differ (results may then differ at rounding level; a reused
    certificate from other code is refused). Returns (result, comparison or None)."""
    from mrm.sim import manifest as mf
    log = log or (lambda s: print(s, file=sys.stderr, flush=True))
    d = Path(run_dir)
    old = mf.read_run(d)
    man = old["manifest"]
    src = man.get("source") or {}
    ins = src.get("inputs") or []
    if not ins:
        raise ExperimentError(f"{d}: the run has no copied experiment file (it was run from a Config without a "
                              f"source file); it cannot be rerun")
    path = d / ins[0]["file"]
    opts = {}
    for k, v in (man.get("options") or {}).items():
        if k in _EXT and v is not None and v != _EXT[k].default:
            opts[k] = v
    corner_files = {e["corner"]: d / e["file"] for e in ins if e.get("corner") is not None}
    exp = load(path, overrides=src.get("overrides") or None, alts=src.get("alts") or None, corner_files=corner_files)
    exp = dataclasses.replace(exp, options=_validate_options({**exp.options, **opts}), _cache={})
    exp.source["path"] = str(path)
    _snapshot_corners(exp, corner_files)
    conv = d / "convergence.json"
    if exp.option("convergence_certificate") and conv.exists():
        with open(conv) as f:
            cj = json.load(f)
        if cj.get("certificate") and "from" in cj:      # the reused certificate, as the run recorded it
            exp.source["certificate"] = cj["certificate"]
    if exp.kind != man.get("kind"):
        raise ExperimentError(f"rerun: kind {exp.kind} != recorded {man.get('kind')}")
    if exp.hash != man.get("experiment_hash"):
        msg = (f"rerun: experiment hash {exp.hash[:12]} != recorded {str(man.get('experiment_hash'))[:12]}: the "
               f"presets, artefacts or the loader changed since the run")
        if not allow_changed_config:
            raise ExperimentError(msg)
        log("WARNING " + msg)
    g_now, g_then = mf.git_state(), man.get("git") or {}
    if (g_now.get("commit"), g_now.get("diff_sha256")) != (g_then.get("commit"), g_then.get("diff_sha256")):
        log(f"WARNING rerun: code differs from the run (commit {str(g_then.get('commit'))[:10]} dirty-diff "
            f"{str(g_then.get('diff_sha256'))[:10]} -> {str(g_now.get('commit'))[:10]} "
            f"{str(g_now.get('diff_sha256'))[:10]}); a bit-for-bit match is not guaranteed")
    env_now, env_then = mf.environment(), man.get("environment") or {}
    for k in ("numpy", "scipy", "numba", "llvmlite", "python"):
        if env_now.get(k) != env_then.get(k):
            log(f"WARNING rerun: {k} {env_then.get(k)} -> {env_now.get(k)}")
    res = run(exp, runs_dir=runs_dir, write=write, log=log, rerun_of=man.get("run_id"),
              argv=["mrm", "rerun", str(d)])
    cmp = None
    if compare and write:
        cmp = mf.compare_runs(d, res.run_dir)
        log("rerun: bit-for-bit IDENTICAL" if cmp["identical"] else
            f"rerun: {len(cmp['differing'])} arrays differ (e.g. {cmp['differing'][:5]})")
        mf.write_json(Path(res.run_dir) / "rerun_comparison.json", {"original": str(d), **cmp})
    return res, cmp


# ================================================================================================ dry run
def estimate(experiment, *, overrides=None, alts=None, kind: str | None = None,
             options: Mapping | None = None) -> dict:
    """``mrm run --dry-run`` (07 P0-10): B, step counts, estimated RAM and wall time of every case, from the
    measured engine speed of docs/handoff/perf.md section 8 (:data:`PERF_REFERENCE`); nothing is run. Arguments as
    for :func:`run` (``options``: extension options from Python, e.g. {"n_threads": 4} from ``--threads``)."""
    from mrm.control.api import CompiledController
    ov = list(_plain_override_list(overrides)) if overrides else []
    if kind is not None:
        ov.append(f"experiment.kind={kind}")
    exp = _as_experiment(experiment, ov or None, alts, options)
    P = PERF_REFERENCE
    cfg = exp.cfg
    dt = float(cfg.get("sim.dt_plant_s"))
    policy = str(cfg.get("sim.substep_policy", "fixed"))
    rate = cfg.get("controller_interface.update_rate_hz")
    T = exp.n_threads
    rows = []
    cases = _plan(exp)
    sc = _scenario(cfg)
    if exp.kind in ("run", "acceptance") and cases and float(sc.time_compression) != 1.0 \
            and not exp.option("convergence_certificate"):
        from mrm.scenarios import convergence_plan
        for c, (sc_c, d) in sorted(convergence_plan(sc, exp.option("compression_factors")).items(), reverse=True):
            cases.insert(0, dataclasses.replace(cases[-1], label=f"convergence_c{c:g}", duration_s=round(
                float(d) / dt) * dt,
                                                record=None, record_default=False))
    for c in cases:
        # the case's own config and controller (a sweep may change the controller, its rate or the policy)
        cfg_c, entry, _, _ = _case_config(exp, c)
        ctrl = _make_controller(entry) if entry else None
        rate_c = cfg_c.get("controller_interface.update_rate_hz")
        policy_c = str(cfg_c.get("sim.substep_policy", "fixed"))
        path = "open" if ctrl is None else ("compiled" if isinstance(ctrl, CompiledController) else "python")
        n_ticks = int(round(c.duration_s / dt))
        pre_ticks = int(round(float((c.self_reference or {}).get("duration_s", 0.02)) / dt)) if c.self_reference \
            else 0
        B = int(c.batch)
        us_tick = max(B * P["us_per_world_tick_parallel"], math.ceil(B / T) * P["us_per_tick_b1_fixed"])
        if policy_c == "auto":
            if B == 1:
                lr = math.log10(float(rate_c)) if rate_c else 4.0
                f100 = P["auto_factor_b1_100khz_ramp"] if any(cc.slow for cc in sc.all_components) \
                    else P["auto_factor_b1_100khz"]
                f = np.interp(lr, [4.0, 5.0], [P["auto_factor_b1_10khz"], f100])
            else:
                f = P["auto_factor_parallel"]
            us_tick *= float(f)
        edges = (n_ticks + pre_ticks) * dt * float(rate_c) if (rate_c and path == "python") else 0.0
        t_py = edges * (P["python_us_per_edge"] + P["python_us_per_edge_per_world"] * B) * 1e-6
        t_setup = P["setup_s"] * (2 if c.self_reference else 1) + (
            P["quasi_static_s_per_point_world"] * B * (2 if c.self_reference else 1) if c.start == "warm" else 0.0)
        wall = (n_ticks + pre_ticks) * us_tick * 1e-6 + t_py + t_setup
        rec = c.record if c.record is not None else (default_records(n_ticks, _period_ticks(cfg_c))
                                                     if c.record_default else [])
        N = cfg.n_rings
        rec_bytes = sum((n_ticks // r.decimation) * B * N * 8 for r in rec)
        ram = (P["ram_base_gb"] + B * (P["ram_mb_per_world"] + (P["ram_mb_per_world_histogram"] if
                                                                exp.option("histogram") else 0.0)) / 1e3
               + rec_bytes / 1e9)
        rows.append({"case": c.label, "B": B, "ticks": n_ticks, "pre_ticks": pre_ticks,
                     "controller": None if entry is None else entry["name"], "path": path,
                     "controller_edges": int(round((n_ticks + pre_ticks) * dt * float(rate_c))) if rate_c and ctrl
                     else 0, "policy": policy_c, "start": c.start, "records": len(rec),
                     "record_mb": rec_bytes / 1e6, "ram_gb": ram, "wall_s": wall})
    if exp.kind == "quasi_static":
        g = exp.grid
        A = len(g.get("ambient_c", np.arange(0.0, 105.0 + 1e-9, 5.0)))
        V = len(g.get("bias_v", np.arange(1.0, 3.75 + 1e-9, 0.25)))
        wall = A * V * exp.batch * P["quasi_static_s_per_point_world"]
        for lab in ["quasi_static"] + [f"quasi_static/corner/{cn}" for cn, _ in _corners(exp, ())]:
            rows.append({"case": lab, "B": exp.batch, "ticks": 0, "points": A * V, "path": "static",
                         "ram_gb": P["ram_base_gb"] + exp.batch * P["ram_mb_per_world"] / 1e3, "wall_s": wall})
    from mrm.sim import kernel as _k
    cache = Path(_k.__file__).parent / "__pycache__"
    warm = any(p.name.startswith("kernel.") and p.suffix == ".nbi" for p in cache.iterdir()) if cache.is_dir() \
        else False
    total = sum(r["wall_s"] for r in rows) + (0.0 if warm else P["cold_compile_s"])
    ram = max([r["ram_gb"] for r in rows] + [0.0])
    ram_total = max(ram, P["cold_compile_gb"] if not warm else 0.0) + sum(r.get("record_mb", 0.0) for r in rows) / 1e3
    return {"experiment": exp.name, "kind": exp.kind, "experiment_hash": exp.hash, "dt_s": dt,
            "substep_policy": policy, "controller_rate_hz": rate, "n_threads": T, "cases": rows,
            "total_ticks": int(sum(r["ticks"] + r.get("pre_ticks", 0) for r in rows)),
            "world_ticks": int(sum((r["ticks"] + r.get("pre_ticks", 0)) * r["B"] for r in rows)),
            "est_wall_s": total, "est_peak_ram_gb": ram_total, "numba_cache_warm": warm,
            "basis": (f"estimated from the measured engine speed in {P['source']}: B = 1 fixed "
                      f"{P['us_per_tick_b1_fixed']} us per tick, B >= 8 on 8 threads {P['us_per_world_tick_parallel']} "
                      f"us per world-tick, auto policy x{P['auto_factor_b1_100khz']:.2f} (100 kHz; "
                      f"x{P['auto_factor_b1_100khz_ramp']:.2f} measured under a soak ramp) to "
                      f"x{P['auto_factor_b1_10khz']:.2f} (10 kHz), Python controllers +{P['python_us_per_edge']:g} "
                      f"us per edge; RAM {P['ram_base_gb']} GB + {P['ram_mb_per_world']} MB per world (measured); "
                      + ("warm numba cache" if warm else
                         f"cold numba cache: +{P['cold_compile_s']:g} s compile, {P['cold_compile_gb']:.1f} GB"))}
