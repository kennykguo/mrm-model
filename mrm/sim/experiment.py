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

from mrm.params.config import Config
from mrm.sim.experiments.case_inputs import assembly_case_inputs, assembly_case_controller, helper_case_controller_ticks
from mrm.sim.experiments.case_plan import assembly_experiment_cases
from mrm.sim.experiments.cases import Case, CaseResult, ExperimentResult
from mrm.sim.experiments.certificates import io_read_compression_certificate, helper_plant_fingerprint
from mrm.params.config import helper_parse_overrides
from mrm.sim.experiments.corners import helper_experiment_corners
from mrm.sim.experiments.overrides import packing_override_arguments
from mrm.sim.experiments.source_files import io_prepare_experiment_inputs
from mrm.sim.experiments.configuration import (
    Experiment,
    helper_config_fingerprint_without_options,
    assembly_experiment_from_config,
    io_load_experiment,
)
from mrm.core.timing import validation_duration_ticks
from mrm.sim.experiments.preflight import validation_experiment_cases
from mrm.sim.experiments.protocols import (
    _KIND_RUNNERS,
)
from mrm.sim.experiments.recording import assembly_standard_records, assembly_experiment_records
from mrm.sim.experiments.population import validation_rank_stability, packing_world_scores
from mrm.sim.experiments.scoring import Criterion, validation_experiment_criteria
from mrm.sim.experiments.settings import (
    _EXTENSION_BY_NAME,
    EXTENSION_KEYS,
    KIND_ALIASES,
    KINDS,
    NAMED_CORNERS,
    PERF_REFERENCE,
    Q1_CAVEAT,
    RANK_METRICS,
    RANKABLE,
    STARTS,
    ExperimentError,
    OptionKey,
    helper_current_case_label,
)

__all__ = [
    "KINDS", "KIND_ALIASES", "helper_current_case_label", "STARTS", "NAMED_CORNERS", "Q1_CAVEAT", "PERF_REFERENCE",
    "EXTENSION_KEYS", "OptionKey", "RANK_METRICS",
    "ExperimentError", "Experiment", "Criterion", "Case", "CaseResult", "ExperimentResult", "io_load_experiment", "assembly_experiment_from_config",
    "io_run_experiment", "assembly_run_estimate", "io_rerun_experiment", "packing_world_scores", "validation_rank_stability", "validation_experiment_criteria", "assembly_experiment_records",
    "assembly_standard_records", "helper_plant_fingerprint", "io_read_compression_certificate", "RANKABLE", "helper_config_fingerprint_without_options",
]


# run
# an Experiment from a path, a Config or an Experiment, with the extra overrides, alts and options.
def _assembly_experiment(
    x: str | Path | Config | Experiment,
    overrides=None,
    alts=None,
    options=None,
) -> Experiment:
    experiment = io_load_experiment(x, overrides, alts, options=options)
    # The manifest lists the devices consulted by this run. Cached variants from an earlier run do not belong there.
    return dataclasses.replace(experiment, source=dict(experiment.source), _cache={})


# run an experiment and normally write `<runs_dir>/<UTC>_<hash8>/`.
# `experiment` accepts a YAML path, preset name, Config or Experiment.
# `overrides` and `alts` follow `io_load_experiment`.
# `options` sets extension options from Python, such as {"n_threads": 4}.
# `kind` overrides experiment.kind.
# `runs_dir` defaults to $MRM_RUNS_DIR or ./runs.
# set `write` False to return results without a run directory.
# `argv` records command arguments in the manifest and defaults to sys.argv.
# `log` receives progress lines and defaults to stderr.
# `rerun_of` records the reproduced run id.
# return an ExperimentResult.
def io_run_experiment(
    experiment=None,
    *,
    config=None,
    overrides=None,
    alts=None,
    options: Mapping | None = None,
    kind: str | None = None,
    runs_dir: str | Path | None = None,
    write: bool = True,
    argv: Sequence[str] | None = None,
    log: Callable[[str], None] | None = None,
    rerun_of: str | None = None,
) -> ExperimentResult:
    # The package-level entry point historically accepted config=, and the simulator accepted experiment=.
    # Both forms identify the same input. Reject ambiguous calls before copying or running a case.
    if config is not None:
        if experiment is not None:
            raise TypeError("supply a single experiment input")
        experiment = config
    if experiment is None:
        raise TypeError("supply an experiment file or configuration")
    log = log or (lambda s: print(s, file=sys.stderr, flush=True))
    ov = packing_override_arguments(helper_parse_overrides(overrides))
    if kind is not None:
        kind = KIND_ALIASES.get(kind, kind)
        if kind not in KINDS:
            raise ExperimentError(f"kind {kind!r} not in {KINDS}")
        ov.append(f"experiment.kind={kind}")
    exp = _assembly_experiment(experiment, ov or None, alts, options)
    t0 = time.perf_counter()
    import datetime as dt
    started = dt.datetime.now(dt.timezone.utc)
    log(f"mrm experiment {exp.helper_experiment_name}: kind {exp.helper_experiment_kind}, hash {exp.helper_experiment_fingerprint[:8]}")
    from mrm.sim import manifest
    state0 = {"git": manifest.io_git_identity(), "environment": manifest.io_numerical_environment()} if write else {}
    summary, results, lines, passed, status, extra = _KIND_RUNNERS[exp.helper_experiment_kind](exp, log)
    wall = time.perf_counter() - t0
    if passed is not None:
        lines.insert(1 if lines and lines[0] == Q1_CAVEAT else 0, f"RESULT: {'PASS' if passed else 'FAIL'}")
    elif status != "ok":
        lines.insert(1 if lines and lines[0] == Q1_CAVEAT else 0, f"RESULT: {status.upper()}")
    lines.append(f"wall time {wall:.1f} s")
    report = "\n".join(lines) + "\n"
    cases = {r.label: r for r in results}
    res = ExperimentResult(kind=exp.helper_experiment_kind, name=exp.helper_experiment_name, experiment_hash=exp.helper_experiment_fingerprint, cases=cases, summary=summary,
                           report=report, passed=passed, status=status, run_dir=None, wall_s=wall, extra=extra)
    if write:
        res.run_dir = _io_write_run_directory(exp, res, started, argv, rerun_of, runs_dir, state0)
        log(f"run directory: {res.run_dir}")
    return res


# the run directory
# the metrics without the histograms (they go to trace.h5 only).
def _helper_metrics_without_histograms(m: Mapping) -> dict:
    out = {}
    for k, v in m.items():
        if k in ("detuning_histogram", "excursion_run_hist_log2"):
            continue
        out[k] = v
    return out


# mrm.sim.manifest.io_run_artifacts over the experiment's Config and every case Config it built (union by file - `used_by` merged, `selected` when any case selects a value from the file).
def _helper_merged_case_artefacts(exp: Experiment) -> list[dict]:
    from mrm.sim import manifest
    merged: dict[str, dict] = {}
    for cfg in [exp.cfg, *exp._cache.values()]:
        for a in manifest.io_run_artifacts(cfg):
            e = merged.get(a["file"])
            if e is None:
                merged[a["file"]] = dict(a, used_by=list(a["used_by"]))
                continue
            e["selected"] = bool(e["selected"] or a["selected"])
            e["used_by"] += [u for u in a["used_by"] if u not in e["used_by"]]
            if a.get("mismatch"):
                e["mismatch"] = True
    return [merged[k] for k in sorted(merged)]


# write the run directory and return its path.
# write copied inputs, experiment.resolved.yaml, manifest.json, metrics.json, trace.h5 and report.txt.
# write convergence.json when available.
# `state0` holds code and environment details captured at run start, so edits during a long run cannot change its recorded provenance.
def _io_write_run_directory(
    exp: Experiment,
    res: ExperimentResult,
    started,
    argv,
    rerun_of,
    runs_dir,
    state0: Mapping | None = None,
) -> Path:
    from mrm.sim import manifest
    d = manifest.io_create_run_directory(runs_dir, exp.helper_experiment_fingerprint[:8], now=started)
    run_id = d.name
    src = exp.source
    inputs = []
    if src.get("path"):
        copies = src.get("input_copies")
        if copies is None:
            # A manually constructed experiment may only have an entry path.
            _, _, inputs_from_path = io_prepare_experiment_inputs(Path(src["path"]))
            copies = inputs_from_path.copies
        for c in copies:
            (d / "inputs" / c["name"]).write_text(c["text"])
            e = {"file": f"inputs/{c['name']}", "original": c["original"], "sha256": c["sha256"]}
            if c.get("corner") is not None:
                e["corner"] = c["corner"]
            inputs.append(e)
    # resolved YAML includes config provenance, resolved options and source details
    import yaml
    tree = exp.cfg.packing_device_tree()
    tree.setdefault("experiment", {})
    for k, v in exp.helper_resolved_extension_options().items():
        tree["experiment"][k] = manifest.packing_json_value(v["value"])
    tree["_source"] = {"files": list(exp.cfg.files), "overrides": list(src.get("overrides") or []),
                       "alts": dict(src.get("alts") or {}), "options_given": sorted(
                           k for k, v in exp.helper_resolved_extension_options().items() if v["given"])}
    (d / "experiment.resolved.yaml").write_text(
        "# experiment.resolved.yaml: every config leaf with its provenance, the resolved experiment\n"
        "# options and the source; written by mrm.sim.experiment\n"
        + yaml.safe_dump(manifest.packing_json_value(tree), sort_keys=True, default_flow_style=None, width=120))
    # include artefacts from every case because corners and sweep points can select different thermal ROMs
    arts = _helper_merged_case_artefacts(exp)
    case_hashes = sorted({r.manifest_inputs.get("case_config_hash") for r in res.cases.values()
                          if r.manifest_inputs.get("case_config_hash")})
    man = {
        "schema": manifest.MANIFEST_SCHEMA, "run_id": run_id, "kind": exp.helper_experiment_kind, "name": exp.helper_experiment_name,
        "status": res.status, "passed": res.passed,
        "experiment_hash": exp.helper_experiment_fingerprint, "config_hash": exp.cfg.helper_device_fingerprint(), "case_config_hashes": case_hashes,
        "created_utc": started.isoformat(), "wall_s": res.wall_s, "rerun_of": rerun_of,
        # use code and environment details captured at run start so later edits cannot change the manifest
        "git": (state0 or {}).get("git") or manifest.io_git_identity(),
        "environment": (state0 or {}).get("environment") or manifest.io_numerical_environment(),
        "argv": list(argv) if argv is not None else list(sys.argv),
        "seeds": exp.helper_experiment_seeds, "source": {"path": src.get("path"), "overrides": list(src.get("overrides") or []),
                                       "alts": dict(src.get("alts") or {}), "chain": src.get("chain") or [],
                                       "inputs": inputs, "options_given": tree["_source"]["options_given"]},
        "options": {k: v["value"] for k, v in exp.helper_resolved_extension_options().items()},
        "artefacts": arts,
        "cases": {lab: {"manifest_inputs": r.manifest_inputs, "wall_s": r.wall_s, "warnings": r.warnings,
                        "group": r.group, "meta": r.meta,
                        "self_reference": None if r.reference is None else {
                            "duration_s": r.reference["duration_s"], "window_s": r.reference["window_s"]}}
                  for lab, r in res.cases.items()},
        "perf_reference": PERF_REFERENCE["source"],
    }
    if "convergence" in res.extra:
        manifest.io_write_run_json(d / "convergence.json", res.extra["convergence"])
        man["convergence"] = {"file": "convergence.json",
                              "max_validated_factor": res.extra["convergence"].get("max_validated_factor")
                              if "max_validated_factor" in res.extra["convergence"]
                              else (res.extra["convergence"].get("certificate") or {}).get("max_validated_factor")}
    res.manifest = man
    manifest.io_write_run_json(d / "metrics.json", {"kind": exp.helper_experiment_kind, "name": exp.helper_experiment_name, "status": res.status,
                                       "passed": res.passed, "summary": res.summary,
                                       "cases": {lab: _helper_metrics_without_histograms(r.metrics) for lab, r in res.cases.items()}})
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
    if "locked_steady_state" in res.extra:
        groups["locked_steady_state"] = res.extra["locked_steady_state"]
    manifest.io_write_trace(d / "trace.h5", groups, attrs={"run_id": run_id, "kind": exp.helper_experiment_kind,
                                                      "experiment_hash": exp.helper_experiment_fingerprint})
    (d / "report.txt").write_text(res.report)
    # Publishing the manifest marks the run ready for a reader after the trace, scores and report have been written.
    manifest.io_write_run_json(d / "manifest.json", man)
    return d


# rerun
# reproduce a run from its directory and return (result, comparison or None).
# reload copied inputs with recorded overrides, alternatives and options.
# use copied corner files and any reused certificate in the run's convergence.json.
# check the experiment hash before running.
# a mismatch raises ExperimentError unless allow_changed_config is True.
# when write is True, write a new directory with rerun_of set to the original id.
# when compare is also True, compare every trace.h5 array bit for bit.
# Warn if code or numerical-library versions differ.
# Differences can change rounding.
# a reused certificate from different code is refused.
def io_rerun_experiment(
    run_dir: str | Path,
    *,
    runs_dir: str | Path | None = None,
    write: bool = True,
    compare: bool = True,
    log: Callable[[str], None] | None = None,
    allow_changed_config: bool = False,
) -> tuple[
    ExperimentResult,
    dict | None,
]:
    from mrm.sim import manifest
    log = log or (lambda s: print(s, file=sys.stderr, flush=True))
    d = Path(run_dir)
    old = manifest.io_read_run(d)
    man = old["manifest"]
    src = man.get("source") or {}
    ins = src.get("inputs") or []
    if not ins:
        raise ExperimentError(f"{d}: the run has no copied experiment file (it was run from a Config without a "
                              f"source file); it cannot be rerun")
    path = d / ins[0]["file"]
    given = src.get("options_given")
    # Older run directories store explicit option names in the resolved YAML alone.
    if given is None and old.get("resolved_yaml"):
        import yaml
        given = (yaml.safe_load(old["resolved_yaml"]).get("_source") or {}).get("options_given")
    opts = {}
    # Passing None for an implicit default clears a conflicting declaration in the original input file.
    for key, value in (man.get("options") or {}).items():
        # Ignore retired options when reading an older manifest. The experiment hash still checks physical identity.
        if key in _EXTENSION_BY_NAME:
            explicit = key in given if given is not None else value != _EXTENSION_BY_NAME[key].default
            opts[key] = value if explicit else None
    corner_files = {e["corner"]: d / e["file"] for e in ins if e.get("corner") is not None}
    exp = io_load_experiment(path, overrides=src.get("overrides") or None, alts=src.get("alts") or None,
                             corner_files=corner_files, options=opts)
    conv = d / "convergence.json"
    if exp.helper_extension_option("convergence_certificate") and conv.exists():
        with open(conv) as f:
            cj = json.load(f)
        if cj.get("certificate") and "from" in cj:      # the reused certificate, as the run recorded it
            exp.source["certificate"] = cj["certificate"]
    man_kind = KIND_ALIASES.get(man.get("kind"), man.get("kind"))      # a run recorded under an old kind name
    if exp.helper_experiment_kind != man_kind:
        raise ExperimentError(f"rerun: kind {exp.helper_experiment_kind} != recorded {man.get('kind')}")
    legacy = exp.helper_experiment_fingerprint != man.get("experiment_hash") and man.get("experiment_hash") in exp.helper_legacy_fingerprints()
    if exp.helper_experiment_fingerprint != man.get("experiment_hash") and not legacy:
        msg = (f"rerun: experiment hash {exp.helper_experiment_fingerprint[:12]} != recorded {str(man.get('experiment_hash'))[:12]}: the "
               f"presets, artefacts or the loader changed since the run")
        if not allow_changed_config:
            raise ExperimentError(msg)
        log("WARNING " + msg)
    g_now, g_then = manifest.io_git_identity(), man.get("git") or {}
    if (g_now.get("commit"), g_now.get("diff_sha256")) != (g_then.get("commit"), g_then.get("diff_sha256")):
        log(f"WARNING rerun: code differs from the run (commit {str(g_then.get('commit'))[:10]} dirty-diff "
            f"{str(g_then.get('diff_sha256'))[:10]} -> {str(g_now.get('commit'))[:10]} "
            f"{str(g_now.get('diff_sha256'))[:10]}); a bit-for-bit match is not guaranteed")
    env_now, env_then = manifest.io_numerical_environment(), man.get("environment") or {}
    for k in manifest.CODE_ENVIRONMENT:
        if k in env_then and env_now.get(k) != env_then[k]:
            log(f"WARNING rerun: {k} {env_then.get(k)} -> {env_now.get(k)}")
    res = io_run_experiment(exp, runs_dir=runs_dir, write=write, log=log, rerun_of=man.get("run_id"),
              argv=["mrm", "rerun", str(d)])
    cmp = None
    if compare and write:
        # a run recorded under an old kind name - its hash was checked above (helper_legacy_fingerprints) - the new run records the new hash
        cmp = manifest.validation_run_reproduction(d, res.run_dir, ignore=("@experiment_hash",) if legacy else ())
        if cmp["identical"]:
            log("rerun: bit-for-bit IDENTICAL")
        elif not cmp["trace_present"]:
            log("rerun: comparison incomplete. At least one run has no comparable trace data.")
        else:
            changed = [*cmp["differing"], *cmp["only_in_a"], *cmp["only_in_b"]]
            log(f"rerun: {len(changed)} recorded quantities changed or were missing. First differences: {changed[:5]}")
        manifest.io_write_run_json(Path(res.run_dir) / "rerun_comparison.json", {"original": str(d), **cmp})
    return (
        res,
        cmp,
    )


# dry run
# estimate each case's world count, plant ticks, RAM in GB and wall time in s without running it.
# use measured engine costs from PERF_REFERENCE.
# Arguments follow `run`, including Python extension options such as {"n_threads": 4}.
# Include self-reference pre-runs, required convergence cases and cold compilation when no kernel cache is present.
# this supplies `mrm run --dry-run`.
def assembly_run_estimate(
    experiment,
    *,
    overrides=None,
    alts=None,
    kind: str | None = None,
    options: Mapping | None = None,
) -> dict:
    from mrm.control.api import CompiledController
    ov = packing_override_arguments(helper_parse_overrides(overrides))
    if kind is not None:
        ov.append(f"experiment.kind={kind}")
    exp = _assembly_experiment(experiment, ov or None, alts, options)
    perf = PERF_REFERENCE
    cfg = exp.cfg
    dt = float(cfg.helper_device_value("sim.dt_plant_s"))
    policy = str(cfg.helper_device_value("sim.substep_policy", "fixed"))
    rate = cfg.helper_device_value("controller_interface.update_rate_hz")
    n_threads = exp.helper_thread_count
    rows = []
    cases = assembly_experiment_cases(exp)
    accelerated = validation_experiment_cases(exp, cases)
    if accelerated is not None and not exp.helper_extension_option("convergence_certificate"):
        from mrm.sim.experiments.compression import assembly_convergence_cases
        cases = assembly_convergence_cases(exp, cases[0], accelerated) + cases
    for c in cases:
        # each case can have a different controller and update rate.
        cfg_c, entry, _, _ = assembly_case_inputs(exp, c)
        ctrl = assembly_case_controller(entry) if entry else None
        rate_c = cfg_c.helper_device_value("controller_interface.update_rate_hz")
        policy_c = str(cfg_c.helper_device_value("sim.substep_policy", "fixed"))
        path = "open" if ctrl is None else ("compiled" if isinstance(ctrl, CompiledController) else "python")
        case_tick_s = float(cfg_c.helper_device_value("sim.dt_plant_s"))
        n_ticks = validation_duration_ticks(c.duration_s, case_tick_s, "experiment.duration_s")
        pre_ticks = validation_duration_ticks(float(c.self_reference.get("duration_s", 0.02)), case_tick_s,
                                              "experiment.self_reference.duration_s") if c.self_reference is not None else 0
        B = int(c.batch)
        # estimate wall time per tick in us from the larger of two limits - aggregate throughput and the serial groups of worlds assigned to each thread
        us_per_tick = max(B * perf["us_per_world_tick_parallel"],
                          math.ceil(B / n_threads) * perf["us_per_tick_b1_fixed"])
        edges = (n_ticks + pre_ticks) * case_tick_s * float(rate_c) if (rate_c and path == "python") else 0.0
        t_py = edges * (perf["python_us_per_edge"] + perf["python_us_per_edge_per_world"] * B) * 1e-6
        t_setup = perf["setup_s"] * (2 if c.self_reference is not None else 1) + (
            perf["locked_steady_state_s_per_point_world"] * B * (2 if c.self_reference is not None else 1)
            if c.start == "warm" else 0.0)
        wall = (n_ticks + pre_ticks) * us_per_tick * 1e-6 + t_py + t_setup
        rec = c.record if c.record is not None else (assembly_standard_records(n_ticks, helper_case_controller_ticks(cfg_c))
                                                     if c.record_default else [])
        N = cfg_c.helper_ring_count
        rec_bytes = sum((n_ticks // r.decimation) * B * N * 8 for r in rec)
        ram = (perf["ram_base_gb"]
               + B * (perf["ram_mb_per_world"]
                      + (perf["ram_mb_per_world_histogram"] if exp.helper_extension_option("histogram") else 0.0)) / 1e3
               + rec_bytes / 1e9)
        rows.append({"case": c.label, "B": B, "ticks": n_ticks, "dt_s": case_tick_s, "pre_ticks": pre_ticks,
                     "controller": None if entry is None else entry["name"], "path": path,
                     "controller_edges": int(round((n_ticks + pre_ticks) * case_tick_s * float(rate_c))) if rate_c and ctrl
                     else 0, "policy": policy_c, "start": c.start, "records": len(rec),
                     "record_mb": rec_bytes / 1e6, "ram_gb": ram, "wall_s": wall})
    if exp.helper_experiment_kind == "locked_steady_state":
        g = exp.helper_sweep_grid
        A = len(g.get("ambient_c", np.arange(0.0, 105.0 + 1e-9, 5.0)))
        V = len(g.get("bias_v", np.arange(1.0, 3.75 + 1e-9, 0.25)))
        wall = A * V * exp.helper_batch_size * perf["locked_steady_state_s_per_point_world"]
        for lab in ["locked_steady_state"] + [f"locked_steady_state/corner/{cn}" for cn, _ in helper_experiment_corners(exp, ())]:
            rows.append({"case": lab, "B": exp.helper_batch_size, "ticks": 0, "points": A * V, "path": "static",
                         "ram_gb": perf["ram_base_gb"] + exp.helper_batch_size * perf["ram_mb_per_world"] / 1e3,
                         "wall_s": wall})
    from mrm.sim import kernel
    cache = Path(kernel.__file__).parent / "__pycache__"  # the numba disk cache of the kernel
    warm = any(p.name.startswith("kernel.") and p.suffix == ".nbi" for p in cache.iterdir()) if cache.is_dir() \
        else False
    total = sum(r["wall_s"] for r in rows) + (0.0 if warm else perf["cold_compile_s"])
    ram = max([r["ram_gb"] for r in rows] + [0.0])
    ram_total = (max(ram, perf["cold_compile_gb"] if not warm else 0.0)
                 + sum(r.get("record_mb", 0.0) for r in rows) / 1e3)
    return {"experiment": exp.helper_experiment_name, "kind": exp.helper_experiment_kind, "experiment_hash": exp.helper_experiment_fingerprint, "dt_s": dt,
            "substep_policy": policy, "controller_rate_hz": rate, "n_threads": n_threads, "cases": rows,
            "total_ticks": int(sum(r["ticks"] + r.get("pre_ticks", 0) for r in rows)),
            "world_ticks": int(sum((r["ticks"] + r.get("pre_ticks", 0)) * r["B"] for r in rows)),
            "est_wall_s": total, "est_peak_ram_gb": ram_total, "numba_cache_warm": warm,
            "basis": (f"estimated from the measured engine speed in {perf['source']}: "
                      f"B = 1 fixed {perf['us_per_tick_b1_fixed']} us per tick, "
                      f"B >= 8 on 8 threads {perf['us_per_world_tick_parallel']} us per world-tick, "
                      f"Python controllers +{perf['python_us_per_edge']:g} us per edge; "
                      f"RAM {perf['ram_base_gb']} GB + {perf['ram_mb_per_world']} MB per world (measured); "
                      + ("warm numba cache" if warm else
                         f"cold numba cache: +{perf['cold_compile_s']:g} s compile, {perf['cold_compile_gb']:.1f} GB"))}
