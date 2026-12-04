# Run an experiment from a file, save its artifacts, reproduce it or estimate its cost.
from __future__ import annotations

import dataclasses
import datetime
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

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


# Send one progress line immediately so a long run can be followed from the terminal.
def _io_print_progress(
    message: str,  # message = line (1) - text describing the current case or result - type str
) -> None:  # return = None - flush the progress line to standard error - type None
    print(message, file=sys.stderr, flush=True)


# Give the estimate and the run the same effective overrides, including a historical experiment kind.
def _packing_run_overrides(
    overrides: Mapping[str, Any] | Iterable[str] | None,  # overrides = inputs (field units) - dotted inputs supplied by mapping or ordered path=value arguments - type Mapping[str, Any] | Iterable[str] | None
    kind: str | None,  # kind = protocol (1) - requested experiment kind, or None to keep the file’s choice - type str | None
) -> list[str]:  # return = arguments (field units) - YAML overrides in application order, with the explicit kind last - type list[str]
    arguments = packing_override_arguments(helper_parse_overrides(overrides))
    # A missing kind leaves the experiment file or its explicit overrides in control.
    if kind is None:
        return arguments
    kind = KIND_ALIASES.get(kind, kind)
    # Report an unrecognized protocol before attempting to plan or run any cases.
    if kind not in KINDS:
        raise ExperimentError(f"kind {kind!r} not in {KINDS}")
    arguments.append(f"experiment.kind={kind}")
    return arguments


# run
# an Experiment from a path, a Config or an Experiment, with the extra overrides, alts and options.
def _assembly_experiment(
    x: str | Path | Config | Experiment,  # x = input (1) - YAML path, preset name, resolved Config or loaded Experiment - type str | Path | Config | Experiment
    overrides: Mapping[str, Any] | Iterable[str] | None = None,  # overrides = replacements (field units) - {path: value} mapping or path=value arguments for io_load_experiment - type Mapping[str, Any] | Iterable[str] | None
    alts: Mapping[str, str] | Iterable[str] | None = None,  # alts = choices (1) - alternative name per config path as a mapping or path=name arguments - type Mapping[str, str] | Iterable[str] | None
    options: Mapping | None = None,  # options = settings (option units) - extension options from Python that take precedence over the file - type Mapping | None
) -> (
    Experiment  # return = experiment (1) - copy with its own source record and an empty case Config cache - type Experiment
):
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
    experiment: str | Path | Config | Experiment | None = None,  # experiment = input (1) - YAML path, preset name, resolved Config or loaded Experiment to run - type str | Path | Config | Experiment | None
    *,
    config: str | Path | Config | Experiment | None = None,  # config = input (1) - legacy keyword for the same input; supply it or experiment, not both - type str | Path | Config | Experiment | None
    overrides: Mapping[str, Any] | Iterable[str] | None = None,  # overrides = replacements (field units) - {path: value} mapping or path=value arguments, read once even from a one-pass iterator - type Mapping[str, Any] | Iterable[str] | None
    alts: Mapping[str, str] | Iterable[str] | None = None,  # alts = choices (1) - alternative name per config path as a mapping or path=name arguments - type Mapping[str, str] | Iterable[str] | None
    options: Mapping | None = None,  # options = settings (option units) - extension options from Python that take precedence over the file, such as {"n_threads": 4} - type Mapping | None
    kind: str | None = None,  # kind = protocol (1) - current or retired experiment.kind name that replaces the file's kind, or None to keep it - type str | None
    runs_dir: str | Path | None = None,  # runs_dir = directory (1) - parent folder for saved runs, or None for $MRM_RUNS_DIR or ./runs - type str | Path | None
    write: bool = True,  # write = save (1) - whether to write a run directory, or only return the result in memory - type bool scalar
    argv: Sequence[str] | None = None,  # argv = arguments (1) - command recorded in the manifest, or None for sys.argv - type Sequence[str] | None
    log: Callable[[str], None] | None = None,  # log = progress (1) - writer for one progress line, or None for standard error - type Callable[[str], None] | None
    rerun_of: str | None = None,  # rerun_of = run_id (1) - identifier of the reproduced run recorded in the manifest, or None for an original run - type str | None
) -> (
    ExperimentResult  # return = result (mixed units) - case results, summary, report, decision, status, wall time in s and run directory - type ExperimentResult
):
    # The package-level entry point historically accepted config=, and the simulator accepted experiment=.
    # Both forms identify the same input. Reject ambiguous calls before copying or running a case.
    if config is not None:
        # Two inputs would leave it unclear which experiment to run.
        if experiment is not None:
            raise TypeError("supply a single experiment input")
        experiment = config
    # Neither keyword names an experiment to load.
    if experiment is None:
        raise TypeError("supply an experiment file or configuration")
    # Progress lines go to standard error unless the caller supplies a writer.
    log = log or _io_print_progress
    ov = _packing_run_overrides(overrides, kind)
    # Load the experiment with the combined overrides, alternatives and Python options.
    exp = _assembly_experiment(experiment, ov or None, alts, options)
    from dataclasses import replace
    exp = replace(exp, record_replay=bool(write and exp.source.get("formats")))
    # Wall time in s is measured from here until the protocol returns.
    t0 = time.perf_counter()
    # The UTC start time names the run directory and becomes the manifest's created_utc.
    started = datetime.datetime.now(datetime.timezone.utc)
    # The first eight hexadecimal digits of the experiment hash identify the run in progress lines and its directory name.
    log(f"mrm experiment {exp.helper_experiment_name}: kind {exp.helper_experiment_kind}, hash {exp.helper_experiment_fingerprint[:8]}")
    from mrm.sim import manifest
    # Capture code and environment details at run start so edits during a long run cannot change the recorded provenance.
    state0 = {"git": manifest.io_git_identity(), "environment": manifest.io_numerical_environment()} if write else {}
    # The protocol returns its summary, case results, report lines, acceptance decision, status and extra data.
    summary, results, lines, passed, status, extra = _KIND_RUNNERS[exp.helper_experiment_kind](exp, log)
    wall = time.perf_counter() - t0
    # A protocol with acceptance criteria states PASS or FAIL at the head of the report.
    if passed is not None:
        # The result line follows the Q1 caveat when the report opens with it.
        lines.insert(1 if lines and lines[0] == Q1_CAVEAT else 0, f"RESULT: {'PASS' if passed else 'FAIL'}")
    elif status != "ok":
        # Without a decision, a status other than ok, such as refused, takes the same place after any Q1 caveat.
        lines.insert(1 if lines and lines[0] == Q1_CAVEAT else 0, f"RESULT: {status.upper()}")
    # Close the report with the wall time in s and a final newline.
    lines.append(f"wall time {wall:.1f} s")
    report = "\n".join(lines) + "\n"
    cases = {r.label: r for r in results}
    # The result has no run directory until one is written.
    res = ExperimentResult(kind=exp.helper_experiment_kind, name=exp.helper_experiment_name, experiment_hash=exp.helper_experiment_fingerprint, cases=cases, summary=summary,
                           report=report, passed=passed, status=status, run_dir=None, wall_s=wall, extra=extra)
    # Without a run directory the result is returned in memory only.
    if write:
        # The result records where its files were written, and the path is reported as progress.
        res.run_dir = _io_write_run_directory(exp, res, started, argv, rerun_of, runs_dir, state0)
        log(f"run directory: {res.run_dir}")
    return res


# the run directory
# the metrics without the histograms (they go to trace.h5 only).
def _helper_metrics_without_histograms(
    m: Mapping,  # m = metrics (metric units) - scores of one case keyed by metric name - type Mapping
) -> (
    dict  # return = metrics (metric units) - the same scores without the two histogram entries - type dict
):
    out = {}
    # Copy every score except the histograms, which are stored in trace.h5 instead.
    for k, v in m.items():
        # The detuning histogram and the excursion run histogram stay out of metrics.json.
        if k in ("detuning_histogram", "excursion_run_hist_log2"):
            continue
        out[k] = v
    return out


# mrm.sim.manifest.io_run_artifacts over the experiment's Config and every case Config it built (union by file - `used_by` merged, `selected` when any case selects a value from the file).
def _helper_merged_case_artefacts(
    exp: Experiment,  # exp = experiment (1) - loaded experiment and the case Configs cached while it ran - type Experiment
) -> (
    list[dict]  # return = files (1) - one source file record per path with merged used_by, selected and mismatch fields, sorted by file - type list[dict]
):
    from mrm.sim import manifest
    merged: dict[str, dict] = {}
    # The experiment's own Config and each cached corner or sweep-point Config can select different files.
    for cfg in [exp.cfg, *exp._cache.values()]:
        # Each record names one source file and the parameters that use it.
        for a in manifest.io_run_artifacts(cfg):
            e = merged.get(a["file"])
            # The first record of a file is copied, so later merges leave the original list unchanged.
            if e is None:
                merged[a["file"]] = dict(a, used_by=list(a["used_by"]))
                # A newly listed file has nothing to merge yet.
                continue
            # A file is selected when any case selects a value from it.
            e["selected"] = bool(e["selected"] or a["selected"])
            e["used_by"] += [u for u in a["used_by"] if u not in e["used_by"]]
            # A mismatch means the stored input no longer matches the bytes seen when the model loaded it.
            if a.get("mismatch"):
                e["mismatch"] = True
    return [merged[k] for k in sorted(merged)]


# write the run directory and return its path.
# write copied inputs, experiment.resolved.yaml, manifest.json, metrics.json, trace.h5 and report.txt.
# write convergence.json when available.
# `state0` holds code and environment details captured at run start, so edits during a long run cannot change its recorded provenance.
def _io_write_run_directory(
    exp: Experiment,  # exp = experiment (1) - loaded experiment with its device, options, source record and cached case Configs - type Experiment
    res: ExperimentResult,  # res = result (mixed units) - finished experiment whose manifest field is filled here - type ExperimentResult
    started: datetime.datetime,  # started = time (UTC) - clock reading at run start that names the directory and sets created_utc - type datetime.datetime
    argv: Sequence[str] | None,  # argv = arguments (1) - command recorded in the manifest, or None for sys.argv - type Sequence[str] | None
    rerun_of: str | None,  # rerun_of = run_id (1) - identifier of the reproduced run, or None for an original run - type str | None
    runs_dir: str | Path | None,  # runs_dir = directory (1) - parent folder for saved runs, or None for $MRM_RUNS_DIR or ./runs - type str | Path | None
    state0: Mapping | None = None,  # state0 = provenance (1) - git and environment records captured at run start, or None to read them now - type Mapping | None
) -> (
    Path  # return = directory (1) - new run directory whose manifest has been published - type Path
):
    from mrm.sim import manifest
    # The directory name joins the UTC start time and the first eight hash digits.
    d = manifest.io_create_run_directory(runs_dir, exp.helper_experiment_fingerprint[:8], now=started)
    run_id = d.name
    src = exp.source
    inputs = []
    # Only an experiment loaded from a file has input copies to save.
    if src.get("path"):
        copies = src.get("input_copies")
        if copies is None:
            # A manually constructed experiment may only have an entry path.
            _, _, inputs_from_path = io_prepare_experiment_inputs(Path(src["path"]))
            copies = inputs_from_path.copies
        # Save each copied input under inputs/ and list its original path and SHA-256 in the manifest.
        for c in copies:
            # Write the text captured when the experiment loaded, not the current file on disk.
            (d / "inputs" / c["name"]).write_text(c["text"])
            e = {"file": f"inputs/{c['name']}", "original": c["original"], "sha256": c["sha256"]}
            # A corner file also records its corner name, so a rerun can restore it.
            if c.get("corner") is not None:
                e["corner"] = c["corner"]
            inputs.append(e)
    # resolved YAML includes config provenance, resolved options and source details
    import yaml
    tree = exp.cfg.packing_device_tree()
    tree.setdefault("experiment", {})
    # Write each extension option at its resolved value, including defaults the file omitted.
    for k, v in exp.helper_resolved_extension_options().items():
        tree["experiment"][k] = manifest.packing_json_value(v["value"])
    tree["_source"] = {"files": list(exp.cfg.files), "overrides": list(src.get("overrides") or []),
                       "alts": dict(src.get("alts") or {}), "options_given": sorted(
                           k for k, v in exp.helper_resolved_extension_options().items() if v["given"])}
    # A two-line header names the file's contents and its writer.
    (d / "experiment.resolved.yaml").write_text(
        "# experiment.resolved.yaml: every config leaf with its provenance, the resolved experiment\n"
        "# options and the source; written by mrm.sim.experiment\n"
        + yaml.safe_dump(manifest.packing_json_value(tree), sort_keys=True, default_flow_style=None, width=120))
    # include artefacts from every case because corners and sweep points can select different thermal ROMs
    arts = _helper_merged_case_artefacts(exp)
    # List each distinct case Config hash once, in sorted order.
    case_hashes = sorted({r.manifest_inputs.get("case_config_hash") for r in res.cases.values()
                          if r.manifest_inputs.get("case_config_hash")})
    man = {
        **(exp.source.get("formats") or {}),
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
    # Save convergence evidence when the protocol produced it, and point the manifest to that file.
    if "convergence" in res.extra:
        # The protocol's convergence evidence is saved unchanged as convergence.json.
        manifest.io_write_run_json(d / "convergence.json", res.extra["convergence"])
        # The validated factor is read from the top level of the evidence, or else from its certificate.
        man["convergence"] = {"file": "convergence.json",
                              "max_validated_factor": res.extra["convergence"].get("max_validated_factor")
                              if "max_validated_factor" in res.extra["convergence"]
                              else (res.extra["convergence"].get("certificate") or {}).get("max_validated_factor")}
    # The result keeps the manifest, and metrics.json stores each case's scores without the histograms.
    res.manifest = man
    manifest.io_write_run_json(d / "metrics.json", {"kind": exp.helper_experiment_kind, "name": exp.helper_experiment_name, "status": res.status,
                                       "passed": res.passed, "summary": res.summary,
                                       "cases": {lab: _helper_metrics_without_histograms(r.metrics) for lab, r in res.cases.items()}})
    groups: dict = {"metrics": {}, "trace": {}, "truth_final": {}, "self_reference": {}}
    # Each case becomes one entry in every trace.h5 group that has data for it.
    for lab, r in res.cases.items():
        # A slash in a case label would otherwise create an unintended nested HDF5 path.
        key = lab.replace("/", "|")
        # Scoring settings are already recorded in each case's manifest inputs as metrics_settings.
        mm = {k: v for k, v in r.metrics.items() if k != "settings"}
        groups["metrics"][key] = mm
        # Only a case that recorded channels adds trace arrays, as time in s and value pairs.
        if r.trace:
            groups["trace"][key] = {k: {"t_s": v["t_s"], "value": v["value"]} for k, v in r.trace.items()}
        # Save the final plant truth only for a case that returned it.
        if r.truth_final:
            groups["truth_final"][key] = r.truth_final
        # A self-reference pre-run adds each ring's reference detuning in pm and monitor current in A.
        if r.reference is not None:
            groups["self_reference"][key] = {"d_ref_pm": r.reference["d_ref_pm"],
                                             "i_monitor_ref_a": r.reference["i_monitor_ref_a"]}
    # A locked steady-state survey adds its saved arrays as a separate group.
    if "locked_steady_state" in res.extra:
        groups["locked_steady_state"] = res.extra["locked_steady_state"]
    # trace.h5 also carries the run id, kind and experiment hash as attributes.
    manifest.io_write_trace(d / "trace.h5", groups, attrs={"run_id": run_id, "kind": exp.helper_experiment_kind,
                                                      "experiment_hash": exp.helper_experiment_fingerprint})
    (d / "report.txt").write_text(res.report)
    # A published v2 manifest promises a complete nominal replay, even if a score missed its target.
    if exp.record_replay and res.status != "refused":
        from webviz.recording import write_replay
        man["replay"] = write_replay(d, exp, res, man)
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
    run_dir: str | Path,  # run_dir = directory (1) - saved run directory containing the manifest and copied inputs to reproduce - type str | Path
    *,
    runs_dir: str | Path | None = None,  # runs_dir = directory (1) - parent folder for the new run, or None for $MRM_RUNS_DIR or ./runs - type str | Path | None
    write: bool = True,  # write = save (1) - whether to write a new run directory with rerun_of set to the original id - type bool scalar
    compare: bool = True,  # compare = check (1) - whether to compare every trace.h5 array bit for bit when a new directory is written - type bool scalar
    log: Callable[[str], None] | None = None,  # log = progress (1) - writer for one progress line, or None for standard error - type Callable[[str], None] | None
    allow_changed_config: bool = False,  # allow_changed_config = permit (1) - whether a changed experiment hash only warns instead of raising - type bool scalar
) -> tuple[
    ExperimentResult,  # return[0] = result (mixed units) - outcome of the repeated run - type ExperimentResult
    dict | None,  # return[1] = comparison (native units) - exact-reproduction decision with differing or missing paths, or None without a comparison - type dict | None
]:
    from mrm.sim import manifest
    # Progress lines go to standard error unless the caller supplies a writer.
    log = log or _io_print_progress
    # Read the recorded manifest and the list of copied inputs from the run directory.
    d = Path(run_dir)
    old = manifest.io_read_run(d)
    man = old["manifest"]
    src = man.get("source") or {}
    ins = src.get("inputs") or []
    # A run made from a Config without a source file has no copied experiment to reload.
    if not ins:
        raise ExperimentError(f"{d}: the run has no copied experiment file (it was run from a Config without a "
                              f"source file); it cannot be rerun")
    # The entry file is copied first, so inputs[0] always starts a rerun.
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
            # Without a recorded list of given options, a value that differs from the default counts as given.
            explicit = key in given if given is not None else value != _EXTENSION_BY_NAME[key].default
            # A given option keeps its recorded value. An implicit default is passed as None.
            opts[key] = value if explicit else None
    # Map each copied corner file back to its recorded corner name for the reload.
    corner_files = {e["corner"]: d / e["file"] for e in ins if e.get("corner") is not None}
    exp = io_load_experiment(path, overrides=src.get("overrides") or None, alts=src.get("alts") or None,
                             corner_files=corner_files, options=opts)
    conv = d / "convergence.json"
    # A rerun takes a reused certificate from the original run's own convergence.json.
    if exp.helper_extension_option("convergence_certificate") and conv.exists():
        # Read the convergence record the original run wrote.
        with open(conv) as f:
            cj = json.load(f)
        if cj.get("certificate") and "from" in cj:      # the reused certificate, as the run recorded it
            exp.source["certificate"] = cj["certificate"]
    man_kind = KIND_ALIASES.get(man.get("kind"), man.get("kind"))      # a run recorded under an old kind name
    # A rerun must use the protocol that the original run used.
    if exp.helper_experiment_kind != man_kind:
        raise ExperimentError(f"rerun: kind {exp.helper_experiment_kind} != recorded {man.get('kind')}")
    # A hash recorded under a retired kind name still identifies the same experiment.
    legacy = exp.helper_experiment_fingerprint != man.get("experiment_hash") and man.get("experiment_hash") in exp.helper_legacy_fingerprints()
    # Any other hash difference means the presets, artefacts or the loader changed since the run.
    if exp.helper_experiment_fingerprint != man.get("experiment_hash") and not legacy:
        msg = (f"rerun: experiment hash {exp.helper_experiment_fingerprint[:12]} != recorded {str(man.get('experiment_hash'))[:12]}: the "
               f"presets, artefacts or the loader changed since the run")
        # The changed experiment is refused unless the caller explicitly accepts it.
        if not allow_changed_config:
            raise ExperimentError(msg)
        # The caller accepted the change, so the rerun continues with a warning.
        log("WARNING " + msg)
    g_now, g_then = manifest.io_git_identity(), man.get("git") or {}
    # Different code can change rounding, so a bit-for-bit match is not guaranteed.
    if (g_now.get("commit"), g_now.get("diff_sha256")) != (g_then.get("commit"), g_then.get("diff_sha256")):
        # Warn with the recorded and current commit and dirty-diff digests.
        log(f"WARNING rerun: code differs from the run (commit {str(g_then.get('commit'))[:10]} dirty-diff "
            f"{str(g_then.get('diff_sha256'))[:10]} -> {str(g_now.get('commit'))[:10]} "
            f"{str(g_now.get('diff_sha256'))[:10]}); a bit-for-bit match is not guaranteed")
    # Numerical-library versions can also change rounding.
    env_now, env_then = manifest.io_numerical_environment(), man.get("environment") or {}
    # Check each code and library version listed in CODE_ENVIRONMENT.
    for k in manifest.CODE_ENVIRONMENT:
        if k in env_then and env_now.get(k) != env_then[k]:
            # Warn only about a version the run recorded and that differs now.
            log(f"WARNING rerun: {k} {env_then.get(k)} -> {env_now.get(k)}")
    # Run the reloaded experiment, recording the original run id and the rerun command.
    res = io_run_experiment(exp, runs_dir=runs_dir, write=write, log=log, rerun_of=man.get("run_id"),
              argv=["mrm", "rerun", str(d)])
    cmp = None
    # The comparison reads the new run directory, so it needs write as well as compare.
    if compare and write:
        # a run recorded under an old kind name - its hash was checked above (helper_legacy_fingerprints) - the new run records the new hash
        cmp = manifest.validation_run_reproduction(d, res.run_dir, ignore=("@experiment_hash",) if legacy else ())
        if cmp["identical"]:
            # Every compared trace quantity matched bit for bit.
            log("rerun: bit-for-bit IDENTICAL")
        elif not cmp["trace_present"]:
            # Without trace data in both runs the comparison cannot be completed.
            log("rerun: comparison incomplete. At least one run has no comparable trace data.")
        else:
            # Otherwise report how many recorded quantities differ or are missing, and list the first five.
            changed = [*cmp["differing"], *cmp["only_in_a"], *cmp["only_in_b"]]
            log(f"rerun: {len(changed)} recorded quantities changed or were missing. First differences: {changed[:5]}")
        # Save the comparison beside the new run, naming the original directory.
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
    experiment: str | Path | Config | Experiment,  # experiment = input (1) - YAML path, preset name, resolved Config or loaded Experiment to estimate - type str | Path | Config | Experiment
    *,
    overrides: Mapping[str, Any] | Iterable[str] | None = None,  # overrides = replacements (field units) - {path: value} mapping or path=value arguments, read once even from a one-pass iterator - type Mapping[str, Any] | Iterable[str] | None
    alts: Mapping[str, str] | Iterable[str] | None = None,  # alts = choices (1) - alternative name per config path as a mapping or path=name arguments - type Mapping[str, str] | Iterable[str] | None
    kind: str | None = None,  # kind = protocol (1) - experiment.kind name that replaces the file's kind, or None to keep it - type str | None
    options: Mapping | None = None,  # options = settings (option units) - extension options from Python that take precedence over the file, such as {"n_threads": 4} - type Mapping | None
) -> (
    dict  # return = estimate (mixed units) - per-case rows and totals of ticks, world-ticks, wall time in s and peak RAM in GB, with the cost basis - type dict
):
    from mrm.control.api import CompiledController
    ov = _packing_run_overrides(overrides, kind)
    # Load the experiment as io_run_experiment would, with the combined overrides.
    exp = _assembly_experiment(experiment, ov or None, alts, options)
    # Measured engine costs convert ticks and worlds to seconds and gigabytes.
    perf = PERF_REFERENCE
    cfg = exp.cfg
    # The base device's plant tick in s, substep policy and controller rate in Hz head the estimate.
    dt = float(cfg.helper_device_value("sim.dt_plant_s"))
    policy = str(cfg.helper_device_value("sim.substep_policy", "fixed"))
    rate = cfg.helper_device_value("controller_interface.update_rate_hz")
    n_threads = exp.helper_thread_count
    rows = []
    # Plan the same cases the run would execute.
    cases = assembly_experiment_cases(exp)
    accelerated = validation_experiment_cases(exp, cases)
    # Without a certificate, a compressed run performs the convergence experiment first.
    if accelerated is not None and not exp.helper_extension_option("convergence_certificate"):
        # The convergence cases are placed before the planned cases.
        from mrm.sim.experiments.compression import assembly_convergence_cases
        cases = assembly_convergence_cases(exp, cases[0], accelerated) + cases
    for c in cases:
        # each case can have a different controller and update rate.
        cfg_c, entry, _, _ = assembly_case_inputs(exp, c)
        # A case without a controller entry runs open loop.
        ctrl = assembly_case_controller(entry) if entry else None
        rate_c = cfg_c.helper_device_value("controller_interface.update_rate_hz")
        policy_c = str(cfg_c.helper_device_value("sim.substep_policy", "fixed"))
        # Label the controller path, since only a Python controller adds a cost per controller edge.
        path = "open" if ctrl is None else ("compiled" if isinstance(ctrl, CompiledController) else "python")
        case_tick_s = float(cfg_c.helper_device_value("sim.dt_plant_s"))
        # Convert the case duration in s to whole plant ticks.
        n_ticks = validation_duration_ticks(c.duration_s, case_tick_s, "experiment.duration_s")
        # A self-reference pre-run adds its own ticks, 0.02 s by default. Without one there are none.
        pre_ticks = validation_duration_ticks(float(c.self_reference.get("duration_s", 0.02)), case_tick_s,
                                              "experiment.self_reference.duration_s") if c.self_reference is not None else 0
        # B is the number of worlds simulated together in this case.
        B = int(c.batch)
        # estimate wall time per tick in us from the larger of two limits - aggregate throughput and the serial groups of worlds assigned to each thread
        us_per_tick = max(B * perf["us_per_world_tick_parallel"],
                          math.ceil(B / n_threads) * perf["us_per_tick_b1_fixed"])
        # Only a Python controller pays per edge. Edges are the simulated seconds times the update rate in Hz.
        edges = (n_ticks + pre_ticks) * case_tick_s * float(rate_c) if (rate_c and path == "python") else 0.0
        # Python controller time in s is the edge count times a per-edge cost in us that grows with B.
        t_py = edges * (perf["python_us_per_edge"] + perf["python_us_per_edge_per_world"] * B) * 1e-6
        # Setup in s is paid again for a self-reference pre-run. A warm start adds the locked steady-state solve per world.
        t_setup = perf["setup_s"] * (2 if c.self_reference is not None else 1) + (
            perf["locked_steady_state_s_per_point_world"] * B * (2 if c.self_reference is not None else 1)
            if c.start == "warm" else 0.0)
        # Case wall time in s is the plant ticks at us_per_tick, plus Python controller and setup time.
        wall = (n_ticks + pre_ticks) * us_per_tick * 1e-6 + t_py + t_setup
        # Use the case's explicit records, the standard records when it asks for the default, or none.
        rec = c.record if c.record is not None else (assembly_standard_records(n_ticks, helper_case_controller_ticks(cfg_c))
                                                     if c.record_default else [])
        # N is the ring count of this case's device.
        N = cfg_c.helper_ring_count
        # The float64 trace holds one value per complete window, world and ring. This estimate excludes the window accumulators and counters.
        rec_bytes = sum((n_ticks // r.decimation) * B * N * 8 for r in rec)
        # Peak RAM in GB is the base, per-world MB including any histogram cost, and the recordings.
        ram = (perf["ram_base_gb"]
               + B * (perf["ram_mb_per_world"]
                      + (perf["ram_mb_per_world_histogram"] if exp.helper_extension_option("histogram") else 0.0)) / 1e3
               + rec_bytes / 1e9)
        # controller_edges counts the edges of any controller, while only Python edges add time.
        rows.append({"case": c.label, "B": B, "ticks": n_ticks, "dt_s": case_tick_s, "pre_ticks": pre_ticks,
                     "controller": None if entry is None else entry["name"], "path": path,
                     "controller_edges": int(round((n_ticks + pre_ticks) * case_tick_s * float(rate_c))) if rate_c and ctrl
                     else 0, "policy": policy_c, "start": c.start, "records": len(rec),
                     "record_mb": rec_bytes / 1e6, "ram_gb": ram, "wall_s": wall})
    # A locked steady-state survey solves a grid of operating points instead of running plant ticks.
    if exp.helper_experiment_kind == "locked_steady_state":
        g = exp.helper_sweep_grid
        # A and V count the ambient points in C and bias points in V, by default 0 to 105 C in 5 C steps and 1 to 3.75 V in 0.25 V steps.
        A = len(g.get("ambient_c", np.arange(0.0, 105.0 + 1e-9, 5.0)))
        V = len(g.get("bias_v", np.arange(1.0, 3.75 + 1e-9, 0.25)))
        # Survey wall time in s is the points times the worlds times the measured cost per point and world.
        wall = A * V * exp.helper_batch_size * perf["locked_steady_state_s_per_point_world"]
        # The nominal survey and each requested corner add one row with the same cost.
        for lab in ["locked_steady_state"] + [f"locked_steady_state/corner/{cn}" for cn, _ in helper_experiment_corners(exp, ())]:
            # Survey memory in GB is the base plus the per-world MB.
            rows.append({"case": lab, "B": exp.helper_batch_size, "ticks": 0, "points": A * V, "path": "static",
                         "ram_gb": perf["ram_base_gb"] + exp.helper_batch_size * perf["ram_mb_per_world"] / 1e3,
                         "wall_s": wall})
    from mrm.sim import kernel
    cache = Path(kernel.__file__).parent / "__pycache__"  # the numba disk cache of the kernel
    # A kernel index file in the numba cache means compilation is skipped. A missing cache directory is cold.
    warm = any(p.name.startswith("kernel.") and p.suffix == ".nbi" for p in cache.iterdir()) if cache.is_dir() \
        else False
    # A cold cache adds the measured compile time in s.
    total = sum(r["wall_s"] for r in rows) + (0.0 if warm else perf["cold_compile_s"])
    ram = max([r["ram_gb"] for r in rows] + [0.0])
    # Peak RAM in GB is the largest case or the cold compile peak, plus all recordings.
    ram_total = (max(ram, perf["cold_compile_gb"] if not warm else 0.0)
                 + sum(r.get("record_mb", 0.0) for r in rows) / 1e3)
    # The basis text states the measured costs behind the estimate and the numba cache state.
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
