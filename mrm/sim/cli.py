# connect experiment commands to loading, estimation, execution, and rerun checks.
# `mrm run` uses the file's experiment kind.
# sweep, mc, compare, and robust force their named kind.
# acceptance processes the selected experiment files and reports their criteria.
# rerun reproduces a saved directory and compares arrays unless comparison is disabled.
# for example, run `mrm run experiments/examples/a1_pi_lock.yaml` or `mrm acceptance experiments/acceptance/a1_slide10_aggressor.yaml`.
# shared options select overrides, alternatives, threads, and output location.
# dry-run estimates worlds, ticks, memory, and wall time without running cases.
# JSON output selects the machine-readable summary instead of the text report.
# exit zero indicates completion with the relevant checks passed.
# exit one reports a failed criterion, rejected run, reproduction mismatch, or execution error.
# exit two reports invalid command-line usage.
# register_cli adds these handlers to the main CLI registry.

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

__all__ = ["register_cli", "format_estimate"]

# command -> (the experiment kind it forces, or None for the file's own kind - help text)
_KIND_COMMANDS = {
    "run": (None, "run an experiment file (the kind it declares: run, sweep, mc, compare, robust, acceptance, "
                  "locked_steady_state) and write runs/<UTC>_<hash8>/"),
    "sweep": ("sweep", "run an experiment as a sweep over experiment.grid"),
    "mc": ("mc", "run an experiment as a Monte Carlo over experiment.n_mc worlds (metrics only)"),
    "compare": ("compare", "compare controllers: nominal, named corners, Latin-hypercube worlds, rank stability"),
    "robust": ("robust", "one controller over the nominal world, the named corners and Latin-hypercube worlds"),
}


# the options shared by run, sweep, mc, compare, robust and acceptance.
def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="PATH=VALUE",
                   help="override a config key or an experiment option (repeatable)")
    p.add_argument("--alt", dest="alts", action="append", default=[], metavar="PATH=NAME",
                   help="select an alternative of a leaf or pin an uncertainty entry (repeatable)")
    p.add_argument("--runs-dir", default=None, help="where run directories go (default $MRM_RUNS_DIR or ./runs)")
    p.add_argument("--threads", type=int, default=None, help="kernel worker threads (experiment.n_threads)")
    p.add_argument("--no-write", action="store_true", help="do not write a run directory")
    p.add_argument("--quiet", action="store_true", help="no progress lines")
    p.add_argument("--json", action="store_true", help="print the summary as JSON instead of the report")


# arguments of run, sweep, mc, compare and robust.
def _setup_kind(p: argparse.ArgumentParser) -> None:
    p.add_argument("experiment", help="experiment YAML file (or preset name)")
    _common(p)
    p.add_argument("--dry-run", action="store_true",
                   help="print B, step counts, estimated RAM and wall time of every case; run nothing")


# arguments of acceptance.
def _setup_acceptance(p: argparse.ArgumentParser) -> None:
    p.add_argument("experiments", nargs="*", help="acceptance experiment files")
    p.add_argument("--all", action="store_true", help="every experiments/acceptance/*.yaml of the repository")
    _common(p)
    p.add_argument("--dry-run", action="store_true", help="estimate only")


# arguments of rerun.
def _setup_rerun(p: argparse.ArgumentParser) -> None:
    p.add_argument("run_dir", help="a run directory runs/<UTC>_<hash8>")
    p.add_argument("--runs-dir", default=None, help="where the new run directory goes (default: beside the old one)")
    p.add_argument("--no-compare", action="store_true", help="do not compare with the original run")
    p.add_argument("--allow-changed-config", action="store_true",
                   help="run even when the experiment hash differs from the recorded one (presets or artefacts "
                        "changed); the comparison then reports the differences")
    p.add_argument("--quiet", action="store_true", help="no progress lines")


# format per-case dry-run costs, totals, and the stated basis of the estimate.
def format_estimate(est: dict) -> str:
    lines = [f"dry run: {est['experiment']} (kind {est['kind']}, hash {est['experiment_hash'][:8]}), dt "
             f"{est['dt_s']:g} s, substep policy {est['substep_policy']}, controller rate "
             f"{est['controller_rate_hz']} Hz, {est['n_threads']} threads",
             "| case | B | ticks | self-ref ticks | controller (path) | edges | start | records (MB) | RAM (GB) | "
             "wall (s) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for case in est["cases"]:
        lines.append(f"| {case['case']} | {case['B']} | {case.get('ticks', 0)} | {case.get('pre_ticks', 0)} | "
                     f"{case.get('controller') or '-'} ({case.get('path')}) | {case.get('controller_edges', 0)} | "
                     f"{case.get('start', '-')} | {case.get('record_mb', 0.0):.1f} | {case['ram_gb']:.2f} | "
                     f"{case['wall_s']:.1f} |")
    lines.append(f"total: {est['total_ticks']} ticks ({est['world_ticks']} world-ticks); estimated wall time "
                 f"{est['est_wall_s']:.0f} s ({est['est_wall_s'] / 3600:.2f} h); estimated peak RAM "
                 f"{est['est_peak_ram_gb']:.2f} GB")
    lines.append(est["basis"])
    return "\n".join(lines)


# reconstruct the supported parsed command options for the saved run manifest.
def _argv(args) -> list[str]:
    out = ["mrm", str(getattr(args, "command", "?"))]
    for k in ("experiment", "run_dir"):
        if getattr(args, k, None):
            out.append(str(getattr(args, k)))
    out += [str(x) for x in getattr(args, "experiments", []) or []]
    out += [f"--set={o}" for o in getattr(args, "overrides", []) or []]
    out += [f"--alt={a}" for a in getattr(args, "alts", []) or []]
    for flag in ("all", "dry_run", "no_write", "no_compare", "allow_changed_config"):
        if getattr(args, flag, False):
            out.append("--" + flag.replace("_", "-"))
    for opt in ("runs_dir", "threads"):
        if getattr(args, opt, None) is not None:
            out.append(f"--{opt.replace('_', '-')}={getattr(args, opt)}")
    return out


# extension options from the command line (--threads).
def _options(args) -> dict:
    return {"n_threads": args.threads} if getattr(args, "threads", None) else {}


# the progress printer (to stderr. silent with --quiet).
def _log(args):
    if getattr(args, "quiet", False):
        return lambda s: None
    return lambda s: print(s, file=sys.stderr, flush=True)


# print the report (or the summary as JSON with --json) and the run directory.
def _report(
    res,
    args,
) -> None:
    if args.json:
        from mrm.sim.manifest import packing_json_value
        print(json.dumps(packing_json_value({"status": res.status, "passed": res.passed, "run_dir": res.run_dir,
                                      "summary": res.summary}), indent=1))
    else:
        print(res.report, end="")
        if res.run_dir:
            print(f"run directory: {res.run_dir}")


# build a command handler with an optional forced experiment kind.
# validate alternatives first.
# then estimate without running, or execute and report the result.
# convert usage and experiment errors to the CLI exit codes.
def _assembly_make_kind_runner(kind: str | None):
    def _run(args) -> int:
        from mrm.sim import experiment
        try:
            _alts(args.alts)
        except _UsageError as e:
            print(f"usage error: {e}", file=sys.stderr)
            return 2
        try:
            if args.dry_run:
                estimate = experiment.assembly_run_estimate(args.experiment, overrides=args.overrides or None, alts=_alts(args.alts),
                                          kind=kind, options=_options(args))
                print(format_estimate(estimate))
                return 0
            result = experiment.io_run_experiment(args.experiment, overrides=args.overrides or None, alts=_alts(args.alts),
                                 options=_options(args), kind=kind, runs_dir=args.runs_dir, write=not args.no_write,
                                 argv=_argv(args), log=_log(args))
        except (experiment.ExperimentError, ValueError, KeyError, TypeError, NotImplementedError,
                FileNotFoundError) as e:
            print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
            return 1
        _report(result, args)
        return 0 if result.status == "ok" else 1
    return _run


# a command-line usage error (exit code 2).
class _UsageError(Exception):
    pass


# {path — name} from the --alt PATH=NAME items (None when there are none).
def _alts(items):
    if not items:
        return None
    out = {}
    for item in items:
        if "=" not in item:
            raise _UsageError(f"--alt {item!r}: expected PATH=NAME")
        path, name = item.split("=", 1)
        out[path.strip()] = name.strip()
    return out


# run selected experiment files and print a pass/fail table with failed criteria.
# all adds repository acceptance files.
# dry-run estimates each selected file.
# continue after one file fails so the table covers the remaining selections.
def _run_acceptance(args) -> int:
    from mrm.sim import experiment
    from mrm.sim.manifest import REPO_ROOT
    files = list(args.experiments)
    if args.all:
        files += sorted(str(p) for p in (REPO_ROOT / "experiments" / "acceptance").glob("*.yaml"))
    if not files:
        print("error: give acceptance files or --all", file=sys.stderr)
        return 2
    try:
        _alts(args.alts)
    except _UsageError as e:
        print(f"usage error: {e}", file=sys.stderr)
        return 2
    rows = []
    exit_code = 0
    for f in files:
        try:
            if args.dry_run:
                estimate = experiment.assembly_run_estimate(f, overrides=args.overrides or None, alts=_alts(args.alts),
                                          options=_options(args))
                print(format_estimate(estimate))
                continue
            result = experiment.io_run_experiment(f, overrides=args.overrides or None, alts=_alts(args.alts), options=_options(args),
                                 runs_dir=args.runs_dir, write=not args.no_write,
                                 argv=_argv(args), log=_log(args))
        except (experiment.ExperimentError, ValueError, KeyError, TypeError, NotImplementedError,
                FileNotFoundError) as e:
            print(f"error: {f}: {type(e).__name__}: {e}", file=sys.stderr)
            rows.append((Path(f).stem, "ERROR", str(e)[:80], None))
            exit_code = 1
            continue
        if not args.quiet:
            _report(result, args)
        failed = [c["id"] for c in (result.summary.get("criteria") or []) if not c["pass"]]
        rows.append((result.name, "PASS" if result.passed else ("FAIL" if result.passed is False else result.status.upper()),
                     ", ".join(failed), result.run_dir))
        if result.status != "ok":
            exit_code = 1
    if rows:
        print("\n| acceptance experiment | result | failed criteria | run directory |")
        print("|---|---|---|---|")
        for name, status, f, run_dir in rows:
            print(f"| {name} | {status} | {f or '-'} | {run_dir or '-'} |")
    return exit_code


# reproduce a saved run and report whether its stored arrays match exactly.
# return the comparison result unless comparison was disabled.
# report missing or differing arrays when a reproduced run does not match.
def _run_rerun(args) -> int:
    from mrm.sim import experiment
    run_dir = Path(args.run_dir)
    try:
        result, comparison = experiment.io_rerun_experiment(run_dir, runs_dir=args.runs_dir if args.runs_dir else run_dir.parent,
                                    compare=not args.no_compare, log=_log(args),
                                    allow_changed_config=args.allow_changed_config)
    except (experiment.ExperimentError, ValueError, KeyError, TypeError, NotImplementedError, FileNotFoundError) as e:
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(f"rerun of {run_dir.name}: {result.run_dir}")
    if comparison is None:
        return 0
    if comparison["identical"]:
        print(f"bit-for-bit identical ({comparison['n_compared']} datasets and attributes in trace.h5)")
        return 0
    if not comparison["trace_present"]:
        print("Comparison incomplete. At least one run has no comparable trace data.")
        return 1
    for label, key in (("Different values", "differing"), ("Only in the original", "only_in_a"),
                       ("Only in the rerun", "only_in_b")):
        paths = comparison[key]
        if paths:
            print(f"{label} ({len(paths)}): {', '.join(paths[:10])}")
    return 1


# one runner per command, made once (mrm.cli.assembly_register_command refuses a second, different run function for a name)
_RUNNERS = {name: _assembly_make_kind_runner(kind) for name, (kind, _) in _KIND_COMMANDS.items()}


# register run, sweep, mc, compare, robust, acceptance and rerun with `mrm.cli.assembly_register_command`.
def register_cli(register) -> None:
    for name, (kind, help_) in _KIND_COMMANDS.items():
        register(name, help_, _setup_kind, _RUNNERS[name])
    register("acceptance", "run acceptance experiment files (experiments/acceptance/*.yaml; each runs the kind it "
                           "declares and judges experiment.acceptance) and report pass / fail",
             _setup_acceptance, _run_acceptance)
    register("rerun", "reproduce a run from its directory and compare it bit for bit", _setup_rerun, _run_rerun)
