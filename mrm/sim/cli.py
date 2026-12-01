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
# assembly_register_experiment_commands adds these handlers to the main CLI registry.

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
import sys
from pathlib import Path
from typing import Any

__all__ = ["assembly_register_experiment_commands", "helper_format_dry_run_estimate"]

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
def _assembly_shared_experiment_options(
    p: argparse.ArgumentParser,  # p = parser (1) - subcommand parser that receives the shared options - type ArgumentParser
) -> None:  # return = None - add the shared options to p - type None
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="PATH=VALUE",
                   help="override a config key or an experiment option (repeatable)")
    p.add_argument("--alt", dest="alts", action="append", default=[], metavar="PATH=NAME",
                   help="select an alternative of a leaf or pin an uncertainty entry (repeatable)")
    # the remaining options select threads, output location and the printed form.
    p.add_argument("--runs-dir", default=None, help="where run directories go (default $MRM_RUNS_DIR or ./runs)")
    p.add_argument("--threads", type=int, default=None, help="kernel worker threads (experiment.n_threads)")
    p.add_argument("--no-write", action="store_true", help="do not write a run directory")
    p.add_argument("--quiet", action="store_true", help="no progress lines")
    p.add_argument("--json", action="store_true", help="print the summary as JSON instead of the report")


# arguments of run, sweep, mc, compare and robust.
def _assembly_kind_options(
    p: argparse.ArgumentParser,  # p = parser (1) - subcommand parser for run, sweep, mc, compare or robust - type ArgumentParser
) -> None:  # return = None - add the experiment argument and options to p - type None
    p.add_argument("experiment", help="experiment YAML file (or preset name)")
    _assembly_shared_experiment_options(p)
    p.add_argument("--dry-run", action="store_true",
                   help="print B, step counts, estimated RAM and wall time of every case; run nothing")


# arguments of acceptance.
def _assembly_acceptance_options(
    p: argparse.ArgumentParser,  # p = parser (1) - subcommand parser for acceptance - type ArgumentParser
) -> None:  # return = None - add the acceptance file arguments and options to p - type None
    p.add_argument("experiments", nargs="*", help="acceptance experiment files")
    p.add_argument("--all", action="store_true", help="every experiments/acceptance/*.yaml of the repository")
    _assembly_shared_experiment_options(p)
    p.add_argument("--dry-run", action="store_true", help="estimate only")


# arguments of rerun.
def _assembly_rerun_options(
    p: argparse.ArgumentParser,  # p = parser (1) - subcommand parser for rerun - type ArgumentParser
) -> None:  # return = None - add the run directory argument and options to p - type None
    p.add_argument("run_dir", help="a run directory runs/<UTC>_<hash8>")
    p.add_argument("--runs-dir", default=None, help="where the new run directory goes (default: beside the old one)")
    p.add_argument("--no-compare", action="store_true", help="do not compare with the original run")
    p.add_argument("--allow-changed-config", action="store_true",
                   help="run even when the experiment hash differs from the recorded one (presets or artefacts "
                        "changed); the comparison then reports the differences")
    p.add_argument("--quiet", action="store_true", help="no progress lines")


# format per-case dry-run costs, totals, and the stated basis of the estimate.
def helper_format_dry_run_estimate(
    est: dict,  # est = estimate (mixed units) - per-case rows and totals of ticks, world-ticks, wall time in s and peak RAM in GB, with the cost basis - type dict
) -> (
    str  # return = report (1) - dry-run header, per-case table, totals and estimate basis as text lines - type str scalar
):
    # the header names the experiment, plant tick, substep policy, controller rate and thread count.
    lines = [f"dry run: {est['experiment']} (kind {est['kind']}, hash {est['experiment_hash'][:8]}), dt "
             f"{est['dt_s']:g} s, substep policy {est['substep_policy']}, controller rate "
             f"{est['controller_rate_hz']} Hz, {est['n_threads']} threads",
             "| case | B | ticks | self-ref ticks | controller (path) | edges | start | records (MB) | RAM (GB) | "
             "wall (s) |", "|---|---|---|---|---|---|---|---|---|---|"]
    # each case contributes one table row of its estimated costs.
    for case in est["cases"]:
        lines.append(f"| {case['case']} | {case['B']} | {case.get('ticks', 0)} | {case.get('pre_ticks', 0)} | "
                     f"{case.get('controller') or '-'} ({case.get('path')}) | {case.get('controller_edges', 0)} | "
                     f"{case.get('start', '-')} | {case.get('record_mb', 0.0):.1f} | {case['ram_gb']:.2f} | "
                     f"{case['wall_s']:.1f} |")
    # the totals also give the estimated wall time in hours.
    lines.append(f"total: {est['total_ticks']} ticks ({est['world_ticks']} world-ticks); estimated wall time "
                 f"{est['est_wall_s']:.0f} s ({est['est_wall_s'] / 3600:.2f} h); estimated peak RAM "
                 f"{est['est_peak_ram_gb']:.2f} GB")
    lines.append(est["basis"])
    return "\n".join(lines)


# reconstruct the supported parsed command options for the saved run manifest.
def _helper_manifest_argv(
    args: argparse.Namespace,  # args = options (1) - parsed command-line arguments of the chosen subcommand - type Namespace
) -> (
    list[str]  # return = argv (1) - reconstructed command recorded in the manifest - type list of str
):
    out = ["mrm", str(getattr(args, "command", "?"))]
    # the experiment file or run directory follows the command name.
    for k in ("experiment", "run_dir"):
        # each subcommand defines at most one of these positional arguments.
        if getattr(args, k, None):
            out.append(str(getattr(args, k)))
    out += [str(x) for x in getattr(args, "experiments", []) or []]
    out += [f"--set={o}" for o in getattr(args, "overrides", []) or []]
    out += [f"--alt={a}" for a in getattr(args, "alts", []) or []]
    # store_true options appear only when they were given.
    for flag in ("all", "dry_run", "no_write", "no_compare", "allow_changed_config"):
        # record each flag that was set.
        if getattr(args, flag, False):
            # argparse stores the dashed option under an underscored attribute name.
            out.append("--" + flag.replace("_", "-"))
    # valued options appear only when they differ from their None default.
    for opt in ("runs_dir", "threads"):
        # write the option in its dashed command-line form with its value.
        if getattr(args, opt, None) is not None:
            out.append(f"--{opt.replace('_', '-')}={getattr(args, opt)}")
    return out


# extension options from the command line (--threads).
def _helper_extension_options(
    args: argparse.Namespace,  # args = options (1) - parsed command-line arguments of the chosen subcommand - type Namespace
) -> (
    dict  # return = options (option units) - extension options from the command line, such as {"n_threads": 4} - type dict
):
    # without a nonzero --threads, the experiment file's thread count stays in effect.
    return {"n_threads": args.threads} if getattr(args, "threads", None) else {}


# discard one progress line (--quiet).
def _io_discard_progress_line(
    line: str,  # line = progress (1) - one progress line from the experiment - type str scalar
) -> None:  # return = None - the line is not written - type None
    return None


# write one progress line to stderr and flush it.
def _io_print_progress_line(
    line: str,  # line = progress (1) - one progress line from the experiment - type str scalar
) -> None:  # return = None - print the line to standard error - type None
    print(line, file=sys.stderr, flush=True)


# the progress printer (to stderr. silent with --quiet).
def _helper_select_progress_writer(
    args: argparse.Namespace,  # args = options (1) - parsed command-line arguments of the chosen subcommand - type Namespace
) -> (
    Callable[[str], None]  # return = log (1) - writer for one progress line - type Callable[[str], None]
):
    # --quiet discards progress lines.
    if getattr(args, "quiet", False):
        return _io_discard_progress_line
    return _io_print_progress_line


# print the report (or the summary as JSON with --json) and the run directory.
def _io_print_experiment_result(
    res: Any,  # res = result (mixed units) - case results, summary, report, decision, status, wall time in s and run directory - type ExperimentResult
    args: argparse.Namespace,  # args = options (1) - parsed command-line arguments of the chosen subcommand - type Namespace
) -> None:  # return = None - print the result to standard output - type None
    # --json selects the machine-readable summary instead of the text report.
    if args.json:
        from mrm.sim.manifest import packing_json_value
        print(json.dumps(packing_json_value({"status": res.status, "passed": res.passed, "run_dir": res.run_dir,
                                      "summary": res.summary}), indent=1))
    else:
        # the text report is followed by the run directory when one was written.
        print(res.report, end="")
        # run_dir is None when no run directory was written.
        if res.run_dir:
            print(f"run directory: {res.run_dir}")


# run one experiment command with an optional forced experiment kind.
# validate alternatives first.
# then estimate without running, or execute and report the result.
# convert usage and experiment errors to the CLI exit codes.
def _io_kind_command(
    args: argparse.Namespace,  # args = options (1) - parsed command-line arguments of the chosen subcommand - type Namespace
    kind: str | None,  # kind = protocol (1) - experiment kind forced by the command, or None to keep the file's kind - type str | None
) -> (
    int  # return = status (1) - 0 for completion with checks passed, 1 for a failure, 2 for invalid usage - type int scalar
):
    from mrm.sim import experiment
    # validate alternatives first.
    try:
        _helper_alternatives_by_path(args.alts)
    except _UsageError as e:
        # a malformed --alt item is invalid command-line usage.
        print(f"usage error: {e}", file=sys.stderr)
        # stop with exit two before loading the experiment.
        return 2
    # convert experiment errors to the CLI exit codes.
    try:
        # dry-run estimates worlds, ticks, memory, and wall time without running cases.
        if args.dry_run:
            estimate = experiment.assembly_run_estimate(args.experiment, overrides=args.overrides or None, alts=_helper_alternatives_by_path(args.alts),
                                      kind=kind, options=_helper_extension_options(args))
            print(helper_format_dry_run_estimate(estimate))
            # the estimate completed without running a case.
            return 0
        result = experiment.io_run_experiment(args.experiment, overrides=args.overrides or None, alts=_helper_alternatives_by_path(args.alts),
                             options=_helper_extension_options(args), kind=kind, runs_dir=args.runs_dir, write=not args.no_write,
                             argv=_helper_manifest_argv(args), log=_helper_select_progress_writer(args))
    except (experiment.ExperimentError, ValueError, KeyError, TypeError, NotImplementedError,
            FileNotFoundError) as e:
        # exit one reports an execution error.
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        # a failed experiment leaves no result to report.
        return 1
    _io_print_experiment_result(result, args)
    # exit one also reports a failed criterion or a refused run.
    return 0 if result.status == "ok" else 1


# `mrm run` - forward to the kind command with the kind listed for run in _KIND_COMMANDS.
def _io_run_command(
    args: argparse.Namespace,  # args = options (1) - parsed command-line arguments of the run subcommand - type Namespace
) -> (
    int  # return = status (1) - exit code of the kind command - type int scalar
):
    # the command table supplies the forced kind, or None for the file's own kind.
    return _io_kind_command(args, _KIND_COMMANDS["run"][0])


# `mrm sweep` - forward to the kind command with the kind listed for sweep in _KIND_COMMANDS.
def _io_sweep_command(
    args: argparse.Namespace,  # args = options (1) - parsed command-line arguments of the sweep subcommand - type Namespace
) -> (
    int  # return = status (1) - exit code of the kind command - type int scalar
):
    # the command table supplies the forced kind, or None for the file's own kind.
    return _io_kind_command(args, _KIND_COMMANDS["sweep"][0])


# `mrm mc` - forward to the kind command with the kind listed for mc in _KIND_COMMANDS.
def _io_mc_command(
    args: argparse.Namespace,  # args = options (1) - parsed command-line arguments of the mc subcommand - type Namespace
) -> (
    int  # return = status (1) - exit code of the kind command - type int scalar
):
    # the command table supplies the forced kind, or None for the file's own kind.
    return _io_kind_command(args, _KIND_COMMANDS["mc"][0])


# `mrm compare` - forward to the kind command with the kind listed for compare in _KIND_COMMANDS.
def _io_compare_command(
    args: argparse.Namespace,  # args = options (1) - parsed command-line arguments of the compare subcommand - type Namespace
) -> (
    int  # return = status (1) - exit code of the kind command - type int scalar
):
    # the command table supplies the forced kind, or None for the file's own kind.
    return _io_kind_command(args, _KIND_COMMANDS["compare"][0])


# `mrm robust` - forward to the kind command with the kind listed for robust in _KIND_COMMANDS.
def _io_robust_command(
    args: argparse.Namespace,  # args = options (1) - parsed command-line arguments of the robust subcommand - type Namespace
) -> (
    int  # return = status (1) - exit code of the kind command - type int scalar
):
    # the command table supplies the forced kind, or None for the file's own kind.
    return _io_kind_command(args, _KIND_COMMANDS["robust"][0])


# a command-line usage error (exit code 2).
class _UsageError(Exception):
    pass


# {path — name} from the --alt PATH=NAME items (None when there are none).
def _helper_alternatives_by_path(
    items: list[str] | None,  # items = choices (1) - --alt PATH=NAME arguments in command-line order - type list of str or None
) -> (
    dict[str, str] | None  # return = alts (1) - alternative name per config path, or None when no --alt was given - type dict[str, str] | None
):
    # without --alt items the experiment keeps its own alternatives.
    if not items:
        return None
    out = {}
    # each item selects one alternative for one path.
    for item in items:
        # an item without = has no path and name to separate.
        if "=" not in item:
            raise _UsageError(f"--alt {item!r}: expected PATH=NAME")
        path, name = item.split("=", 1)
        out[path.strip()] = name.strip()
    return out


# run selected experiment files and print a pass/fail table with failed criteria.
# all adds repository acceptance files.
# dry-run estimates each selected file.
# continue after one file fails so the table covers the remaining selections.
def _io_acceptance_command(
    args: argparse.Namespace,  # args = options (1) - parsed command-line arguments of the acceptance subcommand - type Namespace
) -> (
    int  # return = status (1) - 0 when every file completed with its checks passed, 1 for a failure, 2 for invalid usage - type int scalar
):
    from mrm.sim import experiment
    from mrm.sim.manifest import REPO_ROOT
    files = list(args.experiments)
    # all adds repository acceptance files.
    if args.all:
        # append the repository acceptance files in sorted order.
        files += sorted(str(p) for p in (REPO_ROOT / "experiments" / "acceptance").glob("*.yaml"))
    # a command that selects no file is invalid usage.
    if not files:
        print("error: give acceptance files or --all", file=sys.stderr)
        # stop with exit two because there is nothing to run.
        return 2
    # validate alternatives once before running any file.
    try:
        _helper_alternatives_by_path(args.alts)
    except _UsageError as e:
        # a malformed --alt item is invalid command-line usage.
        print(f"usage error: {e}", file=sys.stderr)
        # stop with exit two before loading any experiment.
        return 2
    rows = []
    exit_code = 0
    # continue after one file fails so the table covers the remaining selections.
    for f in files:
        # an execution error marks this file and moves on to the next one.
        try:
            # dry-run estimates each selected file.
            if args.dry_run:
                estimate = experiment.assembly_run_estimate(f, overrides=args.overrides or None, alts=_helper_alternatives_by_path(args.alts),
                                          options=_helper_extension_options(args))
                print(helper_format_dry_run_estimate(estimate))
                # an estimated file has no result row.
                continue
            result = experiment.io_run_experiment(f, overrides=args.overrides or None, alts=_helper_alternatives_by_path(args.alts), options=_helper_extension_options(args),
                                 runs_dir=args.runs_dir, write=not args.no_write,
                                 argv=_helper_manifest_argv(args), log=_helper_select_progress_writer(args))
        except (experiment.ExperimentError, ValueError, KeyError, TypeError, NotImplementedError,
                FileNotFoundError) as e:
            # record the error in the table and keep the failing exit code.
            print(f"error: {f}: {type(e).__name__}: {e}", file=sys.stderr)
            rows.append((Path(f).stem, "ERROR", str(e)[:80], None))
            exit_code = 1
            # the remaining files still run.
            continue
        # --quiet omits each file's report and keeps the summary table.
        if not args.quiet:
            _io_print_experiment_result(result, args)
        failed = [c["id"] for c in (result.summary.get("criteria") or []) if not c["pass"]]
        # passed is None when no criteria apply, so the row shows the run status instead.
        rows.append((result.name, "PASS" if result.passed else ("FAIL" if result.passed is False else result.status.upper()),
                     ", ".join(failed), result.run_dir))
        # a failed or refused run makes the whole command fail.
        if result.status != "ok":
            exit_code = 1
    # print the pass/fail table when at least one file ran or failed.
    if rows:
        print("\n| acceptance experiment | result | failed criteria | run directory |")
        print("|---|---|---|---|")
        # each row shows a file's result, its failed criteria and its run directory.
        for name, status, f, run_dir in rows:
            print(f"| {name} | {status} | {f or '-'} | {run_dir or '-'} |")
    return exit_code


# reproduce a saved run and report whether its stored arrays match exactly.
# return the comparison result unless comparison was disabled.
# report missing or differing arrays when a reproduced run does not match.
def _io_rerun_command(
    args: argparse.Namespace,  # args = options (1) - parsed command-line arguments of the rerun subcommand - type Namespace
) -> (
    int  # return = status (1) - 0 for an identical or uncompared rerun, 1 for a mismatch or execution error - type int scalar
):
    from mrm.sim import experiment
    run_dir = Path(args.run_dir)
    # convert experiment errors to the CLI exit codes.
    try:
        # without --runs-dir the new run directory goes beside the old one.
        result, comparison = experiment.io_rerun_experiment(run_dir, runs_dir=args.runs_dir if args.runs_dir else run_dir.parent,
                                    compare=not args.no_compare, log=_helper_select_progress_writer(args),
                                    allow_changed_config=args.allow_changed_config)
    except (experiment.ExperimentError, ValueError, KeyError, TypeError, NotImplementedError, FileNotFoundError) as e:
        # exit one reports an execution error.
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        # a failed rerun leaves no directory or comparison to report.
        return 1
    print(f"rerun of {run_dir.name}: {result.run_dir}")
    # comparison is None when it was disabled, so the completed rerun succeeds.
    if comparison is None:
        return 0
    # every compared trace quantity matched bit for bit.
    if comparison["identical"]:
        print(f"bit-for-bit identical ({comparison['n_compared']} datasets and attributes in trace.h5)")
        # an exact reproduction passes the rerun check.
        return 0
    # without trace data in both runs the comparison cannot be completed.
    if not comparison["trace_present"]:
        print("Comparison incomplete. At least one run has no comparable trace data.")
        # an incomplete comparison cannot confirm reproduction, so the rerun check fails.
        return 1
    # report missing or differing arrays when a reproduced run does not match.
    for label, key in (("Different values", "differing"), ("Only in the original", "only_in_a"),
                       ("Only in the rerun", "only_in_b")):
        paths = comparison[key]
        # list at most ten paths of each nonempty category.
        if paths:
            print(f"{label} ({len(paths)}): {', '.join(paths[:10])}")
    return 1


# one runner per command, made once (mrm.cli.assembly_register_command refuses a second, different run function for a name)
_RUNNERS = {"run": _io_run_command, "sweep": _io_sweep_command, "mc": _io_mc_command, "compare": _io_compare_command,
            "robust": _io_robust_command}


# register run, sweep, mc, compare, robust, acceptance and rerun with `mrm.cli.assembly_register_command`.
def assembly_register_experiment_commands(
    register: Callable,  # register = register (1) - mrm.cli.assembly_register_command, which takes a name, help text, setup callback and run callback - type callable
) -> None:  # return = None - add the experiment commands to the main CLI registry - type None
    # each kind command shares the argument setup and uses its runner made once at import.
    for name, (kind, help_) in _KIND_COMMANDS.items():
        register(name, help_, _assembly_kind_options, _RUNNERS[name])
    register("acceptance", "run acceptance experiment files (experiments/acceptance/*.yaml; each runs the kind it "
                           "declares and judges experiment.acceptance) and report pass / fail",
             _assembly_acceptance_options, _io_acceptance_command)
    register("rerun", "reproduce a run from its directory and compare it bit for bit", _assembly_rerun_options, _io_rerun_command)
