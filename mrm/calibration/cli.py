# run calibration fits, write child presets, and compare replica predictions.
# `register_cli` adds `mrm calibrate` to the main CLI.
# `main` provides the same options for `python -m mrm.calibration`.
# `--groups` fits a subset using saved earlier-group context.
# `--quick` reduces profile work.
# `--write-preset-only` rebuilds presets from a record.
# `--before-after-only` reruns replica comparisons from that record.
# use the corresponding `--no-*` options to skip output stages.
# run through tools/memguard.py.
# a full serial fit can take several hours.
# see docs/how-to/REFIT-A-DEVICE.md for methods and findings.
from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from mrm.cli import RegisterCommand

__all__ = ["assembly_register_calibration", "io_calibration_command", "assembly_calibration_options", "io_calibration_results"]


# add the options of `mrm calibrate` to the parser.
def assembly_calibration_options(
    ap: argparse.ArgumentParser,  # ap = parser (1) - standalone parser or calibrate subparser - type ArgumentParser
) -> None:  # return = None - register calibration arguments on this parser - type None
    from mrm.calibration.pipeline import GROUP_ORDER, RESULTS_PATH
    ap.add_argument("--groups", nargs="*", choices=list(GROUP_ORDER), default=None, help="fit groups (default all)")
    ap.add_argument("--quick", action="store_true", help="coarser profiles and fewer starts")
    ap.add_argument("--out", default=str(RESULTS_PATH), help="fit record (JSON)")
    # output switches also support inspecting an existing fit record without repeating the optimization.
    ap.add_argument("--no-preset", action="store_true", help="do not write the calibrated presets")
    ap.add_argument("--no-before-after", action="store_true", help="skip the before/after replica table")
    ap.add_argument("--write-preset-only", action="store_true", help="rewrite the calibrated presets from --out")
    ap.add_argument("--before-after-only", action="store_true", help="only the before/after table from --out")


# run `mrm calibrate` — the fits (unless an `--...-only` option), the presets, the before/after table.
def io_calibration_results(
    args: argparse.Namespace,  # args = request (1) - fitting groups, record path and requested outputs - type Namespace
) -> int:  # return = status (1) - zero on successful completion of the requested operations - type int scalar
    from mrm.calibration import pipeline, preset, report
    output_path = Path(args.out)
    # either output-only mode consumes an existing fit. A new fit writes the same record format.
    if not (args.write_preset_only or args.before_after_only):
        pipeline.solver_fit_groups(args.groups, quick=args.quick, out=output_path)
    record = pipeline.io_load_fit_record(output_path)
    # materialize the bank and bench presets together when requested.
    if not args.before_after_only and not args.no_preset:
        written = preset.io_write_bank_preset(record)
        print(f"wrote {written}")
        written = preset.io_write_bench_preset(record)
        print(f"wrote {written}")
    # compare the original and fitted device against the calibration targets when the table is requested.
    if not args.write_preset_only and not args.no_before_after:
        print("before/after (replica primary protocols, calibration targets only):")
        table = report.validation_before_after(record)
        record["before_after"] = table
        pipeline.io_write_fit_record(record, output_path)
        print(report.helper_format_comparison(table))
    return 0


# register `mrm calibrate` with the mrm CLI (the provider protocol of mrm.cli).
def assembly_register_calibration(
    register: RegisterCommand,  # register = add (1) - callback that adds a subcommand to the main parser - type callable
) -> None:  # return = None - expose the calibration command and its argument setup - type None
    register("calibrate", "fit the model to the calibration targets and write lightmatter_2026_eight_ring_transmitter_calibrated", assembly_calibration_options, io_calibration_results)


# run calibration directly with the same arguments accepted by mrm calibrate.
def io_calibration_command(
    argv: Sequence[str] | None = None,  # argv = arguments (1) - explicit argument list, or None for process arguments - type sequence of strings or None
) -> int:  # return = status (1) - command exit code - type int scalar
    parser = argparse.ArgumentParser(prog="python -m mrm.calibration", description="Fit model parameters to calibration targets.")
    assembly_calibration_options(parser)
    return io_calibration_results(parser.parse_args(argv))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(io_calibration_command())
