# register `mrm report` to generate the validation report.
# report.py owns the parser and computation.
# it loads when this command's parser is built.
# plant and engine modules load when their report sections run.
# `--fast` renders cached results.
# `--recompute predictions` refreshes one section.
# `--preset` selects a plant preset.
# `--check` returns failure if the committed report is stale.
# a full recomputation can take over an hour.
from __future__ import annotations

import argparse

from mrm.cli import RegisterCommand

__all__ = ["assembly_register_report"]


# add `mrm report` to the `mrm.cli` registry.
def assembly_register_report(
    register: RegisterCommand,  # register = add (1) - callback that installs the report command in the main parser - type callable
) -> None:  # return = None - make the validation report available from the command line - type None
    register("report", "write a report in runs/model-validation-results/ (targets, closure, identifiability, uncertainty, ranking, "
                       "generation mix, textbook)", _assembly_report_options, _io_validation_report)


# add the arguments of `mrm report` to the sub-parser `p`.
def _assembly_report_options(
    p: argparse.ArgumentParser,  # p = parser (1) - existing report subparser to configure - type ArgumentParser
) -> None:  # return = None - attach the validation report options to the supplied parser - type None
    from mrm.validation.report import assembly_report_parser
    assembly_report_parser(p)


# run `mrm report` with the parsed arguments.
# returns the exit code.
def _io_validation_report(
    a: argparse.Namespace,  # a = arguments (1) - parsed report mode, preset and output options - type Namespace
) -> int:  # return = status (1) - command exit code including a stale report on a check - type int scalar
    from mrm.validation.report import io_run_report_args
    return io_run_report_args(a)
