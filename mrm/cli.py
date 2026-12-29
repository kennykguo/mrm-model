# build the `mrm` command line from package-provided commands.
# each provider receives a callback that registers its commands.
# setup adds arguments to its parser.
# run executes the parsed command and returns an exit code.
# PROVIDERS lists modules to load when the parser is built, keeping imports light.
# skip a provider if its own module or parent package is absent.
# raise dependency errors from an existing provider.
# duplicate names with different run functions are errors.
# add a provider to extend the command line.
from __future__ import annotations

import argparse
import importlib
import sys
from dataclasses import dataclass
from typing import Callable, Sequence

__all__ = ["Command", "COMMANDS", "PROVIDERS", "assembly_register_command", "assembly_command_parser", "io_run_command"]


# one top-level subcommand (or command group) — its name, help text, argument setup and run function.
@dataclass(frozen=True)
class Command:
    name: str
    help: str
    setup: Callable[[argparse.ArgumentParser], None]
    run: Callable[[argparse.Namespace], int]


RegisterCommand = Callable[[str, str, Callable[[argparse.ArgumentParser], None], Callable[[argparse.Namespace], int]], None]

COMMANDS: dict[str, Command] = {}       # name -> Command, filled by the providers

# `module:function` providers, imported when the parser is built - a provider whose module (or a parent package) does not exist is skipped
PROVIDERS: list[str] = [
    "mrm.params.table:assembly_register_parameter_commands",       # mrm params show | table | explain | diff | keys | validate
    "mrm.sim.cli:assembly_register_experiment_commands",            # mrm run | sweep | mc | compare | robust | acceptance | rerun
    "mrm.validation.cli:assembly_register_report",     # mrm report (the generated docs/results/HARDWARE-COMPARISON.md)
    "mrm.control.cli:assembly_register_control_commands",        # mrm golden | bridge | vectors
    "mrm.calibration.cli:assembly_register_calibration",    # mrm calibrate
]
_PROVIDERS_LOADED = False               # True after every provider has registered


# attach a name, parser setup and executor to the shared command registry.
def assembly_register_command(
    name: str,  # name = command (1) - token typed after mrm - type str scalar
    help: str,  # help = description (1) - text shown beside the command and on its help page - type str scalar
    setup: Callable[[argparse.ArgumentParser], None],  # setup = options (1) - callback that declares the command arguments - type callable
    run: Callable[[argparse.Namespace], int],  # run = execute (1) - callback that receives the parsed arguments and returns an exit code - type callable
) -> None:  # return = None - add or refresh this command in COMMANDS - type None
    # one command name must always dispatch to the same executor, even when a provider registers twice.
    if name in COMMANDS and COMMANDS[name].run is not run:
        raise ValueError(f"mrm command {name!r} is registered twice")
    COMMANDS[name] = Command(name, help, setup, run)


# discover command providers when a parser is requested so importing the package stays lightweight.
def _assembly_register_providers() -> None:  # return = None - populate the registry from installed providers - type None
    global _PROVIDERS_LOADED
    # later parser instances reuse the complete registry.
    if _PROVIDERS_LOADED:
        return
    # the provider specification identifies a module and its registration callback.
    for spec in PROVIDERS:
        module_name, _, function_name = spec.partition(":")
        # optional command groups can be absent from an installation.
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as error:  # distinguish an absent provider from a broken dependency
            # Python can report the missing parent package when the provider is unavailable.
            if error.name and (module_name == error.name or module_name.startswith(error.name + ".")):
                continue
            # a missing dependency inside an installed provider must reach the caller.
            raise
        getattr(module, function_name or "register_cli")(assembly_register_command)
    _PROVIDERS_LOADED = True


# construct the command-line parser with a subparser for every registered experiment or tool.
def assembly_command_parser() -> argparse.ArgumentParser:  # return = parser (1) - configured root parser - type ArgumentParser
    _assembly_register_providers()
    parser = argparse.ArgumentParser(prog="mrm", description="Microring modulator plant model (mrm)")
    commands = parser.add_subparsers(dest="command", required=True)
    # alphabetical registration gives a stable help listing across installations.
    for name in sorted(COMMANDS):
        command = COMMANDS[name]
        command_parser = commands.add_parser(name, help=command.help, description=command.help)
        command.setup(command_parser)
        command_parser.set_defaults(_run=command.run)
    return parser


# dispatch the user's subcommand and return the status expected by the shell.
def io_run_command(
    argv: Sequence[str] | None = None,  # argv = arguments (1) - arguments after the executable name, or None for this process - type sequence of strings or None
) -> int:  # return = status (1) - shell exit code from the chosen command - type int scalar
    parser = assembly_command_parser()
    # argparse reads this process's arguments automatically when argv is None.
    args = parser.parse_args(argv)
    return int(args._run(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(io_run_command())
