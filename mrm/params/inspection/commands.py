"""Run mrm params from the command line."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from mrm.cli import RegisterCommand
import sys
from mrm.params.config import Config, ConfigError, io_load_device
from .explanations import packing_device_inputs, packing_parameter_explanation
from .comparison import packing_parameter_differences, validation_preset_worlds
from .reference import packing_parameter_reference, packing_key_reference


# add the shared arguments (the preset unless preset=False, --set, --alt, --sources, --data-root, --no-thermal-hook) to one `params` subcommand parser.
def assembly_preset_arguments(
    sp: argparse.ArgumentParser,  # sp = command (1) - argparse subcommand receiving the shared preset options - type argparse.ArgumentParser
    preset: bool = True,  # preset = include preset (1) - whether this command takes one positional device name - type bool scalar
) -> (
    None  # return = None - attach common device arguments to this subcommand - type None
):
    # Most queries need one positional preset. Batch validation owns a list of preset names instead.
    if preset:
        sp.add_argument("preset", help="preset name or YAML path")
    sp.add_argument("--set", dest="overrides", action="append", default=[], metavar="PATH=VALUE",
                    help="override a value (tagged provenance 'override'); repeatable")
    sp.add_argument("--alt", dest="alts", action="append", default=[], metavar="PATH=NAME",
                    help="select a leaf alternative or pin an uncertainty entry; repeatable")
    sp.add_argument("--sources", default=None, help="sources.yaml to check source keys against")
    sp.add_argument("--data-root", default=None, help="directory that holds extracted/ (default mrm/data)")
    sp.add_argument("--no-thermal-hook", action="store_true", help="inspect device inputs without assembling the live thermal response")


# load the selected preset with CLI alternatives, overrides, and extra selections.
def io_load_command_device(
    args: argparse.Namespace,  # args = command (1) - parsed parameter subcommand arguments, including device and override selections - type argparse.Namespace
    preset: str | None = None,  # preset = device (1) - explicit device name or YAML path, otherwise the parsed positional argument - type str | None
    extra_set: Sequence[str] = (),  # extra_set = overrides (1) - additional key=value settings for the comparison device - type Sequence[str]
    extra_alt: Sequence[str] = (),  # extra_alt = alternatives (1) - additional key=choice selections for the comparison device - type Sequence[str]
) -> (
    Config  # return = device (declared units) - loaded preset with the requested alternatives and overrides applied - type Config
):
    # Load the selected file with shared overrides first and the comparison device's extra selections last.
    return io_load_device(preset or args.preset, list(args.overrides) + list(extra_set), list(args.alts) + list(extra_alt),
                sources=args.sources, data_root=args.data_root)


# the `thermal_hook` argument for derive and realize — None with --no-thermal-hook, else "auto".
def helper_heat_assembly(
    args: argparse.Namespace,  # args = command (1) - parsed parameter subcommand arguments, including device and override selections - type argparse.Namespace
) -> (
    str | None  # return = assembly (1) - auto for production heat or None for the parameter-only thermal check - type str | None
):
    # Parameter-only inspection can omit thermal system assembly, while the default includes the live heat path.
    return None if getattr(args, "no_thermal_hook", False) else "auto"


# dispatch a parameter subcommand and return 1 when a config or value check fails.
def io_run_parameter_command(
    args: argparse.Namespace,  # args = command (1) - parsed parameter subcommand arguments, including device and override selections - type argparse.Namespace
) -> (
    int  # return = status (1) - process exit status, with one for an invalid preset or failed validation - type int scalar
):
    command = args.params_cmd
    # Present input errors from any parameter subcommand through the same command-line exit status.
    try:
        # Show lists the resolved device inputs before calculating nominal diagnostics.
        if command == "show":
            print(packing_device_inputs(io_load_command_device(args)))
        # The table is the full shareable reference for this one preset.
        elif command == "table":
            text = packing_parameter_reference(io_load_command_device(args), derived=not args.no_derived, thermal_hook=helper_heat_assembly(args))
            # An explicit path requests a saved Markdown reference.
            if args.out:
                # The file must close before the command reports that the reference was written.
                with open(args.out, "w") as stream:
                    stream.write(text)
                print(f"wrote {args.out}")
            else:
                # With no destination, return the reference on standard output for a terminal or pipeline.
                sys.stdout.write(text)
        # Explain follows one requested setting back to its evidence.
        elif command == "explain":
            print(packing_parameter_explanation(io_load_command_device(args), args.path, thermal_hook=helper_heat_assembly(args)))
        # A comparison needs the same common options plus the independent overrides of the second device.
        elif command == "diff":
            a = io_load_command_device(args, args.preset)
            b = io_load_command_device(args, args.other, args.set_b, args.alt_b)
            text = packing_parameter_differences(a, b)
            # Make successful equality visible at the terminal when the structured comparison has no changes to list.
            print(text if text else "(no differences)")
        # The key catalog describes the schema and can be printed without loading a device.
        elif command == "keys":
            sys.stdout.write(packing_key_reference())
        # Batch validation should report each failing device and continue through the supplied list.
        elif command == "validate":
            exit_code = 0
            # Validate each preset independently so the status identifies the affected configuration.
            for preset_name in args.presets:
                # A configuration error in one preset leaves the rest of the requested checks meaningful.
                try:
                    messages = validation_preset_worlds(io_load_command_device(args, preset_name), batch=args.batch,
                        thermal_hook=helper_heat_assembly(args))
                    print(f"{preset_name}: OK")
                    # The device can pass structural validation and still have physical limitations to report.
                    for m in messages:
                        print(f"  warning: {m}")
                except (ConfigError, ValueError) as e:
                    # Keep the unsuccessful batch status even if later presets pass.
                    exit_code = 1
                    print(f"{preset_name}: FAILED\n  {e}")
            # The combined status reports whether every requested preset passed validation.
            return exit_code
        else:  # pragma: no cover - argparse enforces the choices
            raise SystemExit(f"unknown params command {command}")
    except (ConfigError, ValueError) as e:     # value errors include realization and relation failures
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        # An invalid device or unsolved relation is an unsuccessful command.
        return 1
    return 0


# build the argument parsers of the `params` subcommands.
def assembly_parameter_commands(
    p: argparse.ArgumentParser,  # p = parser (1) - top-level parser for the params command group - type argparse.ArgumentParser
) -> (
    None  # return = None - attach the six parameter inspection subcommands to argparse - type None
):
    commands = p.add_subparsers(dest="params_cmd", required=True)
    command_parser = commands.add_parser("show", help="print the resolved config with provenance")
    assembly_preset_arguments(command_parser)
    command_parser = commands.add_parser("table", help="print the docs/reference/PARAMETER-VALUES.md table")
    assembly_preset_arguments(command_parser)
    command_parser.add_argument("--out", default=None, help="write to this file (e.g. docs/reference/PARAMETER-VALUES.md)")
    # A caller can inspect supplied inputs without constructing the nominal device.
    command_parser.add_argument("--no-derived", action="store_true", help="show supplied fields and skip the nominal solve")
    command_parser = commands.add_parser("explain",
        help="print the provenance chain of a key, derived value or diagnostic")
    assembly_preset_arguments(command_parser)
    command_parser.add_argument("path", help="config path, derived.* name, diagnostic name or uncertainty.<entry>")
    command_parser = commands.add_parser("diff", help="compare two configs")
    assembly_preset_arguments(command_parser)
    # The second preset and its overrides select the comparison endpoint independently.
    command_parser.add_argument("other", help="second preset name or YAML path")
    command_parser.add_argument("--set-b", dest="set_b", action="append", default=[],
        help="override for the second config only")
    command_parser.add_argument("--alt-b", dest="alt_b", action="append", default=[],
        help="alternative for the second config only")
    commands.add_parser("keys", help="print the schema key list (docs/reference/PARAMETER-KEYS.md)")
    command_parser = commands.add_parser("validate", help="check the nominal device and a sample of worlds")
    assembly_preset_arguments(command_parser, preset=False)
    # Validation accepts multiple device paths so the author can check several setups in one command.
    command_parser.add_argument("presets", nargs="+", help="preset names or YAML paths")
    command_parser.add_argument("--batch", type=int, default=4, help="sampled batch size for the realize check")


# register the `params` command group with `mrm.cli.assembly_register_command`.
def assembly_register_parameter_commands(
    register: RegisterCommand,  # register = registry (1) - command registration callback taking name, help, parser setup and execution functions - type RegisterCommand
) -> (
    None  # return = None - add the parameter inspector to the public command registry - type None
):
    register("params", "inspect presets: show | table | explain | diff | validate | keys", assembly_parameter_commands,
             io_run_parameter_command)
