# exchange sensor readings and commands with an external controller at each control tick.
# `BridgeController` plugs into the runner's Python controller path.
# it sends an observation frame and waits for one action frame for that same tick.
# the peer can be Python, C, an RTL simulator, or hardware behind a socket.
# wall-clock delay affects run speed, while simulation time advances by ticks.
# `io_serve_controller` implements the Python peer.
# `assembly_c_header` generates the C layout and `C_FXP_PI_SOURCE` supplies a matching fixed-point PI example.
# the handshake sends HELLO and requires READY before observations.
# both peers must agree on protocol version, channel layout, interface, and controller latency.
# the latency is declared before the runner sizes its command pipeline.
# each OBS must receive an ACT that echoes its tick.
# BYE ends the exchange.
# ERROR carries a UTF-8 failure message.
# short reads and lost peers are errors.
# `FrameLayout` packs little-endian records from channel specifications.
# each frame has an eight-byte header with magic MB, version, kind, and payload length.
# OBS contains a u64 tick and one record per world.
# ACT adds a u32 write mask and a reserved zero word before its world records.
# omitted action fields hold their previous commands.
# fields have no padding and use the narrowest integer type that fits the declared channel range.
# boolean values and new-sample flags are bit-packed.
# ring flags use one word per ring, while die flags use one word per world.
# channel order defines the bit order.
# each boolean channel gets a value bit followed by its new bit.
# other channels get a new bit only.
# the full profile carries every exposed sensor and controller-bound actuator.
# minimal carries the latest monitor sample, temperature channels, heater and optional bias commands, their readbacks, and validity/overrange flags.
# custom uses explicit channel lists.
# sample blocks also bring their valid counts.
# framed actions bring applied-register readbacks when the spec exposes them.
# controllers see only framed sensors.
# apply the same action validation as an in-process run, including clipping held compiled commands.
# an unframed action must equal the known plant register.
# refuse unframed heater/bias writes without readback because warm-start registers may differ from channel init values.
# fast per-sample kernels and truth-fed controllers cannot use this edge-only protocol.
# use the same visible channels and commands for bit-identical runs.
# see `docs/reference/HOW-A-RUN-WORKS.md` for the external-controller interface.
from __future__ import annotations

import argparse
import json
import sys
import warnings
from typing import Any, Sequence

from mrm.sim.controller_link.handshake import (
    BridgeController,
    Hello,
    _assembly_hello,
    io_serve_controller,
)
from mrm.sim.controller_link.header import (
    C_FXP_PI_SOURCE,
    _helper_c_macro_name,
    assembly_c_header,
    assembly_controller_spec,
    assembly_framed_spec,
)
from mrm.sim.controller_link.transport import (
    SocketTransport,
    StreamTransport,
    Transport,
    io_connect_peer,
    io_listen_socket,
    io_read_frame,
    io_spawn_peer,
    io_stdio_transport,
    io_write_frame,
)
from mrm.sim.controller_link.wire import (
    _READY,
    KIND,
    MAGIC,
    PROFILES,
    PROTOCOL_VERSION,
    BridgeError,
    FlagBit,
    FrameLayout,
    WireField,
)

__all__ = [
    'BridgeController',
    'BridgeError',
    'C_FXP_PI_SOURCE',
    'FlagBit',
    'FrameLayout',
    'Hello',
    'KIND',
    'MAGIC',
    'PROFILES',
    'PROTOCOL_VERSION',
    'SocketTransport',
    'StreamTransport',
    'Transport',
    'WireField',
    '_READY',
    '_assembly_hello',
    '_helper_c_macro_name',
    'assembly_bridge_arguments',
    'assembly_c_header',
    'assembly_controller_spec',
    'assembly_framed_spec',
    'io_connect_peer',
    'io_listen_socket',
    'io_read_frame',
    'io_run_bridge_command',
    'io_run_bridge_main',
    'io_serve_controller',
    'io_spawn_peer',
    'io_stdio_transport',
    'io_write_frame',
]


# command line
# the config of a preset name or YAML path with `key=value` overrides (UserWarnings silenced).
def _io_load_cfg(
    preset: str,  # preset = preset (1) - preset name or YAML path, as given to the plant side - type str scalar
    overrides: Sequence[str],  # overrides = overrides (1) - repeatable `key=value` config overrides - type sequence of str
) -> (
    Any  # cfg = device (mixed units) - validated device configuration from params.io_load_device - type Any
):
    from mrm import params
    # silence UserWarnings raised while the device loads.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        # return the configuration, passing an empty override list as no overrides.
        return params.io_load_device(preset, overrides=list(overrides) or None)


# the scenario of a registry name and its JSON keyword arguments.
# None keeps the config's scenario.
def _assembly_named_scenario(
    name: str | None,  # name = scenario (1) - scenario registry name, or None to keep the config's scenario - type str or None
    params_json: str | None,  # params_json = arguments (1) - JSON object of scenario builder keyword arguments, or None for none - type str or None
) -> (
    Any  # scenario = scenario (mixed units) - named scenario, or None to keep the config's scenario - type Any
):
    # without a name, the config's own scenario stays in effect.
    if name is None:
        return None
    from mrm.scenarios import registry as scenario_registry
    # absent JSON arguments call the builder with no keyword arguments.
    return scenario_registry.assembly_named_scenario(name, **(json.loads(params_json) if params_json else {}))


# arguments of `mrm bridge` / `python -m mrm.sim.bridge`.
def assembly_bridge_arguments(
    ap: argparse.ArgumentParser,  # ap = parser (1) - parser that receives the bridge subcommands - type argparse.ArgumentParser
) -> (
    None  # return = None - the subcommands and their options are added to ap in place - type None
):
    commands = ap.add_subparsers(dest="bridge_cmd", required=True)
    # serve runs a Python controller as the peer of a plant.
    serve_parser = commands.add_parser("serve",
        help="serve a controller over the bridge (stdin/stdout, or --connect host:port)")
    serve_parser.add_argument("--preset", default="lightmatter_2026_eight_ring_transmitter", help="preset name or YAML path (as given to the plant side)")
    serve_parser.add_argument("--override", action="append", default=[], help="config override key=value (repeatable)")
    serve_parser.add_argument("--scenario", default=None, help="scenario registry name (default: the config's)")
    serve_parser.add_argument("--scenario-params", default=None, help="JSON keyword arguments of the scenario builder")
    # the batch, controller and connection options select the served controller and its plant.
    serve_parser.add_argument("--batch", type=int, default=1)
    serve_parser.add_argument("--controller", required=True, help="registry name or package.module:Class")
    serve_parser.add_argument("--params", default=None, help="JSON controller parameters")
    serve_parser.add_argument("--connect", default=None, help="host:port of a plant waiting with bridge.io_listen_socket()")
    # c-header and c-example write generated C source and share the config and layout options.
    for nm, what in (("c-header", "write mrm_bridge.h for a config"), ("c-example", "write the C FxpPi twin")):
        output_parser = commands.add_parser(nm, help=what)
        output_parser.add_argument("--preset", default="lightmatter_2026_eight_ring_transmitter")
        output_parser.add_argument("--override", action="append", default=[])
        output_parser.add_argument("--scenario", default=None)
        output_parser.add_argument("--scenario-params", default=None)
        output_parser.add_argument("--batch", type=int, default=1)
        # the profile selects which channels the frame layout carries.
        output_parser.add_argument("--profile", default="full", choices=PROFILES)
        output_parser.add_argument("--out", default="-", help="output file (default stdout)")


# execute a parsed `mrm bridge ...` command.
def io_run_bridge_command(
    args: argparse.Namespace,  # args = arguments (1) - parsed `mrm bridge` command line - type argparse.Namespace
) -> (
    int  # status = status (1) - process exit code, 0 on success - type int scalar
):
    cfg = _io_load_cfg(args.preset, args.override)
    scenario_object = _assembly_named_scenario(args.scenario, args.scenario_params)
    spec = assembly_controller_spec(cfg, scenario_object, args.batch)
    # serve answers the plant's observation frames with this controller's actions.
    if args.bridge_cmd == "serve":
        from mrm.control import registry
        # parse the JSON controller parameters, or pass none when the option is absent.
        controller = registry.assembly_controller(args.controller, json.loads(args.params) if args.params else {})
        # with --connect, dial a plant already waiting on host:port.
        if args.connect:
            host, _, port = args.connect.rpartition(":")
            transport: Transport = io_connect_peer(host or "127.0.0.1", int(port))
        else:
            # otherwise exchange frames over this process's stdin and stdout.
            transport = io_stdio_transport()
        # serve until the exchange ends, then report the serve statistics on stderr.
        stats = io_serve_controller(controller, spec, transport)
        transport.close()
        print(json.dumps({"bridge_serve": {k: v for k, v in stats.items() if k != "saturation_counts"}}),
              file=sys.stderr)
        # serving is complete, so no C output is written.
        return 0
    layout = FrameLayout.assembly_from_spec(spec, args.profile)
    # c-header generates the layout header, while c-example emits the fixed-point PI twin.
    text = assembly_c_header(layout, spec_fingerprint=spec.helper_spec_fingerprint()) if args.bridge_cmd == "c-header" else C_FXP_PI_SOURCE
    # '-' writes to stdout, the --out default.
    if args.out == "-":
        sys.stdout.write(text)
    else:
        # otherwise write the text to the named output file.
        with open(args.out, "w") as stream:
            stream.write(text)
    return 0


# `python -m mrm.sim.bridge serve | c-header | c-example`.
def io_run_bridge_main(
    argv: Sequence[str] | None = None,  # argv = arguments (1) - command-line words after the program name, or None to read sys.argv - type sequence of str or None
) -> (
    int  # status = status (1) - process exit code from io_run_bridge_command - type int scalar
):
    parser = argparse.ArgumentParser(prog="python -m mrm.sim.bridge", description='exchange sensor readings and commands with an external controller at each control tick.')
    assembly_bridge_arguments(parser)
    return io_run_bridge_command(parser.parse_args(argv))


if __name__ == "__main__":       # pragma: no cover
    sys.exit(io_run_bridge_main())
