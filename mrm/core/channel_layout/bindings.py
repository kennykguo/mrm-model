# Assign each actuator channel to the scenario or the controller.
from __future__ import annotations

from collections.abc import Iterable, Mapping

from mrm.core.channel_layout.channel import (
    OWNERS,
    BindingError,
    ChannelSpec,
)
from mrm.core.channel_layout.hardware import (
    DEFAULT_BINDINGS,
)


# Owner of every actuator channel - `controller` or `scenario`.
# `bind` is `controller_interface.bind` (channel -> owner).
# an actuator that it does not name takes `DEFAULT_BINDINGS` (or `scenario` for a channel without a default).
# `scenario_drives` lists the actuator channels that the scenario sets ABSOLUTELY - `scenario_offsets` those that it adds an offset to.
# raises BindingError if a channel is bound to the controller and also driven absolutely by the scenario, if a name is unknown, if it is a sensor, or if an owner is not 'controller' or 'scenario'.
# all errors are reported at once.
def assembly_actuator_owners(
    channels: Mapping[str, ChannelSpec],  # channels = signals (mixed units) - available sensor and actuator descriptions keyed by name - type Mapping[str, ChannelSpec]
    bind: Mapping[str, str] | None = None,  # bind = assignments (1) - explicit owner for selected actuator names - type Mapping[str, str] | None
    *,
    scenario_drives: Iterable[str] = (),  # scenario_drives = absolute (1) - actuators whose absolute command is set by the scenario - type Iterable[str]
    scenario_offsets: Iterable[str] = (),  # scenario_offsets = offsets (1) - actuators to which the scenario adds a disturbance - type Iterable[str]
) -> (
    dict[str, str]  # return = owners (1) - one absolute command owner for each actuator, keyed by channel name - type dict[str, str]
):
    bind = dict(bind or {})
    actuators = {n: c for n, c in channels.items() if c.kind == "actuator"}
    errors: list[str] = []
    # Explicit ownership can be assigned only to hardware that exists on this device.
    for name, owner in bind.items():
        # Report spelling errors before interpreting a channel as a sensor or a command.
        if name not in channels:
            errors.append(f"controller_interface.bind: unknown channel {name!r} (actuators: {sorted(actuators)})")
        elif name not in actuators:
            # Sensors are sampled inputs and cannot be assigned an output owner.
            errors.append(f"controller_interface.bind: {name!r} is a sensor; only actuators are bound")
        elif owner not in OWNERS:
            # Only the scenario and the controller can supply absolute commands.
            errors.append(f"controller_interface.bind.{name} = {owner!r}: must be one of {OWNERS}")
    out = {n: bind.get(n, DEFAULT_BINDINGS.get(n, "scenario")) for n in actuators}
    # An absolute disturbance uses the same write port as a controller command.
    for name in scenario_drives:
        # Only installed actuators accept an absolute drive.
        if name not in actuators:
            errors.append(f"scenario sets {name!r}, which is not an actuator channel (actuators: {sorted(actuators)})")
        elif out.get(name) == "controller":
            # Two absolute writers leave the command for this tick ambiguous.
            errors.append(f"{name} is bound to the controller and the scenario also sets it absolutely; bind it to "
                          f"one of them, or make the scenario add an offset instead")
    # Offsets can coexist with a controller command because they add to that command.
    for name in scenario_offsets:
        # Even an additive disturbance needs a physical command channel.
        if name not in actuators:
            errors.append(f"scenario offsets {name!r}, which is not an actuator channel")
    # Return an ownership map only when every explicit assignment and drive is consistent.
    if errors:
        # Include all conflicting channels so the experiment can be corrected in one edit.
        raise BindingError("; ".join(errors))
    return out
