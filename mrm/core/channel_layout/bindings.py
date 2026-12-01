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
def resolve_bindings(channels: Mapping[str, ChannelSpec], bind: Mapping[str, str] | None = None, *,
                     scenario_drives: Iterable[str] = (), scenario_offsets: Iterable[str] = ()) -> dict[str, str]:
    bind = dict(bind or {})
    actuators = {n: c for n, c in channels.items() if c.kind == "actuator"}
    errors: list[str] = []
    for name, owner in bind.items():
        if name not in channels:
            errors.append(f"controller_interface.bind: unknown channel {name!r} (actuators: {sorted(actuators)})")
        elif name not in actuators:
            errors.append(f"controller_interface.bind: {name!r} is a sensor; only actuators are bound")
        elif owner not in OWNERS:
            errors.append(f"controller_interface.bind.{name} = {owner!r}: must be one of {OWNERS}")
    out = {n: bind.get(n, DEFAULT_BINDINGS.get(n, "scenario")) for n in actuators}
    for name in scenario_drives:
        if name not in actuators:
            errors.append(f"scenario sets {name!r}, which is not an actuator channel (actuators: {sorted(actuators)})")
        elif out.get(name) == "controller":
            errors.append(f"{name} is bound to the controller and the scenario also sets it absolutely; bind it to "
                          f"one of them, or make the scenario add an offset instead")
    for name in scenario_offsets:
        if name not in actuators:
            errors.append(f"scenario offsets {name!r}, which is not an actuator channel")
    if errors:
        raise BindingError("; ".join(errors))
    return out
