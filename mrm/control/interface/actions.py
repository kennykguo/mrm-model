# Check controller actions, merge scheduled updates and check reported diagnostics.
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from mrm.control.interface.facts import (
    ON_OUT_OF_RANGE,
    ActionRangeError,
    UndeclaredChannelError,
)
from mrm.control.interface.specification import (
    ControllerSpec,
)
from mrm.core.channels import INT64_MAX, BindingError, ChannelError


# check controller commands before applying them to the device.
# the channel must belong to this controller.
# Arrays must have the declared shape and an integer or boolean data type.
# Floating-point commands are rejected - round them explicitly.
# with mode "clip", limit the command and count each affected element.
# with mode "error", raise ActionRangeError.
# validate() returns copies in each channel's required data type.
class ActionValidator:

    # choose the out-of-range policy and allocate one clip counter for each controller-bound actuator element.
    def __init__(
        self: ActionValidator,  # self = validator (mixed units) - per-channel limits and actuator ownership for the controller - type ActionValidator
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
        on_out_of_range: str | None = None,  # on_out_of_range = policy (1) - clip or error for commands outside a channel range, or None to use spec.on_out_of_range - type str | None
    ) -> None:  # return = None - store the policy and zeroed clip counters - type None
        self.spec = spec
        # an explicit policy overrides the interface setting controller_interface.on_out_of_range.
        self.mode = spec.on_out_of_range if on_out_of_range is None else on_out_of_range
        # only the policies listed in ON_OUT_OF_RANGE have defined command handling.
        if self.mode not in ON_OUT_OF_RANGE:
            raise ValueError(f"on_out_of_range = {self.mode!r}: must be one of {ON_OUT_OF_RANGE}")
        # each counter has its channel's concrete shape so clipping is counted per element.
        self.counts = {
            channel_name: np.zeros(spec.helper_shape_of_channel(channel_name), dtype=np.int64)
            for channel_name in spec.helper_actuator_channels
        }

    # set the clip counts to zero.
    def helper_reset_clip_counts(
        self: ActionValidator,  # self = validator (mixed units) - per-channel limits and actuator ownership for the controller - type ActionValidator
    ) -> None:  # return = None - set the clip counts to zero - type None
        # clear every channel's per-element counter in place.
        for clip_counts in self.counts.values():
            clip_counts[...] = 0

    # Per channel, per element - number of steps in which the command was clipped.
    def helper_saturation_counts(
        self: ActionValidator,  # self = validator (mixed units) - per-channel limits and actuator ownership for the controller - type ActionValidator
    ) -> dict[str, np.ndarray]:  # return = counts (steps) - copies of the clip counters keyed by actuator channel, each with that channel's concrete shape - type dict[str, np.ndarray]
        return {channel_name: clip_counts.copy() for channel_name, clip_counts in self.counts.items()}

    # check command ownership, shapes, integer types, and limits - return converted copies.
    def validation_actions(
        self: ActionValidator,  # self = validator (mixed units) - per-channel limits and actuator ownership for the controller - type ActionValidator
        actions: Mapping[str, Any],  # actions = commands (codes) - controller output keyed by actuator channel - type Mapping[str, Any]
    ) -> dict[str, np.ndarray]:  # return = commands (codes) - validated copies keyed by channel, each with the channel's concrete shape and storage dtype - type dict[str, np.ndarray]
        # step() must return a channel mapping - an empty mapping holds every actuator.
        if not isinstance(actions, Mapping):
            raise TypeError(
                f"controller step() must return a dict of channel -> array (use {{}} to hold every "
                f"actuator), got {type(actions).__name__}"
            )
        spec = self.spec
        validated_actions: dict[str, np.ndarray] = {}
        # check each written channel independently and convert it to its storage type.
        for name, command_values in actions.items():
            # only actuators have an owner binding - any other name is a sensor or undeclared.
            if name not in spec.bindings:
                # a declared channel without a binding is a sensor, which the controller cannot write.
                if name in spec.channels:
                    raise ChannelError(f"controller wrote {name!r}, which is a sensor channel")
                # a name absent from both tables is not declared for this controller.
                raise UndeclaredChannelError(
                    f"controller wrote unknown channel {name!r}; actuators bound to the "
                    f"controller: {sorted(spec.helper_actuator_channels)}"
                )
            # an actuator bound to another owner cannot be written by the controller.
            if spec.bindings[name] != "controller":
                raise BindingError(
                    f"controller wrote {name!r}, which is bound to the {spec.bindings[name]} "
                    f"(controller_interface.bind)"
                )
            channel_spec = spec.channels[name]
            command_array = np.asarray(command_values)
            expected_shape = spec.helper_shape_of_channel(name)
            # the command must have the channel's concrete (B, ...) shape.
            if command_array.shape != expected_shape:
                raise ChannelError(
                    f"{name}: expected shape {expected_shape} {channel_spec.shape}, got {command_array.shape}"
                )
            # floating-point commands are rejected so the controller rounds explicitly.
            if command_array.dtype.kind not in "biu":
                raise TypeError(
                    f"{name}: expected integer codes ({channel_spec.dtype}), got dtype {command_array.dtype}; round "
                    f"explicitly, e.g. np.rint(x).astype(np.int64)"
                )
            if (
                command_array.dtype == np.uint64
            ):  # a uint64 above INT64_MAX would wrap negative in the int64 cast
                command_array = np.minimum(command_array, np.uint64(INT64_MAX))
            integer_commands = command_array.astype(np.int64)
            # min and max are inclusive channel limits, so flag codes strictly outside them.
            outside_limits = (integer_commands < channel_spec.min) | (integer_commands > channel_spec.max)
            # apply the configured policy only when some element is out of range.
            if outside_limits.any():
                # error mode rejects the command instead of saturating it.
                if self.mode == "error":
                    first_invalid_index = tuple(int(index) for index in np.argwhere(outside_limits)[0])
                    # report the first out-of-range element, its code and the allowed range.
                    raise ActionRangeError(
                        f"{name}{list(first_invalid_index)} = {int(integer_commands[first_invalid_index])} outside [{channel_spec.min}, {channel_spec.max}] "
                        f"({channel_spec.unit}); set controller_interface.on_out_of_range: clip to "
                        f"saturate instead"
                    )
                # clip mode counts each affected element for this step, then saturates at the channel limits.
                self.counts[name] += outside_limits
                integer_commands = np.clip(integer_commands, channel_spec.min, channel_spec.max)
            # deliver the checked command in the channel's declared storage type.
            validated_actions[name] = integer_commands.astype(channel_spec.helper_channel_dtype)
        return validated_actions


# keep previous commands for every ring except active_ring.
# held is the previous flattened command array, with shape (B, act_size).
# Replace inactive entries only for valid (B, N) actuator arrays.
# Other channels pass through unchanged, as do invalid commands that ActionValidator must reject.
# a negative active_ring updates all rings.
# Merge before validation so only commands actually applied are range-checked and counted.
# axes - B = simulated worlds, act_size = flattened command words per world.
def helper_merge_round_robin(
    spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    actions: Mapping[str, Any],  # actions = commands (codes) - controller output keyed by channel before validation - type Mapping[str, Any]
    held: np.ndarray,  # held = commands (codes) - previous flattened command array, shape (B, act_size) - type np.ndarray
    active_ring: int,  # active_ring = ring (1) - zero-based ring allowed to update, or negative to update all rings - type int
) -> Mapping[str, Any]:  # return = commands (codes) - actions whose inactive rings in (B, N) actuators carry the held commands - type Mapping[str, Any]
    # a negative ring updates every ring, and a non-mapping result is left for ActionValidator to reject.
    if active_ring < 0 or not isinstance(actions, Mapping):
        return actions
    merged_actions = dict(actions)
    inactive_rings = np.ones(spec.n_rings, dtype=bool)  # the rings that keep the held command
    inactive_rings[int(active_ring)] = False
    # replace inactive ring entries channel by channel.
    for name, command_values in actions.items():
        channel_spec = spec.channels.get(name)
        # only declared (B, N) actuators are per-ring - other channels pass through unchanged.
        if channel_spec is None or channel_spec.kind != "actuator" or tuple(channel_spec.shape) != ("B", "N"):
            continue
        command_array = np.asarray(command_values)
        # invalid shapes and non-integer types pass through unchanged so ActionValidator rejects them.
        if command_array.shape != spec.helper_shape_of_channel(name) or command_array.dtype.kind not in "biu":
            continue
        # a uint64 above INT64_MAX would wrap negative in the int64 cast, so it is limited first.
        command_array = (
            command_array.astype(np.int64)
            if command_array.dtype != np.uint64
            else np.minimum(command_array, np.uint64(INT64_MAX)).astype(np.int64)
        )
        actuator_field = spec.layout.helper_actuator_field(name)  # where this channel sits in the held act vector
        # inactive rings take their entries from this channel's slice of the held command array.
        command_array[:, inactive_rings] = np.asarray(held)[
            :, actuator_field.offset : actuator_field.offset + actuator_field.size
        ][:, inactive_rings]
        merged_actions[name] = command_array
    return merged_actions


# the standard telemetry keys and their meaning (a controller may report other keys too)
TELEMETRY_KEYS: dict[str, str] = {
    "state": "int: state-machine state (controller-defined enumeration)",
    "locked": "bool: the controller declares lock (scored against Truth: missed loss of lock, false alarms)",
    "detuning_est_pm": "float: estimated ring-minus-laser detuning, pm",
    "integrator": "float: integrator value, in the controller's own units",
    "integrator_saturated": "bool: the integrator sits at a clamp (scored as the integrator saturation time)",
}


# check diagnostic arrays and return float64 copies.
# each value must have shape (B, N) and a numeric or boolean type.
# Standard names are listed in TELEMETRY_KEYS - other names are also allowed.
# axes - B = simulated worlds, N = rings.
def validation_telemetry(
    tel: Mapping[str, Any],  # tel = telemetry (mixed units) - diagnostic values keyed by metric name - type Mapping[str, Any]
    spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
) -> dict[str, np.ndarray]:  # return = telemetry (mixed units) - float64 copies keyed by metric name, each shape (B, N) - type dict[str, np.ndarray]
    validated_telemetry = {}
    expected_shape = (spec.n_batch, spec.n_rings)
    # check every reported metric, including names outside TELEMETRY_KEYS.
    for metric_name, metric_values in tel.items():
        metric_array = np.asarray(metric_values)
        # only numeric or boolean values can be stored as float64 diagnostics.
        if metric_array.dtype.kind not in "biuf":
            raise TypeError(f"telemetry {metric_name!r}: dtype {metric_array.dtype} is not numeric")
        # each metric must report one value per world and ring.
        if metric_array.shape != expected_shape:
            raise ChannelError(
                f"telemetry {metric_name!r}: expected shape (B, N) = {expected_shape}, got {metric_array.shape}"
            )
        validated_telemetry[metric_name] = metric_array.astype(np.float64)
    return validated_telemetry
