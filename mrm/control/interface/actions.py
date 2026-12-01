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

    def __init__(
        self: ActionValidator,  # self = validator (mixed units) - per-channel limits and actuator ownership for the controller - type ActionValidator
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
        on_out_of_range: str | None = None,
    ) -> None:
        self.spec = spec
        self.mode = spec.on_out_of_range if on_out_of_range is None else on_out_of_range
        if self.mode not in ON_OUT_OF_RANGE:
            raise ValueError(f"on_out_of_range = {self.mode!r}: must be one of {ON_OUT_OF_RANGE}")
        self.counts = {
            channel_name: np.zeros(spec.helper_shape_of_channel(channel_name), dtype=np.int64)
            for channel_name in spec.helper_actuator_channels
        }

    # set the clip counts to zero.
    def helper_reset_clip_counts(
        self: ActionValidator,  # self = validator (mixed units) - per-channel limits and actuator ownership for the controller - type ActionValidator
    ) -> None:  # return = None - set the clip counts to zero - type None
        for clip_counts in self.counts.values():
            clip_counts[...] = 0

    # Per channel, per element - number of steps in which the command was clipped.
    def helper_saturation_counts(
        self: ActionValidator,  # self = validator (mixed units) - per-channel limits and actuator ownership for the controller - type ActionValidator
    ) -> dict[str, np.ndarray]:
        return {channel_name: clip_counts.copy() for channel_name, clip_counts in self.counts.items()}

    # check command ownership, shapes, integer types, and limits - return converted copies.
    def validation_actions(
        self: ActionValidator,  # self = validator (mixed units) - per-channel limits and actuator ownership for the controller - type ActionValidator
        actions: Mapping[str, Any],
    ) -> dict[str, np.ndarray]:
        if not isinstance(actions, Mapping):
            raise TypeError(
                f"controller step() must return a dict of channel -> array (use {{}} to hold every "
                f"actuator), got {type(actions).__name__}"
            )
        spec = self.spec
        validated_actions: dict[str, np.ndarray] = {}
        for name, command_values in actions.items():
            if name not in spec.bindings:
                if name in spec.channels:
                    raise ChannelError(f"controller wrote {name!r}, which is a sensor channel")
                raise UndeclaredChannelError(
                    f"controller wrote unknown channel {name!r}; actuators bound to the "
                    f"controller: {sorted(spec.helper_actuator_channels)}"
                )
            if spec.bindings[name] != "controller":
                raise BindingError(
                    f"controller wrote {name!r}, which is bound to the {spec.bindings[name]} "
                    f"(controller_interface.bind)"
                )
            channel_spec = spec.channels[name]
            command_array = np.asarray(command_values)
            expected_shape = spec.helper_shape_of_channel(name)
            if command_array.shape != expected_shape:
                raise ChannelError(
                    f"{name}: expected shape {expected_shape} {channel_spec.shape}, got {command_array.shape}"
                )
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
            outside_limits = (integer_commands < channel_spec.min) | (integer_commands > channel_spec.max)
            if outside_limits.any():
                if self.mode == "error":
                    first_invalid_index = tuple(int(index) for index in np.argwhere(outside_limits)[0])
                    raise ActionRangeError(
                        f"{name}{list(first_invalid_index)} = {int(integer_commands[first_invalid_index])} outside [{channel_spec.min}, {channel_spec.max}] "
                        f"({channel_spec.unit}); set controller_interface.on_out_of_range: clip to "
                        f"saturate instead"
                    )
                self.counts[name] += outside_limits
                integer_commands = np.clip(integer_commands, channel_spec.min, channel_spec.max)
            validated_actions[name] = integer_commands.astype(channel_spec.helper_channel_dtype)
        return validated_actions


# keep previous commands for every ring except active_ring.
# held is the previous flattened command array, with shape (B, act_size).
# Replace inactive entries only for valid (B, N) actuator arrays.
# Other channels pass through unchanged, as do invalid commands that ActionValidator must reject.
# a negative active_ring updates all rings.
# Merge before validation so only commands actually applied are range-checked and counted.
def helper_merge_round_robin(
    spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    actions: Mapping[str, Any],
    held: np.ndarray,
    active_ring: int,
) -> Mapping[str, Any]:
    if active_ring < 0 or not isinstance(actions, Mapping):
        return actions
    merged_actions = dict(actions)
    inactive_rings = np.ones(spec.n_rings, dtype=bool)  # the rings that keep the held command
    inactive_rings[int(active_ring)] = False
    for name, command_values in actions.items():
        channel_spec = spec.channels.get(name)
        if channel_spec is None or channel_spec.kind != "actuator" or tuple(channel_spec.shape) != ("B", "N"):
            continue
        command_array = np.asarray(command_values)
        if command_array.shape != spec.helper_shape_of_channel(name) or command_array.dtype.kind not in "biu":
            continue
        command_array = (
            command_array.astype(np.int64)
            if command_array.dtype != np.uint64
            else np.minimum(command_array, np.uint64(INT64_MAX)).astype(np.int64)
        )
        actuator_field = spec.layout.helper_actuator_field(name)  # where this channel sits in the held act vector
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
def validation_telemetry(
    tel: Mapping[str, Any],
    spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
) -> dict[str, np.ndarray]:
    validated_telemetry = {}
    expected_shape = (spec.n_batch, spec.n_rings)
    for metric_name, metric_values in tel.items():
        metric_array = np.asarray(metric_values)
        if metric_array.dtype.kind not in "biuf":
            raise TypeError(f"telemetry {metric_name!r}: dtype {metric_array.dtype} is not numeric")
        if metric_array.shape != expected_shape:
            raise ChannelError(
                f"telemetry {metric_name!r}: expected shape (B, N) = {expected_shape}, got {metric_array.shape}"
            )
        validated_telemetry[metric_name] = metric_array.astype(np.float64)
    return validated_telemetry
