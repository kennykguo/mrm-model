# Give a controller the observations and commands of one ring or one die.
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from mrm.control.interface.facts import (
    UndeclaredChannelError,
)
from mrm.control.interface.observations import (
    BaseController,
    Observation,
    helper_controller_telemetry,
)
from mrm.control.interface.specification import (
    ControllerSpec,
)
from mrm.core.channels import ChannelError


# Setup information for one per-ring controller - spec, world index b, and ring index n.
@dataclass(frozen=True)
class RingContext:

    spec: ControllerSpec
    b: int
    n: int


# Setup information for one per-world controller - spec and world index b.
@dataclass(frozen=True)
class DieContext:

    spec: ControllerSpec
    b: int


# select one world's or one ring's channels without copying the full observation.
# with ring_index=None, read each array at [world_index] and retain the remaining axes.
# otherwise select that ring, remove fixed size-1 axes, and retain laser/sample axes.
# for this per-ring view, trim sample blocks to their valid count.
# sample flags have no sample axis.
class _ControllerChannelSlice(Mapping):
    __slots__ = (
        "_source_channels",
        "_controller_spec",
        "_world_index",
        "_ring_index",
        "_contains_sample_flags",
    )

    def __init__(
        self: _ControllerChannelSlice,  # self = channels (mixed units) - views of the selected world or ring within the bank’s channel arrays - type _ControllerChannelSlice
        source_channels: Mapping,
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
        world_index: int,  # world_index = b (1) - world index - type int scalar
        ring_index: int | None,
        contains_sample_flags: bool,
    ) -> None:
        (
            self._source_channels,
            self._controller_spec,
            self._world_index,
            self._ring_index,
            self._contains_sample_flags,
        ) = source_channels, spec, world_index, ring_index, contains_sample_flags

    def __getitem__(
        self: _ControllerChannelSlice,  # self = channels (mixed units) - views of the selected world or ring within the bank’s channel arrays - type _ControllerChannelSlice
        name: str,
    ):
        channel_values = self._source_channels[name]  # raises UndeclaredChannelError for undeclared names
        channel_spec = self._controller_spec.channels[name]
        channel_axes = [
            axis for axis in channel_spec.shape if not (self._contains_sample_flags and axis == "M")
        ]
        slice_indices = [self._world_index]
        if self._ring_index is not None:
            for axis in channel_axes[1:]:
                if axis == "N":
                    slice_indices.append(self._ring_index)
                elif axis == "M":
                    slice_indices.append(slice(None))
                elif axis == 1:
                    slice_indices.append(0)
                else:
                    slice_indices.append(slice(None))
        selected_values = channel_values[tuple(slice_indices)]
        if self._ring_index is not None and not self._contains_sample_flags and channel_spec.agg == "block":
            valid_sample_count = int(
                self._source_channels[channel_spec.count_channel][self._world_index, self._ring_index]
            )
            selected_values = selected_values[:valid_sample_count]
        return selected_values

    def __iter__(
        self: _ControllerChannelSlice,  # self = channels (mixed units) - views of the selected world or ring within the bank’s channel arrays - type _ControllerChannelSlice
    ):
        return iter(self._source_channels)

    def __len__(
        self: _ControllerChannelSlice,  # self = channels (mixed units) - views of the selected world or ring within the bank’s channel arrays - type _ControllerChannelSlice
    ) -> int:
        return len(self._source_channels)


# one ring's measurements - b is the world index and n is the ring index.
# (B, N) channels become single values.
# (B, N, M) sample blocks become arrays trimmed to the valid count.
# (B, 1) channels become single values - (B, L) channels keep all laser lines.
# the new-sample flags follow the same selection rules.
@dataclass(frozen=True)
class RingObservation:

    tick: int
    dt_s: float
    b: int
    n: int
    sensors: Mapping
    new: Mapping

    @property
    def helper_time_s(
        self: RingObservation,  # self = sample (mixed units) - sensor readings and sample flags for one ring in one world - type RingObservation
    ) -> float:
        return self.tick * self.dt_s


# one simulated world's measurements - b is its world index.
# Remove the leading B dimension from every channel.
# Sample blocks keep their full capacity - read the count channel to identify valid entries.
# active is the round-robin ring mask or None.
@dataclass(frozen=True)
class DieObservation:

    tick: int
    dt_s: float
    b: int
    sensors: Mapping
    new: Mapping
    active: np.ndarray | None

    @property
    def helper_time_s(
        self: DieObservation,  # self = sample (mixed units) - sensor readings and sample flags from one simulated world - type DieObservation
    ) -> float:
        return self.tick * self.dt_s


# return True for boolean or integer data types - reject floating-point values, including 1.0.
def _validation_has_integer_dtype(value) -> bool:
    value_array = np.asarray(value)
    return value_array.dtype.kind in "biu"


# keep previous actuator commands when a controller writes only part of its output.
class _HeldCommandMixin:

    def _helper_reset_held_commands(self: _HeldCommandMixin) -> None:
        self._held_commands: dict[str, np.ndarray] = {}

    # get the stored commands for an actuator channel.
    # at first use, copy its exposed .applied readback if available.
    # Otherwise use its configured initial command.
    # Reject channels that are not actuators assigned to this controller.
    def _helper_held_command(
        self: _HeldCommandMixin,
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
        obs: Observation,
        channel_name: str,
    ) -> np.ndarray:
        if channel_name not in self._held_commands:
            if channel_name not in spec.channels or spec.channels[channel_name].kind != "actuator":
                raise UndeclaredChannelError(
                    f"{channel_name!r} is not an actuator bound to this controller "
                    f"(bound: {sorted(spec.helper_actuator_channels)})"
                )
            readback_channel = channel_name + ".applied"
            if readback_channel in spec.channels:
                self._held_commands[channel_name] = np.array(obs.sensors[readback_channel], dtype=np.int64)
            else:
                self._held_commands[channel_name] = np.full(
                    spec.helper_shape_of_channel(channel_name), spec.channels[channel_name].init, dtype=np.int64
                )
        return self._held_commands[channel_name]


# run an algorithm written for one ring across all worlds and rings.
# factory(RingContext) creates a controller with step(RingObservation).
# it returns one integer code for each actuator it changes.
# Optional telemetry values are scalars.
# Create one instance per world and ring at reset.
# Under round_robin, call only the active ring's instance.
# keep previous commands for channels or rings that are not written.
class PerRing(BaseController, _HeldCommandMixin):
    name = "per_ring"

    def __init__(
        self: PerRing,  # self = controller (mixed units) - per-ring algorithm instances across the simulated worlds - type PerRing
        factory: Callable[[RingContext], Any],
        *,
        name: str | None = None,
        latency_ticks: int = 0,
    ) -> None:
        super().__init__()
        self.factory = factory
        if name is not None:
            self.name = name
        self.latency_ticks = int(latency_ticks)
        self._controller_instances: list[list[Any]] = []

    def reset(
        self: PerRing,  # self = controller (mixed units) - per-ring algorithm instances across the simulated worlds - type PerRing
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> None:
        super().reset(spec)
        self._helper_reset_held_commands()
        self._controller_instances = [
            [self.factory(RingContext(spec, world_index, ring_index)) for ring_index in range(spec.n_rings)]
            for world_index in range(spec.n_batch)
        ]

    def step(
        self: PerRing,  # self = controller (mixed units) - per-ring algorithm instances across the simulated worlds - type PerRing
        obs: Observation,
    ) -> dict[str, np.ndarray]:
        spec = self._validation_reset_spec()
        written_channels: set[str] = set()
        for world_index in range(spec.n_batch):
            for ring_index in range(spec.n_rings):
                if obs.active is not None and not obs.active[ring_index]:
                    continue
                ring_observation = RingObservation(
                    obs.tick,
                    obs.dt_s,
                    world_index,
                    ring_index,
                    _ControllerChannelSlice(obs.sensors, spec, world_index, ring_index, False),
                    _ControllerChannelSlice(obs.new, spec, world_index, ring_index, True),
                )
                ring_actions = (
                    self._controller_instances[world_index][ring_index].step(ring_observation) or {}
                )
                for channel_name, command_value in ring_actions.items():
                    held_commands = self._helper_held_command(spec, obs, channel_name)
                    if spec.channels[channel_name].shape != ("B", "N"):
                        raise ChannelError(
                            f"PerRing can only write (B, N) channels; {channel_name} is {spec.channels[channel_name].shape}"
                        )
                    if np.ndim(command_value) != 0 or not _validation_has_integer_dtype(command_value):
                        raise TypeError(
                            f"PerRing ring ({world_index}, {ring_index}) wrote {channel_name} = {command_value!r}; expected one integer code"
                        )
                    held_commands[world_index, ring_index] = int(command_value)
                    written_channels.add(channel_name)
        return {channel_name: self._held_commands[channel_name].copy() for channel_name in written_channels}

    # every instance's telemetry as (B, N) arrays (NaN where an instance does not report a key).
    def telemetry(
        self: PerRing,  # self = controller (mixed units) - per-ring algorithm instances across the simulated worlds - type PerRing
    ) -> dict[str, np.ndarray]:
        spec = self._validation_reset_spec()
        telemetry_arrays: dict[str, np.ndarray] = {}
        for world_index in range(spec.n_batch):
            for ring_index in range(spec.n_rings):
                for metric_name, metric_value in helper_controller_telemetry(
                    self._controller_instances[world_index][ring_index]
                ).items():
                    if metric_name not in telemetry_arrays:
                        telemetry_arrays[metric_name] = np.full((spec.n_batch, spec.n_rings), np.nan)
                    telemetry_arrays[metric_name][world_index, ring_index] = float(metric_value)
        return telemetry_arrays


# run an algorithm written for one simulated world across all worlds.
# factory(DieContext) creates an object with step(DieObservation).
# Its command arrays omit the B dimension - for example, return N heater commands for that world.
# Optional telemetry contains one value per ring.
# previous commands are retained when a channel is omitted.
class PerDie(BaseController, _HeldCommandMixin):
    name = "per_die"

    def __init__(
        self: PerDie,  # self = controller (mixed units) - per-world algorithm instances and their held commands - type PerDie
        factory: Callable[[DieContext], Any],
        *,
        name: str | None = None,
        latency_ticks: int = 0,
    ) -> None:
        super().__init__()
        self.factory = factory
        if name is not None:
            self.name = name
        self.latency_ticks = int(latency_ticks)
        self._controller_instances: list[Any] = []

    def reset(
        self: PerDie,  # self = controller (mixed units) - per-world algorithm instances and their held commands - type PerDie
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> None:
        super().reset(spec)
        self._helper_reset_held_commands()
        self._controller_instances = [
            self.factory(DieContext(spec, world_index)) for world_index in range(spec.n_batch)
        ]

    def step(
        self: PerDie,  # self = controller (mixed units) - per-world algorithm instances and their held commands - type PerDie
        obs: Observation,
    ) -> dict[str, np.ndarray]:
        spec = self._validation_reset_spec()
        written_channels: set[str] = set()
        for world_index in range(spec.n_batch):
            world_observation = DieObservation(
                obs.tick,
                obs.dt_s,
                world_index,
                _ControllerChannelSlice(obs.sensors, spec, world_index, None, False),
                _ControllerChannelSlice(obs.new, spec, world_index, None, True),
                obs.active,
            )
            world_actions = self._controller_instances[world_index].step(world_observation) or {}
            for channel_name, command_values in world_actions.items():
                held_commands = self._helper_held_command(spec, obs, channel_name)
                command_array = np.asarray(command_values)
                if command_array.shape != held_commands.shape[1:]:
                    raise ChannelError(
                        f"PerDie element {world_index} wrote {channel_name} with shape {command_array.shape}; expected {held_commands.shape[1:]}"
                    )
                if not _validation_has_integer_dtype(command_array):
                    raise TypeError(
                        f"PerDie element {world_index} wrote {channel_name} with dtype {command_array.dtype}; expected integer codes"
                    )
                held_commands[world_index] = command_array
                written_channels.add(channel_name)
        return {channel_name: self._held_commands[channel_name].copy() for channel_name in written_channels}

    # every instance's telemetry as (B, N) arrays (NaN where an instance does not report a key).
    def telemetry(
        self: PerDie,  # self = controller (mixed units) - per-world algorithm instances and their held commands - type PerDie
    ) -> dict[str, np.ndarray]:
        spec = self._validation_reset_spec()
        telemetry_arrays: dict[str, np.ndarray] = {}
        for world_index in range(spec.n_batch):
            for metric_name, metric_values in helper_controller_telemetry(
                self._controller_instances[world_index]
            ).items():
                if metric_name not in telemetry_arrays:
                    telemetry_arrays[metric_name] = np.full((spec.n_batch, spec.n_rings), np.nan)
                telemetry_arrays[metric_name][world_index] = np.asarray(metric_values, dtype=np.float64)
        return telemetry_arrays
