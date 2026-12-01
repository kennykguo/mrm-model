# Schedule several controllers and deliver each one its own sensor sampling window.
from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from mrm.control.interface.facts import (
    SCHEDULES,
)
from mrm.control.interface.observations import (
    Controller,
    Observation,
    helper_controller_fast_kernel,
    helper_controller_telemetry,
)
from mrm.control.interface.specification import (
    ControllerSpec,
)
from mrm.control.interface.views import (
    _HeldCommandMixin,
)
from mrm.core.channels import ChannelError
from mrm.core.timing import (
    TimingError,
    helper_is_schedule_edge,
    helper_schedule_edge_index,
    validation_rate_period_ticks,
)


# Collect measurements between updates of a slower child controller.
# use each channel's aggregation rule - latest replaces, sum/count add, and all/any combine flags.
# sample blocks retain the newest valid samples up to max_samples_per_step per ring.
# their count channels track how many entries are valid.
class _ChildObservationWindow:

    # prepare empty accumulators for one child's sensors and identify its sample blocks and count channels.
    def __init__(
        self: _ChildObservationWindow,  # self = window (mixed units) - measurements accumulated between updates of one child controller - type _ChildObservationWindow
        spec_child: ControllerSpec,  # spec_child = spec_child (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> None:  # return = None - store the child interface and empty accumulators - type None
        self.spec = spec_child
        self.max_samples_per_step = spec_child.samples_per_step
        self.sensor_values: dict[str, np.ndarray] = {}
        self.new_sample_flags: dict[str, np.ndarray] = {}
        # sample blocks use the block aggregation rule and each names its count channel.
        self.sample_block_channels = {
            channel_name: channel_spec
            for channel_name, channel_spec in spec_child.helper_sensor_channels.items()
            if channel_spec.agg == "block"
        }
        self.count_channels = {
            channel_spec.count_channel for channel_spec in self.sample_block_channels.values()
        }
        # the accumulator arrays are allocated at the first observation.
        self.initialized = False

    # Clear accumulated samples, counts, and flags after delivery - retain latest-value channels.
    def _helper_clear_observation_window(
        self: _ChildObservationWindow,  # self = window (mixed units) - measurements accumulated between updates of one child controller - type _ChildObservationWindow
    ) -> None:  # return = None - clear accumulated samples, counts, and flags after delivery and retain latest-value channels - type None
        # reset each channel to the starting value of its aggregation rule.
        for channel_name, channel_spec in self.spec.helper_sensor_channels.items():
            # sample blocks restart empty.
            if channel_spec.agg == "block":
                self.sensor_values[channel_name][...] = 0
            # event sums and counts restart at zero - block count channels are cleared below.
            elif channel_spec.agg in ("sum", "count") and channel_name not in self.count_channels:
                self.sensor_values[channel_name][...] = 0
            # an all-combination restarts true so a later false value clears it.
            elif channel_spec.agg == "all":
                self.sensor_values[channel_name][...] = True
            # an any-combination restarts false so a later true value sets it.
            elif channel_spec.agg == "any":
                self.sensor_values[channel_name][...] = False
        # the count channels of sample blocks restart at zero valid samples.
        for count_channel in self.count_channels:
            self.sensor_values[count_channel][...] = 0
        # no channel has new data after delivery.
        for sample_flags in self.new_sample_flags.values():
            sample_flags[...] = False

    # add one base update's measurements to this child's collection window.
    def helper_add_observation(
        self: _ChildObservationWindow,  # self = window (mixed units) - measurements accumulated between updates of one child controller - type _ChildObservationWindow
        obs: Observation,  # obs = sample (mixed units) - sensor readings and new-sample flags of one base update - type Observation
    ) -> None:  # return = None - add one base update's measurements to this child's collection window - type None
        spec = self.spec
        # allocate the accumulators at the first observation using this child's dimensions.
        if not self.initialized:
            # each sensor receives a value array and a per-world flag array without the M axis.
            for channel_name, channel_spec in spec.helper_sensor_channels.items():
                # values use the channel's shape and dtype, and flags prepend the B axis to the arrival shape.
                self.sensor_values[channel_name] = np.zeros(
                    channel_spec.helper_channel_shape(spec.helper_dimensions), dtype=channel_spec.helper_channel_dtype
                )
                self.new_sample_flags[channel_name] = np.zeros(
                    (spec.n_batch,) + channel_spec.helper_arrival_shape(spec.helper_dimensions), dtype=bool
                )
            self.initialized = True
            self._helper_clear_observation_window()
        # read the count channels of this base update before merging their blocks.
        incoming_counts = {
            count_channel: np.asarray(obs.sensors[count_channel]) for count_channel in self.count_channels
        }
        # merge each sensor that is not a sample block by its aggregation rule.
        for channel_name, channel_spec in spec.helper_sensor_channels.items():
            incoming_values = np.asarray(obs.sensors[channel_name])
            # sample blocks are merged ring by ring below.
            if channel_spec.agg == "block":
                continue
            # count channels are updated together with their blocks below.
            if channel_name in self.count_channels:
                continue
            # latest replaces the stored value.
            if channel_spec.agg == "latest":
                self.sensor_values[channel_name][...] = incoming_values
            # sum and count add the new values in the stored dtype.
            elif channel_spec.agg in ("sum", "count"):
                self.sensor_values[channel_name] += incoming_values.astype(
                    self.sensor_values[channel_name].dtype
                )
            # all combines flags with a logical and.
            elif channel_spec.agg == "all":
                self.sensor_values[channel_name] &= incoming_values.astype(bool)
            # any combines flags with a logical or.
            elif channel_spec.agg == "any":
                self.sensor_values[channel_name] |= incoming_values.astype(bool)
            self.new_sample_flags[channel_name] |= np.asarray(obs.new[channel_name], dtype=bool)
        # merge each group of sample blocks that shares a count channel.
        for count_channel in self.count_channels:
            sample_channels = [
                channel_name
                for channel_name, channel_spec in self.sample_block_channels.items()
                if channel_spec.count_channel == count_channel
            ]
            new_sample_counts = incoming_counts[count_channel]
            stored_sample_counts = self.sensor_values[count_channel]
            # visit every world.
            for world_index in range(spec.n_batch):
                # each ring keeps its own sample history.
                for ring_index in range(spec.n_rings):
                    new_sample_count = int(new_sample_counts[world_index, ring_index])
                    # a ring without new samples keeps its stored block.
                    if new_sample_count <= 0:
                        continue
                    stored_sample_count = int(stored_sample_counts[world_index, ring_index])
                    # append the new samples and keep the newest max_samples_per_step of them.
                    for channel_name in sample_channels:
                        new_samples = np.asarray(obs.sensors[channel_name])[
                            world_index, ring_index, :new_sample_count
                        ]
                        retained_samples = np.concatenate(
                            [
                                self.sensor_values[channel_name][
                                    world_index, ring_index, :stored_sample_count
                                ],
                                new_samples,
                            ]
                        )[-self.max_samples_per_step :]
                        self.sensor_values[channel_name][world_index, ring_index, : retained_samples.size] = (
                            retained_samples
                        )
                    # the stored count is capped at the block capacity.
                    stored_sample_counts[world_index, ring_index] = min(
                        stored_sample_count + new_sample_count, self.max_samples_per_step
                    )
            # mark new data on the block channels and on their count channel.
            for channel_name in sample_channels + [count_channel]:
                self.new_sample_flags[channel_name] |= np.asarray(obs.new[channel_name], dtype=bool)

    # Copy the collected measurements into a child Observation, then clear the window.
    # axes - N = rings.
    def helper_release_observation(
        self: _ChildObservationWindow,  # self = window (mixed units) - measurements accumulated between updates of one child controller - type _ChildObservationWindow
        tick: int,  # tick = time (ticks) - base controller edge at which the child runs - type int
        dt_s: float,  # dt_s = step (s) - duration of one simulation tick - type float
        active: np.ndarray | None,  # active = mask (1) - this child's round-robin ring mask, shape (N,), or None for all rings - type np.ndarray | None
    ) -> Observation:  # return = sample (mixed units) - copies of the accumulated readings and new-sample flags for the child - type Observation
        child_observation = Observation(
            tick,
            dt_s,
            {
                channel_name: channel_values.copy()
                for channel_name, channel_values in self.sensor_values.items()
            },
            {
                channel_name: sample_flags.copy()
                for channel_name, sample_flags in self.new_sample_flags.items()
            },
            active,
        )
        self._helper_clear_observation_window()
        return child_observation


# run several controllers at different update rates.
# Supply (controller, rate_hz) entries, optionally with phase_ticks as a third item.
# for example - CompositeController([(fast_lock, 100e3), (supervisor, 1e3)]).
# the simulator calls this wrapper at a common tick interval that fits every child's period and phase.
# each child receives measurements collected since its own previous update.
# when they write during the same wrapper update, the later child in the list wins.
# Omitted commands keep their previous settings.
# the wrapper uses the largest child computation delay, which conservatively models children with shorter delays.
# set this wrapper's schedule to round_robin to update one ring per child update.
# each child advances through rings at its own rate - non-ring channels are applied in full.
# keep the outer controller_interface.schedule simultaneous to avoid applying round-robin twice.
# this wrapper runs on the Python path.
# compiled composition and child fast_kernel callbacks are not supported.
class CompositeController(_HeldCommandMixin):
    # check the (controller, rate_hz[, phase_ticks]) entries and set the wrapper's name, delay and schedule.
    def __init__(
        self: CompositeController,  # self = controller (mixed units) - child controllers, their update periods and their held commands - type CompositeController
        children: Sequence[tuple],  # children = entries (mixed units) - (controller, rate_hz[, phase_ticks]) for each child, with rate in Hz and phase in ticks - type Sequence[tuple]
        schedule: str = "simultaneous",  # schedule = rule (1) - simultaneous or round_robin ring updates for the children - type str
        name: str = "composite",  # name = label (1) - controller name of the wrapper - type str
    ) -> None:  # return = None - store the checked children and the wrapper settings - type None
        # only the schedules listed in SCHEDULES are defined.
        if schedule not in SCHEDULES:
            raise ValueError(f"schedule {schedule!r} must be one of {SCHEDULES}")
        # a composite needs at least one child to run.
        if not children:
            raise ValueError("CompositeController needs at least one child")
        self.children = []
        # check each entry before accepting it.
        for child_index, entry in enumerate(children):
            # an entry is (controller, rate_hz) or (controller, rate_hz, phase_ticks).
            if len(entry) not in (2, 3):
                raise ValueError(
                    f"child {child_index}: expected (controller, rate_hz[, phase_ticks]), got {entry!r}"
                )
            child_controller, child_rate_hz = entry[0], float(entry[1])
            # the third item is optional, and an omitted phase places the first update at phase zero.
            child_phase_ticks = int(entry[2]) if len(entry) == 3 else 0
            # each child must implement the Controller protocol.
            if not isinstance(child_controller, Controller):
                raise TypeError(
                    f"child {child_index} ({child_controller!r}) does not implement the Controller protocol"
                )
            # a composite has no fast_kernel of its own, so a child kernel cannot be scheduled.
            if helper_controller_fast_kernel(child_controller) is not None:
                # the plant would never call it (a composite runs on the Python path and has no fast_kernel), so a dither written as a fast_kernel would silently vanish
                raise TypeError(
                    f"child {child_index} ({getattr(child_controller, 'name', child_controller)!r}) declares a fast_kernel, which a "
                    f"CompositeController cannot run; run that controller alone"
                )
            self.children.append((child_controller, child_rate_hz, child_phase_ticks))
        self.schedule = schedule
        self.name = name
        # the largest child computation delay conservatively models children with shorter delays.
        self.latency_ticks = max(int(child.latency_ticks) for child, _, _ in self.children)
        self.fast_kernel = None
        # the interface, child interfaces and observation windows are created by reset(spec).
        self.spec: ControllerSpec | None = None
        self._child_specs: list[ControllerSpec] = []
        self._observation_windows: list[_ChildObservationWindow] = []

    # from `controller.params` - {children: [{name, rate_hz, params?, phase_ticks?}], schedule?}.
    @classmethod
    def from_params(
        cls: type[CompositeController],  # cls = factory (1) - class constructed by this factory - type type[CompositeController]
        params: Mapping[str, Any],  # params = settings (mixed units) - controller.params with children, an optional schedule and an optional name - type Mapping[str, Any]
    ) -> "CompositeController":  # return = controller (mixed units) - composite of the registry-built children - type CompositeController
        from mrm.control import registry

        child_controllers = []
        # build each child from its registry name, parameters, rate and optional phase.
        for child_index, child_config in enumerate(params.get("children", ())):
            # every child entry needs a registry name and an update rate.
            if "name" not in child_config or "rate_hz" not in child_config:
                raise ValueError(f"controller.params.children[{child_index}] needs name and rate_hz")
            child_controller = registry.assembly_controller(child_config["name"], child_config.get("params"))
            child_controllers.append(
                (child_controller, float(child_config["rate_hz"]), int(child_config.get("phase_ticks", 0)))
            )
        return cls(
            child_controllers,
            schedule=params.get("schedule", "simultaneous"),
            name=params.get("name", "composite"),
        )

    # the period of every child in plant ticks (each rate must give a whole number of ticks).
    def helper_child_periods(
        self: CompositeController,  # self = controller (mixed units) - child controllers, their update periods and their held commands - type CompositeController
        tick_s: float,  # tick_s = dt (s) - plant simulation tick - type float
    ) -> list[int]:  # return = periods (ticks) - update period of each child in list order - type list[int]
        return [
            validation_rate_period_ticks(child_rate_hz, tick_s, f"controller.params.children[{child_index}].rate_hz")
            for child_index, (_, child_rate_hz, _) in enumerate(self.children)
        ]

    # find the common tick interval that fits every child's update period and phase.
    def helper_base_period_ticks(
        self: CompositeController,  # self = controller (mixed units) - child controllers, their update periods and their held commands - type CompositeController
        tick_s: float,  # tick_s = dt (s) - plant simulation tick - type float
    ) -> int:  # return = period (ticks) - greatest common divisor of the child periods and nonzero phases - type int
        base_period = 0
        # the common interval must divide every child period and every nonzero phase.
        for child_period, (_, _, child_phase) in zip(self.helper_child_periods(tick_s), self.children):
            base_period = math.gcd(base_period, child_period)
            # a zero phase places no extra constraint on the grid.
            base_period = math.gcd(base_period, child_phase) if child_phase else base_period
        return base_period

    # check the base grid, then reset every child with its own spec (its period, phase and schedule).
    def reset(
        self: CompositeController,  # self = controller (mixed units) - child controllers, their update periods and their held commands - type CompositeController
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> None:  # return = None - check the base grid, then reset every child with its own spec (its period, phase and schedule) - type None
        # the composite applies round_robin itself, so an outer round_robin schedule would apply it twice.
        if spec.schedule != "simultaneous":
            raise ValueError(
                f"CompositeController: controller_interface.schedule = {spec.schedule!r}; the engine "
                f"would multiplex the composite's output over the rings on top of its own schedule "
                f"({self.schedule!r}). Set the interface schedule to simultaneous and the composite's "
                f"schedule (controller.params.schedule) to round_robin"
            )
        self.spec = spec
        self._helper_reset_held_commands()
        child_periods = self.helper_child_periods(spec.tick_s)
        timing_errors = []
        # check that every child period and phase lies on the composite's base grid.
        for child_index, (child_period, (_, _, child_phase)) in enumerate(zip(child_periods, self.children)):
            # a remainder means a child edge falls between base edges.
            if child_period % spec.period_ticks or (child_phase - spec.phase_ticks) % spec.period_ticks:
                timing_errors.append(
                    f"child {child_index}: period {child_period} / phase {child_phase} ticks is not on the composite's base grid of "
                    f"{spec.period_ticks} ticks (set controller_interface.update_rate_hz to "
                    f"1 / ({self.helper_base_period_ticks(spec.tick_s)} * dt))"
                )
        # report every off-grid child together.
        if timing_errors:
            raise TimingError("; ".join(timing_errors))
        # each child receives an interface with its own period and phase and the composite's schedule.
        self._child_specs = [
            dataclasses.replace(spec.assembly_with_period(child_period, child_phase), schedule=self.schedule)
            for child_period, (_, _, child_phase) in zip(child_periods, self.children)
        ]
        self._observation_windows = [_ChildObservationWindow(child_spec) for child_spec in self._child_specs]
        # reset each child with its own interface.
        for (child_controller, _, _), child_spec in zip(self.children, self._child_specs):
            child_controller.reset(child_spec)

    # Collect observations, run children whose update is due, and merge their commands.
    def step(
        self: CompositeController,  # self = controller (mixed units) - child controllers, their update periods and their held commands - type CompositeController
        obs: Observation,  # obs = sample (mixed units) - released sensor readings, new-sample flags and active rings at this base edge - type Observation
    ) -> dict[str, np.ndarray]:  # return = commands (codes) - copies of the held commands of the channels written this step, each with its channel's concrete shape - type dict[str, np.ndarray]
        spec = self.spec
        # the child interfaces and windows exist only after reset(spec).
        if spec is None:
            raise RuntimeError("CompositeController: call reset(spec) first")
        written_channels: set[str] = set()
        # recover the scheduled edge - the actual tick can be late by up to tick_jitter_ticks
        base_edge_index = int(helper_schedule_edge_index(obs.tick, spec.period_ticks, spec.phase_ticks))
        scheduled_tick = spec.phase_ticks + base_edge_index * spec.period_ticks
        # a call before the first edge or later than the allowed jitter is not on the base grid.
        if base_edge_index < 0 or obs.tick - scheduled_tick > spec.tick_jitter_ticks:
            raise TimingError(
                f"CompositeController called at tick {obs.tick}, which is not on its base grid "
                f"(period {spec.period_ticks}, phase {spec.phase_ticks}, jitter <= "
                f"{spec.tick_jitter_ticks} ticks)"
            )
        # feed every child's window, then run the children whose edge is due.
        for (child_controller, _, _), child_spec, observation_window in zip(
            self.children, self._child_specs, self._observation_windows
        ):
            observation_window.helper_add_observation(obs)
            # a child between its own edges only accumulates measurements.
            if not helper_is_schedule_edge(scheduled_tick, child_spec.period_ticks, child_spec.phase_ticks):
                continue
            active_rings = None
            active_ring_index = -1
            # under round_robin each child advances one ring per child update.
            if self.schedule == "round_robin":
                # the child's own edge count selects its ring.
                active_ring_index = (
                    int(helper_schedule_edge_index(scheduled_tick, child_spec.period_ticks, child_spec.phase_ticks))
                    % spec.n_rings
                )
                active_rings = np.zeros(spec.n_rings, dtype=bool)
                active_rings[active_ring_index] = True
            child_actions = (
                child_controller.step(
                    observation_window.helper_release_observation(obs.tick, obs.dt_s, active_rings)
                )
                or {}
            )
            # merge each written channel into the held commands - a later child overrides an earlier one.
            for channel_name, command_values in child_actions.items():
                held_commands = self._helper_held_command(spec, obs, channel_name)
                command_array = np.asarray(command_values)
                # a child must write the full channel shape.
                if command_array.shape != held_commands.shape:
                    raise ChannelError(
                        f"child {child_controller.name!r} wrote {channel_name} with shape {command_array.shape}; expected {held_commands.shape}"
                    )
                # child commands must be integer codes.
                if command_array.dtype.kind not in "biu":
                    raise TypeError(
                        f"child {child_controller.name!r} wrote {channel_name} with dtype {command_array.dtype}; expected integer codes"
                    )
                # under round_robin only the active ring of a per-ring channel is updated.
                if active_ring_index >= 0 and spec.channels[channel_name].shape[:2] == ("B", "N"):
                    held_commands[:, active_ring_index] = command_array[:, active_ring_index]
                else:
                    # non-ring channels, and every channel without round_robin, are applied in full.
                    held_commands[...] = command_array
                written_channels.add(channel_name)
        return {channel_name: self._held_commands[channel_name].copy() for channel_name in written_channels}

    # every child's telemetry, keys prefixed `<child name>.` (`<name><index>.` when two share a name).
    def telemetry(
        self: CompositeController,  # self = controller (mixed units) - child controllers, their update periods and their held commands - type CompositeController
    ) -> dict[str, np.ndarray]:  # return = telemetry (mixed units) - child diagnostics keyed by prefixed metric name, in the shape each child reports - type dict[str, np.ndarray]
        combined_telemetry = {}
        child_names = [child.name for child, _, _ in self.children]
        # prefix each child's metrics so children cannot overwrite each other's keys.
        for child_index, (child_controller, _, _) in enumerate(self.children):
            # a shared child name gets its list index appended to stay unique.
            metric_prefix = (
                child_controller.name
                if child_names.count(child_controller.name) == 1
                else f"{child_controller.name}{child_index}"
            )
            # copy each child metric under its prefixed key.
            for metric_name, metric_values in helper_controller_telemetry(child_controller).items():
                combined_telemetry[f"{metric_prefix}.{metric_name}"] = metric_values
        return combined_telemetry
