# Deliver declared sensor channels and hold the values of commands between updates.
from __future__ import annotations

import dataclasses
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Protocol, runtime_checkable

import numpy as np

from mrm.control.interface.facts import (
    UndeclaredChannelError,
)
from mrm.control.interface.specification import (
    ControllerSpec,
)


# a read-only dictionary of the channels provided to this controller.
# Reading an undeclared name raises UndeclaredChannelError.
# Array views are read-only so a controller cannot accidentally overwrite the simulator's sensor buffers.
class StrictChannels(Mapping):
    __slots__ = ("_channels_by_name", "_channel_kind")

    def __init__(
        self: StrictChannels,  # self = channels (mixed units) - read-only values of channels visible to this controller - type StrictChannels
        data: Mapping[str, Any],
        what: str = "sensor",
    ) -> None:
        readonly_channels = {}
        for channel_name, channel_values in data.items():
            channel_array = np.asarray(channel_values)
            if channel_array.flags.writeable:
                channel_array = channel_array.view()
                channel_array.flags.writeable = False
            readonly_channels[channel_name] = channel_array
        self._channels_by_name = readonly_channels
        self._channel_kind = what

    def __getitem__(
        self: StrictChannels,  # self = channels (mixed units) - read-only values of channels visible to this controller - type StrictChannels
        name: str,
    ) -> np.ndarray:
        try:
            return self._channels_by_name[name]
        except KeyError:
            raise UndeclaredChannelError(
                f"{self._channel_kind} channel {name!r} is not declared for this controller (declared: {sorted(self._channels_by_name)})"
            ) from None

    def __iter__(
        self: StrictChannels,  # self = channels (mixed units) - read-only values of channels visible to this controller - type StrictChannels
    ) -> Iterator[str]:
        return iter(self._channels_by_name)

    def __len__(
        self: StrictChannels,  # self = channels (mixed units) - read-only values of channels visible to this controller - type StrictChannels
    ) -> int:
        return len(self._channels_by_name)

    def __repr__(
        self: StrictChannels,  # self = channels (mixed units) - read-only values of channels visible to this controller - type StrictChannels
    ) -> str:
        return f"StrictChannels({sorted(self._channels_by_name)})"


# Measurements and sample flags given to step(obs).
# use obs["tx.monitor.latest"] or obs.sensors["tx.monitor.latest"].
# each channel is an array whose first dimension is B, the number of simulated worlds.
# Undeclared names raise an error.
# tick is the current simulation tick.
# dt_s is the duration of one simulation tick in s.
# the controller update interval can span several ticks.
# t_s converts tick to seconds.
# new contains True where a channel received new data since the previous update.
# these flags have no sample (M) dimension.
# active identifies rings allowed to update - None means all rings.
# copy them first.
# the read-only views are valid during step().
# the simulator can reuse their buffers at the next update.
@dataclass(frozen=True)
class Observation:

    tick: int
    dt_s: float
    sensors: Mapping
    new: Mapping = dataclasses.field(default_factory=dict)
    active: np.ndarray | None = None

    def __post_init__(
        self: Observation,  # self = sample (mixed units) - released sensor readings, validity flags and applied settings at the controller edge - type Observation
    ) -> None:
        object.__setattr__(self, "tick", int(self.tick))
        if not isinstance(self.sensors, StrictChannels):
            object.__setattr__(self, "sensors", StrictChannels(self.sensors, "sensor"))
        if not isinstance(self.new, StrictChannels):
            object.__setattr__(self, "new", StrictChannels(self.new, "new-sample flag of"))

    # derived time in seconds, tick * dt_s (never accumulated).
    @property
    def helper_time_s(
        self: Observation,  # self = sample (mixed units) - released sensor readings, validity flags and applied settings at the controller edge - type Observation
    ) -> float:
        return self.tick * self.dt_s

    def __getitem__(
        self: Observation,  # self = sample (mixed units) - released sensor readings, validity flags and applied settings at the controller edge - type Observation
        name: str,
    ) -> np.ndarray:
        return self.sensors[name]

    # index of the single active ring under round_robin, or -1 when all rings are active.
    @property
    def helper_active_ring(
        self: Observation,  # self = sample (mixed units) - released sensor readings, validity flags and applied settings at the controller edge - type Observation
    ) -> int:
        if self.active is None:
            return -1
        active_ring_indices = np.flatnonzero(self.active)
        return int(active_ring_indices[0]) if active_ring_indices.size == 1 else -1


# the methods and attributes that every controller must provide.
# Required - name, latency_ticks (computation delay), reset(spec), and step(obs).
# step() returns a dictionary of actuator-code arrays.
# Optional - telemetry() for diagnostic arrays and fast_kernel for a compiled sample-block callback.
# the helpers below read these optional parts.
@runtime_checkable
class Controller(Protocol):
    name: str
    latency_ticks: int

    def reset(
        self: Controller,
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> None: ...

    def step(
        self: Controller,
        obs: Observation,
    ) -> dict[str, np.ndarray]: ...


# `ctrl.telemetry()` if it exists, else {}.
def helper_controller_telemetry(ctrl: Any) -> dict[str, np.ndarray]:
    telemetry_function = getattr(ctrl, "telemetry", None)
    return dict(telemetry_function()) if callable(telemetry_function) else {}


# `ctrl.fast_kernel` if it exists, else None.
def helper_controller_fast_kernel(ctrl: Any):
    return getattr(ctrl, "fast_kernel", None)


# Shared setup for a Python controller.
# it builds self.params from the Params dataclass, stores spec during reset(), and creates arrays with dimensions from spec.
# for example, self.zeros("B", "N") creates one zero per world and ring.
# Unknown setting names raise an error.
# write step(obs).
# if you override reset(spec), call super().reset(spec) before using the array helpers.
# telemetry() is optional and returns an empty dictionary by default.
class BaseController:

    name: ClassVar[str] = "base"
    latency_ticks: int = 0
    fast_kernel = None

    @dataclass
    class Params:
        pass

    def __init__(
        self: BaseController,
        params: Mapping[str, Any] | Any | None = None,
        **overrides: Any,
    ) -> None:
        self.params = self._assembly_controller_params(params, overrides)
        self.spec: ControllerSpec | None = None

    # build the declared controller settings, apply overrides, and reject unknown setting names.
    @classmethod
    def _assembly_controller_params(
        cls: type[BaseController],
        params,
        overrides,
    ):
        settings_class = cls.Params
        if params is not None and isinstance(params, settings_class):
            return dataclasses.replace(params, **overrides) if overrides else params
        setting_values = dict(params or {})
        setting_values.update(overrides)
        allowed_settings = {field.name for field in dataclasses.fields(settings_class)}
        unknown_settings = set(setting_values) - allowed_settings
        if unknown_settings:
            raise TypeError(
                f"{cls.__name__}: unknown controller.params {sorted(unknown_settings)}; allowed: {sorted(allowed_settings)}"
            )
        return settings_class(**setting_values)

    # store the interface description before allocating controller state.
    def reset(
        self: BaseController,
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> None:  # return = None - store the interface description before allocating controller state - type None
        self.spec = spec

    def step(
        self: BaseController,
        obs: Observation,
    ) -> dict[str, np.ndarray]:
        raise NotImplementedError(f"{type(self).__name__}.step")

    def telemetry(self: BaseController) -> dict[str, np.ndarray]:
        return {}

    # helpers
    def _validation_reset_spec(self: BaseController) -> ControllerSpec:
        if self.spec is None:
            raise RuntimeError(f"{type(self).__name__}: call reset(spec) first")
        return self.spec


    # Concrete shape of symbols such as ('B', 'N') from the spec.
    def helper_named_shape(
        self: BaseController,
        *symbols,
    ) -> tuple[int, ...]:
        dimensions = self._validation_reset_spec().helper_dimensions
        return tuple(
            dimensions[dimension] if isinstance(dimension, str) else int(dimension) for dimension in symbols
        )

    # Create zeros with named dimensions - ("B", "N") means one entry per world and ring.
    def assembly_zeros(
        self: BaseController,
        *symbols,
        dtype=np.float64,
    ) -> np.ndarray:
        return np.zeros(self.helper_named_shape(*symbols), dtype=dtype)

    # Create an array of fill_value using dimensions such as ("B", "N").
    def assembly_full(
        self: BaseController,
        *symbols,
        fill_value,
        dtype=np.float64,
    ) -> np.ndarray:
        return np.full(self.helper_named_shape(*symbols), fill_value, dtype=dtype)
