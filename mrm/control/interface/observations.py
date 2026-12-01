# Deliver declared sensor channels and hold the values of commands between updates.
from __future__ import annotations

import dataclasses
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Protocol, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike, DTypeLike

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

    # store read-only array views of the supplied channels.
    def __init__(
        self: StrictChannels,  # self = channels (mixed units) - read-only values of channels visible to this controller - type StrictChannels
        data: Mapping[str, Any],  # data = channels (channel units) - array-like values keyed by channel name - type Mapping[str, Any]
        what: str = "sensor",  # what = kind (1) - channel description used in the undeclared-name error - type str
    ) -> None:  # return = None - store the read-only views and the channel description - type None
        readonly_channels = {}
        # wrap every channel as an array the controller cannot write.
        for channel_name, channel_values in data.items():
            channel_array = np.asarray(channel_values)
            # a writable array is replaced by a read-only view of the same buffer.
            if channel_array.flags.writeable:
                channel_array = channel_array.view()
                channel_array.flags.writeable = False
            readonly_channels[channel_name] = channel_array
        self._channels_by_name = readonly_channels
        self._channel_kind = what

    # return a declared channel, or report the declared names for an undeclared one.
    def __getitem__(
        self: StrictChannels,  # self = channels (mixed units) - read-only values of channels visible to this controller - type StrictChannels
        name: str,  # name = channel (1) - channel name requested by the controller - type str
    ) -> np.ndarray:  # return = values (channel units) - read-only view of the channel array in its delivered shape - type np.ndarray
        # look the name up among the declared channels only.
        try:
            return self._channels_by_name[name]
        except KeyError:
            # replace the KeyError with the interface error that lists the declared channels.
            raise UndeclaredChannelError(
                f"{self._channel_kind} channel {name!r} is not declared for this controller (declared: {sorted(self._channels_by_name)})"
            ) from None

    # iterate over the declared channel names.
    def __iter__(
        self: StrictChannels,  # self = channels (mixed units) - read-only values of channels visible to this controller - type StrictChannels
    ) -> Iterator[str]:  # return = names (1) - iterator over the declared channel names - type Iterator[str]
        # the stored mapping holds exactly the declared channels.
        return iter(self._channels_by_name)

    # count the declared channels.
    def __len__(
        self: StrictChannels,  # self = channels (mixed units) - read-only values of channels visible to this controller - type StrictChannels
    ) -> int:  # return = count (1) - number of declared channels - type int
        # the stored mapping holds exactly the declared channels.
        return len(self._channels_by_name)

    # show the declared channel names without their array contents.
    def __repr__(
        self: StrictChannels,  # self = channels (mixed units) - read-only values of channels visible to this controller - type StrictChannels
    ) -> str:  # return = text (1) - class name and sorted channel names - type str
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

    # store the tick as an int and wrap the sensors and new-sample flags as read-only channel mappings.
    def __post_init__(
        self: Observation,  # self = sample (mixed units) - released sensor readings, validity flags and applied settings at the controller edge - type Observation
    ) -> None:  # return = None - normalize the fields of the frozen observation - type None
        object.__setattr__(self, "tick", int(self.tick))
        # a plain sensor mapping is wrapped so undeclared names raise and arrays are read-only.
        if not isinstance(self.sensors, StrictChannels):
            object.__setattr__(self, "sensors", StrictChannels(self.sensors, "sensor"))
        # the new-sample flags receive the same read-only wrapping.
        if not isinstance(self.new, StrictChannels):
            object.__setattr__(self, "new", StrictChannels(self.new, "new-sample flag of"))

    # derived time in seconds, tick * dt_s (never accumulated).
    @property
    def helper_time_s(
        self: Observation,  # self = sample (mixed units) - released sensor readings, validity flags and applied settings at the controller edge - type Observation
    ) -> float:  # return = t (s) - simulation time of this tick - type float
        # multiply the tick count by the tick duration instead of accumulating dt_s.
        return self.tick * self.dt_s

    # read a sensor channel by name, as obs.sensors[name] does.
    def __getitem__(
        self: Observation,  # self = sample (mixed units) - released sensor readings, validity flags and applied settings at the controller edge - type Observation
        name: str,  # name = channel (1) - sensor channel name - type str
    ) -> np.ndarray:  # return = values (channel units) - read-only sensor array whose shape starts with the B worlds - type np.ndarray
        return self.sensors[name]

    # index of the single active ring under round_robin, or -1 when all rings are active.
    @property
    def helper_active_ring(
        self: Observation,  # self = sample (mixed units) - released sensor readings, validity flags and applied settings at the controller edge - type Observation
    ) -> int:  # return = ring (1) - zero-based active ring, or -1 when all rings may update - type int
        # no mask means every ring may update.
        if self.active is None:
            return -1
        active_ring_indices = np.flatnonzero(self.active)
        # only a mask with exactly one active ring identifies a single ring.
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

    # receive the fixed interface description before the first step.
    def reset(
        self: Controller,  # self = controller (mixed units) - object implementing the controller protocol - type Controller
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> None: ...  # return = None - prepare controller state for this interface - type None

    # return actuator-code arrays for the observations at one controller edge.
    def step(
        self: Controller,  # self = controller (mixed units) - object implementing the controller protocol - type Controller
        obs: Observation,  # obs = sample (mixed units) - released sensor readings, new-sample flags and active rings at this controller edge - type Observation
    ) -> dict[str, np.ndarray]: ...  # return = commands (codes) - actuator arrays keyed by channel, each in its channel's concrete shape - type dict[str, np.ndarray]


# `ctrl.telemetry()` if it exists, else {}.
def helper_controller_telemetry(
    ctrl: Any,  # ctrl = controller (1) - controller object with or without a telemetry() method - type Any
) -> dict[str, np.ndarray]:  # return = telemetry (mixed units) - diagnostic arrays keyed by metric in the shape the controller reports, or an empty mapping - type dict[str, np.ndarray]
    telemetry_function = getattr(ctrl, "telemetry", None)
    # telemetry() is optional in the Controller protocol.
    return dict(telemetry_function()) if callable(telemetry_function) else {}


# `ctrl.fast_kernel` if it exists, else None.
def helper_controller_fast_kernel(
    ctrl: Any,  # ctrl = controller (1) - controller object with or without a fast_kernel attribute - type Any
) -> Any:  # return = kernel (1) - the controller's fast_kernel attribute, or None when it is absent - type Any
    # fast_kernel is optional in the Controller protocol, so an absent attribute reads as None.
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

    # build the declared settings and leave the interface unset until reset(spec).
    def __init__(
        self: BaseController,  # self = controller (mixed units) - settings and interface of a Python controller - type BaseController
        params: Mapping[str, Any] | Any | None = None,  # params = settings (mixed units) - a Params instance, a mapping of setting names to values, or None for defaults - type Mapping[str, Any] | Any | None
        **overrides: Any,  # overrides = settings (mixed units) - setting values that replace those in params - type Any
    ) -> None:  # return = None - store the settings and clear the interface - type None
        self.params = self._assembly_controller_params(params, overrides)
        # the interface description is stored by reset(spec).
        self.spec: ControllerSpec | None = None

    # build the declared controller settings, apply overrides, and reject unknown setting names.
    @classmethod
    def _assembly_controller_params(
        cls: type[BaseController],  # cls = factory (1) - controller class whose Params dataclass declares the settings - type type[BaseController]
        params: Mapping[str, Any] | Any | None,  # params = settings (mixed units) - a Params instance, a mapping of setting names to values, or None for defaults - type Mapping[str, Any] | Any | None
        overrides: dict[str, Any],  # overrides = settings (mixed units) - keyword values that replace those in params - type dict[str, Any]
    ) -> Any:  # return = settings (mixed units) - instance of cls.Params with the overrides applied - type Any
        settings_class = cls.Params
        # an existing Params instance is kept, with any overrides applied through dataclasses.replace.
        if params is not None and isinstance(params, settings_class):
            return dataclasses.replace(params, **overrides) if overrides else params
        # otherwise merge the mapping and the overrides into one set of named values.
        setting_values = dict(params or {})
        setting_values.update(overrides)
        allowed_settings = {field.name for field in dataclasses.fields(settings_class)}
        unknown_settings = set(setting_values) - allowed_settings
        # a name outside the Params fields is not a declared controller setting.
        if unknown_settings:
            raise TypeError(
                f"{cls.__name__}: unknown controller.params {sorted(unknown_settings)}; allowed: {sorted(allowed_settings)}"
            )
        return settings_class(**setting_values)

    # store the interface description before allocating controller state.
    def reset(
        self: BaseController,  # self = controller (mixed units) - settings and interface of a Python controller - type BaseController
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> None:  # return = None - store the interface description before allocating controller state - type None
        self.spec = spec

    # a subclass supplies the control update for each observation.
    def step(
        self: BaseController,  # self = controller (mixed units) - settings and interface of a Python controller - type BaseController
        obs: Observation,  # obs = sample (mixed units) - released sensor readings, new-sample flags and active rings at this controller edge - type Observation
    ) -> dict[str, np.ndarray]:  # return = commands (codes) - actuator arrays keyed by channel, each in its channel's concrete shape - type dict[str, np.ndarray]
        raise NotImplementedError(f"{type(self).__name__}.step")

    # report no diagnostics unless a subclass overrides this method.
    def telemetry(
        self: BaseController,  # self = controller (mixed units) - settings and interface of a Python controller - type BaseController
    ) -> dict[str, np.ndarray]:  # return = telemetry (mixed units) - mapping of length zero unless the controller publishes named diagnostic arrays - type dict[str, np.ndarray]
        return {}

    # helpers
    # return the stored interface, which exists only after reset(spec).
    def _validation_reset_spec(
        self: BaseController,  # self = controller (mixed units) - settings and interface of a Python controller - type BaseController
    ) -> ControllerSpec:  # return = spec (mixed units) - interface description stored by reset(spec) - type ControllerSpec
        # the array helpers need the dimensions recorded by reset(spec).
        if self.spec is None:
            raise RuntimeError(f"{type(self).__name__}: call reset(spec) first")
        return self.spec


    # Concrete shape of symbols such as ('B', 'N') from the spec.
    def helper_named_shape(
        self: BaseController,  # self = controller (mixed units) - settings and interface of a Python controller - type BaseController
        *symbols: str | int,  # symbols = axes (1) - dimension names B, N, L, M or S, or fixed integer lengths - type str | int
    ) -> tuple[int, ...]:  # return = shape (elements) - concrete array shape for the requested axes - type tuple[int, ...]
        dimensions = self._validation_reset_spec().helper_dimensions
        # a name reads its length from the spec, and an integer is used as a fixed length.
        return tuple(
            dimensions[dimension] if isinstance(dimension, str) else int(dimension) for dimension in symbols
        )

    # Create zeros with named dimensions - ("B", "N") means one entry per world and ring.
    def assembly_zeros(
        self: BaseController,  # self = controller (mixed units) - settings and interface of a Python controller - type BaseController
        *symbols: str | int,  # symbols = axes (1) - dimension names B, N, L, M or S, or fixed integer lengths - type str | int
        dtype: DTypeLike = np.float64,  # dtype = storage (1) - NumPy dtype of the new array - type DTypeLike
    ) -> np.ndarray:  # return = array (1) - zeros with the shape named by symbols - type np.ndarray
        return np.zeros(self.helper_named_shape(*symbols), dtype=dtype)

    # Create an array of fill_value using dimensions such as ("B", "N").
    def assembly_full(
        self: BaseController,  # self = controller (mixed units) - settings and interface of a Python controller - type BaseController
        *symbols: str | int,  # symbols = axes (1) - dimension names B, N, L, M or S, or fixed integer lengths - type str | int
        fill_value: ArrayLike,  # fill_value = value (array units) - value copied into every element - type ArrayLike
        dtype: DTypeLike = np.float64,  # dtype = storage (1) - NumPy dtype of the new array - type DTypeLike
    ) -> np.ndarray:  # return = array (array units) - fill_value repeated over the shape named by symbols - type np.ndarray
        return np.full(self.helper_named_shape(*symbols), fill_value, dtype=dtype)
