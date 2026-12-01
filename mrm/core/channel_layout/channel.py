# Names, dimensions and limits of one sensor or command channel.
from __future__ import annotations

import math
import operator
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

# One length per axis, in packet storage order. Scalar channel elements have an empty shape.
AxisSizes = tuple[int, ...]

SYMBOLS = ("B", "N", "L", "S", "M")      # shape symbols - batch, rings, laser lines, temperature sensors, samples


KINDS = ("actuator", "sensor")


AGG_RULES = ("block", "count", "latest", "sum", "all", "any")   # how a slower consumer combines steps (ChannelSpec.agg)


OWNERS = ("controller", "scenario")      # who may drive an actuator channel


INT64_MAX = 2**63 - 1


INT32_MAX = 2**31 - 1


_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z0-9_]+)*$")   # dotted lower-case identifiers, e.g. tx.monitor.samples


# an invalid channel definition, an unknown channel name or a shape/dtype mismatch.
class ChannelError(ValueError):
    pass


# an actuator channel bound to both the controller and the scenario, or an invalid binding entry.
class BindingError(ChannelError):
    pass


# describe one integer signal between the plant and a controller.
# name is a dotted lowercase identifier.
# kind is actuator or sensor.
# shape starts with B and can include N, L, S, M, or fixed positive dimensions.
# dtype is an integer or bool NumPy dtype.
# bits is converter width, or None.
# min/max are inclusive.
# unit describes codes, counts, indices, ticks, or flags.
# init is the value before the first write.
# rate_hz is sensor sample rate or actuator maximum update rate.
# None means once per controller step.
# latency_s is nominal converter latency in s, applied by plant I/O.
# agg selects block, count, latest, sum, all, or any for a slower CompositeController.
# block concatenates samples and requires count_channel.
# count sums valid entries, capped at M.
# latest holds the last delivered value.
# its new-sample flag marks delivery.
# sum reports events since the previous step.
# physical = offset + scale*code when a nominal linear conversion is documented.
# otherwise scale/offset/phys_unit are None, including the uncertain heater power law.
# optional marks hardware-dependent channels.
# doc records a short description and source.
@dataclass(frozen=True)
class ChannelSpec:
    name: str
    kind: str
    shape: tuple
    dtype: str
    bits: int | None
    min: int
    max: int
    unit: str
    rate_hz: float | None = None
    latency_s: float = 0.0
    agg: str = "latest"
    count_channel: str | None = None
    init: int = 0
    scale: float | None = None
    offset: float | None = None
    phys_unit: str | None = None
    optional: bool = False
    doc: str = ""

    # Check that the signal, its sample timing and its code limits agree before allocating storage.
    def __post_init__(
        self: ChannelSpec,  # self = channel (mixed units) - hardware signal with its declared axes and storage range - type ChannelSpec
    ) -> (
        None  # return = None - validate a signal before allocating a packet or starting a simulation - type None
    ):
        shape = tuple(self.shape)
        object.__setattr__(self, "shape", shape)
        # The storage type fixes which hardware codes can reach an observation or command packet.
        try:
            dtype = np.dtype(self.dtype)
        except TypeError:
            # A type unknown to NumPy cannot define compatible packet storage.
            raise ChannelError(f"{self.name}: unknown dtype {self.dtype!r}") from None
        # A named axis takes its length from the experiment. A literal axis must already be a positive integer.
        axes_valid = all(
            axis in SYMBOLS if isinstance(axis, str) else isinstance(axis, (int, np.integer)) and not isinstance(axis, bool) and axis >= 1
            for axis in shape
        )
        # Check the signal identity, world and sample axes, block count, and timing before the layout uses them.
        rules = (
            (_NAME_RE.fullmatch(self.name), "channel name must use dotted lower-case identifiers"),
            (self.kind in KINDS, f"kind {self.kind!r} must be one of {KINDS}"),
            (shape[:1] == ("B",), f"shape {shape} must start with 'B'"),
            (axes_valid, f"shape entry in {shape} must be one of {SYMBOLS} or a positive int"),
            (shape.count("B") == 1 and shape.count("M") <= 1, f"shape {shape} has a repeated B or M"),
            (dtype.kind in "biu", f"dtype {self.dtype} must be integer or bool"),
            (self.agg in AGG_RULES, f"agg {self.agg!r} must be one of {AGG_RULES}"),
            ((self.agg == "block") == (self.count_channel is not None), "a block channel needs count_channel, and only it"),
            (self.agg != "block" or "M" in shape, "a block channel needs an 'M' axis"),
            (self.rate_hz is None or (math.isfinite(self.rate_hz) and self.rate_hz > 0), "rate_hz must be positive or None"),
            (math.isfinite(self.latency_s) and self.latency_s >= 0, "latency_s must be finite and >= 0"),
        )
        # Report the first broken channel contract with the signal name so a preset can be corrected.
        for satisfied, reason in rules:
            # A failed rule means the declared channel cannot safely be packed or interpreted.
            if not satisfied:
                # The associated reason identifies the inconsistent fields.
                raise ChannelError(f"{self.name}: {reason}")

        low = validation_channel_integer(self.min, f"{self.name}.min", allow_flag=dtype.kind == "b")
        high = validation_channel_integer(self.max, f"{self.name}.max", allow_flag=dtype.kind == "b")
        initial = validation_channel_integer(self.init, f"{self.name}.init", allow_flag=dtype.kind == "b")
        # A Boolean signal has codes zero and one. Integer signals use the limits of their storage type.
        storage_min, storage_max = (0, 1) if dtype.kind == "b" else (np.iinfo(dtype).min, np.iinfo(dtype).max)
        # There must be at least one legal converter code.
        if low > high:
            # The supplied endpoints put the lower code above the upper code.
            raise ChannelError(f"{self.name}: min {low} > max {high}")
        # Every legal code must survive storing the value in its declared array.
        if low < storage_min or high > storage_max:
            # A limit beyond the type would wrap or truncate a packet value.
            raise ChannelError(f"{self.name}: range [{low}, {high}] does not fit dtype {self.dtype}")
        # The initial value is delivered before the first write to this channel.
        if not low <= initial <= high:
            # Publishing an illegal initial code would disagree with later range checks.
            raise ChannelError(f"{self.name}: init {initial} outside [{low}, {high}]")
        # Packet words are signed 64-bit integers, leaving up to 63 nonnegative code bits.
        if self.bits is not None and not 1 <= validation_channel_integer(self.bits, f"{self.name}.bits") <= 63:
            # An unsupported converter width cannot have a representable code range.
            raise ChannelError(f"{self.name}: bits {self.bits} outside 1..63")

    # the NumPy dtype of the values.
    @property
    def helper_channel_dtype(
        self: ChannelSpec,  # self = channel (mixed units) - hardware signal with its declared axes and storage range - type ChannelSpec
    ) -> (
        np.dtype  # return = dtype (1) - NumPy storage type for this signal - type np.dtype
    ):
        return np.dtype(self.dtype)

    # Concrete shape for dims, e.g. {'B': 4, 'N': 8, 'M': 5}.
    def helper_channel_shape(
        self: ChannelSpec,  # self = channel (mixed units) - hardware signal with its declared axes and storage range - type ChannelSpec
        dims: Mapping[str, int],  # dims = dimensions (elements) - lengths indexed by the symbols for worlds, rings, lines, sensors and samples - type Mapping[str, int]
    ) -> (
        AxisSizes  # return = dimensions (elements) - complete array shape including worlds - type tuple[int, ...]
    ):
        # Substitute the dimensions of this experiment into this signal’s declared axes.
        return helper_axis_sizes(self.shape, dims, self.name)

    # shape of one batch element (the ABI shape) - the resolved shape without B.
    def helper_world_shape(
        self: ChannelSpec,  # self = channel (mixed units) - hardware signal with its declared axes and storage range - type ChannelSpec
        dims: Mapping[str, int],  # dims = dimensions (elements) - lengths indexed by the symbols for worlds, rings, lines, sensors and samples - type Mapping[str, int]
    ) -> (
        AxisSizes  # return = dimensions (elements) - shape of one device’s value without the world axis - type tuple[int, ...]
    ):
        # The first axis indexes devices. A single world occupies one slice of it.
        return self.helper_channel_shape(dims)[1:]

    # shape of the new-sample flag of one batch element - without B and without M.
    def helper_arrival_shape(
        self: ChannelSpec,  # self = channel (mixed units) - hardware signal with its declared axes and storage range - type ChannelSpec
        dims: Mapping[str, int],  # dims = dimensions (elements) - lengths indexed by the symbols for worlds, rings, lines, sensors and samples - type Mapping[str, int]
    ) -> (
        AxisSizes  # return = dimensions (elements) - per-device arrival flags, with each sample block represented by one flag for its channel element - type tuple[int, ...]
    ):
        # One fresh flag covers the whole sample block for an element, so its sample axis drops out.
        return tuple(d for s, d in zip(self.shape[1:], self.helper_world_shape(dims)) if s != "M")


# Convert a discrete channel count to a Python integer without rounding a requested dimension or code limit.
def validation_channel_integer(
    value: object,  # value = value (field units) - proposed discrete count, code or dimension - type object
    name: str,  # name = name (1) - channel or quantity to identify in an error - type str scalar
    *,
    allow_flag: bool = False,  # allow_flag = flags (1) - accept a Boolean value when the channel represents a Boolean flag - type bool scalar
) -> (
    int  # return = count (field units) - exact integer value - type int scalar
):
    # Python treats flags as integers, but a world count or converter width needs a numerical choice.
    if isinstance(value, (bool, np.bool_)):
        # The bounds and initial state of a Boolean signal may be supplied as flags.
        if allow_flag:
            # False and true map exactly to the two hardware codes zero and one.
            return int(value)
        # A true flag used as an axis length would silently allocate one element.
        raise ChannelError(f"{name}: expected a whole number, got a flag")
    # Use the integer index protocol shared by Python and NumPy counts.
    try:
        # An index has an exact whole value, so no truncation is involved.
        return operator.index(value)
    except TypeError:
        # A fractional or text value cannot identify a position or code.
        raise ChannelError(f"{name}: expected a whole number, got {value!r}") from None


# Replace each symbol of `shape` by `dims[symbol]` - raise ChannelError naming a missing symbol.
def helper_axis_sizes(
    shape: Sequence,  # shape = axes (1) - ordered dimension names or literal sizes - type Sequence
    dims: Mapping[str, int],  # dims = dimensions (elements) - lengths indexed by the symbols for worlds, rings, lines, sensors and samples - type Mapping[str, int]
    name: str = '?',  # name = name (1) - channel or quantity to identify in an error - type str scalar
) -> (
    AxisSizes  # return = dimensions (elements) - one concrete length for each requested axis - type tuple[int, ...]
):
    out = []
    # Retain the axis order because packet fields use row-major storage.
    for axis in shape:
        # Each named axis must be defined by the experiment before the packet is allocated.
        if isinstance(axis, str) and axis not in dims:
            # List the known dimensions to locate the missing setup value.
            raise ChannelError(f"{name}: dimension {axis!r} not given (have {sorted(dims)})")
        # Named axes read their run-specific length. Fixed axes carry their own length.
        value = dims[axis] if isinstance(axis, str) else axis
        dimension = validation_channel_integer(value, f"{name} dimension {axis}")
        # A device may have zero temperature sensors. All other declared axes contain at least one element.
        if dimension < 0 or (dimension == 0 and axis != "S"):
            # A nonphysical axis length cannot describe this packet.
            raise ChannelError(f"{name}: dimension {axis} = {dimension} is invalid")
        out.append(dimension)
    return tuple(out)


# M = ceil(controller period / per-ring ADC period), at least 1 - the most samples one step can receive.
# Between two edges P ticks apart, a sample grid of period A puts floor(P/A) or ceil(P/A) samples (constant ADC latency keeps them in order), so ceil is exact.
def helper_sample_capacity(
    controller_period_ticks: int,  # controller_period_ticks = window (ticks) - duration between observation packets - type int scalar
    adc_period_ticks: int,  # adc_period_ticks = spacing (ticks) - period between successive samples of the same ring - type int scalar
) -> (
    int  # return = capacity (samples) - maximum number delivered between adjacent controller edges - type int scalar
):
    controller_ticks = validation_channel_integer(controller_period_ticks, "controller period")
    sample_ticks = validation_channel_integer(adc_period_ticks, "ADC period")
    # Both event grids require a positive interval between samples.
    if controller_ticks < 1 or sample_ticks < 1:
        # A zero or negative interval cannot bound the number of arrivals.
        raise ChannelError(f"periods must be >= 1 tick (got {controller_ticks}, {sample_ticks})")
    # The negative floor division rounds the period ratio upward, allowing one last partly overlapping sample interval.
    return -(-controller_ticks // sample_ticks)      # ceil(p / a) in integers
