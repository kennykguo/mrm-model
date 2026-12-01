# Names, dimensions and limits of one sensor or command channel.
from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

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

    def __post_init__(self):
        if not _NAME_RE.match(self.name):
            raise ChannelError(f"channel name {self.name!r} must be dotted lower-case identifiers")
        if self.kind not in KINDS:
            raise ChannelError(f"{self.name}: kind {self.kind!r} not in {KINDS}")
        shape = tuple(self.shape)
        object.__setattr__(self, "shape", shape)
        if not shape or shape[0] != "B":
            raise ChannelError(f"{self.name}: shape {shape} must start with 'B'")
        for s in shape:
            if not ((isinstance(s, str) and s in SYMBOLS)
                    or (isinstance(s, int) and not isinstance(s, bool) and s >= 1)):
                raise ChannelError(f"{self.name}: shape entry {s!r} must be one of {SYMBOLS} or a positive int")
        if shape.count("B") != 1 or shape.count("M") > 1:
            raise ChannelError(f"{self.name}: shape {shape} has a repeated B or M")
        try:
            dtype = np.dtype(self.dtype)
        except TypeError:
            raise ChannelError(f"{self.name}: unknown dtype {self.dtype!r}") from None
        if dtype.kind not in "biu":
            raise ChannelError(f"{self.name}: dtype {self.dtype} must be integer or bool (codes in, codes out)")
        if self.agg not in AGG_RULES:
            raise ChannelError(f"{self.name}: agg {self.agg!r} not in {AGG_RULES}")
        if (self.agg == "block") != (self.count_channel is not None):
            raise ChannelError(f"{self.name}: a 'block' channel needs count_channel, and only it")
        if self.agg == "block" and "M" not in shape:
            raise ChannelError(f"{self.name}: a 'block' channel needs an 'M' axis")
        if int(self.min) > int(self.max):
            raise ChannelError(f"{self.name}: min {self.min} > max {self.max}")
        lo, hi = (0, 1) if dtype.kind == "b" else (int(np.iinfo(dtype).min), int(np.iinfo(dtype).max))
        if int(self.min) < lo or int(self.max) > hi:
            raise ChannelError(f"{self.name}: range [{self.min}, {self.max}] does not fit dtype {self.dtype}")
        if not int(self.min) <= int(self.init) <= int(self.max):
            raise ChannelError(f"{self.name}: init {self.init} outside [{self.min}, {self.max}]")
        if self.bits is not None and not 1 <= int(self.bits) <= 63:
            raise ChannelError(f"{self.name}: bits {self.bits} outside 1..63")
        if self.rate_hz is not None and not (math.isfinite(self.rate_hz) and self.rate_hz > 0):
            raise ChannelError(f"{self.name}: rate_hz {self.rate_hz!r} must be positive or None")
        if not (math.isfinite(self.latency_s) and self.latency_s >= 0):
            raise ChannelError(f"{self.name}: latency_s {self.latency_s!r} must be >= 0")

    # the NumPy dtype of the values.
    @property
    def np_dtype(self) -> np.dtype:
        return np.dtype(self.dtype)

    # Concrete shape for dims, e.g. {'B': 4, 'N': 8, 'M': 5}.
    def resolve_shape(self, dims: Mapping[str, int]) -> tuple[int, ...]:
        return resolve_shape(self.shape, dims, self.name)

    # shape of one batch element (the ABI shape) - the resolved shape without B.
    def element_shape(self, dims: Mapping[str, int]) -> tuple[int, ...]:
        return self.resolve_shape(dims)[1:]

    # shape of the new-sample flag of one batch element - without B and without M.
    def flag_shape(self, dims: Mapping[str, int]) -> tuple[int, ...]:
        return tuple(d for s, d in zip(self.shape[1:], self.element_shape(dims)) if s != "M")


# Replace each symbol of `shape` by `dims[symbol]` - raise ChannelError naming a missing symbol.
def resolve_shape(shape: Sequence, dims: Mapping[str, int], name: str = "?") -> tuple[int, ...]:
    out = []
    for symbol in shape:
        if isinstance(symbol, str):
            if symbol not in dims:
                raise ChannelError(f"{name}: dimension {symbol!r} not given (have {sorted(dims)})")
            dimension = int(dims[symbol])
            if dimension < 0 or (dimension == 0 and symbol != "S"):
                raise ChannelError(f"{name}: dimension {symbol} = {dimension} must be >= 1")
            out.append(dimension)
        else:
            out.append(int(symbol))
    return tuple(out)


# M = ceil(controller period / per-ring ADC period), at least 1 - the most samples one step can receive.
# Between two edges P ticks apart, a sample grid of period A puts floor(P/A) or ceil(P/A) samples (constant ADC latency keeps them in order), so ceil is exact.
def samples_per_step(controller_period_ticks: int, adc_period_ticks: int) -> int:
    controller_ticks, sample_ticks = int(controller_period_ticks), int(adc_period_ticks)
    if controller_ticks < 1 or sample_ticks < 1:
        raise ChannelError(f"samples_per_step: periods must be >= 1 tick (got {controller_ticks}, {sample_ticks})")
    return max(1, -(-controller_ticks // sample_ticks))      # ceil(p / a) in integers
