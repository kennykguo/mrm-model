# One contribution to a disturbance. Several components can act on the same signal.
from __future__ import annotations

import dataclasses
import hashlib
import math
import zlib
from numpy.typing import ArrayLike

from .component_inputs import (
    validation_element_indices, validation_profile_parameters, validation_profile_table, validation_scenario_index,
    _packing_profile_value,
)
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .signals import (
    DISTS,
    KINDS,
    MAPS,
    SIGNAL_BY_NAME,
    SIGNALS,
    CompressionError,
    ScenarioError,
    SignalSpec,
    helper_signal_index,
)

# data model

# Counter-RNG slot - the low 20 bits of the CRC-32 of `text` (0 <= slot <= mrm.core.rng.SLOT_MAX = 2**20 - 1).
def _helper_random_slot(
    text: str,  # text = identity (1) - link name or component identifiers used to address a random-event draw - type str scalar
) -> (
    int  # return = slot (1) - stable 20-bit counter address for this component - type int scalar
):
    # The generator reserves 20 bits for the slot. Masking a stable checksum gives the same address in separate Python processes.
    return zlib.crc32(text.encode("utf-8")) & 0xFFFFF


# `v` as a 1-D float array - one value shared by all worlds (length 1) or one value per world (length B).
def _packing_world_values(
    v: ArrayLike,  # v = values (signal units) - scalar for all devices or array with shape (worlds,) where worlds counts devices - type ArrayLike
    name: str,  # name = field (1) - component or property name to report on error - type str scalar
) -> (
    np.ndarray  # return = settings (signal units) - shape (rows,) where rows is one for a shared value or the number of simulated worlds - type np.ndarray
):
    a = np.atleast_1d(np.asarray(v, dtype=np.float64))
    # An amplitude or offset describes a scalar per world. Waveform samples belong in the value table.
    if a.ndim != 1:
        # A multidimensional setting would confuse the world axis with signal elements.
        raise ScenarioError(f"{name} must be a scalar or a (B,) array of per-world values, got shape {a.shape}")
    return a


# define one generator on one signal.
# Use the public functions in generators.py to construct a constant, pulse or table.
# signal - name from SIGNALS.
# kind - name from KINDS.
# elements - signal element indices, or None for all.
# site - aggressor site name, used instead of elements for thermal.aggressor_w.
# amp, offset - scalar or (B,) values.
# offset has signal units.
# amp has signal units for const and the analytic
# waveforms.
# for pwl, sampled and random kinds, amp is a factor on values whose tables or parameters carry units.
# t0_s, t1_s - active window in s on the component's own time axis.
# period_s and phase_s are also in s.
# params - kind-specific values, padded to five entries -
# trapezoid (rise_s, high_s, fall_s), smooth_step (duration_s)
# random_walk (knot_s, sigma per sqrt(s), drift per s)
# random_levels (interval_s, a, b, lo, hi), sampled (interval_s)
# table_t - pwl knot times (n,) in s.
# table_v - pwl or sampled values with shape (n,), (Bs, n) or (Bs, E, n).
# the last form gives one row per element.
# random_levels uses table_v for the choice distribution.
# absolute - replace the signal default by 0 on covered elements before adding this contribution.
# slow - use the time axis scaled by time_compression.
# common - share one random draw across covered elements.
# map - identity or bernoulli_td.
# the latter gives transition density 2 r (1 - r) for ones density r.
# stream - RNG stream named scenario_<name>.
# components with the same stream and link share draws.
# linear - interpolate sampled values, otherwise hold each sample.
# periodic - repeat a pwl or sampled table.
# burst_on_s, burst_off_s, burst_phase_s - burst timing in s.
# burst_on_s = 0 disables the envelope.
# hold_before, hold_after - hold the value at the window edge, otherwise add 0 outside the window.
# dist - random_levels distribution.
# uniform uses [a, b], normal uses mean a and standard deviation b, and choice
# uses the table.
# provenance, source, note - source of the numbers.
# label - unique name inside the scenario.
@dataclass(frozen=True, eq=False)
class Component:
    signal: str
    kind: str
    elements: tuple[int, ...] | None = None
    site: str | None = None
    amp: Any = 1.0
    offset: Any = 0.0
    t0_s: float = 0.0
    t1_s: float = math.inf
    period_s: float = 0.0
    phase_s: float = 0.0
    params: tuple[float, ...] = ()
    table_t: Any = None
    table_v: Any = None
    burst_on_s: float = 0.0
    burst_off_s: float = 0.0
    burst_phase_s: float = 0.0
    hold_before: bool = False
    hold_after: bool = False
    absolute: bool = False
    slow: bool = False
    common: bool = True
    map: str = "identity"
    dist: str = "uniform"
    stream: str = "scenario_default"
    link: str = ""
    linear: bool = True
    periodic: bool = False
    provenance: str = "assumed"
    source: str = ""
    note: str = ""
    label: str = ""

    # Validate and freeze one waveform before compilation or fingerprinting.
    def __post_init__(
        self: Component,  # self = component (signal units) - one contribution to a named scenario disturbance - type Component
    ) -> (
        None  # return = None - validate this scenario record before it is used - type None
    ):
        spec = SIGNALS[helper_signal_index(self.signal)]
        # A generator kind, value mapping and distribution must each have a known numerical implementation.
        if self.kind not in KINDS or self.map not in MAPS or self.dist not in DISTS:
            # The signal compiler cannot assign a meaning to an unregistered combination.
            raise ScenarioError(f"unknown generator kind, map or distribution: {self.kind!r}, {self.map!r}, {self.dist!r}")
        # The wavelength scan computes a frequency in hertz for the optical input.
        if self.kind == "wavelength_sweep" and (self.signal != "laser.dfreq_hz" or self.map != "identity"):
            raise ScenarioError("a wavelength sweep supplies laser.dfreq_hz directly")
        # Heat power enters a named heater site. Ring and line signals instead use element indices.
        if (spec.level == "aggressor") != (self.site is not None):
            # Mixing the two address types would apply the disturbance to the wrong physical location.
            raise ScenarioError("thermal.aggressor_w needs site=<aggressor site name>; other signals use elements")
        # Time compression is valid only for external signals designated slow at the device boundary.
        if self.slow and not spec.slow_eligible:
            # Speeding up an ineligible disturbance changes its relation to the plant’s physical response.
            raise CompressionError(f"{self.signal}: only slow exogenous signals may be time-compressed")
        # The scenario namespace keeps disturbance draws separate from hardware and measurement noise.
        if not self.stream.startswith("scenario_"):
            # Use the named scenario stream so a seed reproduces this draw.
            raise ScenarioError(f"stream {self.stream!r} must be named scenario_<name>")
        # A disturbance can run indefinitely, but needs a finite onset and an end after it begins.
        if not math.isfinite(self.t0_s) or not self.t1_s > self.t0_s:
            # Time outside a valid half-open interval cannot select the requested waveform.
            raise ScenarioError(f"{self.label or self.kind}: invalid time window [{self.t0_s}, {self.t1_s})")
        # Phase offsets and gating durations must locate real positions on the scenario clock.
        if not all(map(math.isfinite, (self.phase_s, self.burst_phase_s, self.burst_on_s, self.burst_off_s))):
            # An infinite or missing phase cannot determine whether the gate is open.
            raise ScenarioError(f"{self.kind}: phase and burst durations must be finite")
        # The on and off portions of a burst are elapsed times.
        if self.burst_on_s < 0 or self.burst_off_s < 0:
            # A negative gate duration reverses the cycle ordering.
            raise ScenarioError("burst_on_s and burst_off_s must be >= 0")
        # The Bernoulli transition formula assumes a probability between zero and one.
        if self.map == "bernoulli_td" and self.kind == "random_walk":
            # An unconstrained walk can leave that range, invalidating its transition density.
            raise ScenarioError("map bernoulli_td needs a bounded raw value in [0, 1]; a random walk is unbounded")
        object.__setattr__(self, "elements", validation_element_indices(self.elements))
        params = validation_profile_parameters(self.kind, self.dist, self.params, self.period_s, self.periodic)
        object.__setattr__(self, "params", params)
        # Amplitude and offset may vary by device. Freeze each setting with its original scalar or vector shape.
        for name in ("amp", "offset"):
            value = _packing_profile_value(getattr(self, name), name, allow_missing=False)
            _packing_world_values(value, name)
            object.__setattr__(self, name, value)
        times, values = validation_profile_table(self.kind, self.dist, self.signal, self.table_t, self.table_v,
                                                 self.period_s, self.periodic)
        object.__setattr__(self, "table_t", times)
        object.__setattr__(self, "table_v", values)

    # helpers used by compile and the checks
    # the SignalSpec of the component's signal.
    @property
    def helper_signal_spec(
        self: Component,  # self = component (signal units) - one contribution to a named scenario disturbance - type Component
    ) -> (
        SignalSpec  # return = signal (mixed units) - name, units, element type, bounds and default for the affected quantity - type SignalSpec
    ):
        return SIGNAL_BY_NAME[self.signal]

    # True for the kinds that draw from the counter RNG.
    @property
    def helper_uses_random_draws(
        self: Component,  # self = component (signal units) - one contribution to a named scenario disturbance - type Component
    ) -> (
        bool  # return = random (1) - whether this waveform needs clock-indexed random draws - type bool scalar
    ):
        return self.kind in ("random_walk", "random_levels")

    # Counter-RNG slot - from the link when set (linked components share draws), else from signal, label, kind.
    @property
    def helper_draw_slot(
        self: Component,  # self = component (signal units) - one contribution to a named scenario disturbance - type Component
    ) -> (
        int  # return = slot (1) - repeatable counter address shared by components with an explicit link - type int scalar
    ):
        # An explicit link lets two disturbances share the same random draw. Otherwise their signal, label and shape identify separate slots.
        return _helper_random_slot(self.link or f"{self.signal}|{self.label}|{self.kind}")

    # Number of per-world rows (1 if every field is shared by all worlds).
    def helper_world_count(
        self: Component,  # self = component (signal units) - one contribution to a named scenario disturbance - type Component
    ) -> (
        int  # return = count (worlds) - number of distinct world rows, or one for shared inputs - type int scalar
    ):
        n = {len(_packing_world_values(self.amp, "amp")), len(_packing_world_values(self.offset, "offset"))}
        # Only a table of recorded samples can contribute additional per-device rows.
        if self.table_v is not None and self.kind in ("pwl", "sampled"):
            tv = np.asarray(self.table_v, dtype=np.float64)
            # One-dimensional values describe time alone. A second axis introduces an explicit world count.
            if tv.ndim >= 2:
                n.add(tv.shape[0])
        n.discard(1)
        # All non-broadcast inputs must identify the same set of devices.
        if len(n) > 1:
            # Inconsistent counts leave no one-to-one assignment of values to worlds.
            raise ScenarioError(f"{self.label or self.kind}: per-world arrays disagree in length {sorted(n)}")
        # When every value was shared, a single stored row suffices for the batch.
        return n.pop() if n else 1

    # JSON-friendly description (arrays as sha256 digests) - used by fingerprints and manifests.
    def packing_component_record(
        self: Component,  # self = component (signal units) - one contribution to a named scenario disturbance - type Component
    ) -> (
        dict  # return = record (mixed units) - JSON-ready scalar settings and table digests used to identify the experiment - type dict
    ):
        d = {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}
        # Replace each potentially large numerical input by its content identity in the run record.
        for k in ("amp", "offset", "table_t", "table_v"):
            d[k] = _packing_profile_fingerprint(d[k])
        d["params"] = list(self.params)
        # A missing selector means all elements. An explicit selector retains its order in the saved record.
        d["elements"] = None if self.elements is None else list(self.elements)
        return d


# Retain scalar values and identify numerical tables by both their dimensions and their contents.
def _packing_profile_fingerprint(
    value: Any,  # value = data (signal units) - scalar, numerical array or missing optional table - type Any
) -> (
    float | dict | None  # return = record (signal units) - the scalar itself, a table shape and digest, or None when absent - type float | dict | None
):
    # Optional tables are absent for analytic profiles.
    if value is None:
        # Leave that absence visible in the component identity.
        return None
    array = np.asarray(value, dtype=np.float64)
    # A zero-dimensional value represents one scalar input.
    if array.ndim == 0:
        # Encode the number directly so it stays readable in the run record.
        return float(array)
    return {"shape": list(array.shape), "sha256": hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()}


# define an on-die heater whose power in W enters the thermal ROM.
# site - aggressor site in layout.sites.
# victim_ring - ring at which the target trajectory is defined.
# target - calibrate.AggressorTarget, or None when the user gives power directly.
# power - thermal.aggressor_w components with site set.
# an empty tuple with a target means calibration is pending.
# Scenario.assembly_scenario_arrays requires calibrate.assembly_calibrated_scenario to fill these components first.
# record - calibration residuals, assumed thermal response and provenance, or the provenance of direct power.
# note - free text outside the fingerprint.
@dataclass(frozen=True, eq=False)
class AggressorSpec:
    site: str
    victim_ring: int = 0
    target: Any = None
    power: tuple[Component, ...] = ()
    record: Mapping[str, Any] = field(default_factory=dict)
    note: str = ""

    # Identify the physical ring used to calibrate the disturbance power at this site.
    def __post_init__(
        self: AggressorSpec,  # self = aggressor (W) - heater site, calibration target and victim ring - type AggressorSpec
    ) -> (
        None  # return = None - validate this scenario record before it is used - type None
    ):
        ring = validation_scenario_index(self.victim_ring, "aggressor victim ring")
        # Calibration refers to a physical zero-based victim ring on the device.
        if ring < 0:
            # A negative index could otherwise select a ring from the opposite end of the bank.
            raise ScenarioError("aggressor victim ring must be nonnegative")
        object.__setattr__(self, "victim_ring", ring)

    # True while the aggressor has a target but no calibrated power yet.
    @property
    def helper_needs_calibration(
        self: AggressorSpec,  # self = aggressor (W) - heater site, target and supplied heating power - type AggressorSpec
    ) -> (
        bool  # return = pending (1) - whether the target still needs to be converted to a heater power waveform - type bool scalar
    ):
        return self.target is not None and not self.power


# define the requested start state.
# mrm.sim.experiment uses start when neither the controller entry nor experiment.start sets it.
# heater_init and factory_cal record intent but have no engine reader yet.
# all three fields are independent.
# start - cold or warm.
# heater_init - factory table or zero heater codes.
# factory_cal - True when the controller should receive the factory calibration table.
@dataclass(frozen=True)
class ResetSpec:
    start: str = "warm"
    heater_init: str = "factory"        # factory | zero
    factory_cal: bool = True
    note: str = ""

    # Check the initial-state labels recorded by this scenario.
    def __post_init__(
        self: ResetSpec,  # self = reset (1) - requested initial thermal state and heater initialization - type ResetSpec
    ) -> (
        None  # return = None - validate this scenario record before it is used - type None
    ):
        # A cold start and a warm biased start are the two declared initial conditions.
        if self.start not in ("cold", "warm"):
            # An unknown start would leave the initial plant state ambiguous.
            raise ScenarioError(f"reset start must be cold or warm, got {self.start!r}")
        # The reset description records either factory heater values or zero codes.
        if self.heater_init not in ("factory", "zero"):
            # Reject unknown heater initialization labels before the scenario is serialized.
            raise ScenarioError(f"heater_init must be factory or zero, got {self.heater_init!r}")
