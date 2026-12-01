# One contribution to a disturbance. Several components can act on the same signal.
from __future__ import annotations

import dataclasses
import hashlib
import math
import zlib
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

# NumPy reference shapes (used by calibrate.py, the library and the tests)

# NumPy version of the trapezoid raw value (0 -> 1 -> 0) at local times x (array - all times in the same unit).
def np_trapezoid(x, period, rise, high, fall):
    xm = np.mod(np.asarray(x, dtype=np.float64), period)
    out = np.zeros_like(xm)
    if rise > 0:
        m = xm < rise
        out[m] = xm[m] / rise
    m = (xm >= rise) & (xm < rise + high)
    out[m] = 1.0
    if fall > 0:
        m = (xm >= rise + high) & (xm < rise + high + fall)
        out[m] = 1.0 - (xm[m] - rise - high) / fall
    return out


# NumPy version of the rect_sine raw value |sin(pi x / P)|, P = `period`.
def np_rect_sine(x, period):
    return np.abs(np.sin(np.pi * np.mod(np.asarray(x, dtype=np.float64), period) / period))


# NumPy version of the smooth_step raw value - a raised-cosine step, 0 before x = 0 and 1 after `duration`.
def np_smooth_step(x, duration):
    x = np.asarray(x, dtype=np.float64)
    return np.where(x <= 0, 0.0, np.where(x >= duration, 1.0, 0.5 * (1.0 - np.cos(np.pi * np.clip(x, 0, duration)
                                                                                    / duration))))


# data model

# Counter-RNG slot - the low 20 bits of the CRC-32 of `text` (0 <= slot <= mrm.core.rng.SLOT_MAX = 2**20 - 1).
def _rng_slot(text: str) -> int:
    return zlib.crc32(text.encode("utf-8")) & 0xFFFFF


# `v` as a 1-D float array - one value shared by all worlds (length 1) or one value per world (length B).
def _world_array(v, name: str) -> np.ndarray:
    a = np.atleast_1d(np.asarray(v, dtype=np.float64))
    if a.ndim != 1:
        raise ScenarioError(f"{name} must be a scalar or a (B,) array of per-world values, got shape {a.shape}")
    return a


# define one generator on one signal.
# use the builder functions, such as const and pwl.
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

    def __post_init__(self):
        spec = SIGNAL_BY_NAME.get(self.signal)
        if spec is None:
            helper_signal_index(self.signal)                    # raises with a suggestion
        if self.kind not in KINDS:
            raise ScenarioError(f"unknown generator kind {self.kind!r}; known: {KINDS}")
        if self.map not in MAPS:
            raise ScenarioError(f"unknown map {self.map!r}; known: {MAPS}")
        if self.dist not in DISTS:
            raise ScenarioError(f"unknown distribution {self.dist!r}; known: {DISTS}")
        if spec.level == "aggressor":
            if self.site is None:
                raise ScenarioError(f"{self.signal} components need site=<aggressor site name>")
        elif self.site is not None:
            raise ScenarioError(f"site= is only for thermal.aggressor_w, not {self.signal}")
        if self.slow and not spec.slow_eligible:
            raise CompressionError(
                f"{self.label or self.kind} on {self.signal}: only slow exogenous signals may be time-compressed "
                f"(compression must never speed up a fast transient); eligible: "
                f"{[s.name for s in SIGNALS if s.slow_eligible]}")
        if not self.stream.startswith("scenario_"):
            raise ScenarioError(f"stream {self.stream!r} must be named scenario_<name> (mrm.core.rng)")
        if not (self.t1_s > self.t0_s):
            raise ScenarioError(f"{self.label or self.kind}: window [t0, t1) = [{self.t0_s}, {self.t1_s}) is empty")
        p = tuple(float(v) for v in self.params) + (0.0,) * (5 - len(self.params))      # always 5 parameters
        object.__setattr__(self, "params", p[:5])
        periodic_kinds = ("trapezoid", "rect_sine", "sine")
        if (self.kind in periodic_kinds or self.periodic) and not (self.period_s > 0 or self.kind == "sampled"):
            raise ScenarioError(f"{self.label or self.kind}: period_s must be > 0")
        if self.kind == "trapezoid":
            r, h, f = p[0], p[1], p[2]
            if min(r, h, f) < 0 or r + h + f > self.period_s * (1 + 1e-12):
                raise ScenarioError(f"trapezoid rise/high/fall {r, h, f} must be >= 0 and fit in period "
                                    f"{self.period_s}")
        if self.kind == "smooth_step" and not p[0] > 0:
            raise ScenarioError("smooth_step needs a duration > 0")
        if self.kind in ("random_walk", "sampled") and not p[0] > 0:
            raise ScenarioError(f"{self.kind} needs an interval > 0")
        if self.kind == "random_levels" and not p[0] > 0:
            raise ScenarioError("random_levels needs an interval > 0 (math.inf for a single level)")
        if self.kind in ("pwl", "sampled") or (self.kind == "random_levels" and self.dist == "choice"):
            if self.table_v is None:
                raise ScenarioError(f"{self.label or self.kind} needs table_v")
        if self.kind == "pwl":
            tt = np.asarray(self.table_t, dtype=np.float64)
            if tt.ndim != 1 or tt.size < 1 or np.any(np.diff(tt) < 0) or not np.all(np.isfinite(tt)):
                raise ScenarioError("pwl table_t must be a non-decreasing finite 1-D array")
        if self.burst_on_s < 0 or self.burst_off_s < 0:
            raise ScenarioError("burst_on_s and burst_off_s must be >= 0")
        if self.map == "bernoulli_td" and self.kind == "random_walk":
            raise ScenarioError("map bernoulli_td needs a bounded raw value in [0, 1]; a random walk is unbounded")
        _world_array(self.amp, "amp")
        _world_array(self.offset, "offset")

    # helpers used by compile and the checks
    # the SignalSpec of the component's signal.
    @property
    def spec(self) -> SignalSpec:
        return SIGNAL_BY_NAME[self.signal]

    # True for the kinds that draw from the counter RNG.
    @property
    def is_random(self) -> bool:
        return self.kind in ("random_walk", "random_levels")

    # Counter-RNG slot - from the link when set (linked components share draws), else from signal, label, kind.
    @property
    def slot(self) -> int:
        return _rng_slot(self.link or f"{self.signal}|{self.label}|{self.kind}")

    # Number of per-world rows (1 if every field is shared by all worlds).
    def world_count(self) -> int:
        n = {len(_world_array(self.amp, "amp")), len(_world_array(self.offset, "offset"))}
        if self.table_v is not None and self.kind in ("pwl", "sampled"):
            tv = np.asarray(self.table_v, dtype=np.float64)
            if tv.ndim >= 2:
                n.add(tv.shape[0])
        n.discard(1)
        if len(n) > 1:
            raise ScenarioError(f"{self.label or self.kind}: per-world arrays disagree in length {sorted(n)}")
        return n.pop() if n else 1

    # JSON-friendly description (arrays as sha256 digests) - used by fingerprints and manifests.
    def describe(self) -> dict:
        def enc(v):
            if v is None:
                return None
            a = np.asarray(v, dtype=np.float64)
            if a.ndim == 0:
                return float(a)
            return {"shape": list(a.shape), "sha256": hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()}
        d = {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}
        for k in ("amp", "offset", "table_t", "table_v"):
            d[k] = enc(d[k])
        d["params"] = list(self.params)
        d["elements"] = None if self.elements is None else list(self.elements)
        return d


# define an on-die heater whose power in W enters the thermal ROM.
# site - aggressor site in layout.sites.
# victim_ring - ring at which the target trajectory is defined.
# target - calibrate.AggressorTarget, or None when the user gives power directly.
# power - thermal.aggressor_w components with site set.
# an empty tuple with a target means calibration is pending.
# Scenario.compile requires calibrate.calibrate_scenario to fill these components first.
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

    # True while the aggressor has a target but no calibrated power yet.
    @property
    def pending(self) -> bool:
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

    def __post_init__(self):
        if self.start not in ("cold", "warm"):
            raise ScenarioError(f"reset start must be cold or warm, got {self.start!r}")
        if self.heater_init not in ("factory", "zero"):
            raise ScenarioError(f"heater_init must be factory or zero, got {self.heater_init!r}")
