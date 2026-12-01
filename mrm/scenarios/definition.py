# Combine disturbance components, choose a starting state and describe one scenario.
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .component_inputs import validation_scenario_index
from .components import AggressorSpec, Component, ResetSpec
from .frames import DisturbanceFrame, ScenarioArrays
from .signals import CompressionError, ScenarioError, helper_signal_index

# maximum compressed ramp rate as a fraction of the fast-transient rate, dimensionless.
# this keeps a slow drift below the rates that the control loop must track.
COMPRESSION_RATE_FRACTION = 0.01
# fast-transient reference in K/s - pi * 88.5 K / 0.1307 s = 2127 K/s.
# derived from the rectified-sine fit. CAL-13a checks the slide-10 aggressor trajectory.
FAST_RATE_REF_K_PER_S = math.pi * 88.5 / 0.1307


# collect named disturbances, aggressors, defaults, time compression and reset settings.
# build one with library.py or registry.create / from_config.
# combine scenarios with `a + b` or stack.
# compile makes the kernel arrays.
# render evaluates a DisturbanceFrame.
# times are on the real scenario axis.
# slow components run time_compression times faster in simulated time.
# defaults - replace SignalSpec defaults by a scalar or one value per signal element.
# duration_s - event duration in s, or None for no end.
# slow_cycle_s - duration of one slow cycle on the real axis, in s.
# convergence_plan runs whole slow cycles.
# fast_rate_ref_k_per_s - reference rate for the compression rule, in K/s.
# provenance - records of the number sources.
@dataclass(frozen=True, eq=False)
class Scenario:
    name: str
    components: tuple[Component, ...] = ()
    aggressors: tuple[AggressorSpec, ...] = ()
    time_compression: float = 1.0
    defaults: Mapping[str, Any] = field(default_factory=dict)
    reset: ResetSpec | None = None
    duration_s: float | None = None
    slow_cycle_s: float | None = None
    fast_rate_ref_k_per_s: float = FAST_RATE_REF_K_PER_S
    description: str = ""
    provenance: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self):
        c = float(self.time_compression)
        if not (math.isfinite(c) and c >= 1.0):
            raise CompressionError(f"time_compression must be a finite number >= 1, got {self.time_compression!r}")
        for k in self.defaults:
            helper_signal_index(k)
        labels = [x.label for x in self.components if x.label]
        dup = {l for l in labels if labels.count(l) > 1}
        if dup:
            raise ScenarioError(f"scenario {self.name!r}: duplicate component labels {sorted(dup)}")
        sites = [a.site for a in self.aggressors]
        if len(set(sites)) != len(sites):
            raise ScenarioError(f"scenario {self.name!r}: aggressor site listed twice: {sites}")

    # composition
    # `a + b` stacks two scenarios (see `stack`).
    def __add__(self, other: "Scenario") -> "Scenario":
        return stack([self, other])

    # a copy with the given fields replaced.
    def replace(self, **kw) -> "Scenario":
        return dataclasses.replace(self, **kw)

    # the same scenario with `time_compression = factor` (checked at compile).
    def with_compression(self, factor: float) -> "Scenario":
        return dataclasses.replace(self, time_compression=float(factor))

    # Override signal defaults - keys are signal names with '.' replaced by '__' (or pass a dict to replace).
    def with_defaults(self, **defaults) -> "Scenario":
        d = dict(self.defaults)
        d.update({k.replace("__", "."): v for k, v in defaults.items()})
        return dataclasses.replace(self, defaults=d)

    # attach a power waveform to aggressor `site` and return a new scenario.
    # t_knots_s has shape (n,), starts at 0 and has uniform spacing in s.
    # power_w has shape (n,) or (Bs, n), in W.
    # power must be non-negative.
    # linear selects interpolation between knots.
    # period_s makes the table periodic with spacing period_s / n.
    # otherwise the final value is held.
    # calibrate.calibrate_scenario uses this method.
    # record is stored on the AggressorSpec.
    def with_aggressor_power(self, site: str, t_knots_s, power_w, *, period_s: float | None,
                             record: Mapping[str, Any] | None = None, linear: bool = True) -> "Scenario":
        tk = np.asarray(t_knots_s, dtype=np.float64)
        pw = np.asarray(power_w, dtype=np.float64)
        if pw.ndim == 1:
            pw = pw[None, :]
        if tk.ndim != 1 or pw.shape[-1] != tk.size or tk.size < 2:
            raise ScenarioError("t_knots_s must be (n,) and power_w (n,) or (Bs, n), n >= 2")
        if np.any(pw < -1e-15):
            raise ScenarioError("aggressor power must be >= 0 (a heater can only heat, PAT-1 [0050])")
        d = np.diff(tk)
        if abs(tk[0]) > 1e-15 or np.max(np.abs(d - d[0])) > 1e-9 * max(d[0], 1e-300):
            raise ScenarioError("t_knots_s must be uniform and start at 0")
        if period_s is not None and abs(tk.size * d[0] - period_s) > 1e-9 * period_s:
            raise ScenarioError(f"periodic knots: n * spacing = {tk.size * d[0]} != period {period_s}")
        rec = dict(record or {})
        comp = Component("thermal.aggressor_w", "sampled", site=site, params=(float(d[0]),),
                         table_v=np.clip(pw, 0.0, None), periodic=period_s is not None, linear=linear,
                         period_s=float(period_s or 0.0), hold_after=period_s is None,
                         provenance=rec.get("provenance", "calibrated"), source=rec.get("source", ""),
                         note=rec.get("note", "aggressor power waveform"), label=f"aggressor_power:{site}",
                         stream="scenario_aggressor")
        aggs = []
        found = False
        for a in self.aggressors:
            if a.site == site:
                aggs.append(dataclasses.replace(a, power=(comp,), record=rec))
                found = True
            else:
                aggs.append(a)
        if not found:
            aggs.append(AggressorSpec(site=site, power=(comp,), record=rec))
        return dataclasses.replace(self, aggressors=tuple(aggs))

    # queries
    # the scenario's components plus the power components of its aggressors.
    @property
    def all_components(self) -> tuple[Component, ...]:
        out = list(self.components)
        for a in self.aggressors:
            out.extend(a.power)
        return tuple(out)

    # Aggressor site names in order of first use.
    @property
    def aggressor_sites(self) -> tuple[str, ...]:
        seen: list[str] = []
        for a in self.aggressors:
            if a.site not in seen:
                seen.append(a.site)
        for c in self.components:
            if c.site is not None and c.site not in seen:
                seen.append(c.site)
        return tuple(seen)

    # Sites of the aggressors that still wait for their power calibration.
    @property
    def pending_aggressors(self) -> tuple[str, ...]:
        return tuple(a.site for a in self.aggressors if a.helper_needs_calibration)

    # Names of the signals that a component or a default of this scenario sets.
    def signals_used(self) -> set[str]:
        return {c.signal for c in self.all_components} | set(self.defaults)

    # Actuator channels the scenario sets ABSOLUTELY (for mrm.core.channels.assembly_actuator_owners `scenario_drives`) - `tx.bias` when tx.bias_v is set.
    @property
    def drives(self) -> tuple[str, ...]:
        used = self.signals_used()
        if "tx.bias_v" in used:
            d = self.defaults.get("tx.bias_v")
            if any(c.signal == "tx.bias_v" for c in self.all_components) or (
                    d is not None and np.all(np.isfinite(np.asarray(d, dtype=np.float64)))):
                return ("tx.bias",)
        return ()

    # Actuator channels the scenario adds an offset to (`scenario_offsets`) - `tx.bias` for tx.bias_offset_v.
    @property
    def offsets(self) -> tuple[str, ...]:
        return ("tx.bias",) if "tx.bias_offset_v" in self.signals_used() else ()

    # sha256 (hex, 16 chars) of everything that defines the scenario's signals.
    # it includes the provenance text (note, source, label) of every component and target, so editing such a text changes the fingerprint (and so the convergence certificates that name it).
    def fingerprint(self, *, include_compression: bool = True) -> str:
        d = {
            "name": self.name,
            "components": [c.packing_component_record() for c in self.components],
            "aggressors": [{"site": a.site, "victim_ring": a.victim_ring,
                            "target": None if a.target is None else a.target.describe(),
                            "power": [c.packing_component_record() for c in a.power]} for a in self.aggressors],
            "defaults": {k: np.asarray(v, dtype=np.float64).tolist() for k, v in sorted(self.defaults.items())},
            "reset": None if self.reset is None else dataclasses.asdict(self.reset),
        }
        if include_compression:
            d["time_compression"] = float(self.time_compression)
        text = json.dumps(d, sort_keys=True, default=str, allow_nan=True)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    # Human-readable listing of the components and their provenance.
    def summary(self) -> str:
        lines = [f"scenario {self.name} (time_compression {self.time_compression:g})"]
        if self.description:
            lines.append(f"  {self.description}")
        for c in self.all_components:
            where = f" site={c.site}" if c.site else (f" elements={list(c.elements)}" if c.elements else "")
            lines.append(f"  - {c.label or c.kind}: {c.kind} on {c.signal}{where}"
                         f"{' [slow]' if c.slow else ''}{' [absolute]' if c.absolute else ''}; "
                         f"{c.provenance} {c.source}; {c.note}")
        for a in self.aggressors:
            state = "PENDING CALIBRATION" if a.helper_needs_calibration else a.record.get("provenance", "direct")
            lines.append(f"  aggressor {a.site} -> victim ring {a.victim_ring}: {state}")
        if self.reset is not None:
            lines.append(f"  reset: {self.reset.start} (heater_init {self.reset.heater_init}, factory_cal "
                         f"{self.reset.factory_cal})")
        return "\n".join(lines)

    # compile
    # build ScenarioArrays for the plant tick dt_s in s.
    # n_rings, n_lines and batch give N, L and B.
    # batch row b uses seed + b.
    # aggressor_sites gives the order of the thermal ROM aggressor columns, or defaults to this scenario's site order.
    # raise ScenarioError for pending calibration, unknown sites, invalid element indices or conflicting absolute components.
    # when check_compression is True, check_time_compression also enforces the rate rule.
    def compile(self, *, dt_s: float, n_rings: int, n_lines: int, batch: int = 1, seed: int = 0,
                aggressor_sites: Sequence[str] | None = None, check_compression: bool = True) -> "ScenarioArrays":
        from .compiler import _compile_scenario

        return _compile_scenario(self, dt_s=float(dt_s), n_rings=validation_scenario_index(n_rings, "ring count"), n_lines=validation_scenario_index(n_lines, "line count"),
                                 batch=validation_scenario_index(batch, "world count"), seed=validation_scenario_index(seed, "scenario seed"), aggressor_sites=aggressor_sites,
                                 check_compression=check_compression)

    # evaluate every signal on a tick grid (for plots, the NumPy reference kernel and tests).
    def render(self, *, dt_s: float, n_ticks: int | None = None, ticks=None, stride_ticks: int = 1, tick0: int = 0,
               n_rings: int = 1, n_lines: int = 1, batch: int = 1, seed: int = 0,
               aggressor_sites: Sequence[str] | None = None) -> "DisturbanceFrame":
        arr = self.compile(dt_s=dt_s, n_rings=n_rings, n_lines=n_lines, batch=batch, seed=seed,
                           aggressor_sites=aggressor_sites)
        return arr.assembly_disturbance_frame(n_ticks=n_ticks, ticks=ticks, stride_ticks=stride_ticks, tick0=tick0)

    # a scenario that replays a recorded DisturbanceFrame at its original sampling times.
    @classmethod
    def from_frame(cls, frame: "DisturbanceFrame", name: str = "recorded", **kw) -> "Scenario":
        return cls(name=name, components=frame.assembly_replay_components(), **kw)


# Combine scenarios into one.
# Components add per signal (a repeated label gets the scenario name as a prefix).
# Aggressors are merged by site, and a site may appear only once.
# defaults must agree.
# the time compression must agree, or be 1 in all but one.
# at most one reset spec.
# the strictest (lowest) fast-transient reference rate wins.
def stack(scenarios: Iterable[Scenario], name: str | None = None) -> Scenario:
    scs = [s for s in scenarios]
    if not scs:
        return Scenario(name=name or "static")
    comps: list[Component] = []
    aggs: list[AggressorSpec] = []
    defaults: dict[str, Any] = {}
    reset = None
    comp_c = 1.0
    prov: list = []
    dur = None
    cyc = None
    fast = math.inf
    for s in scs:
        for c in s.components:
            if c.label and any(c.label == o.label for o in comps):
                c = dataclasses.replace(c, label=f"{s.name}.{c.label}")
            comps.append(c)
        for a in s.aggressors:
            if any(a.site == o.site for o in aggs):
                raise ScenarioError(f"aggressor site {a.site!r} is defined by two stacked scenarios")
            aggs.append(a)
        for k, v in s.defaults.items():
            if k in defaults and not np.array_equal(np.asarray(defaults[k]), np.asarray(v), equal_nan=True):
                raise ScenarioError(f"stacked scenarios disagree on the default of {k}: {defaults[k]} vs {v}")
            defaults[k] = v
        if s.reset is not None:
            if reset is not None and reset != s.reset:
                raise ScenarioError("two stacked scenarios define different reset specs")
            reset = s.reset
        if s.time_compression != 1.0:
            if comp_c != 1.0 and comp_c != s.time_compression:
                raise CompressionError("stacked scenarios disagree on time_compression")
            comp_c = s.time_compression
        prov.extend(s.provenance)
        if s.duration_s is not None:
            dur = s.duration_s if dur is None else max(dur, s.duration_s)
        if s.slow_cycle_s is not None:
            cyc = s.slow_cycle_s if cyc is None else max(cyc, s.slow_cycle_s)
        fast = min(fast, s.fast_rate_ref_k_per_s)        # the strictest reference wins
    return Scenario(name=name or "+".join(s.name for s in scs), components=tuple(comps), aggressors=tuple(aggs),
                    time_compression=comp_c, defaults=defaults, reset=reset, duration_s=dur, slow_cycle_s=cyc,
                    fast_rate_ref_k_per_s=fast, description="; ".join(s.description for s in scs if s.description),
                    provenance=tuple(prov))
