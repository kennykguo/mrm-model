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
from numpy.typing import ArrayLike

from .component_inputs import packing_signal_default, validation_scenario_index
from .components import AggressorSpec, Component, ResetSpec
from .frames import DisturbanceFrame, ScenarioArrays, SignalNames
from .signals import CompressionError, ScenarioError

DisturbanceComponents = tuple[Component, ...]


# maximum compressed ramp rate as a fraction of the fast-transient rate, dimensionless.
# this keeps a slow drift below the rates that the control loop must track.
COMPRESSION_RATE_FRACTION = 0.01
# fast-transient reference in K/s - pi * 88.5 K / 0.1307 s = 2127 K/s.
# derived from the rectified-sine fit. CAL-13a checks the slide-10 aggressor trajectory.
FAST_RATE_REF_K_PER_S = math.pi * 88.5 / 0.1307


# collect named disturbances, aggressors, defaults, time compression and reset settings.
# Choose a shipped disturbance with assembly_named_scenario or read the experiment with assembly_scenario_from_config.
# Combine simultaneous disturbances with assembly_scenario_stack.
# Compile a scenario to evaluate its waveforms in the plant, or sample it directly on a chosen recording grid.
# times are on the real scenario axis.
# slow components run time_compression times faster in simulated time.
# defaults - replace SignalSpec defaults by a scalar or one value per signal element.
# duration_s - event duration in s, or None for no end.
# slow_cycle_s - duration of one slow cycle on the real axis, in s.
# assembly_convergence_plan runs whole slow cycles.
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

    # Check that the starting values, clocks and heater sites together define a reproducible disturbance.
    def __post_init__(
        self: Scenario,  # self = scenario (mixed units) - named time-dependent disturbances, initial inputs and timing assumptions - type Scenario
    ) -> (
        None  # return = None - store checked scenario premises and prevent external inputs from changing the starting values - type None
    ):
        c = float(self.time_compression)
        # One means real time. Larger finite factors advance only the slow components faster.
        if not (math.isfinite(c) and c >= 1.0):
            # A lower or non-finite factor cannot represent the selected compressed clock.
            raise CompressionError(f"time_compression must be a finite number >= 1, got {self.time_compression!r}")
        object.__setattr__(self, "time_compression", c)
        # A declared event may end immediately or after a finite elapsed time.
        if self.duration_s is not None and not (math.isfinite(self.duration_s) and self.duration_s >= 0):
            # Use an absent duration for an open-ended scenario.
            raise ScenarioError("duration_s must be a nonnegative finite duration")
        # A repeated slow cycle must span a positive elapsed time.
        if self.slow_cycle_s is not None and not (math.isfinite(self.slow_cycle_s) and self.slow_cycle_s > 0):
            # Zero or non-finite periods cannot define a repeat.
            raise ScenarioError("slow_cycle_s must be a positive finite period")
        # The compression rule compares the slow rate with a fraction of this positive physical rate.
        if not (math.isfinite(self.fast_rate_ref_k_per_s) and self.fast_rate_ref_k_per_s > 0):
            # A missing or infinite reference could silently disable the rate comparison.
            raise CompressionError("the fast reference rate must be positive and finite in K/s")
        # Take ownership of the component sequence and starting values before computing any experiment identities.
        object.__setattr__(self, "components", tuple(self.components))
        object.__setattr__(self, "aggressors", tuple(self.aggressors))
        object.__setattr__(self, "defaults", {name: packing_signal_default(name, value)
                                              for name, value in self.defaults.items()})
        # Named waveforms are identified in diagnostics and in random-stream addressing.
        labels = [component.label for component in self.components if component.label]
        dup = {label for label in labels if labels.count(label) > 1}
        # Two components with the same nonempty label would be ambiguous in the recorded scenario.
        if dup:
            # Report every reused label so the author can distinguish these disturbances.
            raise ScenarioError(f"scenario {self.name!r}: duplicate component labels {sorted(dup)}")
        sites = [a.site for a in self.aggressors]
        # Each heater site may have only one prescribed power history.
        if len(set(sites)) != len(sites):
            # Repeated site definitions would assign power to the same thermal input twice.
            raise ScenarioError(f"scenario {self.name!r}: aggressor site listed twice: {sites}")

    # a copy with the given fields replaced.
    def assembly_scenario_variant(
        self: Scenario,  # self = scenario (mixed units) - named time-dependent disturbances, initial inputs and timing assumptions - type Scenario
        **changes: Any,  # changes = changes (mixed units) - keyword names and replacement values for the scenario fields - type Any
    ) -> (
        Scenario  # return = variant (mixed units) - a new checked scenario with the requested field changes - type Scenario
    ):
        return dataclasses.replace(self, **changes)

    # attach a power waveform to aggressor `site` and return a new scenario.
    # t_knots_s has shape (n,), starts at 0 and has uniform spacing in s.
    # power_w has shape (n,) or (Bs, n), in W.
    # power must be non-negative.
    # linear selects interpolation between knots.
    # period_s makes the table periodic with spacing period_s / n.
    # otherwise the final value is held.
    # calibrate.assembly_calibrated_scenario uses this method.
    # record is stored on the AggressorSpec.
    def assembly_heater_waveform(
        self: Scenario,  # self = scenario (mixed units) - named time-dependent disturbances, initial inputs and timing assumptions - type Scenario
        site: str,  # site = site (1) - named heat input in the thermal response model - type str scalar
        t_knots_s: ArrayLike,  # t_knots_s = knots (s) - uniformly spaced local sample times of shape (samples,) starting at zero - type ArrayLike
        power_w: ArrayLike,  # power_w = power (W) - applied heat in shape (samples,) shared by all worlds or (worlds, samples) - type ArrayLike
        *,
        period_s: float | None,  # period_s = period (s) - duration of one repeated heater cycle, or None to hold the last power - type float | None
        record: Mapping[str, Any] | None = None,  # record = source (mixed units) - calibration evidence, source and assumptions for this power time series - type Mapping[str, Any] | None
        linear: bool = True,  # linear = interpolation (1) - vary power linearly between knots when true, otherwise hold the latest sample - type bool scalar
    ) -> (
        Scenario  # return = scenario (W) - original scenario with the named heater power installed for all affected worlds - type Scenario
    ):
        tk = np.asarray(t_knots_s, dtype=np.float64)
        pw = np.asarray(power_w, dtype=np.float64)
        # A one-dimensional power history is shared by all worlds.
        if pw.ndim == 1:
            pw = pw[None, :]
        # Every world needs one power per knot and at least two knots to determine the spacing.
        if tk.ndim != 1 or pw.ndim != 2 or pw.shape[1] != tk.size or tk.size < 2:
            # A missing or extra axis cannot be paired with the sample clock.
            raise ScenarioError("t_knots_s must be (n,) and power_w (n,) or (Bs, n), n >= 2")
        # This input supplies Joule heating. Allow only roundoff within one femtowatt of zero.
        if np.any(pw < -1e-15):
            # A resistive heater cannot remove heat from its site.
            raise ScenarioError("aggressor power must be >= 0 (a heater can only heat, PAT-1 [0050])")
        # Adjacent time differences give the sampling intervals in seconds.
        d = np.diff(tk)
        # The sampled generator stores one positive interval and starts its local clock at zero.
        if not np.all(np.isfinite(tk)) or d[0] <= 0 or abs(tk[0]) > 1e-15 or not np.allclose(d, d[0], rtol=1e-9, atol=0):
            # An irregular or non-finite grid cannot be reconstructed from that one interval.
            raise ScenarioError("t_knots_s must be uniform and start at 0")
        # A periodic table contains one sample at each interval start, so the wrap occurs after n spacings.
        if period_s is not None and not math.isclose(tk.size * d[0], period_s, rel_tol=1e-9):
            # A different period would move the power samples on every repeat.
            raise ScenarioError(f"periodic knots: n * spacing = {tk.size * d[0]} != period {period_s}")
        rec = dict(record or {})
        # Clamp sub-femtowatt roundoff to zero and retain the calibration source with the drive.
        comp = Component("thermal.aggressor_w", "sampled", site=site, params=(float(d[0]),),
                         table_v=np.clip(pw, 0.0, None), periodic=period_s is not None, linear=linear,
                         period_s=float(period_s or 0.0), hold_after=period_s is None,
                         provenance=rec.get("provenance", "calibrated"), source=rec.get("source", ""),
                         note=rec.get("note", "aggressor power waveform"), label=f"aggressor_power:{site}",
                         stream="scenario_aggressor")
        aggs = []
        found = False
        # Replace the power at its physical heat source while preserving other targets and their evidence.
        for a in self.aggressors:
            # The matching site receives the newly calculated power.
            if a.site == site:
                aggs.append(dataclasses.replace(a, power=(comp,), record=rec))
                found = True
            else:
                # Keep the existing power and calibration of every other site.
                aggs.append(a)
        # A direct-power scenario may introduce a site that had no prior calibration target.
        if not found:
            aggs.append(AggressorSpec(site=site, power=(comp,), record=rec))
        return dataclasses.replace(self, aggressors=tuple(aggs))

    # queries
    # the scenario's components plus the power components of its aggressors.
    @property
    def helper_all_disturbances(
        self: Scenario,  # self = scenario (mixed units) - named time-dependent disturbances, initial inputs and timing assumptions - type Scenario
    ) -> (
        DisturbanceComponents  # return = components (mixed units) - direct disturbances followed by heater power waveforms - type DisturbanceComponents
    ):
        out = list(self.components)
        # The engine receives heater power waveforms alongside the direct thermal and optical disturbances.
        for a in self.aggressors:
            out.extend(a.power)
        return tuple(out)

    # Aggressor site names in order of first use.
    @property
    def helper_heater_sites(
        self: Scenario,  # self = scenario (mixed units) - named time-dependent disturbances, initial inputs and timing assumptions - type Scenario
    ) -> (
        SignalNames  # return = sites (1) - heat input names in their first appearance order - type SignalNames
    ):
        seen: list[str] = []
        # Start with the sites declared by physical heater targets.
        for a in self.aggressors:
            # A heat source occupies a single input column.
            if a.site not in seen:
                seen.append(a.site)
        # A directly supplied power component can introduce another physical site.
        for c in self.components:
            # Only named, previously unseen heat sources add another column.
            if c.site is not None and c.site not in seen:
                seen.append(c.site)
        return tuple(seen)

    # Sites of the aggressors that still wait for their power calibration.
    @property
    def helper_uncalibrated_sites(
        self: Scenario,  # self = scenario (mixed units) - named time-dependent disturbances, initial inputs and timing assumptions - type Scenario
    ) -> (
        SignalNames  # return = sites (1) - heater sites with a temperature or wavelength target but no power waveform - type SignalNames
    ):
        # A target describes the response at a victim ring. It must be converted to source power to drive the plant.
        return tuple(a.site for a in self.aggressors if a.helper_needs_calibration)

    # Names of the signals that a component or a default of this scenario sets.
    def helper_affected_signals(
        self: Scenario,  # self = scenario (mixed units) - named time-dependent disturbances, initial inputs and timing assumptions - type Scenario
    ) -> (
        set[str]  # return = signals (1) - names with an explicit waveform or starting value - type set[str]
    ):
        # The union covers disturbances applied over time and steady inputs present from the first tick.
        return {c.signal for c in self.helper_all_disturbances} | set(self.defaults)

    # Actuator channels the scenario sets ABSOLUTELY (for mrm.core.channels.assembly_actuator_owners `scenario_drives`) - `tx.bias` when tx.bias_v is set.
    @property
    def helper_owned_actuators(
        self: Scenario,  # self = scenario (mixed units) - named time-dependent disturbances, initial inputs and timing assumptions - type Scenario
    ) -> (
        SignalNames  # return = actuators (1) - command channels whose absolute value is chosen by the scenario - type SignalNames
    ):
        default = self.defaults.get("tx.bias_v")
        # A time-dependent absolute bias requires the scenario to own the DAC command channel.
        if any(component.signal == "tx.bias_v" for component in self.helper_all_disturbances):
            # Channel ownership covers all rings driven through that command.
            return ("tx.bias",)
        # A finite default on even one ring supplies an absolute command at startup.
        if default is not None and np.any(np.isfinite(default)):
            # The scenario owns the shared channel. A ring with a missing bias uses its minimum DAC voltage.
            return ("tx.bias",)
        return ()

    # Actuator channels the scenario adds an offset to (`scenario_offsets`) - `tx.bias` for tx.bias_offset_v.
    @property
    def helper_offset_actuators(
        self: Scenario,  # self = scenario (mixed units) - named time-dependent disturbances, initial inputs and timing assumptions - type Scenario
    ) -> (
        SignalNames  # return = actuators (1) - command channels receiving an offset on top of the current command - type SignalNames
    ):
        # Only the additive bias signal modifies the command supplied by another owner.
        return ("tx.bias",) if "tx.bias_offset_v" in self.helper_affected_signals() else ()

    # Identify the components, their values, the starting conditions and where the inputs came from.
    # it includes the provenance text (note, source, label) of every component and target, so editing such a text changes the fingerprint (and so the convergence certificates that name it).
    def helper_scenario_fingerprint(
        self: Scenario,  # self = scenario (mixed units) - named time-dependent disturbances, initial inputs and timing assumptions - type Scenario
        *,
        include_compression: bool = True,  # include_compression = clock (1) - include the speed of the slow scenario clock in the identity - type bool scalar
    ) -> (
        str  # return = digest (1) - sixteen hexadecimal digits identifying the recorded waveform definition and selected clock - type str scalar
    ):
        d = {
            "name": self.name,
            "components": [c.packing_component_record() for c in self.components],
            "aggressors": [{"site": a.site, "victim_ring": a.victim_ring,
                            # A direct-power heater has no calibration target. A calibrated heater retains the definition of its victim-ring target.
                            "target": None if a.target is None else a.target.packing_target_record(),
                            "power": [c.packing_component_record() for c in a.power]} for a in self.aggressors],
            "defaults": {k: np.asarray(v, dtype=np.float64).tolist() for k, v in sorted(self.defaults.items())},
            # An absent reset lets the experiment choose the starting state.
            "reset": None if self.reset is None else dataclasses.asdict(self.reset),
        }
        # Comparisons between compressed and real-time versions omit the factor to identify their shared physical disturbance.
        if include_compression:
            d["time_compression"] = float(self.time_compression)
        text = json.dumps(d, sort_keys=True, default=str, allow_nan=True)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    # Human-readable listing of the components and their provenance.
    def packing_scenario_summary(
        self: Scenario,  # self = scenario (mixed units) - named time-dependent disturbances, initial inputs and timing assumptions - type Scenario
    ) -> (
        str  # return = description (1) - display text describing the source, location and interpretation of each disturbance - type str scalar
    ):
        lines = [f"scenario {self.name} (time_compression {self.time_compression:g})"]
        # A named scenario can provide its physical question as a one-line description.
        if self.description:
            lines.append(f"  {self.description}")
        # Print the location and evidence with each waveform so a reader can trace the disturbance.
        for c in self.helper_all_disturbances:
            # A localized heat source has a named site. Other selected signals list their physical elements.
            where = f" site={c.site}" if c.site else (f" elements={list(c.elements)}" if c.elements else "")
            # A user label identifies the event in a report. The waveform kind still identifies an unlabeled event.
            lines.append(f"  - {c.label or c.kind}: {c.kind} on {c.signal}{where}"
                         f"{' [slow]' if c.slow else ''}{' [absolute]' if c.absolute else ''}; "
                         f"{c.provenance} {c.source}; {c.note}")
        # For each heat source, distinguish a target awaiting calibration from a supplied power waveform.
        for a in self.aggressors:
            # A target cannot drive the plant until calibration assigns its power.
            state = "PENDING CALIBRATION" if a.helper_needs_calibration else a.record.get("provenance", "direct")
            lines.append(f"  aggressor {a.site} -> victim ring {a.victim_ring}: {state}")
        # A declared reset gives the requested starting state and accompanying metadata.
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
    # when check_compression is True, validation_compression_rates also enforces the rate rule.
    def assembly_scenario_arrays(
        self: Scenario,  # self = scenario (mixed units) - named time-dependent disturbances, initial inputs and timing assumptions - type Scenario
        *,
        dt_s: float,  # dt_s = dt (s) - duration of one plant tick - type float scalar
        n_rings: int,  # n_rings = rings (1) - number of physical rings in each simulated device - type int scalar
        n_lines: int,  # n_lines = lines (1) - number of laser lines illuminating each device - type int scalar
        batch: int = 1,  # batch = worlds (1) - number of devices to evaluate together - type int scalar
        seed: int = 0,  # seed = seed (1) - base scenario random seed for the first world - type int scalar
        aggressor_sites: Sequence[str] | None = None,  # aggressor_sites = sites (1) - heat source names in thermal input column order, or None to use scenario order - type Sequence[str] | None
        check_compression: bool = True,  # check_compression = check (1) - enforce the maximum compressed disturbance rate for this compilation - type bool scalar
    ) -> (
        ScenarioArrays  # return = compiled (mixed units) - waveform tables and random keys for this plant clock and batch - type ScenarioArrays
    ):
        from .compiler import assembly_compiled_disturbance

        return assembly_compiled_disturbance(
            self, dt_s=float(dt_s),
            n_rings=validation_scenario_index(n_rings, "ring count"),
            n_lines=validation_scenario_index(n_lines, "line count"),
            batch=validation_scenario_index(batch, "world count"),
            seed=validation_scenario_index(seed, "scenario seed"),
            aggressor_sites=aggressor_sites, check_compression=check_compression,
        )

    # evaluate every signal on a tick grid (for plots, the NumPy reference kernel and tests).
    def assembly_scenario_record(
        self: Scenario,  # self = scenario (mixed units) - named time-dependent disturbances, initial inputs and timing assumptions - type Scenario
        *,
        dt_s: float,  # dt_s = dt (s) - duration of one plant tick - type float scalar
        n_ticks: int | None = None,  # n_ticks = count (samples) - number of samples on a regular grid when explicit ticks are absent - type int | None
        ticks: Sequence[int] | np.ndarray | None = None,  # ticks = positions (ticks) - optional explicit clock positions of shape (samples,) for the recording - type Sequence[int] | np.ndarray | None
        stride_ticks: int = 1,  # stride_ticks = spacing (ticks) - tick interval between regular samples - type int scalar
        tick0: int = 0,  # tick0 = first (ticks) - time of the first regular sample on the plant clock - type int scalar
        n_rings: int = 1,  # n_rings = rings (1) - number of physical rings in each simulated device - type int scalar
        n_lines: int = 1,  # n_lines = lines (1) - number of laser lines illuminating each device - type int scalar
        batch: int = 1,  # batch = worlds (1) - number of devices to evaluate together - type int scalar
        seed: int = 0,  # seed = seed (1) - base scenario random seed for the first world - type int scalar
        aggressor_sites: Sequence[str] | None = None,  # aggressor_sites = sites (1) - heat source names in thermal input column order, or None to use scenario order - type Sequence[str] | None
    ) -> (
        DisturbanceFrame  # return = record (mixed units) - values of each physical disturbance sampled for every requested world and time - type DisturbanceFrame
    ):
        arr = self.assembly_scenario_arrays(dt_s=dt_s, n_rings=n_rings, n_lines=n_lines, batch=batch, seed=seed,
                           aggressor_sites=aggressor_sites)
        return arr.assembly_disturbance_frame(n_ticks=n_ticks, ticks=ticks, stride_ticks=stride_ticks, tick0=tick0)

    # a scenario that replays a recorded DisturbanceFrame at its original sampling times.
    @classmethod
    def assembly_recorded_scenario(
        cls: type[Scenario],  # cls = class (1) - scenario type to construct from the recording - type type[Scenario]
        frame: DisturbanceFrame,  # frame = record (mixed units) - disturbance samples with their times and element assignments - type DisturbanceFrame
        name: str = 'recorded',  # name = name (1) - name to give the experiment disturbance built from these samples - type str scalar
        **settings: Any,  # settings = fields (mixed units) - additional scenario settings such as initial conditions or compression - type Any
    ) -> (
        Scenario  # return = scenario (mixed units) - disturbance waveforms reconstructed from the observed sample positions - type Scenario
    ):
        # Reconstruct each named drive on the observed time axis before applying the experiment settings.
        return cls(name=name, components=frame.assembly_replay_components(), **settings)


# Combine scenarios into one.
# Components add per signal (a repeated label gets the scenario name as a prefix).
# Aggressors are merged by site, and a site may appear only once.
# defaults must agree.
# the time compression must agree, or be 1 in all but one.
# at most one reset spec.
# the strictest (lowest) fast-transient reference rate wins.
def assembly_scenario_stack(
    scenarios: Iterable[Scenario],  # scenarios = parts (mixed units) - disturbances that will act together on one simulated device - type Iterable[Scenario]
    name: str | None = None,  # name = name (1) - name for the combined scenario or None to join its input names - type str | None
) -> (
    Scenario  # return = combined (mixed units) - scenario containing the simultaneous disturbances and their common timing and initial state - type Scenario
):
    parts = list(scenarios)
    # An empty stack describes a device with no added disturbances.
    if not parts:
        # The ordinary static scenario supplies the default state for that case.
        return Scenario(name=name or "static")
    components: list[Component] = []
    aggressors: list[AggressorSpec] = []
    defaults: dict[str, Any] = {}
    reset = None
    compression = 1.0
    # Accumulate the shared clock, initial state, source records and most restrictive reference across parts.
    provenance: list = []
    duration = None
    slow_cycle = None
    fast_rate = math.inf
    # Each part contributes its signals to the same plant and experiment clock.
    for part in parts:
        # Direct components retain their individual waveforms and physical locations.
        for component in part.components:
            # Prefix an already used label with the scenario name so each drive remains identifiable.
            if component.label and any(component.label == previous.label for previous in components):
                component = dataclasses.replace(component, label=f"{part.name}.{component.label}")
            components.append(component)
        # Heat sources are identified by their physical site on the die.
        for heater in part.aggressors:
            # Two independent specifications would compete to set the same power source.
            if any(heater.site == previous.site for previous in aggressors):
                # Reject the conflicting declarations before compiling the thermal inputs.
                raise ScenarioError(f"aggressor site {heater.site!r} is defined by two stacked scenarios")
            aggressors.append(heater)
        # A shared signal has one undisturbed value even when several disturbances modify it.
        for k, v in part.defaults.items():
            # Two different defaults would make the initial condition depend on composition order.
            if k in defaults and not np.array_equal(np.asarray(defaults[k]), np.asarray(v), equal_nan=True):
                # Report the conflicting signal and its two proposed initial values.
                raise ScenarioError(f"stacked scenarios disagree on the default of {k}: {defaults[k]} vs {v}")
            defaults[k] = v
        # Scenarios may inherit one shared reset.
        if part.reset is not None:
            # The plant can begin the experiment in only one state.
            if reset is not None and reset != part.reset:
                # Conflicting reset requests cannot both describe that physical start.
                raise ScenarioError("two stacked scenarios define different reset specs")
            reset = part.reset
        # An uncompressed part can inherit the stack clock. A non-unit factor fixes that clock.
        if part.time_compression != 1.0:
            # All parts that set the slow clock must agree on its speed.
            if compression != 1.0 and compression != part.time_compression:
                # Different speeds cannot share a single compression comparison.
                raise CompressionError("stacked scenarios disagree on time_compression")
            compression = part.time_compression
        provenance.extend(part.provenance)
        # Parallel disturbances may end at different times.
        if part.duration_s is not None:
            # Cover the longest specified event when choosing the stack duration.
            duration = part.duration_s if duration is None else max(duration, part.duration_s)
        # A part may supply a slow-cycle period for a convergence experiment.
        if part.slow_cycle_s is not None:
            # The longest declared slow period supplies the default test duration. Independent periods can require a longer comparison.
            slow_cycle = part.slow_cycle_s if slow_cycle is None else max(slow_cycle, part.slow_cycle_s)
        # The smallest allowed fast reference gives the strictest rate limit.
        fast_rate = min(fast_rate, part.fast_rate_ref_k_per_s)        # the strictest reference wins
    # Keep the constituent descriptions and evidence in the order of application.
    return Scenario(name=name or "+".join(part.name for part in parts), components=tuple(components), aggressors=tuple(aggressors),
                    time_compression=compression, defaults=defaults, reset=reset, duration_s=duration, slow_cycle_s=slow_cycle,
                    fast_rate_ref_k_per_s=fast_rate, description="; ".join(part.description for part in parts if part.description),
                    provenance=tuple(provenance))
