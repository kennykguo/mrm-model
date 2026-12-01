# Evaluate compiled scenarios and replay previously sampled disturbance signals.
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .component_inputs import validation_scenario_index
from .sample_clock import assembly_sample_grid, packing_recorded_ticks, validation_sample_grid, validation_sample_tick

from .components import Component, ResetSpec
from .kernels.edges import helper_last_linear_tick
from .evaluation import assembly_batch_disturbances, assembly_disturbance_history
from .signals import SI_CLIP, SI_NC, SIGNAL_BY_NAME, SIGNALS, ScenarioError, helper_signal_index


SignalNames = tuple[str, ...]
ReplayComponents = tuple[Component, ...]


# hold the arrays used by the scenario kernels.
# one batch output row contains V = n_out values, grouped in SIGNALS order.
# layout maps each name to (offset, width).
# S is the number of signals.
# C is the number of compiled component entries.
# Bs is 1 for shared parameters or B for per-world parameters.
# NT is the total table width.
# NK is the cache width.
# sig_i64 (S, NSI) - output offset, width, first component, component count and clip flag, in SI_* columns.
# sig_f64 (S, NSF) - lower and upper clip limits in signal units.
# elem_default (V,) - output defaults, with 0 on elements covered by an absolute component.
# comp_i64 (C, NCI), comp_f64 (Bs, C, NCF) - component rows in CI_* and CF_* columns.
# tab_f64 (Bs, NT) - pwl, sampled and choice tables stored side by side.
# keys (B, C) uint64 - random key per batch row and component.
# cache0 (B, NK) - initial random-walk and random-level cache.
# copy it with cache_draw_history for each run.
# compression - scenario.time_compression.
# dt_s - plant tick in s used to convert all stored times to ticks.
@dataclass(eq=False)
class ScenarioArrays:
    sig_i64: np.ndarray
    sig_f64: np.ndarray
    elem_default: np.ndarray
    comp_i64: np.ndarray
    comp_f64: np.ndarray
    tab_f64: np.ndarray
    keys: np.ndarray
    cache0: np.ndarray
    compression: float
    dt_s: float
    batch: int
    n_rings: int
    n_lines: int
    aggressor_sites: tuple[str, ...]
    layout: dict[str, tuple[int, int]]
    n_out: int
    drives: tuple[str, ...]
    offsets: tuple[str, ...]
    reset: ResetSpec | None
    fingerprint: str
    component_labels: tuple[str, ...]
    compression_report: Mapping[str, Any] = field(default_factory=dict)

    # Reuse the simulation's random draw history or start an independent evaluation from its initial values.
    def cache_draw_history(
        self: ScenarioArrays,  # self = scenario (mixed units) - compiled disturbances, signal layout and world count - type ScenarioArrays
        cache: np.ndarray | None = None,  # cache = history (signal units) - writable random draw history of shape (worlds, slots) where slots counts cached values per world, or None for a fresh history - type np.ndarray | None
    ) -> (
        np.ndarray  # return = history (signal units) - writable float64 array of shape (worlds, slots) where slots counts cached draw values per world - type np.ndarray
    ):
        # A fresh copy gives an independent simulation its own positions in the random sequences.
        if cache is None:
            # Initial values mark every cached draw as unavailable until its first evaluation.
            return self.cache0.copy()
        # The compiled kernel updates this exact set of floating-point slots in place.
        if (not isinstance(cache, np.ndarray) or cache.shape != self.cache0.shape or
                cache.dtype != self.cache0.dtype or not cache.flags.writeable):
            # An incompatible buffer could corrupt the draw history or index outside its world.
            raise ScenarioError(f"random draw cache must be a writable {self.cache0.dtype} array of shape {self.cache0.shape}")
        return cache

    # (B, V) output rows pre-filled with elem_default (what assembly_signal_defaults writes).
    def assembly_signal_output(
        self: ScenarioArrays,  # self = scenario (mixed units) - compiled disturbances, signal layout and world count - type ScenarioArrays
    ) -> (
        np.ndarray  # return = outputs (signal units) - writable defaults of shape (worlds, width) where width counts all signal elements per world - type np.ndarray
    ):
        # Each world starts from the same signal defaults and needs writable storage for later changes.
        return np.broadcast_to(self.elem_default, (self.batch, self.n_out)).copy()

    # Signals with components (the ones assembly_world_disturbances evaluates - the others are constant defaults).
    @property
    def helper_active_signals(
        self: ScenarioArrays,  # self = scenario (mixed units) - compiled disturbances, signal layout and world count - type ScenarioArrays
    ) -> (
        SignalNames  # return = signals (1) - signal names with one or more time-dependent or constant components - type SignalNames
    ):
        # A positive component count means at least one waveform contributes to this signal.
        return tuple(s.name for s in SIGNALS if self.sig_i64[s.id, SI_NC] > 0)

    # Signals whose components may reach past a clip limit (SI_CLIP) - helper_last_linear_tick steps them per tick.
    @property
    def helper_clipped_signals(
        self: ScenarioArrays,  # self = scenario (mixed units) - compiled disturbances, signal layout and world count - type ScenarioArrays
    ) -> (
        SignalNames  # return = signals (1) - signal names that require per-tick evaluation because their allowed range may clip the sum - type SignalNames
    ):
        # The compiler sets its clipping flag when the summed contributions can cross a physical bound.
        return tuple(s.name for s in SIGNALS if self.sig_i64[s.id, SI_CLIP] != 0)

    # return the assembly_batch_disturbances arguments after tick, through cache, in their required order.
    # time fields are in ticks of dt_s.
    # the engine must use the same dt_s.
    # create a fresh cache when cache is None.
    def packing_evaluator_inputs(
        self: ScenarioArrays,  # self = scenario (mixed units) - compiled disturbances, signal layout and world count - type ScenarioArrays
        cache: np.ndarray | None = None,  # cache = history (signal units) - writable random draw history of shape (worlds, slots) where slots counts cached values per world, or None for a fresh history - type np.ndarray | None
    ) -> tuple[
        float,  # return[0] = factor (1) - compression of slow scenario time - type float scalar
        np.ndarray,  # return[1] = layout (indices) - integer signal descriptors of shape (signals, integer_fields) - type np.ndarray
        np.ndarray,  # return[2] = limits (signal units) - clipping bounds of shape (signals, limit_fields) - type np.ndarray
        np.ndarray,  # return[3] = defaults (signal units) - default value of each element, shape (elements,) - type np.ndarray
        np.ndarray,  # return[4] = layout (indices) - component descriptors of shape (components, integer_fields) - type np.ndarray
        np.ndarray,  # return[5] = parameters (mixed units) - waveform parameters of shape (rows, components, float_fields) where rows is one or the world count - type np.ndarray
        np.ndarray,  # return[6] = knots (mixed units) - packed tables of shape (rows, entries) shared or indexed by world - type np.ndarray
        np.ndarray,  # return[7] = keys (1) - random stream keys of shape (worlds, components) - type np.ndarray
        np.ndarray,  # return[8] = history (signal units) - writable cache of shape (worlds, slots) for this evaluation - type np.ndarray
    ]:
        return (
            self.compression,
            self.sig_i64,
            self.sig_f64,
            self.elem_default,
            self.comp_i64,
            self.comp_f64,
            self.tab_f64,
            self.keys,
            self.cache_draw_history(cache),
        )

    # (comp_f64_b, tab_b) of batch element b (shared row when Bs = 1).
    def packing_world_tables(
        self: ScenarioArrays,  # self = scenario (mixed units) - compiled disturbances, signal layout and world count - type ScenarioArrays
        b: int,  # b = world (1) - zero-based world index in this compiled batch - type int scalar
    ) -> tuple[
        np.ndarray,  # return[0] = parameters (mixed units) - waveform parameters of shape (components, float_fields) for the chosen world - type np.ndarray
        np.ndarray,  # return[1] = table (mixed units) - packed knots and levels of shape (entries,) for that world - type np.ndarray
    ]:
        b = validation_scenario_index(b, "world index")
        # A shared parameter row still belongs to a batch with a fixed number of physical devices.
        if not 0 <= b < self.batch:
            # An index outside that batch cannot identify a world.
            raise ScenarioError(f"world index {b} outside batch of {self.batch}")
        # A single parameter row is broadcast to all worlds. Otherwise use the row of the requested device.
        bb = b if self.comp_f64.shape[0] > 1 else 0
        return (
            self.comp_f64[bb],
            self.tab_f64[bb],
        )

    # every signal at one tick as {name: (B, width)} (Python convenience).
    def assembly_signals_at_tick(
        self: ScenarioArrays,  # self = scenario (mixed units) - compiled disturbances, signal layout and world count - type ScenarioArrays
        tick: int,  # tick = k (ticks) - plant tick at which to inspect the signals - type int scalar
        cache: np.ndarray | None = None,  # cache = history (signal units) - writable random draw history of shape (worlds, slots) where slots counts cached values per world, or None for a fresh history - type np.ndarray | None
    ) -> (
        dict[str, np.ndarray]  # return = signals (signal units) - value array per named disturbance of shape (worlds, elements) where elements counts its ring, line, site or scalar fields - type dict[str, np.ndarray]
    ):
        tick = validation_sample_tick(tick)
        out = np.zeros((self.batch, self.n_out))
        # Evaluate all named disturbances in one flat output buffer for this tick.
        cache = self.cache_draw_history(cache)
        assembly_batch_disturbances(np.int64(tick), self.compression, self.sig_i64, self.sig_f64, self.elem_default, self.comp_i64,
                  self.comp_f64, self.tab_f64, self.keys, cache, out)
        # Slice the flat element axis using each signal’s starting column and width.
        return {name: out[:, o:o + w].copy() for name, (o, w) in self.layout.items()}

    # helper_last_linear_tick for one signal and batch element.
    def helper_next_signal_break(
        self: ScenarioArrays,  # self = scenario (mixed units) - compiled disturbances, signal layout and world count - type ScenarioArrays
        signal: str,  # signal = name (1) - registered physical disturbance name - type str scalar
        tick: int,  # tick = k (ticks) - plant tick at which to inspect the signals - type int scalar
        b: int = 0,  # b = world (1) - zero-based world index in this compiled batch - type int scalar
    ) -> (
        int  # return = end (ticks) - latest safe interpolation endpoint or NO_BREAK when no future change limits the step - type int scalar
    ):
        tick = validation_sample_tick(tick)
        component_row, table_row = self.packing_world_tables(b)
        return int(helper_last_linear_tick(np.int64(helper_signal_index(signal)), np.int64(tick), self.compression, self.sig_i64,
                                     self.comp_i64, component_row, table_row))

    # evaluate on ticks tick0 + i*stride (i < n_ticks), or on explicit `ticks` - returns a DisturbanceFrame.
    def assembly_disturbance_frame(
        self: ScenarioArrays,  # self = scenario (mixed units) - compiled disturbances, signal layout and world count - type ScenarioArrays
        *,
        n_ticks: int | None = None,  # n_ticks = count (samples) - number of sample positions when constructing a regular grid - type int | None
        ticks: Sequence[int] | np.ndarray | None = None,  # ticks = positions (ticks) - explicit positions of shape (samples,) where samples counts selected times, or None for a regular grid - type Sequence[int] | np.ndarray | None
        stride_ticks: int = 1,  # stride_ticks = spacing (ticks) - interval between samples on a regular grid - type int scalar
        tick0: int = 0,  # tick0 = first (ticks) - starting position on a regular grid - type int scalar
        signals: Sequence[str] | None = None,  # signals = selection (1) - ordered names to record, or None for the full signal table - type Sequence[str] | None
    ) -> (
        DisturbanceFrame  # return = recording (mixed units) - named disturbances sampled for every world on the requested clock - type DisturbanceFrame
    ):
        # Without explicit sample times, construct a regular grid from its start, spacing and count.
        if ticks is None:
            # The count determines how many positions to place on that grid.
            if n_ticks is None:
                # Without either input there is no time axis to evaluate.
                raise ScenarioError("render needs n_ticks or ticks")
            ticks = assembly_sample_grid(tick0, stride_ticks, n_ticks)
        else:
            # An explicit vector can be irregular and keeps the requested order.
            ticks = packing_recorded_ticks(ticks)
        out = np.zeros((ticks.size, self.batch, self.n_out))
        assembly_disturbance_history(ticks, self.compression, self.sig_i64, self.sig_f64, self.elem_default, self.comp_i64,
                    self.comp_f64, self.tab_f64, self.keys, self.cache_draw_history(), out)
        # The default recording includes every physical signal. A selection retains the requested names.
        names = list(self.layout) if signals is None else list(signals)
        # Each signal takes its own consecutive columns from the common element axis.
        sig = {n: out[:, :, self.layout[n][0]:self.layout[n][0] + self.layout[n][1]].copy() for n in names}
        # The frame records the actual positions and carries the scenario identity into replay.
        return DisturbanceFrame(dt_s=self.dt_s, tick0=tick0, stride_ticks=stride_ticks,
                                signals=sig, ticks=ticks, interp="linear", source=f"render of "
                                f"{self.fingerprint}", provenance="derived", aggressor_sites=self.aggressor_sites)


# DisturbanceFrame - recorded profiles

# hold rendered or recorded signal values on a tick grid for replay.
# signals[name] has shape (T, Bs, K) and dtype float64.
# T is the sample count, Bs is 1 or B, and K is the signal width.
# samples use tick0 + i*stride_ticks unless ticks supplies explicit positions.
# dt_s gives seconds per tick.
# interp - linear interpolation or zero-order hold (zoh) during replay.
# slow - signals recorded on the real time axis that can be time-compressed.
# additive - signals recorded as deltas.
# other values replace the signal default during replay.
# aggressor_sites - names of thermal.aggressor_w columns.
# render fills these names for power replay.
# replay accepts regular or irregular increasing sample times.
# zero-width signals and signals that contain only NaN are omitted.
# other disturbances use parametric generators.
@dataclass(eq=False)
class DisturbanceFrame:
    dt_s: float
    tick0: int
    stride_ticks: int
    signals: dict[str, np.ndarray]
    ticks: np.ndarray | None = None
    interp: str = "linear"
    slow: frozenset = frozenset()
    additive: frozenset = frozenset()
    provenance: str = "read-off"
    source: str = ""
    note: str = ""
    aggressor_sites: tuple[str, ...] = ()

    # Put every disturbance sample on the same clock and assign its world and element axes.
    def __post_init__(
        self: DisturbanceFrame,  # self = recording (mixed units) - sampled disturbance values, time grid and interpolation convention - type DisturbanceFrame
    ) -> (
        None  # return = None - establish the time axis and sample dimensions for a recorded disturbance - type None
    ):
        # A plant tick must correspond to positive elapsed time.
        if not np.isfinite(self.dt_s) or self.dt_s <= 0:
            # An invalid tick duration leaves the physical times undefined.
            raise ScenarioError("frame dt_s must be positive and finite")
        # Between samples, replay either interpolates or holds the last observed value.
        if self.interp not in ("linear", "zoh"):
            # Other interpolation names have no defined replay behavior.
            raise ScenarioError("interp must be linear or zoh")
        self.signals = dict(self.signals)                  # never mutate the caller's mapping
        self.aggressor_sites = tuple(self.aggressor_sites)
        # Explicit positions determine the clock even when regular-grid defaults were supplied.
        if self.ticks is not None:
            self.ticks = packing_recorded_ticks(self.ticks)
            self.ticks.setflags(write=False)
            # The first explicit record sets the physical starting time.
            if self.ticks.size:
                self.tick0 = int(self.ticks[0])
            # Differences between successive timestamps give the observed intervals in whole ticks.
            spacings = np.diff(self.ticks)
            self.stride_ticks = 1
            # Two or more samples determine whether the spacing is uniform.
            if spacings.size:
                # A common positive spacing identifies a regular grid. Zero marks explicit positions with varying spacing or order.
                self.stride_ticks = int(spacings[0]) if spacings[0] > 0 and np.all(spacings == spacings[0]) else 0
        # An explicit time vector fixes the expected number of samples before reading any signal.
        T = None if self.ticks is None else self.ticks.size
        # Normalize each separately named signal onto the same time axis.
        for k, v in self.signals.items():
            helper_signal_index(k)
            a = np.asarray(v, dtype=np.float64)
            # A one-dimensional series describes one world and one element.
            if a.ndim == 1:
                a = a[:, None, None]
            # A two-dimensional series represents time and elements for one world.
            elif a.ndim == 2:
                a = a[:, None, :]
            # Three axes now identify sample, world and physical element.
            if a.ndim != 3:
                # Extra axes have no corresponding physical index.
                raise ScenarioError(f"frame signal {k}: expected (T, Bs, K), got {a.shape}")
            # Each recorded sample needs a device even when a signal has no physical elements.
            if a.shape[1] == 0:
                # A world-free array has no possible assignment to a run.
                raise ScenarioError(f"frame signal {k} needs at least one world")
            # Only absolute bias may be absent on an observed tick. Infinities have no physical meaning here.
            if np.any(np.isinf(a)) or (k != "tx.bias_v" and np.any(np.isnan(a))):
                # Reject missing or unbounded values that would propagate into the simulated signal.
                raise ScenarioError(f"frame signal {k} contains a non-finite sample")
            # Every signal sample must refer to one shared timestamp.
            if T is not None and a.shape[0] != T:
                # Mismatched lengths cannot be paired with the same clock.
                raise ScenarioError("frame signals and explicit ticks must share the sample count")
            T = a.shape[0]
            self.signals[k] = a
        # A recording without explicit times must define a valid regular grid over its entire sample count.
        if self.ticks is None:
            self.tick0, self.stride_ticks, _ = validation_sample_grid(self.tick0, self.stride_ticks, self.helper_sample_count)

    # Count the positions available to a replay, including a frame with an explicit clock and no selected signals.
    @property
    def helper_sample_count(
        self: DisturbanceFrame,  # self = recording (mixed units) - sampled disturbance values, time grid and interpolation convention - type DisturbanceFrame
    ) -> (
        int  # return = count (samples) - number of sample times shared by all recorded signals - type int scalar
    ):
        # When present, the explicit clock determines how many samples were requested.
        if self.ticks is not None:
            # Each entry represents one requested sample position.
            return self.ticks.size
        # Without timestamps, the first signal supplies the common length. An empty recording contains zero samples.
        return next(iter(self.signals.values())).shape[0] if self.signals else 0

    # Sample times in s (tick * dt).
    def helper_sample_times_s(
        self: DisturbanceFrame,  # self = recording (mixed units) - sampled disturbance values, time grid and interpolation convention - type DisturbanceFrame
    ) -> (
        np.ndarray  # return = times (s) - physical time at each sample, shape (samples,) in the order requested - type np.ndarray
    ):
        # Use measured positions when present, otherwise reconstruct the regular recording clock.
        t = self.ticks if self.ticks is not None else assembly_sample_grid(self.tick0, self.stride_ticks, self.helper_sample_count)
        # Multiply each integer position by the duration of one plant tick to obtain seconds.
        return np.asarray(t, dtype=np.float64) * self.dt_s

    # Rebuild each signal on its recorded clock, including values that differ between worlds or elements.
    def assembly_replay_components(
        self: DisturbanceFrame,  # self = recording (mixed units) - sampled disturbance values, time grid and interpolation convention - type DisturbanceFrame
    ) -> (
        ReplayComponents  # return = components (mixed units) - waveform definitions that replay all recorded signal elements and named heater sites - type ReplayComponents
    ):
        irregular = self.ticks is not None and self.stride_ticks == 0
        times = None
        # Irregular sampling needs explicit break times in the replay waveform.
        if irregular:
            # Rendering can inspect ticks in arbitrary order. Interpolation requires a uniquely ordered sequence.
            if np.any(np.diff(self.ticks) <= 0):
                # Repeated or reversed timestamps do not define a unique next interval.
                raise ScenarioError("replay needs strictly increasing sample ticks")
            # Subtract the first integer tick before converting to seconds to retain accuracy on a late-starting trace.
            times = (self.ticks - self.tick0) * self.dt_s
            # To hold each value until the next sample, place incoming and outgoing values at that same next time.
            if self.interp == "zoh":
                times = np.repeat(times, 2)[1:]
        # An irregular series is stored as timed knots. A regular series needs just its sample spacing.
        kind = "pwl" if irregular else "sampled"
        # Only uniformly sampled waveforms store a single interval in seconds.
        params = () if irregular else (self.stride_ticks * self.dt_s,)
        out = []
        # Rebuild one waveform for each recorded signal and physical location.
        for name, a in self.signals.items():
            spec = SIGNAL_BY_NAME[name]
            # A missing element or an entirely released bias supplies no external command.
            if a.shape[2] == 0 or np.all(np.isnan(a)):
                # The plant can use its undisturbed value for that signal.
                continue
            vals = np.transpose(a, (1, 2, 0))                     # (Bs, K, T)
            # Duplicate the held values to match the paired times at each transition.
            if irregular and self.interp == "zoh":
                vals = np.repeat(vals, 2, axis=-1)[..., :-1]
            # At tick0 * dt_s seconds, local waveform time is zero. Hold the endpoint values outside the recorded interval.
            kw = dict(params=params, table_t=times, t0_s=self.tick0 * self.dt_s,
                      linear=self.interp == "linear", hold_before=True, hold_after=True,
                      absolute=name not in self.additive, slow=name in self.slow, provenance=self.provenance,
                      source=self.source, note=self.note or "recorded profile", stream="scenario_frame")
            # A heat source must be connected to its named site on the die.
            if spec.level == "aggressor":
                # Each recorded power column needs its original physical site.
                if len(self.aggressor_sites) != a.shape[2]:
                    # Without the name the replay could deliver power to the wrong heat path.
                    raise ScenarioError(f"frame has {a.shape[2]} aggressor columns but aggressor_sites "
                                        f"{list(self.aggressor_sites)}; name the sites to replay aggressor power")
                # Install the corresponding world and time series at each named site.
                for j, site in enumerate(self.aggressor_sites):
                    out.append(Component(name, kind, site=site, table_v=vals[:, j, :],
                                         label=f"frame:{name}:{site}", **kw))
                # All columns of the aggressor signal now have their own heat source.
                continue
            # A one-column recording shares a drive across elements. Multiple columns retain their individual values.
            out.append(Component(name, kind, table_v=vals, common=vals.shape[1] == 1, label=f"frame:{name}",
                                 **kw))
        return tuple(out)
