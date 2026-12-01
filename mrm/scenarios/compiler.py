# Convert a scenario in seconds and physical units into arrays for the tick evaluator.
from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np

from mrm.core import rng

from .components import _packing_world_values
from .compilation.bounds import helper_curvature_bound, helper_contribution_range
from .compilation.layout import (
    ComponentRun, assembly_signal_layout, packing_signal_defaults, assembly_component_runs, assembly_absolute_defaults, helper_world_rows,
)
from .compilation.tables import packing_profile_ticks, packing_profile_parameters, packing_component_table
from .compression import validation_compression_rates
from .definition import Scenario
from .frames import ScenarioArrays
from .signals import (
    CF_AMP,
    CF_BURST_OFF,
    CF_BURST_ON,
    CF_BURST_PHASE,
    CF_HSMOOTH,
    CF_OFFSET,
    CF_P0,
    CF_PERIOD,
    CF_PHASE,
    CF_T0,
    CF_T1,
    CI_CACHE_OFF,
    CI_DIST,
    CI_E_HI,
    CI_E_LO,
    CI_FLAGS,
    CI_KIND,
    CI_MAP,
    CI_SIGNAL,
    CI_SLOT,
    CI_TAB_LEN,
    CI_TAB_OFF,
    DISTS,
    FL_ABSOLUTE,
    FL_COMMON,
    FL_HOLD_AFTER,
    FL_HOLD_BEFORE,
    FL_LINEAR,
    FL_PER_ELEMENT,
    FL_PERIODIC,
    FL_SLOW,
    KINDS,
    MAPS,
    NCF,
    NCI,
    NSF,
    NSI,
    SF_HI,
    SF_LO,
    SI_C0,
    SI_CLIP,
    SI_NC,
    SI_OFF,
    SI_WIDTH,
    SIGNALS,
    ScenarioError,
)


# Form one independent random key per world and mark every waveform cache as empty before the first tick.
def packing_scenario_random_state(
    entries: Sequence[ComponentRun],  # entries = entries (1) - component records in the order consumed by the evaluator - type Sequence[ComponentRun]
    comp_i64: np.ndarray,  # comp_i64 = integer_fields (mixed units) - shape (runs, fields) where runs counts component ranges and fields counts integer layout entries - type np.ndarray
    batch: int,  # batch = worlds (1) - number of independently simulated physical banks - type int scalar
    seed: int,  # seed = seed (1) - random seed assigned to the first device in this batch - type int scalar
    cache_columns: int,  # cache_columns = columns (1) - number of random-state storage cells needed per world - type int scalar
) -> tuple[
    np.ndarray,  # return[0] = keys (1) - random stream keys of shape (worlds, runs) where worlds counts devices and runs counts compiled components - type np.ndarray
    np.ndarray,  # return[1] = cache (mixed units) - empty random-state cache of shape (worlds, columns) where worlds counts devices and columns counts reserved state cells - type np.ndarray
]:
    seeds = rng.assembly_world_seeds(seed, batch)
    keys = np.zeros((batch, len(entries)), dtype=np.uint64)
    # Each compiled waveform retains a random stream associated with its physical disturbance type.
    for row, run in enumerate(entries):
        component = run.component
        stream_id = rng.helper_stream_id(component.stream)
        # Combining that stream with each device seed reproduces the same world inside or outside a batch.
        for world in range(batch):
            keys[world, row] = rng.helper_world_stream_key(np.int64(seeds[world]), np.int64(stream_id))
    cache0 = np.zeros((batch, cache_columns), dtype=np.float64)
    # Initialize the waveform caches before the first call into the tick kernel.
    for row, run in enumerate(entries):
        component, first, stop = run.component, run.first, run.stop
        # Analytic waveforms have no random history to initialize.
        if component.helper_uses_random_draws:
            start = comp_i64[row, CI_CACHE_OFF]
            # A walk saves its knot index and two endpoint values. A random level saves its interval index and value.
            stride = 3 if component.kind == "random_walk" else 2
            # A shared draw needs one cache entry. Independent elements each need their own history.
            for element in range(1 if component.common else stop - first):
                cache0[:, start + stride * element] = -1.0                  # no cached knot / interval
    return (
        keys,
        cache0,
    )


# Lay out the signals, pack the disturbance definitions, and initialize the random state for this batch of devices.
def assembly_compiled_disturbance(
    scenario: Scenario,  # scenario = scenario (mixed units) - experiment disturbance definitions, physical defaults and compression factor - type Scenario
    *,
    dt_s: float,  # dt_s = dt (s) - elapsed physical time per plant tick - type float scalar
    n_rings: int,  # n_rings = rings (1) - number of ring modulators in each physical bank - type int scalar
    n_lines: int,  # n_lines = lines (1) - number of laser lines in each physical bank - type int scalar
    batch: int,  # batch = worlds (1) - number of independently simulated physical banks - type int scalar
    seed: int,  # seed = seed (1) - random seed assigned to the first device in this batch - type int scalar
    aggressor_sites: Sequence[str] | None,  # aggressor_sites = sites (1) - ordered names of local heating sites or None to use the disturbance definition - type Sequence[str] | None
    check_compression: bool,  # check_compression = check (1) - apply the documented slow-input rate test before returning this batch - type bool scalar
) -> (
    ScenarioArrays  # return = arrays (mixed units) - signal layout, waveform data, random state and timing used to run this batch - type ScenarioArrays
):
    # The tick duration converts every scheduled event from seconds to the kernel clock.
    if not (dt_s > 0 and math.isfinite(dt_s)):
        # Zero or nonfinite tick length cannot define the event schedule.
        raise ScenarioError(f"dt_s must be a positive finite number, got {dt_s}")
    # A batch describes at least one device with a ring and a laser line.
    if n_rings < 1 or n_lines < 1 or batch < 1:
        # Empty physical axes prevent the engine from constructing a usable bank.
        raise ScenarioError("n_rings, n_lines and batch must be >= 1")
    pending_sites = scenario.helper_uncalibrated_sites
    # A target trajectory describes what happens at a ring while the thermal input requires heater power.
    if pending_sites:
        # Calibration must convert the target into a heat input before constructing kernel tables.
        raise ScenarioError(f"scenario {scenario.name!r}: aggressor(s) {list(pending_sites)} have a target but no power waveform; "
                            f"run mrm.scenarios.calibrate.assembly_calibrated_scenario with the plant's thermal response "
                            f"first (the power is calibrated so that the victim ring follows the target)")
    # Prefer the engine's column order when supplied. Otherwise use the heater order declared by this scenario.
    sites = tuple(aggressor_sites) if aggressor_sites is not None else scenario.helper_heater_sites
    # Each physical heater name must identify exactly one thermal input column.
    if isinstance(aggressor_sites, str) or len(set(sites)) != len(sites):
        # Duplicate sites would route both disturbances to the first matching heater.
        raise ScenarioError("aggressor_sites needs an ordered sequence of distinct heater site names")
    # Every heat source named by the experiment needs a matching column in the plant.
    missing = set(scenario.helper_heater_sites) - set(sites)
    # Missing sources have no heat path to the victim ring.
    if missing:
        # Identify the missing sites before compiling any waveform or random state.
        raise ScenarioError(f"aggressor site(s) {sorted(missing)} not among the engine's aggressor sites {list(sites)}")
    layout = assembly_signal_layout({"die": 1, "ring": n_rings, "line": n_lines, "aggressor": len(sites)})
    elem_default = packing_signal_defaults(scenario, layout)
    entries = assembly_component_runs(scenario, layout, sites)
    assembly_absolute_defaults(entries, layout, elem_default)
    # World-specific amplitudes or tables need separate rows. Shared waveforms can use one row for the whole batch.
    world_rows = helper_world_rows(entries, batch)
    run_count = len(entries)                        # number of component entries (one per contiguous element run)
    comp_i64 = np.zeros((run_count, NCI), dtype=np.int64)
    comp_f64 = np.zeros((world_rows, run_count, NCF), dtype=np.float64)
    tables: list[np.ndarray] = []           # one array per table, sharing the world row axis
    next_table_column = 0
    cache_columns = 0
    sig_i64 = np.zeros((len(SIGNALS), NSI), dtype=np.int64)
    sig_f64 = np.zeros((len(SIGNALS), NSF), dtype=np.float64)
    # Store the address, width and physical clipping limits of each signal for use on every tick.
    for signal in SIGNALS:
        output_offset, width = layout[signal.name]
        sig_i64[signal.id, SI_OFF] = output_offset
        sig_i64[signal.id, SI_WIDTH] = width
        sig_f64[signal.id, SF_LO] = signal.lo
        sig_f64[signal.id, SF_HI] = signal.hi

    # divide foh_tol among curved components because their errors from a straight line can add.
    curved_counts: dict[str, int] = {}
    # Several overlapping curved waveforms can add their interpolation errors on the same signal.
    for run in entries:
        component = run.component
        # Straight segments have zero curvature between their known edges.
        if helper_curvature_bound(component, 1.0) > 0.0:
            # Count just the curved contributions when dividing this signal's error allowance.
            curved_counts[component.signal] = curved_counts.get(component.signal, 0) + 1
    # reachable value range per output element (for SI_CLIP) - default (0 under an absolute component) + components
    signal_lower = np.nan_to_num(elem_default.copy(), nan=0.0)
    signal_upper = signal_lower.copy()

    # one row of comp_i64 / comp_f64 per entry
    for row, run in enumerate(entries):
        component, first, stop = run.component, run.first, run.stop
        spec = component.helper_signal_spec
        signal_id = spec.id
        # The signal's first component is the current row when no previous row supplied that signal.
        if sig_i64[signal_id, SI_NC] == 0:
            sig_i64[signal_id, SI_C0] = row
        sig_i64[signal_id, SI_NC] += 1
        flag_settings = (
            (FL_SLOW, component.slow), (FL_ABSOLUTE, component.absolute), (FL_COMMON, component.common),
            (FL_HOLD_BEFORE, component.hold_before), (FL_HOLD_AFTER, component.hold_after),
            (FL_PERIODIC, component.periodic), (FL_LINEAR, component.linear),
        )
        # Flags occupy distinct bits, so their sum encodes every enabled property without changing any other flag.
        flags = sum(flag for flag, enabled in flag_settings if enabled)
        comp_i64[row, CI_KIND] = KINDS.index(component.kind)
        comp_i64[row, CI_SIGNAL] = signal_id
        comp_i64[row, CI_E_LO] = first
        comp_i64[row, CI_E_HI] = stop
        comp_i64[row, CI_MAP] = MAPS.index(component.map)
        # The evaluator looks up random samples by distribution, stream key and deterministic component slot.
        comp_i64[row, CI_DIST] = DISTS.index(component.dist)
        comp_i64[row, CI_SLOT] = component.helper_draw_slot
        # tables (times in ticks, values in signal units), appended side by side to tab_f64
        table, point_count, per_element = packing_component_table(run, world_rows, dt_s)
        comp_i64[row, CI_TAB_LEN] = point_count
        # A table with one row per addressed element needs an extra index when the kernel reads a sample.
        if per_element:
            flags |= FL_PER_ELEMENT
        # Analytic waveforms use no sample-table columns.
        if table is not None:
            comp_i64[row, CI_TAB_OFF] = next_table_column
            tables.append(np.ascontiguousarray(table))
            next_table_column += table.shape[1]
        # A walk needs to retain its previous and next knot for interpolation.
        if component.kind == "random_walk":
            comp_i64[row, CI_CACHE_OFF] = cache_columns
            # Reserve three cells for each independent walk: its knot index and two values.
            cache_columns += 3 * (1 if component.common else stop - first)
        # A random-level waveform holds one draw until the next event.
        elif component.kind == "random_levels":
            comp_i64[row, CI_CACHE_OFF] = cache_columns
            # Each independent level needs space for its interval index and the draw for that interval.
            cache_columns += 2 * (1 if component.common else stop - first)
        comp_i64[row, CI_FLAGS] = flags
        # floats (times converted to ticks)
        amplitude = np.broadcast_to(_packing_world_values(component.amp, "amp"), (world_rows,))
        offset = np.broadcast_to(_packing_world_values(component.offset, "offset"), (world_rows,))
        comp_f64[:, row, CF_AMP] = amplitude
        comp_f64[:, row, CF_OFFSET] = offset
        time_columns = [CF_T0, CF_T1, CF_PERIOD, CF_PHASE, CF_BURST_ON, CF_BURST_OFF, CF_BURST_PHASE]
        seconds = [component.t0_s, component.t1_s, component.period_s, component.phase_s, component.burst_on_s, component.burst_off_s, component.burst_phase_s]
        # Convert the seven shared times together so onsets, phases and burst boundaries follow the same rounding rule.
        comp_f64[:, row, time_columns] = packing_profile_ticks(seconds, dt_s)
        comp_f64[:, row, CF_P0:CF_P0 + 5] = packing_profile_parameters(component, dt_s)
        # CF_HSMOOTH limits the error from a straight line.
        # kappa bounds |f''| in signal units per s^2.
        # over h seconds, the error is at most kappa h^2 / 8.
        # use this component's share of foh_tol as tol.
        kappa = helper_curvature_bound(component, float(np.max(np.abs(amplitude))))
        tolerance = spec.foh_tol / max(1, curved_counts.get(component.signal, 1))
        # Rearranging the interpolation bound gives the maximum span in seconds. Divide by dt to obtain plant ticks.
        comp_f64[:, row, CF_HSMOOTH] = math.sqrt(8.0 * tolerance / kappa) / dt_s if kappa > 0 else math.inf
        lower, upper = helper_contribution_range(component, amplitude, offset)
        output_start = layout[component.signal][0]
        signal_lower[output_start + first:output_start + stop] += lower
        # Summing conservative bounds across active components bounds the total signal before clipping.
        signal_upper[output_start + first:output_start + stop] += upper
        # aliasing guard - require at least 4 ticks per fast period.
        # this is a design choice.
        if component.kind in ("sine", "rect_sine", "trapezoid", "wavelength_sweep") and not component.slow and component.period_s < 4 * dt_s:
            warnings.warn(f"{component.label or component.kind} on {component.signal}: period {component.period_s} s is below 4 plant ticks "
                          f"({dt_s} s); it aliases on the tick grid", RuntimeWarning, stacklevel=3)

    # SI_CLIP marks signals whose reachable range passes a finite clip limit.
    for signal in SIGNALS:
        output_offset, width = layout[signal.name]
        # A zero-width or undisturbed signal cannot cross a clipping boundary during the run.
        if width == 0 or sig_i64[signal.id, SI_NC] == 0:
            # Its evaluator can keep the fixed baseline without an extra tick boundary.
            continue
        # A stochastic signal can have an infinite bound, even though each realized draw is finite.
        with np.errstate(invalid="ignore"):
            # Use the largest absolute endpoint as the scale for finite floating-point comparisons.
            span = max(1.0, float(np.nanmax(np.abs(np.concatenate([signal_lower[output_offset:output_offset + width], signal_upper[output_offset:output_offset + width]])))))
        # Infinite bounds receive zero tolerance so a potentially clipped tail still forces per-tick evaluation.
        roundoff = 1e-12 * span if math.isfinite(span) else 0.0
        # A sum that can reach outside its bounds may develop a corner inside an otherwise linear interval.
        if np.any(signal_lower[output_offset:output_offset + width] < signal.lo - roundoff) or np.any(signal_upper[output_offset:output_offset + width] > signal.hi + roundoff):
            sig_i64[signal.id, SI_CLIP] = 1

    # Join each component's table into one array. A purely analytic scenario needs no table columns.
    tab_f64 = np.concatenate(tables, axis=1) if tables else np.zeros((world_rows, 0))
    # counter-RNG keys - one per batch element and component, from the batch seed and the component's stream
    keys, cache0 = packing_scenario_random_state(entries, comp_i64, batch, seed, cache_columns)

    compression_report: dict[str, Any] = {}
    # When requested, verify that compressed external disturbances remain slow on the physical plant clock.
    if check_compression:
        compression_report = validation_compression_rates(scenario)
    return ScenarioArrays(
        sig_i64=sig_i64, sig_f64=sig_f64, elem_default=elem_default, comp_i64=comp_i64,
        comp_f64=np.ascontiguousarray(comp_f64), tab_f64=np.ascontiguousarray(tab_f64), keys=keys, cache0=cache0,
        compression=float(scenario.time_compression), dt_s=dt_s, batch=batch, n_rings=n_rings, n_lines=n_lines,
        aggressor_sites=sites, layout=layout, n_out=elem_default.size, drives=scenario.helper_owned_actuators, offsets=scenario.helper_offset_actuators, reset=scenario.reset,
        fingerprint=scenario.helper_scenario_fingerprint(), component_labels=tuple(run.component.label or run.component.kind for run in entries),
        compression_report=compression_report)
