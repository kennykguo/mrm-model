"""Measure the steady operating point and compare the main run with each ring's own reference."""
from __future__ import annotations

import math
import numpy as np

from mrm.sim.experiments.options import validation_reference_times
from mrm.core.timing import validation_duration_ticks
from mrm.params.config import Config
from mrm.scenarios import library
from mrm.scenarios.definition import Scenario
from mrm.sim.scoring.fields import AF_MONITOR_MAX_A, AF_MONITOR_MIN_A, AI_TICKS
from mrm.sim.scoring.records import RecordSpec
from mrm.sim.scoring.settings import MetricsState
from .case_inputs import assembly_case_controller, helper_case_controller_ticks
from .settings import ExperimentError


# the static scenario with the main scenario's signal defaults (ambient, bias, transition density).
def assembly_reference_scenario(
    sc: Scenario,  # sc = disturbance (mixed units) - combined waveform, physical defaults and requested reset - type Scenario
) -> (
    Scenario  # return = reference (mixed units) - static device inputs and initial reset used to measure the operating point - type Scenario
):
    # An absolute base-temperature waveform replaces the default used by a static reference.
    if any(c.signal == "thermal.t_base_k" and getattr(c, "absolute", False) for c in sc.helper_all_disturbances):
        # Dropping it would measure a different operating temperature and misidentify the lock target.
        raise ExperimentError(f"experiment.self_reference: scenario {sc.name!r} drives the base temperature with "
                              f"a component (its operating point at t = 0 is not a static one); use "
                              f"metrics.lock_reference oracle or line")
    return library.assembly_static().assembly_scenario_variant(defaults=dict(sc.defaults), reset=sc.reset)


# choose a monitor-envelope window length in plant ticks.
# scoring starts at sf_ticks and the run ends at n_ticks.
# a window must start at the scoring boundary to avoid mixing unscored startup into its extremes.
# a window must end at the run boundary to include the last ticks.
# the greatest common divisor of the two boundaries satisfies both with the fewest windows.
# use that divisor if it gives at most max_windows windows.
# Otherwise choose the smallest divisor of sf_ticks at or above the minimum window length.
# this can leave an incomplete final window unrecorded.
# The trace contains only complete windows. Independent scoring counters include every scored endpoint.
def helper_monitor_window_ticks(
    n_ticks: int,  # n_ticks = duration (ticks) - plant intervals from reset to the end of the main experiment - type int scalar
    sf_ticks: int,  # sf_ticks = boundary (ticks) - number of plant intervals before the requested scoring interval begins - type int scalar
    max_windows: int = 10000,  # max_windows = limit (windows) - maximum number of completed monitor trace windows per world and ring - type int scalar
) -> (
    int  # return = width (ticks) - number of consecutive plant intervals represented by a monitor envelope trace sample - type int scalar
):
    total_ticks, score_start_tick = int(n_ticks), int(sf_ticks)
    # Ceiling division gives the shortest integer width compatible with the trace's storage limit.
    min_window_ticks = max(1, -(-total_ticks // max_windows))
    # A shared divisor aligns both boundaries. Starting at zero requires only alignment with the run end.
    aligned_window_ticks = math.gcd(total_ticks, score_start_tick) if score_start_tick > 0 else total_ticks
    # Prefer exact tiling when the number of stored windows is affordable.
    if aligned_window_ticks >= min_window_ticks:
        # The greatest divisor gives the fewest windows while preserving both boundaries.
        return aligned_window_ticks
    # The end can leave a partial plotting window when the scoring start and run duration share too few factors.
    if score_start_tick >= min_window_ticks:
        # Try the largest affordable window count first. Its divisor gives the smallest width aligned with the scoring start.
        count = next(parts for parts in range(score_start_tick // min_window_ticks, 0, -1) if score_start_tick % parts == 0)
        # Convert the selected number of windows before scoring into their common width in ticks.
        return score_start_tick // count
    return min_window_ticks


# Run a separate static experiment on the same devices and compute the median of the window means.
def assembly_operating_reference(
    cfg: Config,  # cfg = device (mixed units) - resolved settings for this particular set of overrides and physical inputs - type Config
    entry: dict | None,  # entry = controller (mixed units) - selected controller name, parameters, start override and case bindings - type dict | None
    scenario: Scenario,  # scenario = disturbance (mixed units) - waveform and reset that the resolved configuration will apply - type Scenario
    options: dict,  # options = settings (s) - duration of the reference run and trailing interval in which its operating point is measured - type dict
    run_options: dict,  # run_options = settings (mixed units) - main case world seeds, device draws, initial state and simulator options - type dict
) -> (
    dict  # return = reference (mixed units) - median ring detuning in picometers and monitor current in amperes, with the sampling interval and count - type dict
):
    from mrm.sim import runner
    duration_s, window_s = validation_reference_times(options)
    tick_s = float(cfg.helper_device_value("sim.dt_plant_s"))
    total_ticks = validation_duration_ticks(duration_s, tick_s, "experiment.self_reference.duration_s", allow_zero=False)
    period = helper_case_controller_ticks(cfg)
    # Aim for ten mean samples in the trailing interval, each covering whole controller periods.
    width = period * max(1, round(window_s / (10 * period * tick_s)))
    detuning = RecordSpec("detuning_m", width, "mean")
    current = RecordSpec("i_monitor_a", width, "mean")
    reference = runner.physics_run_scenario(cfg, assembly_case_controller(entry), assembly_reference_scenario(scenario),
                           duration_s=duration_s, record=[detuning, current], **run_options)
    detuning_m = reference.trace[detuning.packing_record_key]["value"]
    current_a = reference.trace[current.packing_record_key]["value"]
    # A window must start inside the trailing interval measured from the actual final tick, including any unrecorded tail.
    start_ticks = np.arange(len(detuning_m), dtype=np.int64) * width
    time_before_end_s = (total_ticks - start_ticks) * tick_s
    within = time_before_end_s <= np.nextafter(window_s, np.inf)
    # The requested reference may be shorter than a single complete sample window.
    if not np.any(within):
        # Without a full window there is no measured lock target to apply to the main run.
        raise ExperimentError(f"experiment.self_reference: no complete {width}-tick window inside the last "
                              f"window_s = {window_s} s of the {duration_s} s pre-run")
    # Take the median across time separately for each device and ring. Convert its detuning from meters to picometers.
    return {"d_ref_pm": np.median(detuning_m[within], axis=0) * 1e12,
            "i_monitor_ref_a": np.median(current_a[within], axis=0), "duration_s": duration_s,
            "window_s": window_s, "wall_s": reference.wall_s, "n_windows": int(np.count_nonzero(within))}


# Compare every scored tick with the operating current of its own ring and world.
def packing_monitor_deviations(
    state: MetricsState,  # state = scores (mixed units) - per-world and per-ring accumulators reset at the actual scoring boundary - type MetricsState
    reference_a: np.ndarray,  # reference_a = reference (A) - operating monitor current of the same devices, shape (worlds, rings) - type np.ndarray
) -> (
    dict  # return = deviations (mixed units) - per-world, per-ring current changes in percent and largest absolute deviation in microamperes - type dict
):
    measured = state.ai[:, :, AI_TICKS] > 0
    # An explicit zero-duration run can return its initial state, with no scored monitor reading.
    low_a = np.where(measured, state.af[:, :, AF_MONITOR_MIN_A], np.nan)
    high_a = np.where(measured, state.af[:, :, AF_MONITOR_MAX_A], np.nan)
    # A minimum above the maximum means the opposite initial sentinels survived the scored run.
    if np.any(low_a > high_a):
        # A world with elapsed ticks should have an endpoint. Refuse to score using unfilled accumulator rows.
        raise ExperimentError("No scored monitor reading was accumulated. If the model code changed, clear the "
                              "compiled cache with .venv/bin/python tools/clear_numba_cache.py and rerun.")
    # A zero reference can make the percentage undefined even when the absolute current change is known.
    with np.errstate(divide="ignore", invalid="ignore"):
        # Percent measures the signed change from steady current. The largest absolute change is converted from amperes to microamperes.
        return {"monitor_error_pct_min": (low_a - reference_a) / reference_a * 100.0,
                "monitor_error_pct_max": (high_a - reference_a) / reference_a * 100.0,
                "monitor_dev_ua_max": np.maximum(np.abs(high_a - reference_a), np.abs(low_a - reference_a)) * 1e6}
