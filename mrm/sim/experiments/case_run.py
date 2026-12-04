"""Run the selected device worlds and measure lock against their steady operating point."""
from __future__ import annotations

import time
import warnings
from collections.abc import Callable
import numpy as np

from mrm.plant.bank.truth import Truth
from mrm.core.timing import validation_duration_ticks
from mrm.scenarios.registry import assembly_scenario_from_config
from mrm.sim.scoring.records import RecordSpec
from .case_inputs import assembly_case_inputs, assembly_case_controller, helper_case_controller_ticks, assembly_start_options
from .cases import Case, CaseResult
from .configuration import Experiment
from .recording import assembly_standard_records
from .reference import assembly_operating_reference, helper_monitor_window_ticks, packing_monitor_deviations


# the final Truth as a dict of arrays (for trace.h5).
def packing_final_truth(
    t: Truth,  # t = state (mixed units) - physical quantities at the final tick for each world and hardware element - type Truth
) -> (
    dict  # return = fields (mixed units) - named arrays for the final state grouped by world, ring, optical line or temperature observer - type dict
):
    out = {k: np.asarray(v) for k, v in (t.fields or {}).items()}
    # Line powers, wavelengths and thermal observers have different physical axes from the ring signals.
    for k in ("p_chip_w", "p_out_w", "lam_m", "t_obs"):
        v = getattr(t, k, None)
        # Include each additional quantity when the plant supplied it in the final snapshot.
        if v is not None:
            out[k] = np.asarray(v)
    out["tick"] = np.asarray(t.tick)
    return out


# Run the disturbance on one batch and retain the scores, selected trace, final state and inputs needed to reproduce it.
def assembly_case_result(
    exp: Experiment,  # exp = experiment (mixed units) - validated device file with the selected protocol and population settings - type Experiment
    case: Case,  # case = case (mixed units) - one planned batch with its controller, physical overrides and world choices - type Case
    log: Callable[[str], None] | None = None,  # log = progress (1) - optional recipient of the case label, simulated duration and elapsed wall time - type Callable[[str], None] | None
) -> (
    CaseResult  # return = outcome (mixed units) - scored measurements, recorded channels, final state and setup provenance for one case - type CaseResult
):
    from mrm.sim import runner
    started = time.perf_counter()
    cfg, entry, overrides, alternatives = assembly_case_inputs(exp, case)
    # A comparison or the viewer can supply a specific waveform. Other cases use the resolved device scenario.
    scenario = case.scenario if case.scenario is not None else assembly_scenario_from_config(cfg)
    tick_s = float(cfg.helper_device_value("sim.dt_plant_s"))
    ticks = validation_duration_ticks(case.duration_s, tick_s, "experiment.duration_s")
    # A normal single run has a standard trace. An explicit list chooses its own signals and window widths.
    records = assembly_standard_records(ticks, helper_case_controller_ticks(cfg)) if case.record_default else list(case.record or [])
    # The steady reference and main run must use the same devices, random seeds, starting state and numerical settings.
    shared = {"batch": case.batch, "seeds": case.seeds if case.seeds is not None else exp.helper_experiment_seeds,
              "uncertainty": case.uncertainty, "variation": case.variation, "n_threads": exp.helper_thread_count,
              "histogram": bool(exp.helper_extension_option("histogram")), "oracle": bool(exp.helper_extension_option("oracle")),
              **assembly_start_options(case.start)}
    reference = None
    scoring = None
    score_from_s = float(exp.helper_extension_option("score_from_s") or 0.0)
    # Collect warnings from both trajectories with the case that produced them.
    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter("always")
        # A controller may lock at a deliberate wavelength offset. Measure its static operating point first when requested.
        if case.self_reference is not None:
            reference = assembly_operating_reference(cfg, entry, scenario, case.self_reference, shared)
            scoring = {"lock_reference": "target", "lock_target_pm": reference["d_ref_pm"]}
            first = validation_duration_ticks(score_from_s, tick_s, "score_from_s")
            width = helper_monitor_window_ticks(ticks, first)
            extrema = [RecordSpec("i_monitor_a", width, reducer) for reducer in ("min", "max")]
            have = {record.packing_record_key for record in records}
            # Add missing extrema channels so the reader can inspect the monitor trace alongside the independent score.
            records.extend(record for record in extrema if record.packing_record_key not in have)
        # Sampled devices use streaming scores, including monitor deviations. Only the nominal bank keeps traces.
        if exp.source.get("formats") and case.group == "mc":
            records = []
        replay = None
        # Only the nominal trajectory needs spatial maps. Sampled banks retain their realized inputs and scores.
        if exp.record_replay and case.label in ("main", "nominal") and case.group != "convergence":
            from webviz.recording import prepare_replay
            replay, factory, channels = prepare_replay(exp, case, cfg, scenario, ticks, tick_s)
            shared["plant_factory"] = factory
            records = list({r.packing_record_key: r for r in channels}.values())
        result = runner.physics_run_scenario(cfg, assembly_case_controller(entry), scenario, duration_s=case.duration_s,
                            score_from_s=score_from_s, record=records or None, metrics=scoring, **shared)
    # Preserve the first occurrence of each warning to keep repeated device messages readable.
    if replay is not None:
        replay["plant"] = result.plant
    device_notices = [f"UserWarning: {message}" for message in cfg.warnings]
    runtime_notices = [f"{notice.category.__name__}: {notice.message}" for notice in notices]
    # The device may already have been loaded before either trajectory issued a warning.
    messages = list(dict.fromkeys(device_notices + runtime_notices))
    metrics = dict(result.metrics)
    warm = result.manifest_inputs.get("warm_start") or {}
    # Warm-start feasibility, power limitation and order changes describe different aspects of the initial state.
    for key in ("no_code", "supply_limited", "order_hopped"):
        # Only publish a warm-start diagnostic when the initialization procedure measured it.
        if warm.get(key) is not None:
            metrics[f"warm_start_{key}"] = np.asarray(warm[key], bool)
    # Report current changes relative to the same ring's separately measured steady operating current.
    if reference is not None:
        metrics.update(packing_monitor_deviations(result.plant.metrics_state, reference["i_monitor_ref_a"]))
    # Wall time includes the reference measurement as well as the disturbance run.
    wall_s = time.perf_counter() - started
    # Keep resolved device identity and overrides with the trace for reproduction.
    manifest = dict(result.manifest_inputs, start=case.start, controller_entry=entry, overrides=overrides,
                    alts=alternatives, case_config_hash=cfg.helper_device_fingerprint())
    # Python callers and the CLI can supply their own progress writer.
    if exp.source.get("formats"):
        from webviz.recording import bank_inputs
        manifest["bank_inputs"] = bank_inputs(result.plant)
    if log is not None:
        # Show the device count and distinguish simulated seconds from elapsed run time.
        log(f"  {case.label}: B = {case.batch}, {case.duration_s:g} s simulated, {wall_s:.1f} s wall")
    return CaseResult(label=case.label, metrics=metrics, trace=result.trace, truth_final=packing_final_truth(result.truth_final),
                      manifest_inputs=manifest, wall_s=wall_s, warnings=messages, reference=reference,
                      group=case.group, meta=dict(case.meta), replay=replay)
