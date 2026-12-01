"""Run a real-time reference and compare the requested acceleration for every simulated device."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np

from mrm.scenarios.convergence import (
    CONVERGENCE_METRICS, CONVERGENCE_PER_RING, DEFAULT_CONVERGENCE_TOLERANCES, ConvergenceCertificate,
    assembly_convergence_plan, validation_compression_certificate, validation_convergence_results,
)
from mrm.scenarios.definition import Scenario
from mrm.scenarios.signals import CompressionError
from mrm.sim import manifest
from mrm.scenarios.registry import assembly_scenario_from_config
from .case_inputs import assembly_case_inputs
from .case_run import assembly_case_result
from .cases import Case, CaseResult
from .certificates import io_read_compression_certificate, helper_plant_fingerprint
from .configuration import Experiment


# Build the same comparison cases for the cost estimate and the actual run.
def assembly_convergence_cases(
    exp: Experiment,  # exp = experiment (mixed units) - device, clock interval, requested comparisons and world settings - type Experiment
    main: Case,  # main = case (mixed units) - controller, seeds, starting state and devices used by the main experiment - type Case
    scenario: Scenario,  # scenario = scenario (mixed units) - physical disturbance, slow cycle and requested time compression - type Scenario
) -> (
    list[Case]  # return = cases (mixed units) - ordered runs sharing the main devices and start with one physical cycle per speed - type list[Case]
):
    comparisons = assembly_convergence_plan(scenario, exp.helper_extension_option("compression_factors"))
    cfg, _, _, _ = assembly_case_inputs(exp, main)
    tick_s = float(cfg.helper_device_value("sim.dt_plant_s"))
    cases = []
    # The physical cycle is shared but its simulated duration and sampled clock grid vary with speed.
    for factor, (waveform, duration_s) in comparisons.items():
        # Place the end of the cycle on the nearest plant tick, as in the saved experiment.
        ticks = round(duration_s / tick_s)
        # Rounding a compressed cycle to zero ticks would leave no observed plant state.
        if ticks < 1:
            # Such an empty interval cannot provide evidence that the acceleration works.
            raise CompressionError(f"at {factor:g}x, a {duration_s:g} s comparison covers less than one plant sample")
        # Keep the main case's controller, seeds and start, and collect comparison metrics without saving full traces.
        # Keep nearby fractional speeds distinguishable in the saved case paths, and preserve the integer labels used in older runs.
        speed_label = str(factor).removesuffix(".0")
        cases.append(replace(main, label=f"convergence_c{speed_label}", scenario=waveform, duration_s=ticks * tick_s,
                             record=None, record_default=False, group="convergence", meta={"factor": factor}))
    return cases


# Compare each world separately so that agreement in another ring or world cannot hide a failed measurement.
def _validation_world_speeds(
    scenario: Scenario,  # scenario = scenario (mixed units) - physical disturbance, slow cycle and requested time compression - type Scenario
    readings: dict,  # readings = readings (metric units) - per-speed results with a world axis and an additional ring axis for detuning - type dict
    batch: int,  # batch = count (worlds) - number of complete devices simulated in each comparison - type int scalar
    plant_id: str,  # plant_id = plant_id (1) - hash of device, controller, start, seeds and world configuration - type str scalar
    engine_id: str,  # engine_id = engine_id (1) - hash of the simulation code and numerical environment - type str scalar
) -> tuple[
    list[dict],  # return[0] = reports (metric units) - per-world differences and largest validated factor - type list[dict]
    float,  # return[1] = speed (1) - largest tested factor accepted in every world - type float scalar
]:
    reports = []
    maximum = max(readings)
    # The same world index denotes the same sampled device and noise seeds at each speed.
    for world in range(batch):
        # Select that device's vector of ring detunings and its scalar world measurements.
        measured = {factor: {metric: values[world] for metric, values in row.items()} for factor, row in readings.items()}
        report = validation_convergence_results(scenario, measured, plant_fingerprint=plant_id, code_fingerprint=engine_id)
        # With no certified acceleration, only real time remains available for this world.
        accepted = report.certificate.max_validated_factor if report.certificate else 1.0
        reports.append({"world": world, "passed": report.passed, "failures": list(report.failures),
                        "details": {str(key): value for key, value in report.details.items()}, "max_validated_factor": accepted})
        # The largest permitted speed for the batch is the smallest one accepted by its member devices.
        maximum = min(maximum, accepted)
    return (
        reports,
        maximum,
    )


# Run one physical cycle at each speed with the exact plant, controller and seeds of the requested case.
def _validation_run_speeds(
    exp: Experiment,  # exp = experiment (mixed units) - device, clock interval, requested comparisons and world settings - type Experiment
    main: Case,  # main = case (mixed units) - controller, seeds, starting state and devices used by the main experiment - type Case
    scenario: Scenario,  # scenario = scenario (mixed units) - physical disturbance, slow cycle and requested time compression - type Scenario
    log: Callable[[str], Any],  # log = progress (1) - callback that displays or saves one progress message - type Callable[[str], Any]
    plant_id: str,  # plant_id = plant_id (1) - hash of device, controller, start, seeds and world configuration - type str scalar
    engine_id: str,  # engine_id = engine_id (1) - hash of the simulation code and numerical environment - type str scalar
) -> tuple[
    ConvergenceCertificate | None,  # return[0] = evidence (mixed units) - accepted speeds or None when every accelerated speed failed - type ConvergenceCertificate | None
    dict,  # return[1] = report (metric units) - measurements and agreement by speed and world - type dict
    list[CaseResult],  # return[2] = runs (mixed units) - executed reference and accelerated cases in clock-speed order - type list[CaseResult]
]:
    results = []
    readings = {}
    # Each comparison uses the same physical cycle at one of the speeds to be assessed.
    for case in assembly_convergence_cases(exp, main, scenario):
        result = assembly_case_result(exp, case, log)
        results.append(result)
        row = {}
        # Store the six measurements required for comparing this case to real time.
        for metric in CONVERGENCE_METRICS:
            # Preserve per-ring peaks so a different ring cannot hide the excursion. Other metrics are defined per world.
            source = result.metrics if metric in CONVERGENCE_PER_RING else result.metrics["world"]
            row[metric] = np.asarray(source[metric], dtype=float)
        readings[case.meta["factor"]] = row
    # A world failing one metric can limit the speed accepted for the entire batch.
    reports, maximum = _validation_world_speeds(scenario, readings, main.batch, plant_id, engine_id)
    scenario_id = scenario.helper_scenario_fingerprint(include_compression=False)
    speeds = sorted(readings)
    cert = None
    # A run may fail at its fastest speed yet still produce a certificate for a slower tested speed.
    if maximum > 1.0:
        # Retain the measurements from failed speeds too so a reader can inspect what set the limit.
        saved = {str(factor): {metric: values.tolist() for metric, values in row.items()} for factor, row in readings.items()}
        cert = ConvergenceCertificate(scenario_id, plant_id, tuple(speeds), maximum, saved,
                                      dict(DEFAULT_CONVERGENCE_TOLERANCES), engine_id)
    # Absence of a certificate leaves the numerical evidence available in the report.
    report = {
        "factors": speeds, "plant_fingerprint": plant_id, "code_fingerprint": engine_id, "scenario_fingerprint": scenario_id,
        "passed": all(world["passed"] for world in reports), "max_validated_factor": maximum,
        "worlds": reports, "certificate": cert.packing_certificate_record() if cert else None, "cycle_s": scenario.slow_cycle_s,
        "note": ("One slow cycle per speed. Compare every world with real time. Detuning is checked ring by ring. "
                 "Event counts must match. Compare the heater range and total integrated errors over each simulated cycle. "
                 "The certificate records the tested speeds, their measurements and the allowed differences."),
    }
    return (
        cert,
        report,
        results,
    )


# Release the main case when the exact requested speed has passed for the same plant, worlds and engine.
def validation_compressed_case(
    exp: Experiment,  # exp = experiment (mixed units) - device, clock interval, requested comparisons and world settings - type Experiment
    main: Case,  # main = case (mixed units) - controller, seeds, starting state and devices used by the main experiment - type Case
    log: Callable[[str], Any],  # log = progress (1) - callback that displays or saves one progress message - type Callable[[str], Any]
) -> tuple[
    bool,  # return[0] = allowed (1) - whether the evidence covers this case - type bool scalar
    list[CaseResult],  # return[1] = comparisons (mixed units) - cases actually executed to measure convergence - type list[CaseResult]
    dict,  # return[2] = report (metric units) - records for the experiment result or an empty mapping at real time - type dict
    list[str],  # return[3] = messages (1) - reason for the accepted speed or the refusal - type list[str]
]:
    # A planned case may carry its own disturbance. Otherwise resolve the YAML with this case's overrides.
    cfg, entry, _, _ = assembly_case_inputs(exp, main)
    # Convergence cases carry a specific waveform. Other cases inherit the resolved device scenario.
    scenario = main.scenario if main.scenario is not None else assembly_scenario_from_config(cfg)
    # Real time supplies its own physical reference.
    if scenario.time_compression == 1.0:
        # No auxiliary runs or comparison reports are needed at ordinary speed.
        return (
            True,
            [],
            {},
            [],
        )
    # Include device, software, start, scoring settings and worlds when deciding whether saved evidence can be reused.
    worlds = {"batch": main.batch, "uncertainty": main.uncertainty, "variation": main.variation,
              "seeds": dict(main.seeds if main.seeds is not None else exp.helper_experiment_seeds),
              "score_from_s": float(exp.helper_extension_option("score_from_s") or 0.0)}
    # Controller choice can be supplied on the case itself, independently of the controller section on the device.
    worlds["controller"] = None if entry is None else {"name": entry["name"], "params": entry.get("params", {})}
    worlds["self_reference"] = main.self_reference
    worlds["oracle"] = exp.helper_extension_option("oracle")
    plant_id = helper_plant_fingerprint(cfg, main.start, worlds)
    engine_id = manifest.io_engine_fingerprint()
    path = exp.helper_extension_option("convergence_certificate")
    # Reused certificates need no new comparison cases. A fresh comparison records every executed case here.
    results = []
    # An explicitly supplied certificate is an instruction to reuse measured evidence for this setup.
    if path:
        saved = exp.source.get("certificate")
        # During a replay, read the evidence captured with the run. A fresh experiment loads the named file.
        cert = ConvergenceCertificate.assembly_recorded_certificate(saved) if saved else io_read_compression_certificate(path)
        report = {"certificate": cert.packing_certificate_record(), "from": str(path)}
    else:
        # Without saved evidence, run the real-time and accelerated comparisons on the main case's own devices.
        log(f"Comparing time compression {scenario.time_compression:g} with real time over a {scenario.slow_cycle_s} s cycle")
        cert, report, results = _validation_run_speeds(exp, main, scenario, log, plant_id, engine_id)
    extra = {"convergence": report}
    # Check the exact speed and all identities before allowing the main case to run.
    try:
        validation_compression_certificate(scenario, cert, plant_fingerprint=plant_id, code_fingerprint=engine_id)
    except CompressionError as error:
        # Preserve completed comparisons and the reason for refusal in the experiment result.
        return (
            False,
            results,
            extra,
            [f"REFUSED: {error}"],
        )
    # The main case can now run at its requested speed.
    return (
        True,
        results,
        extra,
        [f"time compression {scenario.time_compression:g} passed the comparison with real time"],
    )
