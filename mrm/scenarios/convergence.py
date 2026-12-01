"""Compare the same device and disturbance at real time and at the requested speeds."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .compression import validation_compression_rates
from .definition import Scenario
from .signals import CompressionError, ScenarioError


# These are acceptance limits chosen for this comparison. Event counts must match exactly.
# Detuning is checked ring by ring. The 0.2 pm floor is the default allowed movement per substep.
# A ring locked on its slope can sit 125 pm from the line. A 5% allowance alone would hide a 6.25 pm change.
# The 0.5 pm cap limits that allowance to one tenth of the assumed 5 pm lock budget.
DEFAULT_CONVERGENCE_TOLERANCES: dict[str, tuple[float, ...]] = {
    "max_abs_detuning_pm": (0.2, 0.05, 0.5),
    "wrong_line_events": (0.0, 0.0),
    "fsr_hop_events": (0.0, 0.0),
    "order_changes": (0.0, 0.0),
    "heater_range_used_codes": (16.0, 0.01),
    "integrated_errors": (1.0, 0.10),
}
CONVERGENCE_METRICS = tuple(DEFAULT_CONVERGENCE_TOLERANCES)
CONVERGENCE_PER_RING = ("max_abs_detuning_pm",)


@dataclass(frozen=True)
class ConvergenceCertificate:
    """Tested speeds and measurements for one scenario, device configuration and engine."""
    scenario_fingerprint: str
    plant_fingerprint: str
    factors: tuple[float, ...]
    max_validated_factor: float
    metrics: Mapping[str, Mapping[str, Any]]
    tolerances: Mapping[str, tuple[float, ...]]
    code_fingerprint: str = ""

    # Preserve the tested speeds, their measurements and their identities in convergence.json.
    def packing_certificate_record(
        self: ConvergenceCertificate,  # self = evidence (mixed units) - results for a specific device, scenario, code version and set of speeds - type ConvergenceCertificate
    ) -> (
        dict  # return = evidence (mixed units) - JSON-ready results including the tested speeds and accepted maximum - type dict
    ):
        # Convert tuples and mapping views to the ordinary objects written in the saved JSON report.
        return {
            "scenario_fingerprint": self.scenario_fingerprint,
            "plant_fingerprint": self.plant_fingerprint,
            "code_fingerprint": self.code_fingerprint,
            "factors": list(self.factors),
            "max_validated_factor": self.max_validated_factor,
            "metrics": {str(key): dict(values) for key, values in self.metrics.items()},
            "tolerances": {key: list(limits) for key, limits in self.tolerances.items()},
        }

    # Restore a saved comparison, including the absence of an engine identity in older records.
    @classmethod
    def assembly_recorded_certificate(
        cls: type[ConvergenceCertificate],  # cls = record_type (1) - class used to restore the saved measurements - type type[ConvergenceCertificate]
        record: Mapping,  # record = evidence (mixed units) - fields from the certificate object in convergence.json - type Mapping
    ) -> (
        ConvergenceCertificate  # return = certificate (mixed units) - comparison that can be checked against the requested experiment - type ConvergenceCertificate
    ):
        # Rebuild immutable speed and tolerance sequences and retain an empty engine identity for historical records.
        return cls(
            scenario_fingerprint=record["scenario_fingerprint"],
            plant_fingerprint=record["plant_fingerprint"],
            factors=tuple(float(factor) for factor in record["factors"]),
            max_validated_factor=float(record["max_validated_factor"]),
            metrics=record["metrics"],
            tolerances={key: tuple(limits) for key, limits in record["tolerances"].items()},
            code_fingerprint=str(record.get("code_fingerprint") or ""),
        )


@dataclass(frozen=True)
class ConvergenceReport:
    """Per-speed measurements, discrepancies and any speeds cleared for use."""
    passed: bool
    details: Mapping[float, Mapping[str, Mapping[str, Any]]]
    failures: tuple[str, ...]
    certificate: ConvergenceCertificate | None


# Compare the same physical interval at each speed, including real time and the actual experiment speed.
def assembly_convergence_plan(
    sc: Scenario,  # sc = scenario (mixed units) - disturbance definitions, clock speed and physical cycle length - type Scenario
    factors: Sequence[float] = (1.0, 10.0, 100.0),  # factors = speeds (1) - additional clock speed multipliers to compare with real time - type Sequence[float]
    *,
    cycles: float = 1.0,  # cycles = cycles (1) - number of slow physical periods to observe at each speed - type float scalar
    cycle_s: float | None = None,  # cycle_s = period (s) - duration of one physical cycle or None to take it from the scenario - type float | None
) -> (
    dict[float, tuple[Scenario, float]]  # return = runs (s) - scenario and simulated duration for each speed including real time - type dict[float, tuple[Scenario, float]]
):
    # An explicitly supplied period selects the comparison interval. Otherwise the scenario supplies its own physical cycle.
    cycle_duration_s = cycle_s if cycle_s is not None else sc.slow_cycle_s
    # A disturbance with no declared slow period has no natural reference duration.
    if cycle_duration_s is None:
        # The caller must identify the physical cycle that all runs should cover.
        raise ScenarioError("convergence needs cycle_s when the scenario declares no slow cycle")
    # A comparison needs a positive amount of elapsed physical time.
    if not (math.isfinite(cycles) and cycles > 0 and math.isfinite(cycle_duration_s) and cycle_duration_s > 0):
        # An empty or unbounded interval cannot produce comparable metrics.
        raise ScenarioError("a convergence run needs a positive finite cycle count and period")
    # Include the requested speed itself. A faster and a slower run can both sample a peak that an intermediate run misses.
    speeds = sorted({float(factor) for factor in factors} | {1.0, sc.time_compression})
    cases = {}
    # Keep every physical input fixed when changing the speed of the scenario clock.
    for factor in speeds:
        scenario = sc.assembly_scenario_variant(time_compression=factor)
        validation_compression_rates(scenario)
        # The elapsed simulated time needed to cover a physical cycle falls in inverse proportion to speed.
        cases[factor] = (scenario, cycles * cycle_duration_s / factor)
    return cases


# Compare a scalar metric or the corresponding rings at two speeds with the chosen absolute and relative limits.
def _validation_metric_agreement(
    metric: str,  # metric = quantity (1) - name identifying the measured quantity and its units - type str scalar
    factor: float,  # factor = speed (1) - ratio of physical time to simulated time for the candidate run - type float scalar
    reference: Any,  # reference = baseline (metric units) - real-time reading, a scalar or values with shape (rings,) where rings counts resonators in this world - type Any
    compressed: Any,  # compressed = candidate (metric units) - reading at the requested speed with the same ring selection as the reference - type Any
    limits: tuple[float, ...],  # limits = limits (metric units, 1) - absolute floor, relative fraction and optional absolute cap for this quantity - type tuple[float, ...]
) -> tuple[
    dict,  # return[0] = measurements (metric units) - reference, candidate, allowance and pass flag for one world - type dict
    str,  # return[1] = reason (1) - empty on agreement or a description of the largest violation - type str scalar
]:
    baseline = np.asarray(reference, dtype=float)
    candidate = np.asarray(compressed, dtype=float)
    # Both runs must describe the same physical elements.
    if baseline.shape != candidate.shape:
        # NumPy broadcasting could otherwise compare a missing ring to a repeated value.
        raise ScenarioError(f"factor {factor:g}: {metric} has shape {candidate.shape}, the factor-1 value {baseline.shape}")
    # Each call covers just one world, with at most one axis for rings.
    if baseline.ndim > 1:
        # A second axis would merge independent devices or times into a single ring comparison.
        raise ScenarioError(f"{metric} must be a scalar or a vector of ring measurements for one world")
    # A missing, infinite or empty result supplies no measurement of agreement.
    if not baseline.size or not np.isfinite(baseline).all() or not np.isfinite(candidate).all():
        # Return a failure so other metrics are still checked and reported.
        return (
            {},
            f"factor {factor:g}: {metric} needs a finite reading for every compared element",
        )
    absolute, relative, *cap = limits
    # Use the larger of the absolute floor near zero and a fraction of the real-time reading.
    allowed = np.maximum(absolute, relative * np.abs(baseline))
    # Some quantities also have an absolute ceiling on the permissible difference.
    if cap:
        # This keeps an appreciable static detuning from concealing a large change in lock performance.
        allowed = np.minimum(allowed, cap[0])
    # Subtract the allowance element by element so agreement in another ring cannot mask an excursion.
    excess = np.abs(candidate - baseline) - allowed
    passed = bool(np.all(excess <= 0.0))
    record = {"reference": baseline.tolist(), "compressed": candidate.tolist(), "allowed": allowed.tolist(),
              "pass": float(passed)}
    # Every measured element must lie within its own allowance.
    if passed:
        # Keep the reference and candidate values even for a passing comparison.
        return (
            record,
            "",
        )
    # Select the ring furthest beyond its own limit, rather than the ring with the largest absolute reading.
    worst = int(np.argmax(excess))
    # Scalar metrics describe the whole world and have no ring index to report.
    location = f" ring {worst}" if baseline.ndim else ""
    return (
        record,
        f"factor {factor:g}: {metric}{location} = {candidate.flat[worst]:.6g} vs {baseline.flat[worst]:.6g} (allowed +-{allowed.flat[worst]:.3g})",
    )


# Test every metric against the real-time run. A speed and every smaller tested speed must agree to qualify.
def validation_convergence_results(
    sc: Scenario,  # sc = scenario (mixed units) - disturbance definitions, clock speed and physical cycle length - type Scenario
    results: Mapping[float, Mapping[str, Any]],  # results = readings (metric units) - metrics for one world keyed by speed with 1 as the real-time reference - type Mapping[float, Mapping[str, Any]]
    *,
    tolerances: Mapping[str, tuple[float, ...]] | None = None,  # tolerances = limits (mixed units) - optional overrides of absolute, relative and capped differences by metric - type Mapping[str, tuple[float, ...]] | None
    plant_fingerprint: str = '',  # plant_fingerprint = plant_id (1) - identity of the device, controller, starting conditions and selected worlds - type str scalar
    code_fingerprint: str = '',  # code_fingerprint = engine_id (1) - identity of the simulation code and numerical environment - type str scalar
) -> (
    ConvergenceReport  # return = report (mixed units) - measurements and discrepancies at each speed and the tested speeds that passed - type ConvergenceReport
):
    # An explicitly supplied metric limit replaces that metric's default. The remaining limits still apply.
    limits = {**DEFAULT_CONVERGENCE_TOLERANCES, **(tolerances or {})}
    # Every tolerance has the same order of absolute floor, relative fraction and optional absolute cap.
    for metric, values in limits.items():
        # Each allowed difference must be finite and nonnegative, and its metric must be one of those actually checked.
        if metric not in CONVERGENCE_METRICS or len(values) not in (2, 3) or not all(math.isfinite(v) and v >= 0 for v in values):
            # An unknown metric or invalid tolerance cannot establish agreement.
            raise ScenarioError(f"invalid absolute, relative or capped convergence tolerance for {metric!r}")
    readings = {float(factor): row for factor, row in results.items()}
    # The experiment compares real time with faster positive clock speeds.
    if any(not math.isfinite(factor) or factor < 1.0 for factor in readings):
        # A speed below one or a nonfinite speed falls outside this experiment.
        raise ScenarioError("compression factors must be finite and at least one")
    # Factor one supplies the unaccelerated physical reference.
    if 1.0 not in readings:
        # Comparisons between two accelerated runs cannot establish agreement with real time.
        raise ScenarioError("convergence needs the factor-1 (uncompressed) results")
    reference = readings[1.0]
    # Each required metric must exist in the reference before testing any other speed.
    missing = [metric for metric in CONVERGENCE_METRICS if metric not in reference]
    # A missing reference leaves that physical effect untested for every run.
    if missing:
        # Report all missing reference metrics together so the run can be reproduced with the right recording.
        raise ScenarioError(f"factor-1 results lack the metrics {missing}")
    # A reference by itself supplies no evidence about time compression.
    if len(readings) < 2:
        # At least one other speed must be measured before issuing a comparison report.
        raise ScenarioError("convergence needs a compressed run to compare with real time")
    failures = []
    details = {}
    last_agreeing_speed = 1.0
    # Visit accelerated runs from slowest to fastest so a failed comparison limits which speeds can be certified.
    for factor in sorted(readings.keys() - {1.0}):
        row = {}
        # Use the same metrics for each speed, including lock-independent order changes.
        for metric in CONVERGENCE_METRICS:
            # A missing candidate reading cannot demonstrate agreement for that metric.
            if metric not in readings[factor]:
                failures.append(f"factor {factor:g}: metric {metric} missing")
                # Keep checking the available physical quantities even after finding a missing reading.
                continue
            record, failure = _validation_metric_agreement(metric, factor, reference[metric], readings[factor][metric], limits[metric])
            row[metric] = record
            # Record each disagreement so a reader can identify the limiting metric and ring.
            if failure:
                failures.append(failure)
        details[factor] = row
        # Extend the accepted range only while every comparison so far has passed.
        if not failures:
            last_agreeing_speed = factor
    certificate = None
    # A certificate is useful when at least one tested acceleration passed before the first failure.
    if last_agreeing_speed > 1.0:
        # Preserve all tested speeds and readings so the upper limit and individual results can be inspected separately.
        saved = {str(factor): {metric: np.asarray(value).tolist() for metric, value in row.items()}
                 for factor, row in readings.items()}
        certificate = ConvergenceCertificate(sc.helper_scenario_fingerprint(include_compression=False), plant_fingerprint,
                                             tuple(sorted(readings)), last_agreeing_speed, saved, limits, code_fingerprint)
    return ConvergenceReport(not failures, details, tuple(failures), certificate)


# Check that this device, code and exact sampling speed passed a comparison with real time.
def validation_compression_certificate(
    sc: Scenario,  # sc = scenario (mixed units) - disturbance definitions, clock speed and physical cycle length - type Scenario
    certificate: ConvergenceCertificate | None,  # certificate = evidence (mixed units) - saved comparison or None when no speed has been verified - type ConvergenceCertificate | None
    *,
    plant_fingerprint: str = '',  # plant_fingerprint = plant_id (1) - identity of the device, controller, starting conditions and selected worlds - type str scalar
    code_fingerprint: str | None = None,  # code_fingerprint = engine_id (1) - identity of the simulation code and numerical environment - type str | None
) -> (
    None  # return = None - allow the requested speed or raise an error explaining which evidence is missing - type None
):
    factor = sc.time_compression
    # The uncompressed scenario already uses the same time scale as the reference.
    if factor == 1.0:
        # Running at real time requires no convergence measurement.
        return
    # An accelerated scenario needs measured evidence at its speed.
    if certificate is None:
        # Without a certificate there is no result to connect this speed to real time.
        raise CompressionError(f"scenario {sc.name!r} runs at time_compression {factor:g} without a convergence certificate")
    # Exclude clock speed from the scenario identity while checking that the underlying disturbance is the same.
    if certificate.scenario_fingerprint != sc.helper_scenario_fingerprint(include_compression=False):
        # A different disturbance may have different bandwidth, peaks or event timing.
        raise CompressionError("the convergence certificate belongs to a different scenario")
    # Device, controller, start and random worlds must match the comparison experiment.
    if certificate.plant_fingerprint != plant_fingerprint:
        # A different configuration can respond differently to identical timing.
        raise CompressionError("the convergence certificate belongs to a different plant configuration")
    # When an engine identity is supplied, the evidence must describe precisely those numerical rules.
    if code_fingerprint is not None and certificate.code_fingerprint != code_fingerprint:
        # Early saved comparisons did not identify the code that ran.
        if not certificate.code_fingerprint:
            # Their agreement cannot be attributed to the present implementation.
            raise CompressionError("the convergence certificate records no engine-code fingerprint. Repeat the comparison.")
        # Changing the code or numerical environment invalidates that recorded agreement.
        raise CompressionError("the convergence certificate was made by other engine code or numerics. Repeat the comparison.")
    maximum = certificate.max_validated_factor
    # The stored upper limit must be an observed speed from a comparison with a real-time baseline.
    if not math.isfinite(maximum) or maximum not in certificate.factors or 1.0 not in certificate.factors:
        # Missing or nonfinite bounds cannot certify an accelerated run.
        raise CompressionError("the convergence certificate needs the real-time reference and a finite tested maximum")
    # The accepted range stops before the first tested failure.
    if factor > maximum:
        # Running beyond this limit uses an acceleration not supported by the recorded comparisons.
        raise CompressionError(f"time_compression {factor:g} exceeds the validated factor {maximum:g}")
    # A speed between two tested values can miss a waveform edge that both of its neighbors sampled.
    if factor not in certificate.factors:
        # Require direct evidence for this exact experiment speed.
        raise CompressionError(f"time_compression {factor:g} was not tested at this clock. "
                               "Omit experiment.convergence_certificate to compare this factor with real time.")
