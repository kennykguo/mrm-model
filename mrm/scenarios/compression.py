# Check whether speeding up a slow disturbance preserves the measured result.
from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from mrm.units import C0

from .components import Component, _packing_world_values
from .definition import COMPRESSION_RATE_FRACTION, Scenario
from .signals import CompressionError, ScenarioError

# time compression - the rate rule and the convergence experiment

# bound the absolute contribution rate on the component's own axis, in signal units per s.
# jumps, such as steps and random levels, count as 0 because this rule compares ramp rates.
# the random-walk estimate is |drift| + 4 sigma / sqrt(knot_s).
def component_max_rate(c: Component) -> float:
    amp = float(np.max(np.abs(_packing_world_values(c.amp, "amp"))))
    p = c.params
    if c.kind == "pwl":
        table_times_s = np.asarray(c.table_t, dtype=np.float64)
        table_values = np.asarray(c.table_v, dtype=np.float64)
        time_steps_s = np.diff(table_times_s)
        value_steps = np.abs(np.diff(table_values, axis=-1))
        positive_steps = time_steps_s > 0
        return (amp * float(np.max(value_steps[..., positive_steps] / time_steps_s[positive_steps]))
                if np.any(positive_steps) else 0.0)
    if c.kind == "wavelength_sweep":
        rise, _, fall, start, change = p
        shortest = min(start, start + change)
        # The magnitude of df/dt is c times the wavelength speed divided by wavelength squared.
        return amp * C0 * abs(change) / (min(rise, fall) * shortest ** 2)
    if c.kind == "trapezoid":
        edge_rates_per_s = [1.0 / x for x in (p[0], p[2]) if x > 0]
        return amp * max(edge_rates_per_s) if edge_rates_per_s else 0.0
    if c.kind == "rect_sine":
        return amp * math.pi / c.period_s
    if c.kind == "sine":
        return amp * 2.0 * math.pi / c.period_s
    if c.kind == "smooth_step":
        return amp * math.pi / (2.0 * p[0])
    if c.kind == "random_walk":
        return amp * (abs(p[2]) + 4.0 * p[1] / math.sqrt(p[0]))
    if c.kind == "sampled" and c.linear:
        table_values = np.asarray(c.table_v, dtype=np.float64)
        if table_values.shape[-1] < 2:
            return 0.0
        sampled_steps = np.abs(np.diff(table_values, axis=-1))
        if c.periodic:
            sampled_steps = np.concatenate([sampled_steps, np.abs(table_values[..., :1] - table_values[..., -1:])],
                                           axis=-1)
        return amp * float(np.max(sampled_steps)) / p[0]
    return 0.0


# check compressed ramp rates at load time and return a report.
# raise CompressionError on a violation.
# each slow component must stay at or below fraction times Scenario.fast_rate_ref_k_per_s after time compression.
# the default fraction is 1 %.
# the default reference is the slide-10 peak of 2127 K/s.
# this keeps compressed drifts slow relative to the transients that the control loop must track.
# rate_to_k_per_s converts signal rates to K/s equivalents.
# laser frequency uses Lightmatter's 15 GHz/degC.
# a compressed ramp without an equivalent, such as dB, produces a warning.
# the report includes time_compression, limit_k_per_s and a components mapping.
# checked entries give rate_k_per_s, limit_k_per_s and max_compression.
# unchecked entries give rate_per_s, unit and checked = False.
def check_time_compression(sc: Scenario, *, fraction: float = COMPRESSION_RATE_FRACTION) -> dict:
    factor = float(sc.time_compression)
    limit = fraction * float(sc.fast_rate_ref_k_per_s)
    rep: dict[str, Any] = {"time_compression": factor, "limit_k_per_s": limit, "components": {}}
    errors = []
    for comp in sc.helper_all_disturbances:
        if not comp.slow:
            continue
        rate = component_max_rate(comp)
        to_k_per_s = comp.helper_signal_spec.rate_to_k_per_s
        name = comp.label or comp.kind
        if to_k_per_s is None:
            rep["components"][name] = {"rate_per_s": rate * factor, "unit": comp.helper_signal_spec.unit, "checked": False}
            if factor > 1.0 and rate > 0.0:
                warnings.warn(f"{name} on {comp.signal} is time-compressed but its unit ({comp.helper_signal_spec.unit}) has no "
                              f"K/s equivalent; the time-compression rate rule cannot check it", RuntimeWarning,
                              stacklevel=3)
            continue
        rate_k_per_s = rate * to_k_per_s
        max_factor = limit / rate_k_per_s if rate_k_per_s > 0 else math.inf
        rep["components"][name] = {"rate_k_per_s": rate_k_per_s * factor, "limit_k_per_s": limit,
                                   "max_compression": max_factor, "checked": True}
        if rate_k_per_s * factor > limit * (1 + 1e-12):
            errors.append(f"{name} on {comp.signal}: {rate_k_per_s:.4g} K/s-equivalent x compression {factor:g} = "
                          f"{rate_k_per_s * factor:.4g} K/s exceeds {fraction:.0%} of the fast-transient rate "
                          f"{sc.fast_rate_ref_k_per_s:.4g} K/s (largest allowed compression {max_factor:.4g})")
    if errors:
        raise CompressionError("time_compression rule (compressed ramps must stay slow): " + "; ".join(errors))
    return rep


# Metrics that the convergence experiment compares between each compressed run and the uncompressed run - max
# detuning, wrong-line and FSR-hop events, heater range used and integrated errors.
# A compressed result may be reported only after this experiment passes.
# FSR hops are counted twice - ``fsr_hop_events`` counts re-locks on
# another resonance order (it needs a lock, so a side-of-fringe lock judged about its line counts 0 at every factor), and ``order_changes`` counts the lock-independent changes of the order nearest the declared line (mrm.sim.metrics).
CONVERGENCE_METRICS = ("max_abs_detuning_pm", "wrong_line_events", "fsr_hop_events", "order_changes",
                       "heater_range_used_codes", "integrated_errors")
# Metrics the experiment layer passes per ring ((N,) per world, compared ring by ring), not as the world value.
CONVERGENCE_PER_RING = ("max_abs_detuning_pm",)
# Agreement rule per metric against the uncompressed run - (absolute tolerance, relative tolerance[, cap]). A metric
# passes when |x_c - x_1| <= min(cap, max(abs, rel * |x_1|)), element by element for per-ring values. Event counts
# must match exactly. These tolerances are design choices (assumed), not physics -
# - 0.2 pm is the default sim.max_detuning_step_pm (the largest resonance move in one multi-tick substep).
# - The cap of 0.5 pm is a tenth of the textbook's 5 pm lock budget (unverified - docs/research/ 04_thermal_and_control.md, section 4 'Algorithm catalogue').
# The cap is needed because |d| about the line is dominated by the lock's static offset - a side-of-fringe lock sits ~125 pm from its line, so 5 % of it alone
# would allow +-6.3 pm, more than the lock budget.
# - 16 codes is 2**-12 of a 16-bit DAC.
DEFAULT_CONVERGENCE_TOLERANCES: dict[str, tuple[float, ...]] = {
    "max_abs_detuning_pm": (0.2, 0.05, 0.5),
    "wrong_line_events": (0.0, 0.0),
    "fsr_hop_events": (0.0, 0.0),
    "order_changes": (0.0, 0.0),
    "heater_range_used_codes": (16.0, 0.01),
    "integrated_errors": (1.0, 0.10),
}


# record agreement between compressed and uncompressed runs of one scenario and plant.
# scenario_fingerprint excludes time_compression.
# plant_fingerprint is the caller's configuration hash.
# code_fingerprint identifies the engine code and numerics through mrm.sim.manifest.code_fingerprint.
# an empty string means the caller supplied no identity.
# max_validated_factor is the largest factor that passed when every smaller tested factor also passed.
@dataclass(frozen=True)
class ConvergenceCertificate:
    scenario_fingerprint: str
    plant_fingerprint: str
    factors: tuple[float, ...]
    max_validated_factor: float
    metrics: Mapping[str, Mapping[str, float]]
    tolerances: Mapping[str, tuple[float, ...]]
    code_fingerprint: str = ""

    def to_dict(self) -> dict:
        return {"scenario_fingerprint": self.scenario_fingerprint, "plant_fingerprint": self.plant_fingerprint,
                "code_fingerprint": self.code_fingerprint,
                "factors": list(self.factors), "max_validated_factor": self.max_validated_factor,
                "metrics": {str(k): dict(v) for k, v in self.metrics.items()},
                "tolerances": {k: list(v) for k, v in self.tolerances.items()}}

    @classmethod
    def from_dict(cls, d: Mapping) -> "ConvergenceCertificate":
        return cls(scenario_fingerprint=d["scenario_fingerprint"], plant_fingerprint=d["plant_fingerprint"],
                   factors=tuple(float(x) for x in d["factors"]), max_validated_factor=float(d["max_validated_factor"]),
                   metrics=d["metrics"], tolerances={k: tuple(v) for k, v in d["tolerances"].items()},
                   code_fingerprint=str(d.get("code_fingerprint") or ""))


# hold the pass result, per-factor metric details, failures and optional convergence certificate.
@dataclass(frozen=True)
class ConvergenceReport:
    passed: bool
    details: Mapping[float, Mapping[str, Mapping[str, float]]]
    failures: tuple[str, ...]
    certificate: ConvergenceCertificate | None


# return {factor: (scenario, simulated duration in s)} for the convergence experiment.
# each run covers cycles * cycle_s on the real slow axis.
# cycle_s defaults to Scenario.slow_cycle_s.
# compression factor f makes the simulated duration cycles * cycle_s / f.
# always include factor 1.
# use the same plant and seeds for every run.
# collect CONVERGENCE_METRICS and pass them to assess_convergence before reporting compressed results.
def convergence_plan(sc: Scenario, factors: Sequence[float] = (1.0, 10.0, 100.0), *, cycles: float = 1.0,
                     cycle_s: float | None = None) -> dict[float, tuple[Scenario, float]]:
    cycle_duration_s = cycle_s if cycle_s is not None else sc.slow_cycle_s
    if cycle_duration_s is None:
        raise ScenarioError("convergence_plan needs cycle_s (the scenario declares no slow_cycle_s)")
    compression_factors = sorted({float(factor) for factor in factors} | {1.0})
    out = {}
    for factor in compression_factors:
        scenario = sc.assembly_scenario_variant(time_compression=factor)
        check_time_compression(scenario)
        out[factor] = (scenario, cycles * cycle_duration_s / factor)
    return out


# compare each compressed run with factor 1, using DEFAULT_CONVERGENCE_TOLERANCES.
# results maps each factor to metric values.
# a value is a scalar or a per-ring vector.
# compare vectors element by element.
# every CONVERGENCE_METRICS entry must agree.
# return a ConvergenceReport whose certificate covers factors up to the largest passing factor with no earlier tested failure.
def assess_convergence(sc: Scenario, results: Mapping[float, Mapping[str, Any]], *,
                       tolerances: Mapping[str, tuple[float, ...]] | None = None,
                       plant_fingerprint: str = "", code_fingerprint: str = "") -> ConvergenceReport:
    tol = dict(DEFAULT_CONVERGENCE_TOLERANCES)
    tol.update(tolerances or {})
    res = {float(k): v for k, v in results.items()}
    if 1.0 not in res:
        raise ScenarioError("assess_convergence needs the factor-1 (uncompressed) results")
    ref = res[1.0]
    missing = [m for m in CONVERGENCE_METRICS if m not in ref]
    if missing:
        raise ScenarioError(f"factor-1 results lack the metrics {missing} (all of CONVERGENCE_METRICS are needed)")
    details: dict[float, dict[str, dict[str, float]]] = {}
    failures: list[str] = []
    passed_upto = 1.0
    ok_chain = True
    for f in sorted(res):
        if f == 1.0:
            continue
        d = {}
        ok = True
        for m in CONVERGENCE_METRICS:
            if m not in res[f]:
                failures.append(f"factor {f:g}: metric {m} missing")
                ok = False
                continue
            a, r, *cap = tol[m]
            x1 = np.asarray(ref[m], float)
            xc = np.asarray(res[f][m], float)
            if x1.shape != xc.shape:
                raise ScenarioError(f"factor {f:g}: {m} has shape {xc.shape}, the factor-1 value {x1.shape}")
            allowed = np.maximum(a, r * np.abs(x1))
            if cap:
                allowed = np.minimum(allowed, cap[0])
            excess = np.abs(xc - x1) - allowed
            good = bool(np.all(excess <= 0.0))
            if x1.ndim == 0:
                d[m] = {"reference": float(x1), "compressed": float(xc), "allowed": float(allowed),
                        "pass": float(good)}
            else:
                d[m] = {"reference": x1.tolist(), "compressed": xc.tolist(), "allowed": allowed.tolist(),
                        "pass": float(good)}
            if not good:
                ok = False
                if x1.ndim == 0:
                    failures.append(f"factor {f:g}: {m} = {float(xc):.6g} vs {float(x1):.6g} "
                                    f"(allowed +-{float(allowed):.3g})")
                else:
                    i = int(np.argmax(np.where(np.isnan(excess), np.inf, excess)))
                    failures.append(f"factor {f:g}: {m} ring {i} = {xc.flat[i]:.6g} vs {x1.flat[i]:.6g} "
                                    f"(allowed +-{allowed.flat[i]:.3g})")
        details[f] = d
        if ok and ok_chain:
            passed_upto = f
        else:
            ok_chain = False
    passed = not failures
    cert = None
    if passed_upto > 1.0:
        cert = ConvergenceCertificate(scenario_fingerprint=sc.helper_scenario_fingerprint(include_compression=False),
                                      plant_fingerprint=plant_fingerprint, factors=tuple(sorted(res)),
                                      max_validated_factor=passed_upto,
                                      metrics={str(k): {m: (np.asarray(x).tolist() if np.ndim(x) else x)
                                                        for m, x in v.items()} for k, v in res.items()},
                                      tolerances=tol, code_fingerprint=code_fingerprint)
    return ConvergenceReport(passed=passed, details=details, failures=tuple(failures), certificate=cert)


# require a certificate that covers this scenario's compression and plant.
# uncompressed runs need no certificate.
# otherwise raise CompressionError for missing or mismatched evidence.
# when code_fingerprint is supplied, the certificate must name the same code and numerics.
# mrm.sim.experiment always supplies it, so a certificate with no code fingerprint is refused.
def require_compression_validated(sc: Scenario, certificate: ConvergenceCertificate | None, *,
                                  plant_fingerprint: str = "", code_fingerprint: str | None = None) -> None:
    factor = float(sc.time_compression)
    if factor == 1.0:
        return
    if certificate is None:
        raise CompressionError(f"scenario {sc.name!r} runs at time_compression {factor:g} without a convergence "
                               f"certificate; run convergence_plan / assess_convergence first")
    if certificate.scenario_fingerprint != sc.helper_scenario_fingerprint(include_compression=False):
        raise CompressionError("the convergence certificate belongs to a different scenario")
    if certificate.plant_fingerprint != plant_fingerprint:
        raise CompressionError("the convergence certificate belongs to a different plant configuration")
    if code_fingerprint is not None and certificate.code_fingerprint != code_fingerprint:
        if not certificate.code_fingerprint:
            raise CompressionError("the convergence certificate records no engine-code fingerprint (written before "
                                   "2026-10-16), so it cannot show that the code that runs now converges; run the "
                                   "convergence experiment again")
        raise CompressionError(f"the convergence certificate was made by other engine code or numerics (code "
                               f"fingerprint {certificate.code_fingerprint[:12]}, now {code_fingerprint[:12]}: "
                               f"mrm.sim.manifest.code_fingerprint); run the convergence experiment again")
    if factor > certificate.max_validated_factor * (1 + 1e-12):
        raise CompressionError(f"time_compression {factor:g} exceeds the validated factor "
                               f"{certificate.max_validated_factor:g}")
