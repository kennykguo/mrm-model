"""Turn a measured ring disturbance into a heater power waveform for the plant.

Start with assembly_calibrated_scenario. The heater_fit package contains the measured target, the
thermal response, the map from power to temperature and the nonnegative fit for each world.
"""
from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import Any

import numpy as np

from .definition import Scenario
from .signals import ScenarioError
from .heater_fit.fit import solver_aggressor_power
from .heater_fit.matrices import assembly_periodic_response_matrix, assembly_transient_response_matrix
from mrm.params.device_relations.tuning_curve import physics_shift_from_ring_rise, solver_ring_rise_from_shift
from .heater_fit.target import LAMBDA_REF_M, LM_DLAMBDA_DT_M_PER_K
from .heater_fit.response import FosterResponse, assembly_heater_responses, physics_foster_power_trace
from .heater_fit.result import CalibratedWaveform
from .heater_fit.target import AggressorTarget

__all__ = [
    "LM_DLAMBDA_DT_M_PER_K", "LAMBDA_REF_M", "FosterResponse", "assembly_heater_responses", "AggressorTarget",
    "solver_ring_rise_from_shift", "physics_shift_from_ring_rise", "CalibratedWaveform", "assembly_periodic_response_matrix",
    "assembly_transient_response_matrix", "solver_aggressor_power", "assembly_calibrated_scenario", "physics_foster_power_trace",
]

# fit pending aggressors and return the updated scenario plus per-site fit records.
# `responses` maps source sites to a response or per-world response sequence.
# `model` gives sensitivity and starting temperature, shared or keyed by site.
# pass extra options to `solver_aggressor_power`.
# prepend the zero-power initial point for one-shot fits.
# report a fitted base offset but do not apply it to the scenario.
# warn when such an offset is nonzero.
def assembly_calibrated_scenario(
    scenario: Scenario,  # scenario = scenario (mixed units) - disturbance definitions with local heater targets or explicit powers - type Scenario
    responses: Mapping[str, Any],  # responses = paths (K/W) - site name to shared or per-world heat transfer responses - type Mapping[str, Any]
    *,
    model: Mapping[str, Any] | None = None,  # model = tuning (mixed units) - common or site-specific thermo-optic sensitivity and starting temperature - type Mapping[str, Any] | None
    **kw: Any,  # kw = options (field units) - heater fit settings such as knot count, power cap and smoothing weight - type Any
) -> tuple[
    Scenario,  # return[0] = scenario (mixed units) - updated experiment with heater powers in place of target curves - type Scenario
    dict[str, CalibratedWaveform],  # return[1] = fits (mixed units) - per-site power, thermal response assumptions and remaining error - type dict[str, CalibratedWaveform]
]:
    model = dict(model or {})
    per_site = bool(model) and all(isinstance(v, Mapping) for v in model.values())
    out = {}
    calibrated_scenario = scenario
    # Each heater site needs its own path from that source to the chosen victim.
    for aggressor in scenario.aggressors:
        # A heater already described in watts has no unknown power to fit.
        if not aggressor.helper_needs_calibration:
            # Keep its authored drive intact in the calibrated scenario.
            continue
        # Turning a victim temperature into watts requires the heat path from this particular source.
        if aggressor.site not in responses:
            # Without that response the target could imply an arbitrary choice of power.
            raise ScenarioError(f"no thermal response given for aggressor site {aggressor.site!r}")
        # A per-site model must supply the tuning slope for each requested heater and victim.
        if per_site and aggressor.site not in model:
            # Another ring’s optical sensitivity would give the wrong temperature target.
            raise ScenarioError(f"model is given per site but has no entry for aggressor site {aggressor.site!r}")
        # Use the source-specific tuning coefficients when the model describes sites separately.
        site_model = dict(model[aggressor.site]) if per_site else model
        waveform = solver_aggressor_power(responses[aggressor.site], aggressor.target, **site_model, **kw)
        # A fitted temperature offset changes the baseline used for comparison. The heater supplies only the fitted watts.
        if waveform.offset_k is not None and np.any(waveform.offset_k != 0.0):
            warnings.warn(f"aggressor {aggressor.site!r}: fitted offset {np.array2string(waveform.offset_k,
                precision=3)} K is not "
                          f"applied to the scenario; move the base temperature by it if it is meant", RuntimeWarning,
                          stacklevel=2)
        # A periodic power trace wraps its last knot to its first. A single event starts with zero power at time zero.
        if waveform.period_s is not None:
            calibrated_scenario = calibrated_scenario.assembly_heater_waveform(aggressor.site, waveform.t_knots_s,
                waveform.power_w, period_s=waveform.period_s, record=waveform.packing_fit_record())
        else:
            # prepend the zero initial power before the first one-shot knot.
            t_knots = np.concatenate([[0.0], waveform.t_knots_s])
            power_w = np.concatenate([np.zeros((waveform.power_w.shape[0], 1)), waveform.power_w], axis=1)
            calibrated_scenario = calibrated_scenario.assembly_heater_waveform(aggressor.site, t_knots, power_w,
                period_s=None, record=waveform.packing_fit_record())
        out[aggressor.site] = waveform
    return (
        calibrated_scenario,
        out,
    )
