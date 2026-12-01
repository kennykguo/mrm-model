# Translate a requested disturbance at a victim ring into applied heat at the source.
from __future__ import annotations

import numpy as np
from mrm.params.realize import PlantParams
from mrm.scenarios.generators import Scenario


# convert pending aggressor targets into power waveforms for this realized plant.
# an aggressor target specifies a victim ring's temperature or resonance change, not source watts.
# use the aggressor-to-ring Foster response and the local thermo-optic law
# s(T) = s0*(1 + beta*(T-T0)) to calibrate its waveform.
# ring_t0='lock' starts at pp.thermal.t_ring_lock_k for controller studies.
# 'base' starts at the package base temperature.
# return (calibrated scenario, per-site calibration records).
# see archive/docs/handoff/scenarios.md, section 8.
def assembly_plant_heater_inputs(
    sc: Scenario,  # sc = scenario (mixed units) - time-dependent laser, temperature, traffic and fault inputs - type Scenario
    pp: PlantParams,  # pp = parameters (mixed units) - realized hardware and physical coefficients per world - type PlantParams
    *,
    ring_t0: str = "lock",  # ring_t0 = reference (1) - locked or base thermal reference for aggressor calibration - type str scalar
) -> tuple[
    Scenario,  # return[0] = scenario (mixed units) - scenario with calibrated heat-source waveforms - type Scenario
    dict,  # return[1] = calibration (mixed units) - calibration records keyed by site - type dict
]:
    # an already calibrated scenario carries its power waveform and needs no new site fit.
    if not sc.helper_uncalibrated_sites:
        return (
            sc,
            {},
        )
    from mrm.scenarios import assembly_calibrated_scenario, assembly_heater_responses
    thermal_system = pp.thermal.system
    thermo_optic_models, thermal_responses = {}, {}
    # each aggressor targets a particular ring and therefore needs that ring’s thermal response.
    for aggressor in sc.aggressors:
        # keep the existing waveform for sources specified directly in watts.
        if not aggressor.helper_needs_calibration:
            continue
        tuning_model = {
            "s0_m_per_k": np.asarray(pp.thermal.dlambda_dt_s0_m_per_k)[:, aggressor.victim_ring],
            "beta_per_k": np.asarray(pp.thermal.dlambda_dt_beta_per_k)[:, 0],
            "t_ref_k": np.asarray(pp.thermal.dlambda_dt_t0_k)[:, 0],
        }
        # the locked reference uses the warm ring’s tuning slope to convert temperature to wavelength.
        if ring_t0 == "lock":
            tuning_model["ring_t0_k"] = np.asarray(pp.thermal.t_ring_lock_k)[:, aggressor.victim_ring]
        thermo_optic_models[aggressor.site] = tuning_model
        thermal_responses[aggressor.site] = assembly_heater_responses(thermal_system, victim_ring=aggressor.victim_ring,
            site=aggressor.site)
    calibrated_scenario, calibrations = assembly_calibrated_scenario(sc, thermal_responses, model=thermo_optic_models)
    # retain the calibration records so the applied heating can be reproduced.
    return (
        calibrated_scenario,
        {site: fit.packing_fit_record() for site, fit in calibrations.items()},
    )
