"""Read a local heater, monitor or thermal gain in the units used by the parameter table."""
from __future__ import annotations

import numpy as np
from mrm.params import relations
from .evidence import Derived
from mrm.params.realization.properties import PlantParams


# Express monitor and heater sensitivity in the same codes and display units as an experiment.
def assembly_hardware_diagnostics(
    view: Derived,  # view = view (display units) - nominal device with writable diagnostics, input paths and warnings - type Derived
) -> (
    None  # return = None - record local code-to-power and temperature sensitivities with the physical inputs they use - type None
):
    params = view.params
    diagnostics, inputs = view.diagnostics, view.inputs
    optics_params, thermal_params, values = params.optics, params.thermal, params.values
    tuning_inputs = ["derived.thermal.s_lock_m_per_k", relations.P_Z]
    fsr = optics_params.fsr_hz[0]
    # which combined gains can measurements determine?
    # report ADC codes per optical power, resonance shift per heater code, linewidth, temperature sensitivity, and input-power sensitivity.
    monitor = params.monitor
    # the full-scale current reads code 2^bits - 1, so one LSB is full scale / (2^bits - 1), as in the plant (mrm.plant.sensing.MonitorHw.assembly_monitor_hardware)
    codes_per_a = ((1 << monitor.adc_bits) - 1) / monitor.adc_full_scale_a[0, 0]
    # Convert optical power to current and then to ADC codes. One microwatt supplies one millionth of the current per watt.
    diagnostics["monitor_codes_per_uw_at_drop"] = monitor.responsivity_a_per_w[0] * monitor.gain_scale[0, 0] * codes_per_a * 1e-6
    inputs["monitor_codes_per_uw_at_drop"] = ["ring.monitor.responsivity_a_per_w", "ring.monitor.gain_scale",
                                              "ring.monitor.adc_bits", "ring.monitor.adc_full_scale_ua"]
    heater = params.heater
    # Up to five distinct codes cover the usable positive drive range, where voltage and current drive have a changing slope.
    code_grid = np.unique(np.linspace(max(heater.code_min, 1), heater.code_max, 5).round().astype(np.int64))
    # use the local tuning slope at lock.
    # the fsr_integral efficiency averages sensitivity over a full FSR sweep, so it can differ when beta is nonzero.
    # Through temperature, metres per kelvin times kelvins per heater watt gives metres per watt.
    tuning_m_per_w = thermal_params.s_lock_m_per_k[0] * thermal_params.z_heater_ring_k_per_w[0]
    diagnostics["heater_code_grid"] = code_grid
    # Through heater power, watts per DAC count times metres per watt gives a local wavelength shift per count.
    power_slope = physics_heater_power_slope(params, code_grid.astype(float))
    diagnostics["heater_pm_per_code"] = power_slope * tuning_m_per_w[None, :] * 1e12
    inputs["heater_pm_per_code"] = [*tuning_inputs, "ring.heater.r_cold_ohm", "ring.heater.dac_bits",
                                    "ring.heater.full_scale_v", "ring.heater.full_scale_a", "ring.heater.full_scale_w"]
    diagnostics["disturbance_pm_per_k"] = thermal_params.s_lock_m_per_k[0] * 1e12
    inputs["disturbance_pm_per_k"] = [relations.P_S0, relations.P_BETA, relations.P_TLOCK]
    # convenient anchors in display units
    diagnostics["heater_efficiency_nm_per_mw"] = thermal_params.heater_efficiency_m_per_w[0] * 1e9 * 1e-3
    diagnostics["z_heater_ring_k_per_mw"] = thermal_params.z_heater_ring_k_per_w[0] * 1e-3
    diagnostics["fsr_thz"] = fsr / 1e12
    diagnostics["fsr_nm"] = values["derived.optics.fsr_m"][0] * 1e9
    diagnostics["radius_um"] = optics_params.radius_m[0] * 1e6
    # A displayed value retains the parameter path from which its unit conversion was made.
    for kname, path in (("heater_efficiency_nm_per_mw", relations.P_EFF), ("z_heater_ring_k_per_mw", relations.P_Z),
                        ("fsr_thz", "derived.optics.fsr_hz"), ("fsr_nm", "derived.optics.fsr_m"),
                        ("radius_um", relations.P_RADIUS)):
        inputs[kname] = [path]
    # The DC rescaling exists only when the assembled thermal path supplies that diagnostic.
    if "rom_dc_scale" in params.diagnostics:
        diagnostics["rom_dc_scale"] = np.asarray(params.diagnostics["rom_dc_scale"])
        inputs["rom_dc_scale"] = [relations.P_Z, "ring.thermal.rom_file"]


# return ideal heater power sensitivity in W/code, shaped `(codes, N)`.
# use the nominal driver law and cold resistance without temperature dependence.
# the ideal DAC fraction is code divided by its maximum code.
# voltage and current drive give quadratic power.
# direct power drive is linear.
def physics_heater_power_slope(
    params: PlantParams,  # params = device (SI units) - nominal heater hardware and per-ring cold resistance - type PlantParams
    codes: np.ndarray,  # codes = code (DAC counts) - register settings at which to take the power derivative, shape (settings,) where settings counts the requested drive codes - type np.ndarray
) -> (
    np.ndarray  # return = gain (W/code) - derivative of ideal heater power, shape (settings, rings) where settings counts drive codes and rings counts resonators - type np.ndarray
):
    heater = params.heater
    # The largest unsigned code is 2^bits - 1. It maps to the driver's stated full scale.
    maximum_code = float((1 << heater.dac_bits) - 1)
    resistance_ohm = heater.r_cold_ohm[0]                     # (N,)
    mode = int(heater.driver_mode[0, 0])
    code_column = codes[:, None]
    if mode == 0:     # voltage drive — P = (V_fs c/(2^bits - 1))^2/R
        # Differentiating P = (V_fs*code/code_max)²/R gives 2*V_fs²*code/(code_max²*R) watts per code.
        return 2.0 * heater.full_scale_v[0, 0] ** 2 * code_column / (maximum_code * maximum_code * resistance_ohm[None, :])
    if mode == 1:     # current drive — P = (I_fs c/(2^bits - 1))^2 R
        # Differentiating P = (I_fs*code/code_max)²*R gives 2*I_fs²*code*R/code_max² watts per code.
        return 2.0 * heater.full_scale_a[0, 0] ** 2 * code_column * resistance_ohm[None,
            :] / (maximum_code * maximum_code)
    if mode == 2:     # power drive — P = P_fs c/(2^bits - 1)
        # With direct power drive, dP/dcode = P_fs/code_max is constant for every register setting and ring.
        return np.full((codes.size, resistance_ohm.size), heater.full_scale_w[0, 0] / maximum_code)
    raise ValueError(f"unknown heater drive law {mode}")
