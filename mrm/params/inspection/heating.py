"""Estimate feedback from optical heating and the thermal margin to the next resonance."""
from __future__ import annotations

import numpy as np
from mrm.params import relations
from .evidence import Derived
import math
from mrm.units import C0
from .evidence import BISTABILITY_FACTOR


# Estimate isolated-ring heating at resonance and the ambient temperature that exhausts lock margin.
def assembly_heating_diagnostics(
    view: Derived,  # view = view (display units) - nominal device with writable diagnostics, input paths and warnings - type Derived
) -> (
    None  # return = None - record peak-power heating estimates and the order-hop margin separately for each ring - type None
):
    params = view.params
    diagnostics, inputs = view.diagnostics, view.inputs
    optics_params, thermal_params, values = params.optics, params.thermal, params.values
    warnings = view.warnings
    # is optical heating strong enough to permit bistability?
    # compare the peak heat-induced resonance shift with 0.770 times the linewidth.
    # a ratio above one permits multiple equilibria for some detunings.
    # it does not identify the branch occupied by a time-dependent simulation.
    # The cold vacuum wavelength gives the resonance angular frequency, omega in radians per second.
    omega = 2 * math.pi * C0 / optics_params.lambda_res_cold_m[0]
    # energy decay rates in 1/s — intrinsic loss, through coupling, and drop coupling
    k_i, k_t, k_d = (omega / optics_params.q_intrinsic[0], omega / optics_params.q_through[0],
                     omega / optics_params.q_drop[0])
    total_decay_rate = k_i + k_t + k_d
    layout, laser = params.layout, params.laser
    bus_position = np.argsort(layout.bus_order)          # bus position of each ring
    line_power_w = laser.power_w[0][layout.ring_to_line]
    # Input transmission accounts for the chip coupling. Each preceding ring spacing adds another length of lossy bus.
    ring_input_w = line_power_w * laser.input_transmission[0, 0] * np.exp(-laser.bus_loss_per_m[0, 0]
                                                              * layout.ring_spacing_on_bus_m * bus_position)
    # On resonance the stored energy per input watt is 4*k_t/total_decay_rate². Intrinsic decay releases it and heat_fraction turns it into local heat.
    abs_fraction = optics_params.heat_fraction[0] * 4.0 * k_t * k_i / (total_decay_rate * total_decay_rate)   # heat per input power, on resonance (-)
    peak_absorbed_w = abs_fraction * ring_input_w
    selfheat_gain_m_per_w = thermal_params.self_heating_gain_m_per_w[0]
    fwhm_m = optics_params.lambda_res_cold_m[0] / optics_params.q_loaded[0]
    diagnostics["p_in_ring_dbm"] = 10.0 * np.log10(ring_input_w / 1e-3)
    diagnostics["p_abs_peak_mw"] = peak_absorbed_w * 1e3
    # Convert metres per watt to picometres of resonance shift per milliwatt of optical heat.
    diagnostics["self_heating_gain_pm_per_mw"] = selfheat_gain_m_per_w * 1e12 * 1e-3
    diagnostics["bistability_ratio"] = selfheat_gain_m_per_w * peak_absorbed_w / (BISTABILITY_FACTOR * fwhm_m)
    tuning_inputs = ["derived.thermal.s_lock_m_per_k", relations.P_Z]
    selfheat_inputs = [*tuning_inputs, "ring.thermal.z_ratio_opt_heater"]
    absorption_inputs = [relations.P_QL, relations.P_QI, relations.P_QT, relations.P_QD, relations.P_ETA,
                "laser.power_per_line_dbm", "optical_path.chip_input_loss_db", "optical_path.bus_loss_db_per_mm"]
    inputs["self_heating_gain_pm_per_mw"] = selfheat_inputs
    # The peak depends on both the ring decay channels and how much laser power reaches the ring.
    inputs["p_abs_peak_mw"] = absorption_inputs
    inputs["p_in_ring_dbm"] = absorption_inputs[-3:]
    inputs["bistability_ratio"] = selfheat_inputs + absorption_inputs
    # This threshold concerns optical feedback and applies only when heating by absorbed light is active.
    if np.any(diagnostics["bistability_ratio"] > 1.0) and params.flags.self_heating:
        warnings.append(f"bistability_ratio up to {diagnostics['bistability_ratio'].max():.2f}. The isolated-resonance estimate "
                        "permits multiple steady temperatures at some detunings. Read the temperature trace to see which state was reached.")

    # how much temperature margin remains before the heater-reachable order changes?
    # integrate resonance sensitivity to estimate the ambient threshold at peak absorption and reference bias.
    # BND-2 uses this order-hop margin.
    beta = thermal_params.dlambda_dt_beta_per_k[0, 0]
    t_ref = optics_params.t_ref_k[0, 0]
    diagnostics["t_ring_lock_c"] = thermal_params.t_ring_lock_k[0] - 273.15
    inputs["t_ring_lock_c"] = [relations.P_TLOCK]
    shift = values["derived.optics.lock_offset_m"][0] - selfheat_gain_m_per_w * peak_absorbed_w      # the heater-reachable order (R2)
    t_hop = np.full(params.n_rings, np.nan)
    # One ring can exhaust the measured tuning range while its neighbors still have finite order-hop margins.
    for ring in range(params.n_rings):
        # Solve the integrated tuning curve from this ring's reference temperature.
        try:
            t_hop[ring] = relations.solver_temperature_for_shift(t_ref, shift[ring], thermal_params.dlambda_dt_t0_k[0, 0],
                                                               thermal_params.dlambda_dt_s0_m_per_k[0, ring], beta)
        except ValueError:
            # Keep its missing result as NaN and name the affected ring without discarding its neighbors' results.
            warnings.append(f"ring {ring}: the required order-hop shift is outside the measured positive-slope tuning branch")
    # Order-hop temperatures are stored in kelvin during the solve and displayed in degrees Celsius.
    diagnostics["t_amb_order_hop_c"] = t_hop - 273.15
    inputs["t_amb_order_hop_c"] = [relations.P_OFFSET, relations.P_OFFSET_T] + selfheat_inputs + absorption_inputs
    # Convert linewidth to picometres and absorbed watts to the local resonance shift per incident milliwatt.
    diagnostics["fwhm_pm"] = fwhm_m * 1e12
    inputs["fwhm_pm"] = [relations.P_QL, "derived.optics.lambda_res_cold_m"]
    diagnostics["selfheat_pm_per_mw_in"] = selfheat_gain_m_per_w * abs_fraction * 1e9
    inputs["selfheat_pm_per_mw_in"] = selfheat_inputs + absorption_inputs[:5]
