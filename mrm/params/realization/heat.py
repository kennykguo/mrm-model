# Choose thermal inputs and check self-heating on the realized bank.
from __future__ import annotations

import math
from dataclasses import fields
from typing import Any

import numpy as np

from mrm.params import relations
from mrm.params.config import Config
from mrm.plant.heat.system import ThermalSystem
from mrm.params.realization.properties import (
    LaserParams,
    OpticsParams,
    RealizeError,
    ThermalInputs,
    ThermalParams,
)
from mrm.units import C0

# cross-ring optical heating uses the previous substep's absorption.
# bound the gain introduced by this numerical lag.
# this dimensionless limit is 0.05.
SELFHEAT_LAG_GAIN_MAX = 0.05


# max |dP_abs/d lambda| of a Lorentzian P_max/(1+(d/HWHM)^2) is P_max * 3*sqrt(3)/8 / HWHM (at d = HWHM/sqrt(3)).
_LORENTZ_MAX_SLOPE = 3.0 * math.sqrt(3.0) / 8.0


# ring.thermal.* interim keys passed to InterimRom in SI, and those passed in um (the InterimRom unit)
_INTERIM_FIELDS_SI = ("tau_fast_s", "share_fast_frac", "tau_slow_s", "tail_tau_s", "tail_share_frac",
                      "selfheat_tau_s", "selfheat_share_frac", "heater_self_ratio", "heater_node_tau_s",
                      "xt_nearest_frac", "xt_floor_frac", "xt_next_frac", "xt_tau_ref_s", "xt_tau_min_s",
                      "xt_tau_far_s", "site_floor_frac", "site_max_frac")


_INTERIM_FIELDS_UM = ("xt_dist_ref_um", "xt_far_um", "site_ref_um")


# Build the measured thermal response for the bank or for the optical paths used in the lag check.
# the interim model uses config time constants and the derived heater gain.
# convert distance fields back to um where its API requires them.
# A world may use its own calibrated reference distance and coupling cap.
def _assembly_device_heat_paths(
    thermal_module: Any,  # thermal_module = assembly (1) - installed thermal module or a compatible instrumented assembly - type Any
    cfg: Config,  # cfg = device (declared units) - preset defining device positions and heat-response settings - type Config
    thermal_inputs: ThermalInputs,  # thermal_inputs = anchors (SI units) - measured gains, times, scales and geometry retained with the run - type ThermalInputs
    vals: dict,  # vals = fields (SI units) - solved quantities indexed by parameter path - type dict
    N: int,  # N = rings (1) - ring count in each simulated bank - type int scalar
    optical_paths_only: bool = False,  # optical_paths_only = selection (1) - include just waveguide absorption and ring temperature for a setup-only check - type bool scalar
) -> (
    ThermalSystem  # return = response (SI units) - packed heat paths with each world’s time constants and gains - type ThermalSystem
):
    B = thermal_inputs.z_heater_ring_k_per_w.shape[0]
    scale_fields = {f.name for f in fields(thermal_module.ThermalScales)}
    # Only scales defined by the thermal assembly have a physical meaning in the response.
    unknown = set(thermal_inputs.scales) - scale_fields
    # An unrecognized uncertainty entry would otherwise appear to change the device while having no effect.
    if unknown:
        raise RealizeError(f"uncertainty.thermal.{sorted(unknown)} are not ThermalScales fields {sorted(scale_fields)}")
    scales = {k: np.asarray(v, float) for k, v in thermal_inputs.scales.items()}
    scales["scaling_hypothesis"] = list(thermal_inputs.scaling_hypothesis)
    # The calibrated heater and optical gains set the DC response before applying the uncertainty factors.
    model_options = {"z_heater_ring_k_per_w": np.asarray(thermal_inputs.z_heater_ring_k_per_w),
          "z_ratio_opt_heater": np.asarray(vals["ring.thermal.z_ratio_opt_heater"], float).reshape(-1)}
    # Every populated timing or gain field replaces its measured-response default for all rings on that die.
    for field_name in _INTERIM_FIELDS_SI:
        path = f"ring.thermal.{field_name}"
        # An omitted field keeps the physical default defined by the measured-response model.
        if path in vals:
            model_options[field_name] = np.broadcast_to(np.asarray(vals[path], float), (B, 1))[:, 0].copy()
    # Thermal geometry and the optical gap law use micrometres at their interface.
    for field_name in _INTERIM_FIELDS_UM:
        path = f"ring.thermal.{field_name}"
        # Resolved fields carry SI metres separately for each world.
        if path in vals:
            # These distances are per die. Convert the whole batch from metres to the geometry law's micrometres.
            model_options[field_name] = np.asarray(vals[path], float).reshape(B) / 1e-6
        # A layout distance supplied directly in the preset is already in micrometres.
        elif cfg.helper_device_value(path) is not None:
            model_options[field_name] = float(cfg.helper_device_value(path))
    # These offsets are two-dimensional positions shared by the simulated layout.
    for field_name in ("pd_offset_um", "temp_sensor_offset_um", "driver_offset_um"):
        offset = cfg.helper_device_value(f"ring.thermal.{field_name}")
        # The thermal module supplies its nominal position when a component has no explicit offset.
        if offset is not None:
            model_options[field_name] = tuple(float(x) for x in offset)
    model_options["xt_tau_law"] = str(cfg.helper_device_value("ring.thermal.xt_tau_law"))
    model_options["crosstalk_dynamics"] = str(cfg.helper_device_value("ring.thermal.crosstalk_dynamics"))
    # each ring's r_ref (R3, (B, N) in um) - the crosstalk tau law takes heat-source-to-victim distances, the centre distance less the ring radii (mrm.plant.thermal.physics_crosstalk_time_constant_s)
    model_options["ring_radius_um"] = np.broadcast_to(np.asarray(vals[relations.P_RADIUS], float), (B, N)) / 1e-6
    rom = thermal_module.InterimRom(**model_options)
    # Only optical absorption feeding ring temperature contributes to the one-tick cross-ring feedback.
    options = {"sources": ("waveguide_absorption",), "observers": ("ring_mode_weighted",)} if optical_paths_only else {}
    return thermal_module.assembly_thermal_system(
        rom, thermal_inputs.sites_um, N, thermal_module.ThermalScales(**scales),
        temp_sensors=thermal_inputs.temp_sensors, ring_pitch_um=thermal_inputs.ring_pitch_um, **options,
    )


# Estimate the largest one-tick optical feedback between rings using the measured heat paths and an isolated-line slope.
def _validation_cross_ring_lag_gain(
    optics: OpticsParams,  # optics = optics (SI units) - resonance wavelengths, coupling losses and linewidth in each ring - type OpticsParams
    thermal: ThermalParams,  # thermal = heat (SI units) - resonant wavelength response per kelvin near the operating point - type ThermalParams
    laser: LaserParams,  # laser = laser (SI units) - strongest nominal line power and input transmission for each world - type LaserParams
    dt: float,  # dt = step (s) - time for which the neighboring absorbed power is held - type float scalar
    system: ThermalSystem,  # system = paths (SI units) - heat gains, lag times and endpoint indices for the device - type ThermalSystem
    thermal_module: Any,  # thermal_module = assembly (1) - installed thermal module or a compatible instrumented assembly - type Any
) -> (
    float  # return = gain (1) - largest estimated temperature feedback from delaying optical heat by one tick - type float scalar
):
    # With a single ring there is no neighboring absorbed power to lag.
    if optics.n_g.shape[1] < 2:
        return 0.0
    # Angular resonance frequency is two pi times the speed of light divided by the cold resonance wavelength.
    omega_rad_per_s = 2.0 * math.pi * C0 / optics.lambda_res_cold_m
    # Angular frequency divided by each quality factor gives its independent energy loss rate per second.
    intrinsic_rate = omega_rad_per_s / optics.q_intrinsic
    through_rate = omega_rad_per_s / optics.q_through
    drop_rate = omega_rad_per_s / optics.q_drop
    # Intrinsic loss and escape through the two couplers contribute additively to the linewidth.
    total_rate = intrinsic_rate + through_rate + drop_rate
    # The brightest line after the chip input sets the single-resonance illumination assumed by this estimate.
    input_power_w = np.max(laser.power_w, axis=1, keepdims=True) * laser.input_transmission
    # At line center the absorbed fraction is four times the input-coupling and intrinsic rates over the squared total rate, times the fraction that becomes heat.
    peak_absorbed_w = optics.heat_fraction * 4.0 * through_rate * intrinsic_rate / (total_rate * total_rate) * input_power_w
    # Loaded Q is resonance wavelength divided by full linewidth. Half that width sets the Lorentzian detuning scale.
    half_linewidth_m = optics.lambda_res_cold_m / (2.0 * optics.q_loaded)
    # The largest absolute Lorentzian slope is three square roots of three over eight times the peak divided by half-width.
    slope_w_per_m = peak_absorbed_w * _LORENTZ_MAX_SLOPE / half_linewidth_m
    # Watts per metre times absolute metres per kelvin gives the magnitude of the absorbed-power response to temperature.
    slope_w_per_k = slope_w_per_m * np.abs(thermal.s_lock_m_per_k)
    from mrm.plant.thermal import physics_cross_optical_lag_gain

    # Use the thermal assembly’s response when it supplies one, including when instrumentation wraps the production model.
    calculate_gain = getattr(thermal_module, "physics_cross_optical_lag_gain", physics_cross_optical_lag_gain)
    # The most sensitive ring in any world sets the batch check.
    return float(np.max(calculate_gain(system, dt, slope_w_per_k)))
