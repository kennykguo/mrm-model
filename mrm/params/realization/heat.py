# Choose thermal inputs and check self-heating on the realized bank.
from __future__ import annotations

import math
from dataclasses import fields

import numpy as np

from mrm.params import relations
from mrm.params.realization.properties import (
    LaserParams,
    LayoutParams,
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
                      "xt_tau_far_s", "site_floor_frac")


_INTERIM_FIELDS_UM = ("xt_dist_ref_um", "xt_far_um", "site_ref_um")


# assemble dynamics and return the system plus optional optical DC gains.
# the interim model uses config time constants and the derived heater gain.
# convert distance fields back to um where its API requires them.
# a scalar distance option must agree across worlds.
def _assemble_thermal(thermal_module, cfg, thermal_inputs: ThermalInputs, vals: dict, N: int):
    B = thermal_inputs.z_heater_ring_k_per_w.shape[0]
    scale_fields = {f.name for f in fields(thermal_module.ThermalScales)}
    unknown = set(thermal_inputs.scales) - scale_fields
    if unknown:
        raise RealizeError(f"uncertainty.thermal.{sorted(unknown)} are not ThermalScales fields {sorted(scale_fields)}")
    scales = {k: np.asarray(v, float) for k, v in thermal_inputs.scales.items()}
    scales["scaling_hypothesis"] = list(thermal_inputs.scaling_hypothesis)
    model_options = {"z_heater_ring_k_per_w": np.asarray(thermal_inputs.z_heater_ring_k_per_w),
          "z_ratio_opt_heater": np.asarray(vals["ring.thermal.z_ratio_opt_heater"], float).reshape(-1)}
    for f in _INTERIM_FIELDS_SI:
        p = "ring.thermal." + f
        if p in vals:
            model_options[f] = np.broadcast_to(np.asarray(vals[p], float), (B, 1))[:, 0].copy()
    for f in _INTERIM_FIELDS_UM:
        p = "ring.thermal." + f
        if p in vals:
            # the per-world value (a hypothesis may set it) - InterimRom takes one float, so worlds must agree
            v = np.asarray(vals[p], float).reshape(-1) / 1e-6          # SI m -> um (the InterimRom unit)
            if np.max(v) - np.min(v) > 1e-9 * max(float(np.max(np.abs(v))), 1.0):
                raise RealizeError(f"{p} differs between worlds ({np.min(v):g}..{np.max(v):g} um); the interim "
                                   f"thermal model takes one value per batch: pin the hypothesis that sets it")
            model_options[f] = float(v[0])
        elif cfg.helper_device_value(p) is not None:
            model_options[f] = float(cfg.helper_device_value(p))
    for f in ("pd_offset_um", "temp_sensor_offset_um", "driver_offset_um"):
        v = cfg.helper_device_value("ring.thermal." + f)
        if v is not None:
            model_options[f] = tuple(float(x) for x in v)
    model_options["xt_tau_law"] = str(cfg.helper_device_value("ring.thermal.xt_tau_law"))
    model_options["crosstalk_dynamics"] = str(cfg.helper_device_value("ring.thermal.crosstalk_dynamics"))
    # each ring's r_ref (R3, (B, N) in um) - the crosstalk tau law takes heat-source-to-victim distances, the centre distance less the ring radii (mrm.plant.thermal.physics_crosstalk_time_constant_s)
    model_options["ring_radius_um"] = np.broadcast_to(np.asarray(vals[relations.P_RADIUS], float), (B, N)) / 1e-6
    rom = thermal_module.InterimRom(**model_options)
    system = thermal_module.assembly_thermal_system(rom, thermal_inputs.sites_um, N, thermal_module.ThermalScales(**scales),
                                     temp_sensors=thermal_inputs.temp_sensors,
                                     ring_pitch_um=thermal_inputs.ring_pitch_um)
    return system


# bound the feedback gain from delaying cross-ring absorption by one step.
# the optical-heating calculation uses the previous substep's absorbed power for other rings.
# estimate its largest small-signal gain and require less than `SELFHEAT_LAG_GAIN_MAX` when self-heating is enabled.
# this checks a numerical lag approximation, separately from physical thermal bistability.
# combine the largest Lorentzian absorption slope with thermal gains and the fraction of each cross-ring response reached in one step.
# use the assembled system's cross-path calculation when available.
# otherwise use interim poles and distances.
def _selfheat_lag_gain(
    cfg,
    optics: OpticsParams,
    thermal: ThermalParams,
    laser: LaserParams,
    layout: LayoutParams,
    dt: float,
    system,
    thermal_module=None,
) -> float | None:

    N = optics.n_g.shape[1]
    if N < 2:
        return 0.0
    omega_rad_per_s = 2 * math.pi * C0 / optics.lambda_res_cold_m
    intrinsic_decay_rate, through_coupling_decay_rate, drop_coupling_decay_rate = (
        omega_rad_per_s / optics.q_intrinsic,
        omega_rad_per_s / optics.q_through,
        omega_rad_per_s / optics.q_drop,
    )
    total_decay_rate = intrinsic_decay_rate + through_coupling_decay_rate + drop_coupling_decay_rate
    input_power_w = np.max(laser.power_w, axis=1, keepdims=True) * laser.input_transmission
    peak_absorbed_w = (
        optics.heat_fraction
        * 4.0
        * through_coupling_decay_rate
        * intrinsic_decay_rate
        / (total_decay_rate * total_decay_rate)
        * input_power_w
    )
    half_linewidth_m = optics.lambda_res_cold_m / (2.0 * optics.q_loaded)
    power_resonance_derivative_bound_w_per_m = (
        peak_absorbed_w * _LORENTZ_MAX_SLOPE / half_linewidth_m
    )  # (B,N) W/m
    selfheat_gain_m_per_w = thermal.self_heating_gain_m_per_w  # (B,N) m/W
    if (
        system is not None
        and thermal_module is not None
        and hasattr(thermal_module, "physics_cross_optical_lag_gain")
    ):
        power_temp_derivative_bound_w_per_k = (
            power_resonance_derivative_bound_w_per_m * thermal.s_lock_m_per_k
        )  # (B,N) W/K
        return float(
            np.max(thermal_module.physics_cross_optical_lag_gain(system, dt, power_temp_derivative_bound_w_per_k))
        )
    interim = thermal.inputs.interim
    dist_m = layout.ring_distance_m  # (N,N) m - ring centre-to-centre distance
    positive_distances_m = dist_m[dist_m > 0]
    if positive_distances_m.size == 0:  # every ring on one site - no cross path
        return 0.0
    ranks = np.unique(np.round(positive_distances_m / positive_distances_m.min(), 9))
    near = np.isclose(dist_m, positive_distances_m.min()) & (dist_m > 0)
    second = (
        (np.isclose(dist_m, ranks[1] * positive_distances_m.min()) & (dist_m > 0))
        if ranks.size > 1
        else np.zeros_like(near)
    )

    # the per-world interim value `name` as a (B, 1, 1) array (`default` when absent).
    def interim_value(name, default=None):
        if name not in interim:
            return default
        return np.asarray(interim[name], float).reshape(-1, 1, 1)

    floor = interim_value("xt_floor_frac")
    cross_fraction = np.where(
        near[None],
        interim_value("xt_nearest_frac"),
        np.where(second[None], interim_value("xt_next_frac", floor), floor),
    )
    # use the plant's distance-to-time-constant law when available.
    # its distances are in um and run from ring edge to ring edge.
    # otherwise use the near-field distance-squared law.
    r_um = np.asarray(optics.radius_m, float) * 1e6  # (B,N)
    d_um = np.maximum(dist_m[None] * 1e6 - r_um[:, :, None] - r_um[:, None, :], 0.0)
    far_m = interim_value("xt_far_m")
    law = str(cfg.helper_device_value("ring.thermal.xt_tau_law"))
    try:
        from mrm.plant.thermal import physics_crosstalk_time_constant_s
    except ImportError:  # pragma: no cover - the thermal module is part of the package
        calculate_crosstalk_time_constant_s = None
    if physics_crosstalk_time_constant_s is not None:
        far_s = interim_value("xt_tau_far_s")
        tau = physics_crosstalk_time_constant_s(
            d_um,
            interim_value("xt_tau_ref_s"),
            float(np.asarray(interim["xt_dist_ref_m"]).ravel()[0]) * 1e6,
            interim_value("xt_tau_min_s"),
            far_s,
            float(far_m.ravel()[0]) * 1e6 if far_m is not None else 100.0,
            law,
        )  # 100 um - InterimRom.xt_far_um default
    else:  # pragma: no cover
        tau = np.maximum(
            interim_value("xt_tau_min_s"),
            interim_value("xt_tau_ref_s") * (d_um * 1e-6 / interim_value("xt_dist_ref_m")) ** 2,
        )
        if far_m is not None and "xt_tau_far_s" in interim:
            tau = np.where(d_um * 1e-6 > far_m, interim_value("xt_tau_far_s"), tau)
    scale = thermal.inputs.scales.get("time_scale_slow")
    if scale is not None:
        tau = tau * np.asarray(scale, float).reshape(-1, 1, 1)
    xt_scale = thermal.inputs.scales.get("crosstalk_scale")
    if xt_scale is not None:
        cross_fraction = cross_fraction * np.asarray(xt_scale, float).reshape(-1, 1, 1)
    self_paths = np.eye(N, dtype=bool)[None]
    cross_fraction = np.where(self_paths, 0.0, cross_fraction)
    step_fraction = -np.expm1(-dt / np.where(tau > 0, tau, np.inf))
    gain = (
        step_fraction
        * cross_fraction
        * (selfheat_gain_m_per_w * power_resonance_derivative_bound_w_per_m)[:, None, :]
    ).sum(axis=2)
    return float(np.max(gain))
