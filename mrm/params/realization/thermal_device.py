# Connect the device's measured thermal anchors, geometry and uncertain heat paths to its temperature response.
from __future__ import annotations

from typing import Any

import numpy as np

from mrm.params import relations, schema
from mrm.params.config import Config
from mrm.params.realization.heat import _assembly_device_heat_paths
from mrm.params.realization.properties import ThermalInputs, ThermalParams, _packing_readonly_array
from mrm.params.realization.world_inputs import WorldInputs
from mrm.plant.heat.system import ThermalSystem


# Build the thermal response and keep the heat paths needed for the numerical feedback check.
def _assembly_thermal_device(
    cfg: Config,  # cfg = device (declared units) - validated preset and simulation settings - type Config
    inputs: WorldInputs,  # inputs = fields (SI units) - solved device quantities and their fallback record - type WorldInputs
    switches: dict[str, np.ndarray],  # switches = choices (1) - enum codes per device, shape (worlds, 1) where worlds counts devices - type dict[str, np.ndarray]
    world: dict[str, np.ndarray],  # world = coordinates (field units) - sampled scales or choices by name, shape equal to world count - type dict[str, np.ndarray]
    BN: tuple[int, int],  # BN = dimensions (1) - world count followed by ring count - type tuple[int, int]
    B1: tuple[int, int],  # B1 = dimensions (1) - world count followed by one shared die value - type tuple[int, int]
    thermal_module: Any,  # thermal_module = assembly (1) - production thermal module or compatible instrumented assembly - type Any
    inputs_only: bool,  # inputs_only = selection (1) - retain the device settings and build only the cross-ring paths for the lag check - type bool scalar
) -> tuple[
    ThermalParams,  # return[0] = device (SI units) - tuning and thermal response with the source settings - type ThermalParams
    ThermalSystem,  # return[1] = response (SI units) - measured paths used to check the cross-ring lag - type ThermalSystem
]:
    s0 = inputs.packing_field(relations.P_S0, BN)
    beta = inputs.packing_field("derived.thermal.beta_eff_per_k", B1)
    t0 = inputs.packing_field(relations.P_T0, B1)
    s_lock = inputs.packing_field("derived.thermal.s_lock_m_per_k", BN)     # m/K - dlambda/dT at the lock temperature
    z_h = inputs.packing_field(relations.P_Z, BN)                           # K/W - Z_heater->ring(0)
    z_ratio = inputs.packing_field("ring.thermal.z_ratio_opt_heater", B1)
    # The optical-to-heater gain ratio scales the measured kelvins per watt at each ring.
    z_opt = z_h * z_ratio                                         # K/W - Z_opt->ring(0)
    thermal_core = dict(
        dlambda_dt_s0_m_per_k=s0, dlambda_dt_beta_per_k=beta, dlambda_dt_t0_k=t0,
        t_ring_lock_k=inputs.packing_field(relations.P_TLOCK, BN), s_lock_m_per_k=s_lock,
        heater_efficiency_m_per_w=inputs.packing_field(relations.P_EFF, BN), z_heater_ring_k_per_w=z_h,
        # Metres per kelvin times kelvins per absorbed watt gives wavelength shift per optical watt.
        z_ratio_opt_heater=z_ratio, z_opt_ring_k_per_w=z_opt, self_heating_gain_m_per_w=s_lock * z_opt)

    # Save the timing, coupling and distance inputs alongside the assembled response.
    interim = {}
    for p in schema.SCHEMA:
        # Die-level times, fractions and distances describe the shape of the measured heat response.
        if p.startswith("ring.thermal.") and (p.endswith("_s") or p.endswith("_frac") or p.endswith("_um")):
            # A temperature response shared across the die uses one value per world.
            if p in inputs.values and schema.SCHEMA[p].level != "ring":
                nm = p.rsplit(".", 1)[1]
                # Store distances with an SI metre suffix to match their converted values.
                interim[f"{nm[:-3]}_m" if nm.endswith("_um") else nm] = inputs.packing_field(p, B1)   # SI names (um -> m)
    # untargeted interval/dist draws under uncertainty.thermal.* are ThermalScales factors - hypotheses there (for example thermal.family and thermal.stack) act through their per-world switches and leaves, not as scales
    scales = {n[len("thermal."):]: np.asarray(v) for n, v in world.items() if n.startswith("thermal.")
              and cfg.uncertainty[n].fields.get("target") is None and cfg.uncertainty[n].fields.get("kind") != "hypothesis"}
    family_key = schema.SCHEMA["ring.thermal.family"]
    stack_key = schema.SCHEMA["ring.thermal.stack"]
    scaling_key = schema.SCHEMA["ring.thermal.scaling_hypothesis"]
    sites = dict(cfg.helper_device_value("layout.sites") or {})
    sensor_records = list(cfg.helper_device_value("temp_sensors") or [])
    # Keep the measurement anchors, layout and world choices with the response for inspection after the run.
    thermal_inputs = ThermalInputs(
        model="interim", rom_path=None, interim=interim, z_heater_ring_k_per_w=_packing_readonly_array(z_h),
        z_opt_ring_k_per_w=_packing_readonly_array(z_opt), dlambda_dt_s0_m_per_k=_packing_readonly_array(s0),
        dlambda_dt_beta_per_k=_packing_readonly_array(beta), dlambda_dt_t0_k=_packing_readonly_array(t0),
        family=_packing_readonly_array(switches["ring.thermal.family"]), family_names=family_key.enum,
        stack=_packing_readonly_array(switches["ring.thermal.stack"]), stack_names=stack_key.enum, scales=scales,
        dt_s=float(cfg.helper_value_in_si("sim.dt_plant_s")),
        scaling_hypothesis=tuple(scaling_key.enum[int(c)] for c in switches[scaling_key.path][:, 0]),
        sites_um=sites, temp_sensors=sensor_records, ring_pitch_um=cfg.helper_device_value("layout.ring_pitch_um"))
    # A setup-only request checks the same feedback paths as a full thermal system without constructing the other endpoints.
    heat_for_check = _assembly_device_heat_paths(
        thermal_module, cfg, thermal_inputs, inputs.values, BN[1], optical_paths_only=inputs_only)
    # Only a full run keeps the assembled heat response for stepping through time.
    system = None if inputs_only else heat_for_check
    return (
        ThermalParams(**thermal_core, system=system, inputs=thermal_inputs),
        heat_for_check,
    )
