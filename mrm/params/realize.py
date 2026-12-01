# Assemble one physical device per world from a validated preset.
# sampled_inputs.py chooses uncertain design values and applies an explicit sweep.
# device_solution.py draws local fabrication errors and closes the physical relations.
# The component builders read those solved values and pack SI arrays for the live plant.
from __future__ import annotations

from typing import Any

import numpy as np

from mrm.params import relations, schema
from mrm.params.config import Config
from mrm.params.realization.sampled_inputs import assembly_sampled_inputs
from mrm.params.realization.device_solution import solver_manufactured_devices
from mrm.params.realization.checks import (
    _validation_finite_device_inputs,
)
from mrm.params.realization.geometry import (
    _JACOBIAN_INPUT_DIMS,
    JACOBIAN_TARGETS,
)
from mrm.params.realization.optical_inputs import _assembly_device_lasers, _assembly_device_optics
from mrm.params.realization.data_inputs import _assembly_bias_supply, _assembly_data_path
from mrm.params.realization.thermal_device import _assembly_thermal_device
from mrm.params.realization.world_inputs import WorldInputs
from mrm.params.realization.device_timing import _assembly_device_timing
from mrm.params.realization.thermometers import _assembly_thermometers
from mrm.params.realization.hardware import (
    _assembly_heater,
    _assembly_junction,
    _assembly_monitor,
)
from mrm.params.realization.heat import (
    SELFHEAT_LAG_GAIN_MAX,
    _validation_cross_ring_lag_gain,
)
from mrm.params.realization.layout import (
    WORLD_VARIABLES,
    _assembly_device_layout,
    assembly_line_frequencies_hz,
)
from mrm.params.realization.properties import (
    BiasDacParams,
    DatapathParams,
    FidelityFlags,
    HeaterParams,
    JunctionParams,
    LaserParams,
    LayoutParams,
    MonitorParams,
    OpticsParams,
    PlantParams,
    RealizeError,
    TempSensorParams,
    ThermalInputs,
    ThermalParams,
    TimingParams,
    _packing_readonly_array,
)
from mrm.params.realization.world_draws import _assembly_device_seeds
from mrm.units import C0

__all__ = [
    'BiasDacParams',
    'DatapathParams',
    'FidelityFlags',
    'HeaterParams',
    'JACOBIAN_TARGETS',
    'JunctionParams',
    'LaserParams',
    'LayoutParams',
    'MonitorParams',
    'OpticsParams',
    'PlantParams',
    'RealizeError',
    'SELFHEAT_LAG_GAIN_MAX',
    'TempSensorParams',
    'ThermalInputs',
    'ThermalParams',
    'TimingParams',
    'WORLD_VARIABLES',
    '_JACOBIAN_INPUT_DIMS',
    'assembly_line_frequencies_hz',
    'assembly_device_worlds',
]


# Build the physical parameter arrays, world records and source evidence for a batch of devices.
def assembly_device_worlds(
    cfg: Config,  # cfg = device (declared units) - validated preset with independent inputs and uncertainty ranges - type Config
    batch: int = 1,  # batch = worlds (1) - number of distinct devices to assemble - type int scalar
    seeds: int | np.ndarray | dict = 0,  # seeds = seeds (1) - base integer, vector of shape (worlds,) or separate device and uncertainty streams, where worlds counts devices - type int | np.ndarray | dict
    grid: dict | None = None,  # grid = sweep (declared units) - one value per world for each swept independent property - type dict | None
    *,
    uncertainty: str | None = None,  # uncertainty = design (1) - nominal, sample or lhs, defaulting to the experiment setting - type str | None
    variation: str | None = None,  # variation = fabrication (1) - off for nominal hardware or sample for fabricated devices - type str | None
    thermal_hook: Any = "auto",  # thermal_hook = assembly (1) - thermal module, auto for the live model or None for settings with only the optical lag check - type Any
) -> (
    PlantParams  # return = devices (SI units) - ring, laser and hardware inputs with choices, seeds, thermal settings and diagnostics - type PlantParams
):
    # Each world has one assigned seed and one output row. A rounded request would change that pairing.
    if isinstance(batch, (bool, np.bool_)) or not isinstance(batch, (int, np.integer)) or batch < 1:
        raise RealizeError("batch must be >= 1 and an integer number of worlds")
    B = int(batch)
    N, L = cfg.helper_ring_count, cfg.helper_line_count
    # An explicit uncertainty setting takes precedence over the preset’s experiment default.
    uncertainty_mode = cfg.helper_device_value("experiment.uncertainty", "sample") if uncertainty is None else uncertainty
    # Fabrication spread has its own setting independent of uncertainty in the shared design.
    variation_mode = cfg.helper_device_value("experiment.variation", "sample") if variation is None else variation
    # Only these designs assign a numerical probability rank or a nominal value to each world.
    if uncertainty_mode not in ("nominal", "sample", "lhs"):
        raise RealizeError(f"uncertainty mode {uncertainty_mode!r} must be nominal, sample or lhs")
    # Local fabrication errors may be sampled or set to their nominal values.
    if variation_mode not in ("off", "sample"):
        raise RealizeError(f"variation mode {variation_mode!r} must be off or sample")
    element_seeds = _assembly_device_seeds(seeds, B, cfg)          # {"device": (B,), "uncertainty": (B,)} int64
    layout = _assembly_device_layout(cfg, N, L)
    diagnostics: dict[str, Any] = {"uncertainty_mode": uncertainty_mode, "variation_mode": variation_mode,
                            "defaults_used": [], "clipped": {}}

    # Preserve the order of operations so fabrication errors act on the selected design and sweep point.
    samples = assembly_sampled_inputs(cfg, uncertainty_mode, element_seeds["uncertainty"], grid)
    world, switches = samples.world, samples.switches
    grid_frequencies_hz, directions = assembly_line_frequencies_hz(cfg)
    # Divide light speed by frequency to obtain the vacuum wavelength of each line on the common grid.
    grid_wavelengths_m = C0 / grid_frequencies_hz
    # Map each physical ring to its designated line and repeat that grid for every manufactured device.
    line_wavelengths_m = np.broadcast_to(grid_wavelengths_m[layout.ring_to_line], (B, N)).copy()
    ctx, individual_solutions = solver_manufactured_devices(
        cfg, samples, layout, line_wavelengths_m, element_seeds["device"], variation_mode, diagnostics)
    latency_scale = ctx.latency_scale
    si_values = ctx.vals
    # Compare the solved quantities against the physical relations before handing them to the plant.
    residuals = relations.validation_relation_residuals(si_values)
    diagnostics["relation_residuals"] = residuals
    diagnostics["relation_notes"] = dict(ctx.notes)
    # If redundant measurements had different evidence across worlds, keep their separate reconciliation records.
    if individual_solutions:
        diagnostics["relation_notes_by_world"] = [one.notes for one in individual_solutions]

    # Each field carries either one value per world, or one value for each ring or laser in that world.
    BN, B1 = (B, N), (B, 1)
    inputs = WorldInputs(si_values, diagnostics["defaults_used"])

    optics = _assembly_device_optics(cfg, inputs, line_wavelengths_m, element_seeds["device"], variation_mode)
    # Both full simulations and parameter-only inspections use the production heat-path calculation by default.
    if thermal_hook == "auto" or thermal_hook is None:
        from mrm.plant import thermal as thermal_module
    else:
        # A caller may supply an instrumented thermal module to inspect the assembly.
        thermal_module = thermal_hook
    thermal, heat_for_check = _assembly_thermal_device(
        cfg, inputs, switches, world, BN, B1, thermal_module, inputs_only=thermal_hook is None)
    # A stored thermal system identifies the module that assembled it.
    diagnostics["thermal_hook"] = getattr(thermal_module, "__name__", None) if thermal.system is not None else None
    # Assemble the actuators and their timing before packing the sensors that read them.
    junction = _assembly_junction(inputs, BN, B1)
    heater = _assembly_heater(cfg, inputs, switches, BN, B1, element_seeds["device"], variation_mode)
    timing = _assembly_device_timing(cfg, si_values, latency_scale)
    bias = _assembly_bias_supply(cfg, inputs, B1)
    monitor = _assembly_monitor(cfg, inputs, timing, BN, B1, variation_mode)
    temp_sensors = _assembly_thermometers(cfg, layout, element_seeds["device"], latency_scale, B, timing.dt_s, variation_mode)
    # The driver and receiver use each die’s electrical settings and incident laser power.
    datapath = _assembly_data_path(cfg, inputs, switches, BN, B1)
    laser = _assembly_device_lasers(cfg, inputs, B1, grid_frequencies_hz, directions)
    # Record the fixed production laws and the noise or splitting present on this hardware.
    flags = FidelityFlags(
        self_heating=1,
        thermo_optic_order=2,
        thermal_model=0, junction_model=0,
        backscatter=int(np.any(optics.backscatter_splitting_hz)),
        shot_noise=1,
        pattern_noise=schema.helper_enum_code("fidelity.pattern_noise", cfg.helper_device_value("fidelity.pattern_noise")),
        data_modulation=0,
        heater_anchor=1)

    # Missing required physical inputs must be reported before an experiment advances.
    _validation_finite_device_inputs(optics, thermal, heater, laser, junction)

    # Estimate the feedback left one tick behind when one ring heats its neighbor.
    lag = _validation_cross_ring_lag_gain(optics, thermal, laser, timing.dt_s, heat_for_check, thermal_module)
    diagnostics["selfheat_lag_gain"] = lag
    # A large estimated feedback makes this tick too long for the current device.
    if not lag < SELFHEAT_LAG_GAIN_MAX:
        raise RealizeError(f"self-heating: the lagged cross-ring optical heating has a per-substep gain of {lag:.3g} "
                           f">= {SELFHEAT_LAG_GAIN_MAX} at dt = {timing.dt_s:g} s; reduce sim.dt_plant_s")
    bad = {k: v for k, v in residuals.items() if not v <= 1e-12}      # nan (a non-finite input) fails too
    # A non-finite residual or a relative error over one part in a trillion invalidates the solved device.
    if bad:
        raise RealizeError(f"device relations do not close to 1e-12: {bad}")

    frozen_world = {k: _packing_readonly_array(np.asarray(v)) for k, v in world.items()}
    # Freeze each numerical array so the plant and its provenance cannot silently diverge during the run.
    frozen_values = {k: _packing_readonly_array(np.asarray(v)) if isinstance(v, np.ndarray) else v for k, v in si_values.items()}
    frozen_values.update({f"switch.{k}": _packing_readonly_array(v) for k, v in switches.items()})
    return PlantParams(
        batch=B, n_rings=N, n_lines=L, optics=optics, thermal=thermal, junction=junction, heater=heater,
        bias_dac=bias, monitor=monitor, temp_sensors=temp_sensors, datapath=datapath, laser=laser, layout=layout,
        timing=timing, flags=flags, world=frozen_world, world_choices=samples.world_choices,
        seeds={k: _packing_readonly_array(v) for k, v in element_seeds.items()}, config_hash=cfg.helper_device_fingerprint(), values=frozen_values,
        derivations=dict(ctx.derivations), diagnostics=diagnostics, thermal_inputs=thermal.inputs,
        derivations_by_world=tuple(one.derivations for one in individual_solutions))
