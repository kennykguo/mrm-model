# Describe an experiment's disturbances as signals the plant reads over time.
# `assembly_named_scenario` builds a named scenario.
# `assembly_scenario_from_config` builds one from an experiment config.
# `assembly_scenario_stack` combines disturbances on their named signals.
# `Scenario.assembly_scenario_arrays` turns these descriptions into kernel arrays.
# generators.py provides builders for pulses and ramps. signals.py gives each signal's units and range.
# definition.py combines components into one scenario. compiler.py converts time to plant ticks.
# evaluation.py produces the signal value the plant sees at each tick.
# read `library.py` for named experiments and their source assumptions.
# read `registry.py` for name lookup and config assembly.
# `calibrate.py` fits heater power when an aggressor is specified by its target temperature or resonance motion instead of power.
# For nearby heater cycle, build the named scenario, extract the heater-to-ring response, then fit heater power with `assembly_calibrated_scenario`.
# compile the resulting scenario with the plant tick, ring and line counts, batch size, seed, and aggressor sites.
# a target must be calibrated first.
# the signal and kernel-array contract is in `archive/docs/handoff/scenarios.md`.

from mrm.scenarios.generators import (
    SIGNALS, SIGNAL_BY_NAME, AggressorSpec, CompressionError, Component, ConvergenceCertificate, ConvergenceReport,
    DisturbanceFrame, ResetSpec, Scenario, ScenarioArrays, ScenarioError, SignalSpec, validation_convergence_results,
    validation_compression_rates, assembly_convergence_plan, validation_compression_certificate, assembly_batch_disturbances, assembly_world_disturbances, assembly_signal_defaults,
    assembly_signal_values, helper_last_linear_tick, assembly_disturbance_history, helper_signal_index, assembly_scenario_stack,
)
from mrm.scenarios.calibrate import (
    AggressorTarget, CalibratedWaveform, FosterResponse, solver_aggressor_power, assembly_calibrated_scenario,
    assembly_heater_responses, solver_ring_rise_from_shift, physics_shift_from_ring_rise,
)
from mrm.scenarios.registry import helper_scenario_names, assembly_named_scenario, packing_builder_help, assembly_scenario_from_config, assembly_scenario_registration, helper_scenario_builder
from mrm.scenarios import library

__all__ = [
    "SIGNALS", "SIGNAL_BY_NAME", "SignalSpec", "helper_signal_index", "Component", "AggressorSpec", "ResetSpec", "Scenario",
    "ScenarioArrays", "DisturbanceFrame", "ScenarioError", "CompressionError", "assembly_scenario_stack",
    "assembly_batch_disturbances", "assembly_signal_defaults", "assembly_world_disturbances", "assembly_signal_values", "helper_last_linear_tick", "assembly_disturbance_history",
    "validation_compression_rates", "assembly_convergence_plan", "validation_convergence_results", "validation_compression_certificate",
    "ConvergenceCertificate", "ConvergenceReport",
    "AggressorTarget", "CalibratedWaveform", "FosterResponse", "solver_aggressor_power", "assembly_calibrated_scenario",
    "assembly_heater_responses", "solver_ring_rise_from_shift", "physics_shift_from_ring_rise",
    "helper_scenario_names", "assembly_named_scenario", "packing_builder_help", "assembly_scenario_from_config", "assembly_scenario_registration", "helper_scenario_builder", "library",
]
