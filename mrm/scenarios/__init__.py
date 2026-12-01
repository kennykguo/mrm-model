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
# For A1, build the named scenario, extract the heater-to-ring response, then fit heater power with `calibrate_scenario`.
# compile the resulting scenario with the plant tick, ring and line counts, batch size, seed, and aggressor sites.
# a target must be calibrated first.
# the signal and kernel-array contract is in `archive/docs/handoff/scenarios.md`.

from mrm.scenarios.generators import (
    SIGNALS, SIGNAL_BY_NAME, AggressorSpec, CompressionError, Component, ConvergenceCertificate, ConvergenceReport,
    DisturbanceFrame, ResetSpec, Scenario, ScenarioArrays, ScenarioError, SignalSpec, assess_convergence,
    check_time_compression, convergence_plan, require_compression_validated, scen_eval, scen_eval_b, scen_init_b,
    scen_eval_signal_b, scen_next_break_b, scen_render, helper_signal_index, assembly_scenario_stack,
)
from mrm.scenarios.calibrate import (
    AggressorTarget, CalibratedWaveform, FosterResponse, calibrate_aggressor_power, calibrate_scenario,
    foster_from_system, resonance_to_rise_k, rise_to_resonance_m,
)
from mrm.scenarios.registry import helper_scenario_names, assembly_named_scenario, packing_builder_help, assembly_scenario_from_config, assembly_scenario_registration, helper_scenario_builder
from mrm.scenarios import library

__all__ = [
    "SIGNALS", "SIGNAL_BY_NAME", "SignalSpec", "helper_signal_index", "Component", "AggressorSpec", "ResetSpec", "Scenario",
    "ScenarioArrays", "DisturbanceFrame", "ScenarioError", "CompressionError", "assembly_scenario_stack",
    "scen_eval", "scen_init_b", "scen_eval_b", "scen_eval_signal_b", "scen_next_break_b", "scen_render",
    "check_time_compression", "convergence_plan", "assess_convergence", "require_compression_validated",
    "ConvergenceCertificate", "ConvergenceReport",
    "AggressorTarget", "CalibratedWaveform", "FosterResponse", "calibrate_aggressor_power", "calibrate_scenario",
    "foster_from_system", "resonance_to_rise_k", "rise_to_resonance_m",
    "helper_scenario_names", "assembly_named_scenario", "packing_builder_help", "assembly_scenario_from_config", "assembly_scenario_registration", "helper_scenario_builder", "library",
]
