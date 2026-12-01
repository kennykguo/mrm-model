# describe outside disturbances as signals the plant reads over time.
# `create` builds a named scenario.
# `from_config` builds one from an experiment config.
# `stack` combines disturbances on their named signals.
# `Scenario.compile` turns these descriptions into kernel arrays.
# generators.py provides builders for pulses and ramps. signals.py gives each signal's units and range.
# definition.py combines components into one scenario. compiler.py converts time to plant ticks.
# evaluation.py produces the signal value the plant sees at each tick.
# read `library.py` for named experiments and their source assumptions.
# read `registry.py` for name lookup and config assembly.
# `calibrate.py` fits heater power when an aggressor is specified by its target temperature or resonance motion instead of power.
# for example, create A1, extract its aggressor-to-victim thermal response, then call `calibrate_scenario` with the ring's temperature sensitivity.
# compile the resulting scenario with the plant tick, ring and line counts, batch size, seed, and aggressor sites.
# a target must be calibrated first.
# the signal and kernel-array contract is in `archive/docs/handoff/scenarios.md`.

from mrm.scenarios.generators import (
    SIGNALS, SIGNAL_BY_NAME, AggressorSpec, CompressionError, Component, ConvergenceCertificate, ConvergenceReport,
    DisturbanceFrame, ResetSpec, Scenario, ScenarioArrays, ScenarioError, SignalSpec, assess_convergence,
    check_time_compression, convergence_plan, require_compression_validated, scen_eval, scen_eval_b, scen_init_b,
    scen_eval_signal_b, scen_next_break_b, scen_render, helper_signal_index, stack,
)
from mrm.scenarios.calibrate import (
    AggressorTarget, CalibratedWaveform, FosterResponse, calibrate_aggressor_power, calibrate_scenario,
    foster_from_system, resonance_to_rise_k, rise_to_resonance_m,
)
from mrm.scenarios.registry import available, create, describe, from_config, register, resolve
from mrm.scenarios import library

__all__ = [
    "SIGNALS", "SIGNAL_BY_NAME", "SignalSpec", "helper_signal_index", "Component", "AggressorSpec", "ResetSpec", "Scenario",
    "ScenarioArrays", "DisturbanceFrame", "ScenarioError", "CompressionError", "stack",
    "scen_eval", "scen_init_b", "scen_eval_b", "scen_eval_signal_b", "scen_next_break_b", "scen_render",
    "check_time_compression", "convergence_plan", "assess_convergence", "require_compression_validated",
    "ConvergenceCertificate", "ConvergenceReport",
    "AggressorTarget", "CalibratedWaveform", "FosterResponse", "calibrate_aggressor_power", "calibrate_scenario",
    "foster_from_system", "resonance_to_rise_k", "rise_to_resonance_m",
    "available", "create", "describe", "from_config", "register", "resolve", "library",
]
