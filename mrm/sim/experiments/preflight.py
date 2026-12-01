"""Check the actual setup of each planned case before spending time on the first device."""
from __future__ import annotations

import json
from collections.abc import Sequence

from mrm.core.timing import validation_duration_ticks
from mrm.scenarios.definition import Scenario
from mrm.scenarios.registry import assembly_scenario_from_config
from .case_inputs import assembly_case_inputs, assembly_case_controller
from .cases import Case
from .configuration import Experiment
from .settings import ExperimentError


# Check the device clock, controller and scenario after applying each case's overrides.
def validation_experiment_cases(
    exp: Experiment,  # exp = experiment (mixed units) - file containing the protocol and device settings - type Experiment
    cases: Sequence[Case],  # cases = plan (mixed units) - runs with individual device and controller choices - type Sequence[Case]
) -> (
    Scenario | None  # return = accelerated (mixed units) - the single scenario requiring a compression comparison, or None at real time - type Scenario | None
):
    visited = set()
    accelerated = None
    # A sweep can change the clock or accelerate a disturbance at only one grid point.
    for case in cases:
        cfg, entry, _, _ = assembly_case_inputs(exp, case)
        tick_s = float(cfg.helper_device_value("sim.dt_plant_s"))
        validation_duration_ticks(case.duration_s, tick_s, "experiment.duration_s")
        # Batched worlds can share an identical resolved device, controller and scenario.
        identity = (id(cfg), json.dumps(entry, sort_keys=True, default=str), id(case.scenario))
        if identity in visited:
            # Duration was checked for this case. The remaining checks already covered these same inputs.
            continue
        visited.add(identity)
        # An explicit convergence waveform replaces the disturbance defined in the case's YAML.
        scenario = case.scenario if case.scenario is not None else assembly_scenario_from_config(cfg)
        assembly_case_controller(entry)
        # Real-time scenarios require no evidence about acceleration.
        if scenario.time_compression != 1.0:
            # Only a single run or single-case acceptance protocol can collect a certificate for this setup.
            if len(cases) != 1 or exp.helper_experiment_kind not in ("run", "acceptance"):
                # Identify the grid point or named condition that actually requested the unverified speed.
                raise ExperimentError(f"case {case.label!r} requests {scenario.time_compression:g}× time compression. "
                                      "Time compression needs a convergence certificate per plant and controller. "
                                      "Use a single run or single-case acceptance experiment to test this speed.")
            accelerated = scenario
    return accelerated
