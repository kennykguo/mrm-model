"""Resolve the device, controller and starting state for one planned run."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from mrm.control import registry
from mrm.core.timing import validation_rate_period_ticks
from mrm.params.config import Config
from mrm.scenarios.definition import Scenario
from .cases import Case
from .configuration import Experiment
from .settings import STARTS, ExperimentError


# a controller entry {name, params, overrides, alts, start, label} from a name or a mapping (checked).
def assembly_controller_entry(
    entry: str | Mapping,  # entry = controller (mixed units) - selected controller name, parameters, start override and case bindings - type str | Mapping
) -> (
    dict  # return = entry (mixed units) - controller selection and optional case overrides in the common mapping format - type dict
):
    # A bare name uses the registered controller with its default parameters and starting state.
    if isinstance(entry, str):
        # Use the name as its result label so this case can be found in the report.
        return {"name": entry, "params": {}, "overrides": [], "alts": {}, "start": None, "label": entry}
    # A mapping must identify the controller that will receive any options.
    if not isinstance(entry, Mapping) or "name" not in entry:
        # Identify the invalid entry before attempting to construct or run a controller.
        raise ExperimentError(f"controller entry {entry!r}: a name or {{name, params, overrides, alts, start, label}}")
    # Only these fields affect the controller, the case inputs or the saved label.
    bad = set(entry) - {"name", "params", "overrides", "alts", "start", "label"}
    # A misspelled field could otherwise leave the requested condition untested.
    if bad:
        # Include the name so the author can find the offending entry in a comparison.
        raise ExperimentError(f"controller entry {entry.get('name')}: unknown keys {sorted(bad)}")
    st = entry.get("start")
    # A per-controller reset must be one of the plant's supported initial states.
    if st is not None and st not in STARTS:
        # Identify the rejected starting state before building any comparison cases.
        raise ExperimentError(f"controller entry {entry['name']}: start {st!r} not in {STARTS}")
    # Overrides can be YAML path/value pairs or an ordered list of assignments.
    ov = entry.get("overrides") or []
    # A mapping supplies separate path and value fields. Convert it to the loader's assignment form.
    if isinstance(ov, Mapping):
        ov = [f"{k}={v}" for k, v in ov.items()]
    return {"name": str(entry["name"]), "params": dict(entry.get("params") or {}), "overrides": [str(x) for x in ov],
            "alts": dict(entry.get("alts") or {}), "start": st, "label": str(entry.get("label", entry["name"]))}


# build a controller entry from this Config's controller section.
# rebuild entries marked `from_config` from each case's Config so sweeps over controller.name and controller.params.<p> reach the controller.
def assembly_device_controller_entry(
    cfg: Config,  # cfg = device (mixed units) - resolved settings for this particular set of overrides and physical inputs - type Config
) -> (
    dict | None  # return = entry (mixed units) - controller options to resolve again after device overrides, or None for open loop - type dict | None
):
    name = cfg.helper_device_value("controller.name")
    # A device without a controller entry runs open loop.
    if not name:
        # Leave the feedback interface disconnected for this case.
        return None
    prm = cfg.helper_device_value("controller.params", {})
    # Named controller options are passed as keyword settings when the case executes.
    if not isinstance(prm, Mapping):
        # A sequence or scalar cannot supply the named settings requested by this controller.
        raise ExperimentError("controller.params must be a mapping of controller options")
    return {"name": str(name), "params": prm, "overrides": [], "alts": {}, "start": None, "label": str(name),
            "from_config": True}


# choose the case start state.
# use the controller entry first, then experiment.start, then the scenario's ResetSpec.
# a warm ResetSpec selects warm.
# Any other ResetSpec, or no setting, selects cold.
def helper_case_start(
    exp: Experiment,  # exp = experiment (mixed units) - validated device file with the selected protocol and population settings - type Experiment
    entry: dict | None,  # entry = controller (mixed units) - selected controller name, parameters, start override and case bindings - type dict | None
    sc: Scenario,  # sc = disturbance (mixed units) - combined waveform, physical defaults and requested reset - type Scenario
) -> (
    str  # return = state (1) - warm, cold, or cold_settled after applying controller, experiment and scenario preferences - type str scalar
):
    # A comparison may deliberately give different controllers different starting conditions.
    if entry is not None and entry.get("start"):
        # The controller-specific start has the narrowest scope and takes precedence.
        return entry["start"]
    s = exp.options.get("start")
    # An experiment-wide reset applies to every case without a controller-specific start.
    if s:
        # Use the author's common start even when a scenario normally requests another reset.
        return s
    # With neither override, the disturbance can request a warm bank. Otherwise start at power-up.
    return "warm" if sc.reset is not None and sc.reset.start == "warm" else "cold"


# the runner options of a start state (STARTS).
def assembly_start_options(
    start: str,  # start = state (1) - selected heater and thermal initialization protocol - type str scalar
) -> (
    dict  # return = options (mixed units) - plant initial heater code and thermal settling instructions passed to the runner - type dict
):
    if start == "warm":
        # The heater can only add heat. Select a reachable optical order before settling the hot branch.
        return {"heater_code": "locked_steady_state_reachable", "settle": True, "reset_protocol": "branch_high"}
    # A cold-settled run starts from minimum heater power with its thermal state equilibrated.
    if start == "cold_settled":
        # The low branch selects the cold history when optical heating admits multiple steady states.
        return {"settle": True, "reset_protocol": "branch_low"}
    return {}


# Plant ticks per controller period (1 without a controller rate).
def helper_case_controller_ticks(
    cfg: Config,  # cfg = device (mixed units) - resolved settings for this particular set of overrides and physical inputs - type Config
) -> (
    int  # return = period (ticks) - exact plant intervals per controller update, or one interval without a rate - type int scalar
):
    dt = float(cfg.helper_device_value("sim.dt_plant_s"))
    rate = cfg.helper_device_value("controller_interface.update_rate_hz")
    # Without a controller period, an automatic trace can use one plant tick as its time unit.
    return validation_rate_period_ticks(rate, dt, "controller_interface.update_rate_hz") if rate is not None else 1


# the controller object of an entry (None - open loop).
def assembly_case_controller(
    entry: dict | None,  # entry = controller (mixed units) - selected controller name, parameters, start override and case bindings - type dict | None
) -> (
    Any  # return = implementation (1) - freshly initialized controller object, or None to leave the loop open - type Any
):
    # An open-loop case has no control algorithm to reset or run at its clock edges.
    if entry is None:
        # The plant will accept scenario drives without issuing feedback commands.
        return None
    return registry.assembly_controller(entry["name"], dict(entry.get("params") or {}))


# resolve one case's Config, controller entry, overrides and alternatives.
# apply the case's overrides first and the controller entry's overrides second.
# Rebuild a `from_config` controller from the resolved Config so controller parameter sweeps take effect.
# return all four values.
def assembly_case_inputs(
    exp: Experiment,  # exp = experiment (mixed units) - validated device file with the selected protocol and population settings - type Experiment
    case: Case,  # case = case (mixed units) - one planned batch with its controller, physical overrides and world choices - type Case
) -> tuple[
    Config,  # return[0] = device (mixed units) - resolved case configuration - type Config
    dict | None,  # return[1] = controller (mixed units) - effective controller entry with its case-specific settings - type dict | None
    list[str],  # return[2] = overrides (mixed units) - ordered path and value assignments used to resolve this case - type list[str]
    dict,  # return[3] = alternatives (1) - selected named values or hypotheses keyed by physical parameter - type dict
]:
    entry = case.controller
    # Apply the controller's assignments last so a comparison can bind its own device inputs.
    overrides = list(case.overrides) + (list(entry.get("overrides", [])) if entry else [])
    alts = dict(case.alts)
    # Controller-specific alternatives use the same precedence as its numeric assignments.
    if entry:
        alts.update(entry.get("alts") or {})
    cfg = exp.io_load_device_variant(tuple(overrides), alts)
    # Device-derived controller settings may have changed at this point in a sweep.
    if entry is not None and entry.get("from_config"):
        entry = assembly_device_controller_entry(cfg)
    # Save the exact assignments beside the resolved config so the result can be traced to its case.
    return (
        cfg,
        entry,
        overrides,
        alts,
    )
