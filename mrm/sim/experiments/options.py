# Validate run settings before the simulator constructs worlds or records a trace.
from __future__ import annotations

import difflib
from collections.abc import Mapping
from typing import Any

import numpy as np

from mrm.params import schema
from mrm.params.config import Config
from mrm.sim.experiments.recording import assembly_experiment_records
from mrm.sim.experiments.scoring import assembly_criteria
from mrm.sim.experiments.settings import ExperimentError, EXTENSION_KEYS, RANKABLE, _EXTENSION_BY_NAME, _validation_option_value


# Collect explicitly declared runner settings from a device that has already passed the parameter schema.
def packing_device_run_options(
    cfg: Config,  # cfg = device (mixed units) - resolved device whose experiment section may also define run settings - type Config
) -> dict:  # return = options (mixed units) - runner settings supplied by the device file - type dict
    options = {}
    # The device schema and the runner share some experiment settings.
    for option in EXTENSION_KEYS:
        path = f"experiment.{option.name}"
        # A runner-only setting was read separately when preparing the experiment file.
        if schema.SCHEMA.get(path) is None and not schema.helper_is_open_field(path):
            continue
        # Preserve the distinction between an explicitly chosen value and the runner's default.
        if not cfg.validation_contains_input(path):
            continue
        value = cfg.helper_device_value(path)
        # A null entry requests the option's default.
        if value is None:
            continue
        # The device loader also accepts a whole-number float for an integer setting.
        if option.type == "int" and isinstance(value, float) and value.is_integer():
            value = int(value)
        options[option.name] = value
    return options


# Find the duration of the separate reference run and the tail window used to define its baseline.
def validation_reference_times(
    options: Mapping[str, Any],  # options = reference (s) - duration_s and window_s supplied under experiment.self_reference - type Mapping[str, Any]
) -> tuple[
    float,  # return[0] = duration (s) - time simulated with the steady reference input - type float scalar
    float,  # return[1] = window (s) - time at the end of that run used to measure the baseline - type float scalar
]:
    values = {"duration_s": 0.02, "window_s": 0.005}
    # Only the total duration and the measurement window set the reference clock.
    unknown = set(options) - values.keys()
    # A misspelling must not silently substitute the default reference interval.
    if unknown:
        raise ExperimentError(f"experiment.self_reference: unknown keys {sorted(unknown)} (duration_s, window_s)")
    # Both intervals are elapsed times given in seconds.
    for name, value in options.items():
        # An omitted or null duration uses the same default during planning and execution.
        if value is None:
            continue
        # A finite positive number can later be converted to a count on the selected device clock.
        if (isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value) or value <= 0):
            raise ExperimentError(f"experiment.self_reference.{name}: a positive finite number of seconds, got {value!r}")
        values[name] = float(value)
    # A tail window cannot contain samples from before the reference run began.
    if values["window_s"] > values["duration_s"]:
        raise ExperimentError(f"experiment.self_reference: window_s {values['window_s']} s exceeds the pre-run "
                              f"duration_s {values['duration_s']} s")
    return (
        values["duration_s"],
        values["window_s"],
    )


# Check the run options as a group, including comparisons that need more than one setting.
def validation_run_options(
    options: Mapping[str, Any],  # options = declarations (mixed units) - runner settings after applying parents and user overrides - type Mapping[str, Any]
) -> dict:  # return = settings (mixed units) - checked options ready for planning, hashing and execution - type dict
    checked = {}
    # Every supplied option first passes the type and range checks in its registry entry.
    for name, value in options.items():
        # Suggest a nearby name so a misspelt recording or scoring setting is visible to the author.
        if name not in _EXTENSION_BY_NAME:
            near = difflib.get_close_matches(str(name), list(_EXTENSION_BY_NAME), n=1)
            # Include a suggestion only when a registered option closely matches.
            hint = f" (did you mean {near[0]!r}?)" if near else ""
            # An unregistered option has no effect on any supported experiment.
            raise ExperimentError(f"unknown experiment key experiment.{name}{hint}")
        checked[name] = _validation_option_value(_EXTENSION_BY_NAME[name], value)
    # An experiment without a self-reference does not need a second time interval.
    if checked.get("self_reference") is not None:
        validation_reference_times(checked["self_reference"])
    # A sample clock suffices to parse recording syntax. Each case later supplies its own real clock.
    if checked.get("record") is not None:
        assembly_experiment_records(checked["record"], n_ticks=1000, period_ticks=10)
    # Parse comparisons and units before a potentially long acceptance run.
    if checked.get("acceptance") is not None:
        assembly_criteria(checked["acceptance"])
    # Rankings compare worlds under metrics for which a smaller value is better.
    if checked.get("rank_metrics") is not None:
        bad = [str(key) for key in checked["rank_metrics"] if key not in RANKABLE]
        # An empty list cannot select a best controller.
        if bad or not checked["rank_metrics"]:
            raise ExperimentError(f"experiment.rank_metrics: {bad or 'empty'}; a ranking uses world metrics where "
                                  f"lower is better: {list(RANKABLE)}")
    # A factor of one preserves time. Larger factors accelerate the disturbance.
    if checked.get("compression_factors") is not None:
        factors = [float(factor) for factor in checked["compression_factors"]]
        # A certificate compares actual simulations at one or more finite rates.
        if not factors or not all(np.isfinite(factor) and factor >= 1.0 for factor in factors):
            raise ExperimentError("experiment.compression_factors must be finite and >= 1")
        checked["compression_factors"] = factors
    return checked
