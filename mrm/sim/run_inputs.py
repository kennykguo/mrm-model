# Resolve the device, random seeds, disturbance and controller that a batch will use.
from __future__ import annotations

import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from mrm import params
from mrm.control.api import Controller
from mrm.params.config import Config
from mrm.params.realize import PlantParams
from mrm.scenarios.generators import Scenario


# Resolve the four independent sources of randomness in a run.
def assembly_run_seeds(
    seeds: int | Mapping[str, int] | None,  # seeds = seeds (1) - shared seed or per-source base seeds - type int, mapping or None
) -> dict[str, int]:  # return = bases (1) - seeds for device variation, uncertainty, noise and scenario - type dict of ints
    bases = {"device": 0, "uncertainty": 0, "noise": 0, "scenario": 0}
    # Zero is a reproducible starting point for every unspecified stream.
    if seeds is None:
        return bases
    # One number seeds all four streams. Their separate stream keys keep their draws distinct.
    if isinstance(seeds, (int, np.integer)):
        return dict.fromkeys(bases, int(seeds))
    # A mapping overrides only the streams it names. Retain additional keys for the run record.
    bases.update({name: int(value) for name, value in dict(seeds).items()})
    return bases


# Pair the settings visible to the controller with the physical device drawn for each world.
def assembly_run_inputs(
    cfg_or_params: Config | PlantParams | str | Path,  # cfg_or_params = device (1) - preset, configuration or realized bank - type Config, PlantParams, str or Path
    *,
    batch: int = 1,  # batch = B (worlds) - number of complete banks to realize - type int scalar
    seeds: int | Mapping[str, int] | None = None,  # seeds = seeds (1) - shared or per-source base seeds - type int, mapping or None
    uncertainty: str | None = None,  # uncertainty = choice (1) - how to choose uncertain parameter values - type str or None
    variation: str | None = None,  # variation = variation (1) - how to draw manufacturing variation - type str or None
    cfg: Config | None = None,  # cfg = settings (1) - unsampled configuration for an already realized device - type Config or None
) -> tuple[
    Config,  # return[0] = cfg (1) - unsampled settings used for the controller interface - type Config
    PlantParams,  # return[1] = devices (1) - physical inputs in SI for the realized banks - type PlantParams
    dict[str, int],  # return[2] = bases (1) - random seed for each independent source - type dict of ints
]:
    seed_bases = assembly_run_seeds(seeds)
    # A caller can supply a particular device. Keep its physical values private from the controller specification.
    if hasattr(cfg_or_params, "timing") and hasattr(cfg_or_params, "thermal"):
        # The sampled physical arrays cannot recover the controller's original design inputs.
        if cfg is None:
            raise ValueError("pass cfg= with a PlantParams (the ControllerSpec is built from the unsampled config)")
        # The provided arrays already contain the device draw for every world.
        return (
            cfg,
            cfg_or_params,
            seed_bases,
        )

    # Names and paths resolve inheritance and units before the first world is drawn.
    config = params.io_load_device(cfg_or_params) if isinstance(cfg_or_params, (str, Path)) else cfg_or_params
    uncertainty_mode = uncertainty or config.helper_device_value("experiment.uncertainty") or "sample"
    variation_mode = variation or config.helper_device_value("experiment.variation") or "sample"
    # Only device and uncertainty seeds affect these arrays. Noise and scenario seeds enter during the run.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        plant_params = params.assembly_device_worlds(
            config, int(batch), seeds={"device": seed_bases["device"], "uncertainty": seed_bases["uncertainty"]},
            uncertainty=uncertainty_mode, variation=variation_mode,
        )
    return (
        config,
        plant_params,
        seed_bases,
    )


# Turn a registered controller name into the controller that will receive the plant observations.
def assembly_run_controller(
    controller: Controller | str | None,  # controller = controller (1) - existing instance, registered name or open loop - type Controller, str or None
    controller_params: Mapping[str, Any] | None,  # controller_params = settings (1) - constructor inputs for a named controller - type mapping or None
) -> Controller | None:  # return = feedback (1) - controller instance or open loop - type Controller or None
    # Open loop needs no controller. An existing instance already carries its chosen parameters.
    if not isinstance(controller, str):
        return controller
    from mrm.control import registry
    return registry.assembly_controller(controller, dict(controller_params or {}))


# Resolve the disturbance schedule that supplies the plant inputs throughout this run.
def assembly_run_scenario(
    scenario: Scenario | str | None,  # scenario = disturbance (1) - schedule, registered name or use the config - type Scenario, str or None
    cfg: Config,  # cfg = settings (1) - scenario selection and arguments from the experiment - type Config
) -> Scenario:  # return = schedule (1) - time-dependent signals for this batch - type Scenario
    from mrm.scenarios import registry
    # With no explicit schedule, the experiment may name one disturbance or combine several.
    if scenario is None:
        return registry.assembly_scenario_from_config(cfg)
    # A name given directly uses the builder's default arguments.
    if isinstance(scenario, str):
        return registry.assembly_named_scenario(scenario)
    # Reject unknown objects here so a bad schedule fails before any simulation time has elapsed.
    if not isinstance(scenario, Scenario):
        raise TypeError(f"scenario must be None, a name or a Scenario, got {type(scenario).__name__}")
    return scenario
