# compare published measurements with predictions from matching model protocols.
# start with targets/README.md for target roles and fields.
# targets_io.py loads and checks them.
# replicas.py reproduces each measurement protocol on the plant.
# `validation_score_prediction` compares its prediction with the target's declared tolerance.
# calibration targets may be fitted.
# held-out validation and bounds stay separate.
# excluded values retain reasons for being neither fitted nor scored.
# oracle.py provides a true-state control benchmark.
# sensitivity.py measures uncertain-input effects and local parameter identifiability.
# report.py builds the validation report through `mrm report`.
# new measurement runs write to runs/model-validation-results/predictions.json by default.
# target APIs load immediately.
# replica exports load on first access, so loading target definitions does not also load the plant or create an import cycle.
from __future__ import annotations

from importlib import import_module
from typing import Any

from mrm.validation.targets_io import (
    REPLICA_NAMES,
    Evaluation,
    ExcludedItem,
    Target,
    TargetSchemaError,
    validation_score_prediction,
    io_load_all,
    io_load_calibration_targets,
    io_load_excluded,
    io_load_targets,
)

# names that are re-exported lazily from mrm.validation.replicas (every replica function included)
_REPLICA_EXPORTS = (
    "ReplicaResult", "ReplicaBlocked", "StaticRing", "LockPoint", "LockRunRequest", "REPLICAS",
    "LM_DLAMBDA_DT_M_PER_K", "PREDICTIONS_PATH", "helper_default_run_fn", "assembly_resolved_plant", "io_load_config", "helper_preset_for",
    "physics_bank_gains", "physics_bus_line_powers", "assembly_target_prediction", "assembly_prediction_records", "io_write_predictions",
    "physics_notch_er_vs_heater_v", "physics_loaded_q_from_3db_width", "physics_tuning_range_at_v", "physics_reloma_map",
    "physics_monitor_current_at_lock", "physics_stabilizer_code_vs_t", "physics_apparent_shift_fixed_code",
    "physics_bistability_sweep", "physics_heater_power_per_fsr", "physics_resonance_vs_heater_v",
    "physics_resonance_shift_vs_bias", "physics_cold_resonance_offset", "physics_eo_bandwidth_at_bias",
    "physics_pd_responsivity", "physics_laser_line_statistics", "physics_aggressor_trajectory",
    "physics_mode_solve_published_geometry", "physics_self_heating_time_constant", "physics_thermal_step_published_stack",
    "physics_adjacent_order_penalty", "physics_order_hop_margin", "physics_aggressor_feasibility",
)

__all__ = ["REPLICA_NAMES", "Evaluation", "ExcludedItem", "Target", "TargetSchemaError", "validation_score_prediction", "io_load_all",
           "io_load_calibration_targets", "io_load_excluded", "io_load_targets", "replicas", "targets_io",
           *_REPLICA_EXPORTS]


# load replica implementations on first access so reading target definitions stays independent of the plant.
def __getattr__(
    name: str,  # name = attribute (1) - validation name requested by Python or an importer - type str scalar
) -> Any:  # return = export (1) - requested module, replica function, class or constant - type object from the defining module
    # the submodule names themselves resolve to module objects.
    if name in ("replicas", "targets_io"):
        return import_module(f"mrm.validation.{name}")
    # the public replica names live together with their measurement protocols.
    if name in _REPLICA_EXPORTS:
        return getattr(import_module("mrm.validation.replicas"), name)
    # a miss must behave like ordinary Python attribute lookup.
    raise AttributeError(f"module 'mrm.validation' has no attribute {name!r}")


# make deferred replica names discoverable through dir() before their modules load.
def __dir__() -> list[str]:  # return = names (1) - sorted local and deferred module attributes - type list of strings
    # the union includes both loaded names and lazy exports once, in lookup order for display.
    return sorted(set(globals()) | set(__all__))
