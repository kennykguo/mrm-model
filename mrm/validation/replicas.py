# Match a published target to the measurement performed on the simulated device.
# The named protocols in measurements/ use the target conditions, such as optical power and heater bias.
# REPLICAS maps each name in the target files to one calculation. assembly_target_prediction returns its value and conditions.
# assembly_prediction_records repeats those protocols for the requested targets. io_write_predictions saves their comparisons.
# For independent thermal and optical studies start in measurements/offline.py.

# Run a named measurement protocol and compare its prediction with the target.
from __future__ import annotations

import dataclasses
import datetime
import warnings
import json
import sys
import platform
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any
import numpy as np
from mrm.sim.records.directories import io_pending_run_file
from mrm.sim.records.identity import io_git_identity
from mrm.validation import targets_io
from mrm.validation.target_measurements.types import Target

from mrm.validation.measurements.bank import physics_bank_gains, physics_bus_line_powers
from mrm.validation.measurements.channel_spacing import (
    physics_adjacent_order_penalty,
    physics_aggressor_trajectory,
    physics_order_hop_margin,
)
from mrm.validation.measurements.electro_optic import (
    physics_eo_bandwidth_at_bias,
    physics_laser_line_statistics,
    physics_pd_responsivity,
)
from mrm.validation.measurements.feasibility import physics_aggressor_feasibility
from mrm.validation.measurements.heater import (
    physics_cold_resonance_offset,
    physics_heater_power_per_fsr,
    physics_notch_er_vs_heater_v,
    physics_resonance_shift_vs_bias,
    physics_resonance_vs_heater_v,
    physics_tuning_range_at_v,
)
from mrm.validation.measurements.inputs import (
    LM_DLAMBDA_DT_M_PER_K,
    PREDICTIONS_PATH,
    PRESET_FOR_GENERATION,
    ReplicaBlocked,
    ReplicaResult,
    _assembly_blocked_result,
    _helper_jsonable,
    io_load_config,
    assembly_resolved_plant,
)
from mrm.validation.measurements.modulation import physics_apparent_shift_fixed_code, physics_reloma_map
from mrm.validation.measurements.offline import (
    physics_mode_solve_published_geometry,
    physics_self_heating_time_constant,
    physics_thermal_step_published_stack,
)
from mrm.validation.measurements.spectrum import physics_loaded_q_from_3db_width
from mrm.validation.measurements.stabilization import physics_bistability_sweep, physics_stabilizer_code_vs_t
from mrm.validation.measurements.static_ring import LockPoint, StaticRing
from mrm.validation.measurements.tracking import (
    LockRunRequest,
    helper_default_run_fn,
    physics_monitor_current_at_lock,
)

__all__ = [
    "ReplicaResult", "ReplicaBlocked", "StaticRing", "LockPoint", "LockRunRequest", "REPLICAS", "LM_DLAMBDA_DT_M_PER_K",
    "helper_default_run_fn", "assembly_resolved_plant", "io_load_config", "helper_preset_for", "physics_bank_gains", "physics_bus_line_powers", "assembly_target_prediction",
    "assembly_prediction_records", "io_write_predictions", "PREDICTIONS_PATH",
    "physics_notch_er_vs_heater_v", "physics_loaded_q_from_3db_width", "physics_tuning_range_at_v", "physics_reloma_map", "physics_monitor_current_at_lock",
    "physics_stabilizer_code_vs_t", "physics_apparent_shift_fixed_code", "physics_bistability_sweep", "physics_heater_power_per_fsr",
    "physics_resonance_vs_heater_v", "physics_resonance_shift_vs_bias", "physics_cold_resonance_offset", "physics_eo_bandwidth_at_bias",
    "physics_pd_responsivity", "physics_laser_line_statistics", "physics_aggressor_trajectory", "physics_mode_solve_published_geometry",
    "physics_self_heating_time_constant", "physics_thermal_step_published_stack", "physics_adjacent_order_penalty", "physics_order_hop_margin",
    "physics_aggressor_feasibility", "io_run_replicas_command",
]


# Registry, target runner, predictions file
# replica name (the ``replica`` field of a target) -> replica function
REPLICAS: dict[str, Callable[..., ReplicaResult]] = {
    "notch_er_vs_heater_v": physics_notch_er_vs_heater_v, "loaded_q_from_3db_width": physics_loaded_q_from_3db_width,
    "tuning_range_at_v": physics_tuning_range_at_v, "relOMA_map": physics_reloma_map,
    "monitor_current_at_lock": physics_monitor_current_at_lock, "stabilizer_code_vs_T": physics_stabilizer_code_vs_t,
    "apparent_shift_fixed_code": physics_apparent_shift_fixed_code, "bistability_sweep": physics_bistability_sweep,
    "heater_power_per_fsr": physics_heater_power_per_fsr, "resonance_vs_heater_v": physics_resonance_vs_heater_v,
    "resonance_shift_vs_bias": physics_resonance_shift_vs_bias, "cold_resonance_offset": physics_cold_resonance_offset,
    "eo_bandwidth_at_bias": physics_eo_bandwidth_at_bias, "pd_responsivity": physics_pd_responsivity,
    "laser_line_statistics": physics_laser_line_statistics, "aggressor_trajectory": physics_aggressor_trajectory,
    "mode_solve_published_geometry": physics_mode_solve_published_geometry,
    "self_heating_time_constant": physics_self_heating_time_constant,
    "thermal_step_published_stack": physics_thermal_step_published_stack, "adjacent_order_penalty": physics_adjacent_order_penalty,
    "order_hop_margin": physics_order_hop_margin, "aggressor_feasibility": physics_aggressor_feasibility,
}
# every replica named in the target files is implemented, and no other
assert set(REPLICAS) == set(targets_io.REPLICA_NAMES), set(targets_io.REPLICA_NAMES) ^ set(REPLICAS)


# the preset a target is replicated on - LIGHTMATTER_2025 bench numbers on `lightmatter_2025_single_ring_test_device`, the rest on `lightmatter_2026_eight_ring_transmitter`.
def helper_preset_for(
    target: Target,  # target = measurement (target units) - published measurement identified by its device generation - type Target
) -> str:  # return = preset (1) - device used for this generation when the caller supplies none - type str scalar
    return PRESET_FOR_GENERATION.get(str(getattr(target, "generation", "LIGHTMATTER_2026")), "lightmatter_2026_eight_ring_transmitter")


# Reproduce one published measurement under its recorded conditions and retain the outcome.
def assembly_target_prediction(
    target: Target,  # target = measurement (target units) - registered protocol, measurement conditions and published tolerance - type Target
    plant: Any = None,  # plant = device (mixed units) - preset, Config or realized bank to measure, defaulting to the target's generation - type Any
    **kw: Any,  # kw = conditions (protocol units) - explicit conditions passed to the named measurement - type Any
) -> ReplicaResult:  # return = prediction (target units) - protocol value, conditions and any reason it could not be measured - type ReplicaResult
    fn = REPLICAS[target.replica]
    # The generation recorded for a target selects the bench device unless the caller supplies one.
    plant = helper_preset_for(target) if plant is None else plant
    # Keep a solver’s convergence or fallback warnings with the measurement, including when the protocol stops early.
    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter("always")
        # The registry key is the measurement named in the frozen target file.
        try:
            res = fn(plant, target, **kw)
        except ReplicaBlocked as e:
            # A missing input leaves the prediction unknown and must remain visible in the report.
            res = _assembly_blocked_result(target.replica, target, str(target.unit), str(e))
        except Exception as e:                                              # noqa: BLE001
            # Preserve a failed calculation so other targets can finish and the failure can be investigated.
            res = ReplicaResult(target.replica, None, str(target.unit), status="error", target_id=target.id,
                                notes=[f"{e.__class__.__name__}: {e}"])
    res.notes.extend(dict.fromkeys(f"{w.category.__name__}: {w.message}" for w in notices))
    res.target_id = target.id
    # Some protocols already record a more specific device identity.
    if res.conditions is not None and "preset" not in res.conditions and isinstance(plant, str):
        res.conditions["preset"] = plant
    return res


# True when a prediction has a NaN or inf leaf (the JSON file writes NaN as null, inf as "inf").
def _validation_nonfinite(
    x: Any,  # x = prediction (target units) - scalar, array or mapping produced by the protocol - type Any
) -> bool:  # return = nonfinite (1) - whether a numeric prediction contains a NaN or infinity - type bool scalar
    # A structured target can contain several separately measured numbers.
    if isinstance(x, Mapping):
        return any(_validation_nonfinite(v) for v in x.values())
    # Test numerical values before JSON turns a nonfinite result into a marker.
    try:
        return not bool(np.all(np.isfinite(np.asarray(x, dtype=float))))
    except (TypeError, ValueError):
        # A categorical result can be compared by label without a numeric finiteness test.
        return False


# targets_io.validation_score_prediction of an `ok` result as a dict (None when there is no value - {"error": ...} when it fails).
def _validation_evaluation(
    target: Target,  # target = measurement (target units) - published quantity and the rule for judging agreement - type Target
    res: ReplicaResult,  # res = prediction (target units) - value and status from the matching measurement procedure - type ReplicaResult
) -> dict | None:  # return = score (mixed units) - comparison details, error, or no score if the calculation did not return a value - type dict | None
    # A blocked or failed protocol supplies no quantitative comparison.
    if res.status != "ok" or res.value is None:
        return None
    # Use the target’s own units and tolerance to judge the returned value.
    try:
        ev = targets_io.validation_score_prediction(target, res.value)
    except Exception as e:                                              # noqa: BLE001
        # Keep the prediction visible even if it has the wrong shape for scoring.
        return {"error": f"{e.__class__.__name__}: {e}"}
    return dataclasses.asdict(ev)


# Produce one comparable JSON record for every requested target in the selected roles.
def assembly_prediction_records(
    roles: Sequence[str] = ("calibration", "validation", "bounds"),  # roles = registers (1) - target sets to read in order - type Sequence[str]
    *,
    ids: Sequence[str] | None = None,  # ids = targets (1) - selected measurement identifiers or all entries in those registers - type Sequence[str] | None
    plant_by_id: Mapping[str, Any] | None = None,  # plant_by_id = devices (mixed units) - supplied plant for a target that should use a custom device - type Mapping[str, Any] | None
    verbose: bool = False,  # verbose = progress (1) - print a status line after each prediction - type bool scalar
) -> list[dict]:  # return = records (target units) - measured values, predictions, scores, conditions and elapsed time by target - type list[dict]
    targets = [target for role in roles for target in targets_io.io_load_targets(role)]
    # A misspelt ID should be detected before running any of the other target protocols.
    if ids is not None:
        # Look up IDs across the requested roles so a calibration-only query stays isolated from held-out files.
        missing = set(ids) - {target.id for target in targets}
        # Reporting success for the matching subset would hide a skipped measurement.
        if missing:
            raise ValueError(f"unknown target IDs in the selected roles: {', '.join(sorted(missing))}")
        targets = [target for target in targets if target.id in ids]
    records = []
    # Run in register order so the saved table can be read beside the original targets.
    for target in targets:
        started = time.perf_counter()
        plant = (plant_by_id or {}).get(target.id)
        result = assembly_target_prediction(target, plant)
        # The generation default only identifies the device when the author did not supply a different plant.
        preset = helper_preset_for(target) if plant is None else getattr(plant, "name", None)
        # A caller may supply a preset name or an explicit file path instead of a loaded device.
        if isinstance(plant, (str, Path)):
            preset = str(plant)
        # The protocol may have resolved a device name from the supplied configuration.
        measured_on = (result.conditions or {}).get("preset") or preset
        record = {"id": target.id, "role": target.role, "target_status": target.status,
                  "scored": target.validation_scored, "replica": target.replica, "preset": measured_on,
                  "quantity": target.quantity, "unit": target.unit, "value": target.value, "sigma": target.sigma,
                  "tolerance": dict(target.tolerance), "replica_status": result.status, "predicted": result.value,
                  "predicted_nonfinite": result.status == "ok" and _validation_nonfinite(result.value),
                  "variants": result.variants, "conditions": result.conditions, "notes": result.notes,
                  "detail": result.detail, "evaluation": _validation_evaluation(target, result),
                  "runtime_s": round(time.perf_counter() - started, 2)}
        records.append(_helper_jsonable(record))
        # Long comparisons can report progress without changing the data stored for a target.
        if verbose:
            evaluation = record["evaluation"] or {}
            print(f"{target.id:8s} {result.status:8s} {evaluation.get('level', '-'):10s} {record['runtime_s']:7.1f}s",
                  flush=True)
    return records


# Save the selected measurements with their roles, actual device conditions and frozen target hashes.
def io_write_predictions(
    path: str | Path | None = None,  # path = output (1) - JSON destination or the default under runs/model-validation-results - type str | Path | None
    records: list[dict] | None = None,  # records = measurements (target units) - completed prediction records to publish or None to measure them now - type list[dict] | None
    **kw: Any,  # kw = selection (mixed units) - target IDs, roles or devices to use when running the measurements - type Any
) -> Path:  # return = output (1) - path of the complete prediction report - type Path
    # Keep generated results together. An explicit path can point to a particular experiment.
    path = Path(path) if path is not None else PREDICTIONS_PATH
    # Supplied records retain the observations the caller actually made.
    recs = assembly_prediction_records(**kw) if records is None else records
    identity = io_git_identity()
    # Preserve the short revision used by older reports. The git record carries the full revision and the working changes.
    short_commit = (identity.get("commit") or "")[:7] or None
    doc = {"schema": "mrm.validation.predictions/1",
           "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "git_commit": short_commit, "git": identity, "python": platform.python_version(),
           "frozen_sha256": {r: targets_io.io_file_sha256(r) for r in targets_io.FROZEN_ROLES},
           "note": "Each record identifies the measurement, the device and its conditions. Evaluation compares the "
                   "prediction with the target's declared tolerance.",
           "counts": {s: sum(1 for r in recs if r["replica_status"] == s) for s in ("ok", "blocked", "error")},
           "records": recs}
    # Publish a complete report even if another comparison is writing the same destination.
    path.parent.mkdir(parents=True, exist_ok=True)
    with io_pending_run_file(path) as pending:
        # Store strict JSON after converting any nonfinite values into their declared markers.
        pending.write_text(json.dumps(_helper_jsonable(doc), indent=1, allow_nan=False) + "\n", encoding="utf-8")
    return path


# `python -m mrm.validation.replicas [--ids CAL-1 VAL-1 ...] [--out PATH] [--list]`.
def io_run_replicas_command(
    argv: Sequence[str] | None = None,  # argv = arguments (1) - command-line options or None to use the process arguments - type Sequence[str] | None
) -> int:  # return = status (1) - zero after listing protocols or publishing the requested predictions - type int scalar
    import argparse
    ap = argparse.ArgumentParser(prog="python -m mrm.validation.replicas", description='``python -m mrm.validation.replicas [--ids CAL-1 VAL-1 ...] [--out PATH] [--list]``.')
    ap.add_argument("--ids", nargs="+", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--list", action="store_true", help="list the replicas and exit")
    ns = ap.parse_args(argv)
    # Listing shows the stable names used in target files without running any measurements.
    if ns.list:
        # Sort the names so the relevant protocol is easy to find.
        for k in sorted(REPLICAS):
            print(k)
        # A listing does not produce a prediction file.
        return 0
    # Give an invalid measurement selection the usual command-line error and exit status.
    try:
        p = io_write_predictions(ns.out, ids=ns.ids, verbose=True)
    except ValueError as exc:
        # A bad selector leaves the output untouched and tells the author which value to fix.
        ap.error(str(exc))
    print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(io_run_replicas_command())
