# Match a published target to the measurement performed on the simulated device.
# The named protocols in measurements/ use the target conditions, such as optical power and heater bias.
# REPLICAS maps each name in the target files to one calculation. run_target returns its value and conditions.
# predict_all repeats those protocols for the requested targets. write_predictions saves their comparisons.
# For independent thermal and optical studies start in measurements/offline.py.

# Run a named measurement protocol and compare its prediction with the target.
from __future__ import annotations

import dataclasses
import datetime
import json
import sys
import time
from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
from pathlib import Path
from typing import Any
import numpy as np
from mrm.validation import targets_io

from mrm.validation.measurements.aggressor import _aggressor_ratio as _aggressor_ratio, _aggressor_rises as _aggressor_rises, _calibrated_aggressor as _calibrated_aggressor
from mrm.validation.measurements.bank import bank_gains, bus_line_powers
from mrm.validation.measurements.channel_spacing import (
    adjacent_order_penalty, aggressor_trajectory, order_hop_margin,
)
from mrm.validation.measurements.electro_optic import (
    _eo_response as _eo_response, _eo_waveform as _eo_waveform, eo_bandwidth_at_bias, laser_line_statistics, pd_responsivity,
)
from mrm.validation.measurements.feasibility import aggressor_feasibility
from mrm.validation.measurements.heater import (
    cold_resonance_offset, heater_power_per_fsr, notch_er_vs_heater_v, resonance_shift_vs_bias,
    resonance_vs_heater_v, tuning_range_at_v,
)
from mrm.validation.measurements.inputs import (
    LM_DLAMBDA_DT_M_PER_K, PREDICTIONS_PATH, PRESET_FOR_GENERATION, ReplicaBlocked, ReplicaResult, _blocked as _blocked,
    _jsonable as _jsonable, load_config, resolve_plant,
)
from mrm.validation.measurements.modulation import (
    _fixed_drive_track as _fixed_drive_track, apparent_shift_fixed_code, relOMA_map,
)
from mrm.validation.measurements.offline import (
    mode_solve_published_geometry, self_heating_time_constant, thermal_step_published_stack,
)
from mrm.validation.measurements.operating_point import _bank_codes as _bank_codes, _code_stats as _code_stats, _median_stats as _median_stats
from mrm.validation.measurements.spectrum import loaded_q_from_3db_width
from mrm.validation.measurements.stabilization import bistability_sweep, stabilizer_code_vs_T
from mrm.validation.measurements.static_ring import LockPoint, StaticRing, _fsr_m as _fsr_m
from mrm.validation.measurements.tracking import (
    LockRunRequest, _dynamic_lock as _dynamic_lock, _scenario_bias as _scenario_bias, default_run_fn, monitor_current_at_lock,
)

__all__ = [
    "ReplicaResult", "ReplicaBlocked", "StaticRing", "LockPoint", "LockRunRequest", "REPLICAS", "LM_DLAMBDA_DT_M_PER_K",
    "default_run_fn", "resolve_plant", "load_config", "preset_for", "bank_gains", "bus_line_powers", "run_target",
    "predict_all", "write_predictions", "PREDICTIONS_PATH",
    "notch_er_vs_heater_v", "loaded_q_from_3db_width", "tuning_range_at_v", "relOMA_map", "monitor_current_at_lock",
    "stabilizer_code_vs_T", "apparent_shift_fixed_code", "bistability_sweep", "heater_power_per_fsr",
    "resonance_vs_heater_v", "resonance_shift_vs_bias", "cold_resonance_offset", "eo_bandwidth_at_bias",
    "pd_responsivity", "laser_line_statistics", "aggressor_trajectory", "mode_solve_published_geometry",
    "self_heating_time_constant", "thermal_step_published_stack", "adjacent_order_penalty", "order_hop_margin",
    "aggressor_feasibility", "main",
]


# Registry, target runner, predictions file
# replica name (the ``replica`` field of a target) -> replica function
REPLICAS: dict[str, Callable[..., ReplicaResult]] = {
    "notch_er_vs_heater_v": notch_er_vs_heater_v, "loaded_q_from_3db_width": loaded_q_from_3db_width,
    "tuning_range_at_v": tuning_range_at_v, "relOMA_map": relOMA_map,
    "monitor_current_at_lock": monitor_current_at_lock, "stabilizer_code_vs_T": stabilizer_code_vs_T,
    "apparent_shift_fixed_code": apparent_shift_fixed_code, "bistability_sweep": bistability_sweep,
    "heater_power_per_fsr": heater_power_per_fsr, "resonance_vs_heater_v": resonance_vs_heater_v,
    "resonance_shift_vs_bias": resonance_shift_vs_bias, "cold_resonance_offset": cold_resonance_offset,
    "eo_bandwidth_at_bias": eo_bandwidth_at_bias, "pd_responsivity": pd_responsivity,
    "laser_line_statistics": laser_line_statistics, "aggressor_trajectory": aggressor_trajectory,
    "mode_solve_published_geometry": mode_solve_published_geometry,
    "self_heating_time_constant": self_heating_time_constant,
    "thermal_step_published_stack": thermal_step_published_stack, "adjacent_order_penalty": adjacent_order_penalty,
    "order_hop_margin": order_hop_margin, "aggressor_feasibility": aggressor_feasibility,
}
# every replica named in the target files is implemented, and no other
assert set(REPLICAS) == set(targets_io.REPLICA_NAMES), set(targets_io.REPLICA_NAMES) ^ set(REPLICAS)


# the preset a target is replicated on - G25 bench numbers on `g25_test_vehicle`, the rest on `g26`.
def preset_for(target) -> str:
    return PRESET_FOR_GENERATION.get(str(getattr(target, "generation", "G26")), "g26")


# run the target's named replica on plant, or on preset_for(target) when plant is None.
# convert ReplicaBlocked to a blocked result.
# convert other exceptions raised by the replica to error results with their messages.
# attach the target ID and preset to the result.
def run_target(
    target,
    plant=None,
    **kw,
) -> ReplicaResult:
    fn = REPLICAS[target.replica]
    plant = preset_for(target) if plant is None else plant
    try:
        res = fn(plant, target, **kw)
    except ReplicaBlocked as e:
        res = _blocked(target.replica, target, str(target.unit), str(e))
    except Exception as e:                                              # noqa: BLE001
        res = ReplicaResult(target.replica, None, str(target.unit), status="error", target_id=target.id,
                            notes=[f"{e.__class__.__name__}: {e}"])
    res.target_id = target.id
    if res.conditions is not None and "preset" not in res.conditions and isinstance(plant, str):
        res.conditions["preset"] = plant
    return res


# True when a prediction has a NaN or inf leaf (the JSON file writes NaN as null, inf as "inf").
def _validation_nonfinite(x: Any) -> bool:
    if isinstance(x, Mapping):
        return any(_validation_nonfinite(v) for v in x.values())
    try:
        return not bool(np.all(np.isfinite(np.asarray(x, dtype=float))))
    except (TypeError, ValueError):
        return False


# targets_io.evaluate of an `ok` result as a dict (None when there is no value - {"error": ...} when it fails).
def _evaluation(
    target,
    res: ReplicaResult,
) -> dict | None:
    if res.status != "ok" or res.value is None:
        return None
    try:
        ev = targets_io.evaluate(target, res.value)
    except Exception as e:                                              # noqa: BLE001
        return {"error": f"{e.__class__.__name__}: {e}"}
    return dataclasses.asdict(ev)


# run the selected targets and return one JSON-compatible record per target.
# each record includes target values and tolerances, prediction, variants, conditions, notes, diagnostics and runtime in s.
# evaluation records targets_io.evaluate for information.
# the report does the scoring.
# JSON stores NaN as null.
# predicted_nonfinite marks an ok result with NaN or infinity so it remains identifiable as a failed prediction.
def predict_all(
    roles: Sequence[str] = ("calibration", "validation", "bounds"),
    *,
    ids: Sequence[str] | None = None,
    plant_by_id: Mapping[str, Any] | None = None,
    verbose: bool = False,
) -> list[dict]:
    recs = []
    for role in roles:
        for t in targets_io.load_targets(role):
            if ids is not None and t.id not in ids:
                continue
            t0 = time.time()
            plant = (plant_by_id or {}).get(t.id)
            res = run_target(t, plant)
            rec = {"id": t.id, "role": role, "target_status": t.status, "scored": t.scored, "replica": t.replica,
                   "preset": plant if isinstance(plant, str) else (res.conditions or {}).get("preset",
                                                                                          preset_for(t)),
                   "quantity": t.quantity, "unit": t.unit, "value": t.value, "sigma": t.sigma,
                   "tolerance": dict(t.tolerance), "replica_status": res.status, "predicted": res.value,
                   "predicted_nonfinite": res.status == "ok" and _validation_nonfinite(res.value),
                   "variants": res.variants, "conditions": res.conditions, "notes": res.notes,
                   "detail": res.detail, "evaluation": _evaluation(t, res),
                   "runtime_s": round(time.time() - t0, 2)}
            recs.append(_jsonable(rec))
            if verbose:
                ev = rec["evaluation"] or {}
                print(f"{t.id:8s} {res.status:8s} {ev.get('level', '-'):10s} {rec['runtime_s']:7.1f}s", flush=True)
    return recs


# write `latest_predictions.json` (schema `mrm.validation.predictions/1`) for the report generator.
def write_predictions(
    path: str | Path | None = None,
    records: list[dict] | None = None,
    **kw,
) -> Path:
    import platform
    path = Path(path) if path is not None else PREDICTIONS_PATH
    recs = predict_all(**kw) if records is None else records
    try:
        import subprocess
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=targets_io.REPO_DIR, capture_output=True,
                                text=True, timeout=10).stdout.strip() or None
    except Exception:                                                   # noqa: BLE001
        commit = None
    doc = {"schema": "mrm.validation.predictions/1",
           "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "git_commit": commit, "python": platform.python_version(),
           "frozen_sha256": {r: targets_io.file_sha256(r) for r in targets_io.FROZEN_ROLES},
           "note": "predictions of the replica protocols on the uncalibrated presets (no parameter was tuned to a "
                   "target); 'evaluation' is targets_io.evaluate for information, the report scores",
           "counts": {s: sum(1 for r in recs if r["replica_status"] == s) for s in ("ok", "blocked", "error")},
           "records": recs}
    path.write_text(json.dumps(_jsonable(doc), indent=1, allow_nan=False) + "\n")
    return path


# `python -m mrm.validation.replicas [--ids CAL-1 VAL-1 ...] [--out PATH] [--list]`.
def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m mrm.validation.replicas", description='``python -m mrm.validation.replicas [--ids CAL-1 VAL-1 ...] [--out PATH] [--list]``.')
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--list", action="store_true", help="list the replicas and exit")
    ns = ap.parse_args(argv)
    if ns.list:
        for k in sorted(REPLICAS):
            print(k)
        return 0
    p = write_predictions(ns.out, ids=ns.ids, verbose=True)
    print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
