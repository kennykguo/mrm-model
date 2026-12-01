# Resolve the preset, device realization and conditions for one measurement.
from __future__ import annotations

import dataclasses
import math
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any
import numpy as np
from mrm.units import C0
from mrm.validation import targets_io


# Lightmatter 2026 prints "~15 GHz/degC" at 1310 nm. This gives 85.86 pm/K for CAL-6 thermal sensitivity.
# export the slope in m/K for callers. Aggressor scenarios use the same conversion from resonance shift to degC
# in mrm.scenarios.calibrate.LM_DLAMBDA_DT_M_PER_K.
LM_DLAMBDA_DT_M_PER_K = 15e9 * (1310e-9) ** 2 / C0
# the predictions file that io_write_predictions writes and the report generator reads
PREDICTIONS_PATH = Path("runs") / "validation" / "predictions.json"
# preset each target generation is replicated on (G25 bench device vs the G26 bank)
PRESET_FOR_GENERATION = {"G25": "g25_test_vehicle", "G26": "g26", "Guide": "g26", "EVK100": "g26", "L20": "g26",
                         "M1000": "g26", "OCP": "g26", "OCI": "g26", "GF": "g26", "PAT": "g26", "none": "g26"}
# config key of the heater DAC full scale for each driver law (V, A, W)
_FULL_SCALE_KEY = {"voltage": "ring.heater.full_scale_v", "current": "ring.heater.full_scale_a",
                   "power": "ring.heater.full_scale_w"}


# results
# a replica lacks an artefact, controller or runner.
# the message identifies the missing input.
class ReplicaBlocked(RuntimeError):
    pass


# prediction and diagnostics for one target.
# value uses unit and the shape that targets_io.validation_score_prediction expects.
# a non-ok result has value None.
# status is ok, blocked for a missing input, or error for an exception caught by assembly_target_prediction.
# conditions records JSON-compatible assumptions.
# variants maps hypothesis labels to predictions with the same shape as value.
# detail holds intermediate results.
# notes holds free-text caveats.
@dataclasses.dataclass
class ReplicaResult:

    replica: str
    value: Any
    unit: str
    status: str = "ok"
    target_id: str | None = None
    conditions: dict = dataclasses.field(default_factory=dict)
    variants: dict = dataclasses.field(default_factory=dict)
    detail: dict = dataclasses.field(default_factory=dict)
    notes: list = dataclasses.field(default_factory=list)

    @property
    def validation_ok(self: ReplicaResult) -> bool:
        return self.status == "ok"

    # JSON-ready dict (numpy arrays and scalars converted).
    def packing_json_record(self: ReplicaResult) -> dict:
        return _helper_jsonable(dataclasses.asdict(self))


# convert numpy values to Python values for JSON.
# NaN becomes None.
# positive and negative infinity become the strings "inf" and "-inf".
def _helper_jsonable(x: Any) -> Any:
    if isinstance(x, Mapping):
        return {str(k): _helper_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_helper_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _helper_jsonable(x.tolist())
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if math.isfinite(v) else (None if math.isnan(v) else ("inf" if v > 0 else "-inf"))
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, Path):
        return str(x)
    return x


# a `blocked` result of replica `name` with the reason as its note.
def _assembly_blocked_result(
    name: str,
    target,
    unit: str,
    reason: str,
    **conditions,
) -> ReplicaResult:
    return ReplicaResult(name, None, unit, status="blocked", target_id=getattr(target, "id", None),
                         conditions=dict(conditions), notes=[reason])


# merge target.replica_args with the caller's keyword arguments.
# caller values win.
# keep an explicit None, such as p_in_dbm=None for zero optical power.
def _helper_replica_args(
    target,
    kw: Mapping[str, Any],
) -> dict:
    a = dict(getattr(target, "replica_args", None) or {})
    a.update(kw)
    return a


# the target's unit, or `default` without a target.
def _helper_target_unit(
    target,
    default: str,
) -> str:
    return str(getattr(target, "unit", None) or default)


# Plant resolution
# True for a realized PlantParams (duck-typed).
def _validation_is_plant_params(x) -> bool:
    return hasattr(x, "optics") and hasattr(x, "thermal") and hasattr(x, "batch")


# the file a Config was loaded from (the last one of its extends chain), for re-loading it with alts.
def _io_config_file(cfg) -> str | Path:
    f = Path(cfg.files[-1])
    if not f.is_absolute():
        f = targets_io.REPO_DIR / f
    return f


# load a Config from a preset, path or Config, with extra alternatives and overrides.
# reload an existing Config with its original alternatives and overrides retained.
# suppress artefact-fallback warnings here because cfg.warnings already records them.
def io_load_config(
    plant,
    *,
    alts: Mapping[str, str] | None = None,
    overrides: Mapping[str, Any] | None = None,
):
    from mrm import params
    if _validation_is_plant_params(plant):
        raise TypeError("a PlantParams cannot be re-loaded; pass a preset name or a Config")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if isinstance(plant, (str, Path)):
            if not alts and not overrides:
                return params.io_load_device(plant)
            return params.io_load_device(plant, overrides=dict(overrides or {}), alts=dict(alts or {}))
        if not alts and not overrides:
            return plant
        a = dict(plant.alts_applied)
        a.update(alts or {})
        o = dict(plant.overrides_applied)
        o.update(overrides or {})
        return params.io_load_device(_io_config_file(plant), overrides=o, alts=a)


# return (cfg, pp) from a preset, path or Config.
# a realized PlantParams returns (None, plant).
# defaults give one world, nominal uncertainty, no device variation and seed 0.
# alts pins hypotheses, for example {"uncertainty.heater.driver_mode": "current"}.
def assembly_resolved_plant(
    plant,
    *,
    batch: int = 1,
    uncertainty: str = "nominal",
    variation: str = "off",
    seeds=0,
    alts: Mapping[str, str] | None = None,
    overrides: Mapping[str, Any] | None = None,
):
    from mrm import params
    if _validation_is_plant_params(plant):
        if alts or overrides:
            raise TypeError("hypothesis alternatives need a preset name or a Config, not a PlantParams")
        return (
            None,
            plant,
        )
    cfg = io_load_config(plant, alts=alts, overrides=overrides)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pp = params.assembly_device_worlds(cfg, int(batch), seeds=seeds, uncertainty=uncertainty, variation=variation)
    return (
        cfg,
        pp,
    )


# Choice names of an `uncertainty` hypothesis entry (empty when absent).
def _helper_hypothesis_choices(
    cfg,
    entry: str,
) -> tuple[str, ...]:
    if cfg is None:
        return ()
    e = cfg.uncertainty.get(entry)
    if e is None:
        return ()
    fields = getattr(e, "fields", None) or {}
    ch = fields.get("choices") if isinstance(fields, Mapping) else None
    return tuple(ch) if ch else ()


# the plant part of `ReplicaResult.conditions` - preset, alternatives, overrides, batch, config hash and the number of artefact fallbacks.
def _packing_plant_record(
    cfg,
    pp,
) -> dict:
    return {"preset": getattr(cfg, "name", None) if cfg is not None else None,
            "alts": dict(getattr(cfg, "alts_applied", {}) or {}),
            "overrides": {k: _helper_jsonable(v) for k, v in (getattr(cfg, "overrides_applied", {}) or {}).items()},
            "batch": int(pp.batch), "config_hash": getattr(pp, "config_hash", None),
            "artefact_fallbacks": sum(1 for w in (getattr(cfg, "warnings", []) or []) if "fallback" in w)}
