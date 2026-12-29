# Resolve the preset, device realization and conditions for one measurement.
from __future__ import annotations

import dataclasses
import math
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
PREDICTIONS_PATH = Path("runs") / "model-validation-results" / "predictions.json"
# preset each target generation is replicated on (LIGHTMATTER_2025 bench device vs the LIGHTMATTER_2026 bank)
PRESET_FOR_GENERATION = {"LIGHTMATTER_2025": "lightmatter_2025_single_ring_test_device", "LIGHTMATTER_2026": "lightmatter_2026_eight_ring_transmitter", "Guide": "lightmatter_2026_eight_ring_transmitter", "EVK100": "lightmatter_2026_eight_ring_transmitter", "L20": "lightmatter_2026_eight_ring_transmitter",
                         "M1000": "lightmatter_2026_eight_ring_transmitter", "OCP": "lightmatter_2026_eight_ring_transmitter", "OCI": "lightmatter_2026_eight_ring_transmitter", "GF": "lightmatter_2026_eight_ring_transmitter", "PAT": "lightmatter_2026_eight_ring_transmitter", "none": "lightmatter_2026_eight_ring_transmitter"}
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

    # True when the replica produced a prediction, that is when its status is ok.
    @property
    def validation_ok(
        self: ReplicaResult,  # self = result (target units) - prediction, status and diagnostics for one target - type ReplicaResult
    ) -> bool:  # return = ok (1) - whether the status is ok and the value holds a prediction - type bool scalar
        return self.status == "ok"

    # JSON-ready dict (numpy arrays and scalars converted).
    def packing_json_record(
        self: ReplicaResult,  # self = result (target units) - prediction, status and diagnostics for one target - type ReplicaResult
    ) -> dict:  # return = record (target units) - every result field with numpy values converted for JSON - type dict
        # each field converts through the same JSON rules as nested values.
        return _helper_jsonable(dataclasses.asdict(self))


# convert numpy values to Python values for JSON.
# NaN becomes None.
# positive and negative infinity become the strings "inf" and "-inf".
def _helper_jsonable(
    x: Any,  # x = value (input units) - scalar, array, sequence or mapping recorded by a replica - type Any
) -> Any:  # return = value (input units) - the same content as JSON-compatible Python values - type Any
    # mappings keep their entries under string keys.
    if isinstance(x, Mapping):
        return {str(k): _helper_jsonable(v) for k, v in x.items()}
    # sequences become lists.
    if isinstance(x, (list, tuple)):
        return [_helper_jsonable(v) for v in x]
    # arrays convert through nested lists.
    if isinstance(x, np.ndarray):
        return _helper_jsonable(x.tolist())
    # numpy integers become Python integers.
    if isinstance(x, (np.integer,)):
        return int(x)
    # floats stay numbers when finite.
    if isinstance(x, (np.floating, float)):
        v = float(x)
        # NaN becomes None, and the infinities become the strings inf and -inf.
        return v if math.isfinite(v) else (None if math.isnan(v) else ("inf" if v > 0 else "-inf"))
    # numpy booleans become Python booleans.
    if isinstance(x, (np.bool_,)):
        return bool(x)
    # paths are recorded as strings.
    if isinstance(x, Path):
        return str(x)
    return x


# a `blocked` result of replica `name` with the reason as its note.
def _assembly_blocked_result(
    name: str,  # name = replica (1) - replica name recorded with the result - type str scalar
    target: targets_io.Target | None,  # target = measurement (target units) - target whose id is recorded, or None - type Target | None
    unit: str,  # unit = unit (1) - unit of the value the replica would have returned - type str scalar
    reason: str,  # reason = note (1) - missing input that blocks the replica - type str scalar
    **conditions: Any,  # conditions = conditions (mixed units) - JSON-compatible assumptions recorded with the result - type Any
) -> ReplicaResult:  # return = blocked (target units) - result with no value, status blocked and the reason as its note - type ReplicaResult
    # a non-ok result has value None, and its note identifies the missing input.
    return ReplicaResult(name, None, unit, status="blocked", target_id=getattr(target, "id", None),
                         conditions=dict(conditions), notes=[reason])


# merge target.replica_args with the caller's keyword arguments.
# caller values win.
# keep an explicit None, such as p_in_dbm=None for zero optical power.
def _helper_replica_args(
    target: targets_io.Target | None,  # target = measurement (target units) - target whose replica_args set the protocol, or None - type Target | None
    kw: Mapping[str, Any],  # kw = conditions (protocol units) - explicit conditions passed by the caller - type Mapping[str, Any]
) -> dict:  # return = args (protocol units) - replica_args updated by the caller's keywords - type dict
    a = dict(getattr(target, "replica_args", None) or {})
    a.update(kw)
    return a


# the target's unit, or `default` without a target.
def _helper_target_unit(
    target: targets_io.Target | None,  # target = measurement (target units) - target whose unit is reported, or None - type Target | None
    default: str,  # default = unit (1) - replica unit used without a target unit - type str scalar
) -> str:  # return = unit (1) - unit of the reported value - type str scalar
    # a target's own unit wins over the replica default.
    return str(getattr(target, "unit", None) or default)


# Plant resolution
# True for a realized PlantParams (duck-typed).
def _validation_is_plant_params(
    x: Any,  # x = plant (mixed units) - preset name, path, Config or realized bank passed as the plant - type Any
) -> bool:  # return = realized (1) - whether x has the optics, thermal and batch fields of a PlantParams - type bool scalar
    return hasattr(x, "optics") and hasattr(x, "thermal") and hasattr(x, "batch")


# the file a Config was loaded from (the last one of its extends chain), for re-loading it with alts.
def _io_config_file(
    cfg: Any,  # cfg = config (mixed units) - loaded configuration with its extends chain of files - type Config
) -> str | Path:  # return = file (1) - absolute path of the last file in the extends chain - type str | Path
    f = Path(cfg.files[-1])
    # a relative config file is located from the repository root.
    if not f.is_absolute():
        # join the repository root and the relative file.
        f = targets_io.REPO_DIR / f
    return f


# load a Config from a preset, path or Config, with extra alternatives and overrides.
# reload an existing Config with its original alternatives and overrides retained.
def io_load_config(
    plant: Any,  # plant = device (mixed units) - preset name, path or Config to load - type str, Path or Config
    *,
    alts: Mapping[str, str] | None = None,  # alts = choices (1) - named physical alternatives or hypothesis choices to pin - type Mapping[str, str] | None
    overrides: Mapping[str, Any] | None = None,  # overrides = replacements (field units) - physical values and settings held fixed by the experiment - type Mapping[str, Any] | None
) -> Any:  # return = device (mixed units) - validated physical inputs and sampling rules - type Config
    from mrm import params
    # a realized PlantParams cannot be re-loaded.
    if _validation_is_plant_params(plant):
        raise TypeError("a PlantParams cannot be re-loaded; pass a preset name or a Config")
    # A preset name or path identifies the input to load.
    if isinstance(plant, (str, Path)):
        # without alternatives or overrides the preset loads as written.
        if not alts and not overrides:
            return params.io_load_device(plant)
        # otherwise the preset loads with the extra alternatives and overrides.
        return params.io_load_device(plant, overrides=dict(overrides or {}), alts=dict(alts or {}))
    # an existing Config without extras is returned unchanged.
    if not alts and not overrides:
        return plant
    # reload an existing Config with its original alternatives and overrides retained.
    a = dict(plant.alts_applied)
    a.update(alts or {})
    o = dict(plant.overrides_applied)
    o.update(overrides or {})
    # the caller's alternatives and overrides win over the retained ones.
    return params.io_load_device(_io_config_file(plant), overrides=o, alts=a)


# return (cfg, pp) from a preset, path or Config.
# a realized PlantParams returns (None, plant).
# defaults give one world, nominal uncertainty, no device variation and seed 0.
# alts pins hypotheses, for example {"uncertainty.heater.driver_mode": "current"}.
def assembly_resolved_plant(
    plant: Any,  # plant = device (mixed units) - preset, Config or realized bank to measure - type Any
    *,
    batch: int = 1,  # batch = worlds (1) - number of distinct devices to assemble - type int scalar
    uncertainty: str = "nominal",  # uncertainty = design (1) - nominal, sample or lhs - type str scalar
    variation: str = "off",  # variation = fabrication (1) - off for nominal hardware or sample for fabricated devices - type str scalar
    seeds: int | np.ndarray | dict = 0,  # seeds = seeds (1) - base integer, vector of shape (worlds,) or separate device and uncertainty streams, where worlds counts devices - type int | np.ndarray | dict
    alts: Mapping[str, str] | None = None,  # alts = choices (1) - named physical alternatives or hypothesis choices to pin - type Mapping[str, str] | None
    overrides: Mapping[str, Any] | None = None,  # overrides = replacements (field units) - physical values and settings held fixed by the experiment - type Mapping[str, Any] | None
) -> tuple[
    Any,  # return[0] = cfg (mixed units) - loaded configuration, or None for a realized PlantParams - type Config or None
    Any,  # return[1] = pp (SI units) - ring, laser and hardware inputs of every world - type PlantParams
]:
    from mrm import params
    # a realized PlantParams returns (None, plant).
    if _validation_is_plant_params(plant):
        # hypothesis alternatives need a preset name or a Config to re-load.
        if alts or overrides:
            raise TypeError("hypothesis alternatives need a preset name or a Config, not a PlantParams")
        # a realized bank has no Config.
        return (
            None,
            plant,
        )
    cfg = io_load_config(plant, alts=alts, overrides=overrides)
    pp = params.assembly_device_worlds(cfg, int(batch), seeds=seeds, uncertainty=uncertainty, variation=variation)
    return (
        cfg,
        pp,
    )


# Choice names of an `uncertainty` hypothesis entry (empty when absent).
def _helper_hypothesis_choices(
    cfg: Any,  # cfg = config (mixed units) - loaded configuration, or None for a realized bank - type Config or None
    entry: str,  # entry = name (1) - uncertainty entry such as heater.driver_mode - type str scalar
) -> tuple[str, ...]:  # return = choices (1) - choice names of the entry, empty when absent - type tuple[str, ...]
    # a realized bank without a Config has no hypothesis entries.
    if cfg is None:
        return ()
    e = cfg.uncertainty.get(entry)
    # an absent entry has no choices.
    if e is None:
        return ()
    fields = getattr(e, "fields", None) or {}
    # only a mapping of fields can name choices.
    ch = fields.get("choices") if isinstance(fields, Mapping) else None
    # an entry without listed choices gives an empty tuple.
    return tuple(ch) if ch else ()


# the plant part of `ReplicaResult.conditions` - preset, alternatives, overrides, batch, config hash and the number of artefact fallbacks.
def _packing_plant_record(
    cfg: Any,  # cfg = config (mixed units) - loaded configuration, or None for a realized bank - type Config or None
    pp: Any,  # pp = bank (SI units) - realized devices whose batch size and config hash are recorded - type PlantParams
) -> dict:  # return = record (1) - preset, alternatives, overrides, batch, config hash and artefact fallback count - type dict
    # A prebuilt bank may have no Config. Save any known input substitutions with the measurement they affect.
    return {"preset": getattr(cfg, "name", None) if cfg is not None else None,
            "alts": dict(getattr(cfg, "alts_applied", {}) or {}),
            "overrides": {k: _helper_jsonable(v) for k, v in (getattr(cfg, "overrides_applied", {}) or {}).items()},
            "batch": int(pp.batch), "config_hash": getattr(pp, "config_hash", None),
            "device_warnings": list(getattr(cfg, "warnings", [])),
            "artefact_fallbacks": sum(1 for w in (getattr(cfg, "warnings", []) or []) if "fallback" in w)}
