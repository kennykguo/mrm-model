# Resolve the nominal design values a model-based controller may use.
from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from mrm.core.device_inputs import helper_design_fingerprint, helper_design_getter
from mrm.control.knowledge import KnowledgeError, NominalView

# knowledge token (controller_interface.knowledge) that lets a controller realize the nominal design as its model
KNOWLEDGE_TOKEN = "model_nominal"

# finite-difference steps for the static slopes
_FD_TEMP_STEP_K = 2e-3          # ring / heater temperature step, K
_FD_DETUNING_STEP_M = 1e-13     # rigid detuning step, m (0.1 pm)
_FD_CODE_STEP = 8.0             # heater code step, codes


# the nominal model behind `cfg` - the model config of a `ControllerSpec.nominal` view (needs model_nominal, else KnowledgeError), or `cfg` itself (a Config - verification, the oracle).
def _helper_model_config(
    cfg: Any,  # cfg = design (mixed units) - controller nominal view or a configuration used directly by verification and the oracle - type NominalView or Config
) -> Any:  # return = model (mixed units) - filtered nominal model of a view, or the given configuration unchanged - type Config or mapping
    # a controller view releases only its filtered nominal model, whereas verification passes the configuration itself.
    return cfg.assembly_nominal_model_config() if isinstance(cfg, NominalView) else cfg


# Raise `KnowledgeError` unless every token of `required` is in `knowledge`.
def validation_knowledge_tokens(
    knowledge: Iterable[str],  # knowledge = granted tokens (1) - entries of controller_interface.knowledge - type Iterable[str]
    required: Sequence[str] = (KNOWLEDGE_TOKEN,),  # required = needed tokens (1) - tokens that must all be granted, model_nominal by default - type Sequence[str]
    who: str = "controller",  # who = caller (1) - name reported in the error message - type str
) -> None:  # return = None - returns when every required token is granted and raises KnowledgeError otherwise - type None
    have = set(knowledge or ())
    missing = [t for t in required if t not in have]
    # a model-based controller cannot realize its model, so the error names the override that grants the missing tokens.
    if missing:
        raise KnowledgeError(
            f"{who} needs controller_interface.knowledge to contain {missing} (it has {sorted(have)}): a model-based "
            f"controller realizes the nominal design (uncertainty nominal, variation off) as its model. Add it with "
            f"the override controller_interface.knowledge=[{', '.join(sorted(have | set(missing)))}]")


# nominal realize
_PLANT_PARAMS_CACHE: dict[str, Any] = {}      # config fingerprint -> nominal PlantParams (cleared above 16 entries)


# `assembly_device_worlds(cfg, 1, uncertainty="nominal", variation="off")` (cached by the config fingerprint).
# the nominal design only - every `uncertainty` entry at its nominal choice, no per-device variation.
def assembly_nominal_plant_params(
    cfg: Any,  # cfg = design (mixed units) - controller nominal view or configuration whose nominal model is realized - type NominalView or Config
) -> Any:  # return = nominal device (SI units) - one realized world with nominal uncertainty choices and no variation - type PlantParams
    from mrm.params.realize import (
        assembly_device_worlds,  # local import - the nominal design, never a sampled world
    )
    cfg = _helper_model_config(cfg)
    key = helper_design_fingerprint(cfg)
    # a design with the same fingerprint reuses the nominal world realized for it earlier.
    if key is not None and key in _PLANT_PARAMS_CACHE:
        return _PLANT_PARAMS_CACHE[key]
    pp = assembly_device_worlds(cfg, 1, seeds=0, uncertainty="nominal", variation="off")
    # linearization needs the assembled thermal system, which realization builds only with thermal_hook='auto'.
    if pp.thermal.system is None:
        raise ValueError("linearize needs the assembled thermal system (realize thermal_hook='auto')")
    # only a provider that can compute an identity may supply a key for cached model results.
    if key is not None:
        # the cache is cleared above 16 entries rather than growing with every distinct design.
        if len(_PLANT_PARAMS_CACHE) > 16:
            _PLANT_PARAMS_CACHE.clear()
        _PLANT_PARAMS_CACHE[key] = pp
    return pp


# `cfg.helper_value_in_si(key)` in SI, or `default` when the key is absent or `cfg` has no `si`.
def _helper_config_si_value(
    cfg: Any,  # cfg = design (mixed units) - configuration or controller nominal view that may offer an SI lookup - type Any
    key: str,  # key = path (1) - dotted configuration key such as scenario.ambient_c - type str
    default: Any = None,  # default = fallback (SI units) - value returned when the key or the SI lookup is absent - type Any
) -> Any:  # return = value (SI units) - configured value converted to SI, or default - type Any
    si = helper_design_getter(cfg, si=True)
    # a design without an SI lookup cannot convert the key, so the caller's fallback applies.
    if callable(si):
        # a strict schema raises for an absent key rather than returning the fallback.
        try:
            v = si(key, None)
        except Exception:      # noqa: BLE001 - an absent key in a strict schema
            # an absent key is treated like a key without a value.
            v = None
        # a key without a value falls back to the caller's default.
        return default if v is None else v
    return default
