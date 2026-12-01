# Resolve the nominal design values a model-based controller may use.
from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from mrm.control.knowledge import KnowledgeError, NominalView

# knowledge token (controller_interface.knowledge) that lets a controller realize the nominal design as its model
KNOWLEDGE_TOKEN = "model_nominal"

# finite-difference steps for the static slopes
_FD_TEMP_STEP_K = 2e-3          # ring / heater temperature step, K
_FD_DETUNING_STEP_M = 1e-13     # rigid detuning step, m (0.1 pm)
_FD_CODE_STEP = 8.0             # heater code step, codes


# the nominal model behind `cfg` - the model config of a `ControllerSpec.nominal` view (needs model_nominal, else KnowledgeError), or `cfg` itself (a Config - verification, the oracle).
def _model_config(cfg):
    return cfg.model_config() if isinstance(cfg, NominalView) else cfg


# Raise `KnowledgeError` unless every token of `required` is in `knowledge`.
def check_knowledge(knowledge: Iterable[str], required: Sequence[str] = (KNOWLEDGE_TOKEN,), who: str = "controller"
                    ) -> None:
    have = set(knowledge or ())
    missing = [t for t in required if t not in have]
    if missing:
        raise KnowledgeError(
            f"{who} needs controller_interface.knowledge to contain {missing} (it has {sorted(have)}): a model-based "
            f"controller realizes the nominal design (uncertainty nominal, variation off) as its model. Add it with "
            f"the override controller_interface.knowledge=[{', '.join(sorted(have | set(missing)))}]")


# nominal realize
_PLANT_PARAMS_CACHE: dict[str, Any] = {}      # config fingerprint -> nominal PlantParams (cleared above 16 entries)


# the config's fingerprint (the cache key), or None when it has none (then nothing is cached).
def _config_fingerprint(cfg) -> str | None:
    fingerprint = getattr(cfg, "fingerprint", None)
    return fingerprint() if callable(fingerprint) else None


# `realize(cfg, 1, uncertainty="nominal", variation="off")` (cached by the config fingerprint).
# the nominal design only - every `uncertainty` entry at its nominal choice, no per-device variation.
def nominal_plant_params(cfg):
    from mrm.params.realize import (
        realize,  # local import - the nominal design, never a sampled world
    )
    cfg = _model_config(cfg)
    key = _config_fingerprint(cfg)
    if key is not None and key in _PLANT_PARAMS_CACHE:
        return _PLANT_PARAMS_CACHE[key]
    pp = realize(cfg, 1, seeds=0, uncertainty="nominal", variation="off")
    if pp.thermal.system is None:
        raise ValueError("linearize needs the assembled thermal system (realize thermal_hook='auto')")
    if key is not None:
        if len(_PLANT_PARAMS_CACHE) > 16:
            _PLANT_PARAMS_CACHE.clear()
        _PLANT_PARAMS_CACHE[key] = pp
    return pp


# `cfg.si(key)` in SI, or `default` when the key is absent or `cfg` has no `si`.
def _cfg_si(cfg, key, default=None):
    si = getattr(cfg, "si", None)
    if callable(si):
        try:
            v = si(key, None)
        except Exception:      # noqa: BLE001 - an absent key in a strict schema
            v = None
        return default if v is None else v
    return default
