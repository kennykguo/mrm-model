# limit each controller to the nominal design information its knowledge tokens permit.
# a controller may know design values but must not read a sampled world's offsets, Q, or heater efficiency.
# NominalView exposes only granted keys from the unsampled design through ControllerSpec.nominal.
# get returns config units.
# si returns SI values.
# reading an ungranted key raises KnowledgeError.
# helper_token_keys merges the coarse calibration.KNOWLEDGE_TOKENS and fine FINE_TOKENS vocabularies.
# model_nominal permits the full nominal model except experiment settings and scenario disturbances.
# it retains only the nominal ambient and bias operating point listed in MODEL_SCENARIO_KEYS.
# assembly_nominal_model_config returns that filtered model for nominal linearization with variation disabled.
# seeds and world choices could reconstruct hidden sampled parameters.
# filtering prevents that path and keeps the view's fingerprint independent of experiment seeds.
# the fingerprint includes granted tokens, released values and ranges, and the filtered model when model_nominal is granted.
from __future__ import annotations

from mrm.core.device_inputs import helper_design_getter

import hashlib
import json
from collections.abc import Iterable, Mapping
from typing import Any

from mrm.control.calibration import KNOWLEDGE_TOKENS

__all__ = ["KnowledgeError", "MODEL_NOMINAL", "FINE_TOKENS", "MODEL_EXCLUDED_PREFIXES", "MODEL_SCENARIO_KEYS",
           "helper_token_keys", "helper_released_keys", "NominalView", "assembly_knowledge_view"]

# the token that releases the whole nominal model (mrm.control.models.KNOWLEDGE_TOKEN)
MODEL_NOMINAL = "model_nominal"

# the fine vocabulary of the feedback-lock helpers - token -> the config keys it releases
# (docs/research/07_design_critique.md, 'Controller knowledge, Truth isolation, and an oracle baseline', names line_grid, ring_to_line, heater_r_nominal and dlambda_dt_nominal - the others are proposed in archive/docs/handoff/controllers_a.md).
# Re-exported as ``mrm.control.baselines.pi_lock.KNOWLEDGE_KEYS``.
FINE_TOKENS: dict[str, tuple[str, ...]] = {
    "heater_law": ("ring.heater.driver_mode", "ring.heater.full_scale_v", "ring.heater.full_scale_a",
                   "ring.heater.full_scale_w", "ring.heater.r_cold_ohm", "ring.heater.dac_bits"),
    "heater_r_nominal": ("ring.heater.r_cold_ohm",),
    "heater_efficiency": ("ring.heater.p_fsr_mw", "ring.optics.fsr_thz"),
    "dlambda_dt_nominal": ("ring.thermal.dlambda_dt_pm_per_k",),
    "linewidth": ("ring.optics.q_loaded",),
    "thermal_dynamics": ("ring.thermal.tau_fast_s", "ring.thermal.tau_slow_s", "ring.thermal.share_fast_frac"),
    "bias_efficiency": ("ring.junction.eff_at_0v_pm_per_v", "ring.junction.v_bi_v",
                        "ring.junction.depletion_exponent", "ring.junction.fill_fraction"),
}

# what model_nominal never releases - the experiment section (seeds, world choices - they rebuild the sampled worlds)
# and the scenario section (the disturbances a run will apply), except its nominal operating point below
MODEL_EXCLUDED_PREFIXES = ("experiment.", "scenario.")
# the scenario keys that model_nominal does release - the nominal operating point (ambient, bias)
MODEL_SCENARIO_KEYS = ("scenario.ambient_c", "scenario.bias_v", "scenario.bias_offset_v")


# the controller asked for nominal-model knowledge that controller_interface.knowledge does not grant.
class KnowledgeError(PermissionError):
    pass


# token -> the config keys it releases (both vocabularies merged - model_nominal is not listed - it releases the whole design but the excluded sections).
def helper_token_keys() -> dict[str, tuple[str, ...]]:  # return = released keys (1) - configuration keys released by each coarse or fine token - type dict[str, tuple[str, ...]]
    out: dict[str, tuple[str, ...]] = {}
    # each coarse token releases the configuration keys listed beside it.
    for token, (_, keys) in KNOWLEDGE_TOKENS.items():
        out[token] = tuple(keys)
    for token, keys in FINE_TOKENS.items():
        # a fine token adds its keys after any coarse keys of the same name, without repeating a key.
        out[token] = tuple(dict.fromkeys(out.get(token, ()) + tuple(keys)))
    return out


# the config keys the tokens of `knowledge` release (without model_nominal's whole design).
def helper_released_keys(
    knowledge: Iterable[str],  # knowledge = granted tokens (1) - entries of controller_interface.knowledge, or None for none - type Iterable[str]
) -> frozenset:  # return = released keys (1) - configuration keys released by the granted coarse and fine tokens - type frozenset
    keys_by_token = helper_token_keys()
    out: set[str] = set()
    # a token outside both vocabularies releases no keys.
    for token in knowledge or ():
        out.update(keys_by_token.get(token, ()))
    return frozenset(out)


# True for a key that even model_nominal never releases (experiment section, scenario beyond its op point).
def _validation_model_excluded(
    key: str,  # key = path (1) - dotted configuration key - type str
) -> bool:  # return = excluded (1) - True for experiment keys and scenario keys outside the nominal operating point - type bool
    return key.startswith(MODEL_EXCLUDED_PREFIXES) and key not in MODEL_SCENARIO_KEYS


# the tokens that release `key` (for the error message).
def _helper_who_releases(
    key: str,  # key = path (1) - dotted configuration key that a controller tried to read - type str
) -> list[str]:  # return = tokens (1) - sorted names of every token that releases key - type list[str]
    # the error message lists every token whose released keys include this key.
    return sorted(t for t, keys in helper_token_keys().items() if key in keys)


# `v` as plain JSON-able data (mappings, lists, numbers), for the fingerprint.
def _helper_plain_data(
    v: Any,  # v = value (config units) - design value, range or nested mapping to serialize - type Any
) -> Any:  # return = plain value (config units) - the same data as dictionaries with string keys, lists and numbers - type Any
    # JSON object keys must be strings, so nested mappings are converted key by key.
    if isinstance(v, Mapping):
        return {str(k): _helper_plain_data(x) for k, x in v.items()}
    # tuples and lists both serialize as JSON arrays.
    if isinstance(v, (list, tuple)):
        return [_helper_plain_data(x) for x in v]
    # arrays and NumPy scalars convert to native lists and numbers.
    if hasattr(v, "tolist"):
        return v.tolist()
    return v


# provide a token-filtered interface to the unsampled design.
# design is Config or a dotted-key mapping in config units.
# knowledge lists granted tokens.
# get and si reject ungranted keys.
# leaves returns only released parameter leaves and their ranges.
# assembly_nominal_model_config requires model_nominal.
# wrapping an existing view uses its underlying design and the new tokens, rather than retaining the previous token filter.
class NominalView:

    __slots__ = ("_design", "_knowledge", "_keys", "_model", "_model_cfg", "_fp")

    # record the underlying design, the granted tokens and the keys those tokens release.
    def __init__(
        self: NominalView,  # self = design (mixed units) - permitted nominal device values exposed to the controller - type NominalView
        design: Any,  # design = design (config units) - Config, dotted-key mapping or an existing view of either - type Any
        knowledge: Iterable[str] = (),  # knowledge = granted tokens (1) - entries of controller_interface.knowledge - type Iterable[str]
    ) -> None:  # return = None - the view is initialized in place - type None
        # wrapping an existing view uses its underlying design and the new tokens, rather than retaining the previous token filter.
        if isinstance(design, NominalView):
            design = design._design
        self._design = design
        self._knowledge = tuple(knowledge or ())
        self._model = MODEL_NOMINAL in self._knowledge
        self._keys = helper_released_keys(self._knowledge)
        # the filtered model and the fingerprint are computed on first use.
        self._model_cfg = None
        self._fp = None

    # access
    # report the knowledge tokens granted to this view.
    @property
    def helper_knowledge_tokens(
        self: NominalView,  # self = design (mixed units) - permitted nominal device values exposed to the controller - type NominalView
    ) -> tuple:  # return = granted tokens (1) - knowledge tokens in their granted order - type tuple
        return self._knowledge

    # True if a granted token releases `key`.
    def validation_key_released(
        self: NominalView,  # self = design (mixed units) - permitted nominal device values exposed to the controller - type NominalView
        key: str,  # key = path (1) - dotted configuration key - type str
    ) -> bool:  # return = released (1) - True when a granted token releases key - type bool
        # a coarse or fine token lists this key explicitly.
        if key in self._keys:
            return True
        # model_nominal releases the whole design except the experiment section and scenario disturbances.
        return self._model and not _validation_model_excluded(key)

    # Raise KnowledgeError, with the tokens that would release `key`, unless `key` is released.
    def _validation_require_released(
        self: NominalView,  # self = design (mixed units) - permitted nominal device values exposed to the controller - type NominalView
        key: str,  # key = path (1) - dotted configuration key that a controller tried to read - type str
    ) -> None:  # return = None - returns when key is released and raises KnowledgeError otherwise - type None
        # an unreleased key is refused with the tokens that would release it.
        if not self.validation_key_released(key):
            granting_tokens = _helper_who_releases(key)
            # seeds and world choices could reconstruct hidden sampled parameters, so no token releases them.
            if _validation_model_excluded(key):
                reason = ("the experiment section (seeds, world choices) and the scenario are never part of the nominal "
                       "design a controller may read")
            elif granting_tokens:
                # a coarse or fine token releases this key without the whole model.
                reason = f"grant one of {granting_tokens} (or {MODEL_NOMINAL}) in controller_interface.knowledge"
            else:
                # no named token lists this key, so only the whole nominal model releases it.
                reason = f"only {MODEL_NOMINAL} (the whole nominal model) releases it"
            # the error names the key, the granted tokens and the way to release it.
            raise KnowledgeError(f"spec.nominal: {key!r} is not released by controller_interface.knowledge "
                                 f"{list(self._knowledge)}: {reason}")

    # the design's value of a released key (config units, as the design's own `get`).
    def helper_device_value(
        self: NominalView,  # self = design (mixed units) - permitted nominal device values exposed to the controller - type NominalView
        key: str,  # key = path (1) - dotted configuration key - type str
        default: Any = None,  # default = fallback (config units) - value returned when the design has no lookup or no value - type Any
    ) -> Any:  # return = value (config units) - released design value or default - type Any
        self._validation_require_released(key)
        get = helper_design_getter(self._design)
        # a design without a native-unit lookup supplies only the fallback.
        if not callable(get):
            return default
        return get(key, default)

    # the design's value of a released key in SI.
    def helper_value_in_si(
        self: NominalView,  # self = design (mixed units) - permitted nominal device values exposed to the controller - type NominalView
        key: str,  # key = path (1) - dotted configuration key - type str
        default: Any = None,  # default = fallback (SI units) - value returned when the design has no value for key - type Any
    ) -> Any:  # return = value (SI units) - released design value converted to SI, or default - type Any
        self._validation_require_released(key)
        si = helper_design_getter(self._design, si=True)
        # a design with its own SI lookup performs the conversion itself.
        if callable(si):
            return si(key, default)
        # otherwise read the config-unit value and convert it here.
        value = self.helper_device_value(key, None)
        # a mapping entry carries its quantity under its value field.
        if isinstance(value, Mapping) and "value" in value:
            value = value["value"]
        # an absent value has no unit to convert.
        if value is None:
            return default
        from mrm.params.units import helper_to_si
        return helper_to_si(key, value)

    # the design's leaves of the released keys (a Config's `Leaf` objects, with their ranges).
    @property
    def leaves(
        self: NominalView,  # self = design (mixed units) - permitted nominal device values exposed to the controller - type NominalView
    ) -> dict:  # return = leaves (config units) - released parameter leaves with their ranges, keyed by configuration path - type dict
        design_leaves = getattr(self._design, "leaves", None)
        # a design without a leaf mapping has no parameter ranges to release.
        if not isinstance(design_leaves, Mapping):
            return {}
        return {k: v for k, v in design_leaves.items() if self.validation_key_released(k)}

    # return and cache the nominal model permitted by model_nominal.
    # remove experiment settings and scenario disturbances.
    # retain the nominal ambient/bias operating point.
    # raise KnowledgeError when model_nominal is absent, or TypeError for an unsupported design object.
    def assembly_nominal_model_config(
        self: NominalView,  # self = design (mixed units) - permitted nominal device values exposed to the controller - type NominalView
    ) -> Any:  # return = model (config units) - design without experiment settings or scenario disturbances - type Config or mapping
        # only model_nominal releases the whole nominal model.
        if not self._model:
            raise KnowledgeError(f"spec.nominal.model_config() needs {MODEL_NOMINAL!r} in controller_interface."
                                 f"knowledge (it has {list(self._knowledge)}); add it with the override "
                                 f"controller_interface.knowledge=[{', '.join([*self._knowledge, MODEL_NOMINAL])}]")
        # the filtered model is built once and cached.
        if self._model_cfg is None:
            design = self._design
            without = getattr(design, "packing_filtered_device", None) or getattr(design, "without", None)
            # a design that can filter itself removes the excluded sections and keeps the nominal operating point.
            if callable(without):
                self._model_cfg = without(MODEL_EXCLUDED_PREFIXES, keep=MODEL_SCENARIO_KEYS)
            elif isinstance(design, Mapping):
                # a dotted-key mapping is filtered key by key with the same exclusion rule.
                self._model_cfg = {k: v for k, v in design.items() if not _validation_model_excluded(str(k))}
            else:
                # any other design object offers no way to remove the excluded sections.
                raise TypeError(f"spec.nominal: cannot build the nominal model from {type(design).__name__}")
        return self._model_cfg

    # identity
    # return a cached 16-hex SHA-256 prefix for the tokens and information they release.
    # include released values and ranges.
    # with model_nominal, also include the filtered model's hash or serialized data.
    # experiment seeds and world choices do not enter the filtered model.
    def helper_device_fingerprint(
        self: NominalView,  # self = design (mixed units) - permitted nominal device values exposed to the controller - type NominalView
    ) -> str:  # return = fingerprint (1) - 16 hexadecimal characters of the SHA-256 digest - type str
        # the fingerprint is computed once and cached.
        if self._fp is None:
            body: dict[str, Any] = {"knowledge": sorted(self._knowledge)}
            # with model_nominal, also include the filtered model's hash or serialized data.
            if self._model:
                model = self.assembly_nominal_model_config()
                model_hash = getattr(model, "helper_device_fingerprint", None) or getattr(model, "hash", None)
                # a model with its own hash supplies it, and a plain mapping is serialized instead.
                body["model"] = model_hash() if callable(model_hash) else json.dumps(_helper_plain_data(model),
                    sort_keys=True, default=str)
            released_values = {}
            design_leaves = getattr(self._design, "leaves", None)
            # include released values and ranges in sorted key order.
            for k in sorted(self._keys):
                # a released key may be absent from this design.
                try:
                    value = helper_design_getter(self._design)(k, None)
                except Exception:      # noqa: BLE001 - a key this design does not carry
                    # an absent key contributes no value to the fingerprint.
                    value = None
                # only a key with a leaf in the design has a parameter range.
                parameter_range = getattr(design_leaves.get(k), "range", None) if isinstance(design_leaves,
                    Mapping) and k in design_leaves else None
                released_values[k] = [_helper_plain_data(value), _helper_plain_data(parameter_range)]
            # hash the sorted JSON form so equal content gives an equal fingerprint.
            body["released"] = released_values
            blob = json.dumps(body, sort_keys=True, default=str)
            self._fp = hashlib.sha256(blob.encode()).hexdigest()[:16]
        return self._fp

    # record the granted tokens and the fingerprint of the information they release.
    def packing_view_dict(
        self: NominalView,  # self = design (mixed units) - permitted nominal device values exposed to the controller - type NominalView
    ) -> dict:  # return = record (1) - knowledge token list and fingerprint string - type dict
        return {"knowledge": list(self._knowledge), "fingerprint": self.helper_device_fingerprint()}

    # Equal views - the same tokens over equal designs (a Config compares by identity).
    def __eq__(
        self: NominalView,  # self = design (mixed units) - permitted nominal device values exposed to the controller - type NominalView
        other: object,  # other = object (1) - value compared with this view - type object
    ) -> bool:  # return = equal (1) - True for the same tokens over equal designs - type bool
        # Python then tries the comparison defined by the other operand.
        if not isinstance(other, NominalView):
            return NotImplemented
        return self._knowledge == other._knowledge and (self._design is other._design
                                                        or self._design == other._design)

    # hash the granted tokens with the fingerprint of the information they release.
    def __hash__(
        self: NominalView,  # self = design (mixed units) - permitted nominal device values exposed to the controller - type NominalView
    ) -> int:  # return = hash (1) - Python hash of the tokens and fingerprint - type int
        # the tokens and the fingerprint of the released content identify the view.
        return hash((self._knowledge, self.helper_device_fingerprint()))

    # describe the granted tokens and the type of the underlying design.
    def __repr__(
        self: NominalView,  # self = design (mixed units) - permitted nominal device values exposed to the controller - type NominalView
    ) -> str:  # return = text (1) - readable summary of the view - type str
        return f"NominalView(knowledge={list(self._knowledge)}, design={type(self._design).__name__})"


# return design filtered by knowledge, or None for no design.
# reuse an existing view when tokens match exactly.
# otherwise apply the new tokens to its underlying design.
def assembly_knowledge_view(
    design: Any,  # design = design (config units) - Config, dotted-key mapping, existing view, or None - type Any
    knowledge: Iterable[str],  # knowledge = granted tokens (1) - entries of controller_interface.knowledge - type Iterable[str]
) -> NominalView | None:  # return = view (config units) - knowledge-filtered design, or None for no design - type NominalView or None
    # no design gives the controller no nominal view.
    if design is None:
        return None
    tokens = tuple(knowledge or ())
    # reuse an existing view when tokens match exactly.
    if isinstance(design, NominalView) and design.helper_knowledge_tokens == tokens:
        return design
    # otherwise apply the new tokens to its underlying design.
    return NominalView(design, tokens)
