# Decode parameter overrides and uncertainty choices from the experiment.
from __future__ import annotations

from typing import Any, Iterable, Mapping

from mrm.params import schema
from mrm.params.configuration.definitions import (
    ConfigError,
)
from mrm.params.configuration.records import (
    Config,
    UncertaintyEntry,
)
from mrm.params.configuration.yaml_reader import (
    yaml_load,
)


# normalize overrides — a dict {path — value} or strings "path=value" (value parsed as YAML).
def parse_overrides(overrides: Mapping[str, Any] | Iterable[str] | None) -> dict[str, Any]:
    if overrides is None:
        return {}
    if isinstance(overrides, Mapping):
        return dict(overrides)
    out = {}
    for s in overrides:
        if not isinstance(s, str) or "=" not in s:
            raise ConfigError(f"override {s!r} must be 'path=value'")
        k, v = s.split("=", 1)
        out[k.strip()] = _bool_as_enum_word(k.strip(), yaml_load(v))
    return out


# yAML 1.1 reads off / on / no / yes as booleans.
# for an enum setting whose words do not include the boolean but include exactly one word of that meaning, the word is meant — `--set experiment.variation=off` is 'off', not False.
# Other values are returned unchanged.
def _bool_as_enum_word(path: str, v: Any) -> Any:
    if not isinstance(v, bool):
        return v
    key = schema.lookup(path)
    if key is None or key.type != "enum" or v in key.enum:
        return v
    words = [w for w in key.enum if isinstance(w, str) and w.lower() in (("on", "yes", "true") if v else
                                                                         ("off", "no", "false"))]
    return words[0] if len(words) == 1 else v


# normalize alternatives — a dict {path — name} or strings "path=name".
def _parse_alts(alts: Mapping[str, str] | Iterable[str] | None) -> dict[str, str]:
    if alts is None:
        return {}
    if isinstance(alts, Mapping):
        return {str(k): str(v) for k, v in alts.items()}
    out = {}
    for s in alts:
        if "=" not in s:
            raise ConfigError(f"alt {s!r} must be 'path=name'")
        k, v = s.split("=", 1)
        out[k.strip()] = v.strip()
    return out


# replace a renamed enum word (schema.ENUM_ALIASES) with its new word, in the settings and their leaves.
def _apply_enum_aliases(cfg: Config) -> None:
    for path, word_map in schema.ENUM_ALIASES.items():
        v = cfg.settings.get(path)
        if isinstance(v, str) and v in word_map:
            cfg.settings[path] = word_map[v]
            leaf = cfg.setting_leaves.get(path)
            if leaf is not None:
                leaf.value = word_map[v]


# return each hypothesis choice as a mapping of paths to selections.
# normalize the short target-plus-list form into the same structure as the explicit choice mappings.
# selections can be alternative names or values.
def _hypothesis_choice_map(entry: UncertaintyEntry) -> dict[str, dict[str, Any]]:
    choices = entry.fields.get("choices")
    target = entry.fields.get("target")
    if isinstance(choices, list):
        if not target:
            return {}
        return {str(choice): {target: str(choice)} for choice in choices}
    if isinstance(choices, dict):
        out = {}
        for choice, selections in choices.items():
            if isinstance(selections, dict):
                out[str(choice)] = dict(selections)
            elif target:
                out[str(choice)] = {target: selections}
            else:
                out[str(choice)] = {}
        return out
    return {}
