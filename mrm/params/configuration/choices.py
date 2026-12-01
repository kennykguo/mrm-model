# Read explicit overrides and named choices when assembling a device from its preset.
from __future__ import annotations

from typing import Any, Iterable, Mapping

from mrm.params import schema
from mrm.params.configuration.definitions import ConfigError
from mrm.params.configuration.records import Config, UncertaintyEntry
from mrm.params.configuration.yaml_reader import io_read_yaml


# Convert command-line overrides into the same path-to-value mapping accepted by a Python experiment.
def helper_parse_overrides(
    overrides: Mapping[str, Any] | Iterable[str] | None,  # overrides = selections (mixed units) - paths and values or path=value arguments - type Mapping, Iterable[str] or None
) -> (
    dict[str, Any]  # return = values (mixed units) - replacement values in the units of their device keys - type dict[str, Any]
):
    # Omitted overrides preserve the values chosen by the preset.
    if overrides is None:
        return {}
    # A Python caller can supply structured values directly, including arrays and tables.
    if isinstance(overrides, Mapping):
        return dict(overrides)
    values = {}
    # Each command-line argument describes one independent setting or physical value.
    for argument in overrides:
        # The first equals sign separates the device path from a YAML value.
        if not isinstance(argument, str) or "=" not in argument:
            raise ConfigError(f"override {argument!r} must be 'path=value'")
        path, raw_value = argument.split("=", 1)
        path = path.strip()
        values[path] = _helper_enum_word(path, io_read_yaml(raw_value))
    return values


# Recover an enum word such as off when the YAML reader has interpreted it as a Boolean.
def _helper_enum_word(
    path: str,  # path = key (1) - dotted configuration path defining the permitted choices - type str scalar
    v: Any,  # v = decoded (mixed units) - value after reading the YAML argument - type Any
) -> (
    Any  # return = setting (mixed units) - unambiguous enum word or the original value - type Any
):
    # Only Boolean values lose an original word such as off or yes during YAML decoding.
    if not isinstance(v, bool):
        return v
    key = schema.SCHEMA.get(path)
    # Ordinary Boolean fields and enums explicitly admitting the Boolean already have the correct value.
    if key is None or key.type != "enum" or v in key.enum:
        return v
    # Interpret the Boolean in terms of the enum's own permitted spellings.
    spellings = ("on", "yes", "true") if v else ("off", "no", "false")
    matches = [word for word in key.enum if isinstance(word, str) and word.lower() in spellings]
    # Only one matching word establishes which value the author intended.
    return matches[0] if len(matches) == 1 else v


# Read named alternatives as text so a choice called off stays a name.
def _helper_parse_alternatives(
    alts: Mapping[str, str] | Iterable[str] | None,  # alts = selections (1) - mapping or path=name arguments supplied by the experiment - type Mapping, Iterable[str] or None
) -> (
    dict[str, str]  # return = choices (1) - chosen alternative for each overridden device path - type dict[str, str]
):
    # With no explicit choice the device keeps its preset selection.
    if alts is None:
        return {}
    # Python mappings already identify which path each name belongs to.
    if isinstance(alts, Mapping):
        return {str(path): str(name) for path, name in alts.items()}
    choices = {}
    # Command-line entries can independently pin different uncertain quantities.
    for argument in alts:
        # A choice must name the field it applies to.
        if not isinstance(argument, str) or "=" not in argument:
            raise ConfigError(f"alt {argument!r} must be 'path=name'")
        path, name = argument.split("=", 1)
        choices[path.strip()] = name.strip()
    return choices


# Translate historical setting words to their current spelling in both views of the resolved device.
def _helper_update_setting_names(
    cfg: Config,  # cfg = device (mixed units) - resolved configuration with its settings and evidence records - type Config
) -> (
    None  # return = None - update setting values and matching parameter leaves together - type None
):
    # Each setting has its own vocabulary of older spellings.
    for path, word_map in schema.ENUM_ALIASES.items():
        value = cfg.settings.get(path)
        # Leave a current spelling or an unrelated value for normal schema validation.
        if isinstance(value, str) and value in word_map:
            cfg.settings[path] = word_map[value]
            leaf = cfg.setting_leaves.get(path)
            # Only settings represented by physical leaves have a second stored value.
            if leaf is not None:
                leaf.value = word_map[value]


# Expand each named device hypothesis into the physical changes made when a world draws it.
def _assembly_hypothesis_choices(
    entry: UncertaintyEntry,  # entry = uncertainty (mixed units) - registered hypothesis from the device preset - type UncertaintyEntry
) -> (
    dict[str, dict[str, Any]]  # return = choices (mixed units) - per-hypothesis mapping of target paths to selected values - type dict[str, dict[str, Any]]
):
    choices = entry.fields.get("choices")
    target = entry.fields.get("target")
    # A list of names is shorthand for alternatives of a single target.
    if isinstance(choices, list):
        # Without the common target a name refers to no device property.
        if not target:
            return {}
        # Each name selects the correspondingly named alternative of that target.
        return {str(choice): {target: str(choice)} for choice in choices}
    # A mapping can describe a hypothesis that changes several properties together.
    if isinstance(choices, dict):
        selections = {}
        # Preserve every named choice, including choices with no physical overrides.
        for choice, values in choices.items():
            # An explicit mapping can give each property its own value or alternative name.
            if isinstance(values, dict):
                selections[str(choice)] = dict(values)
            # A scalar value belongs to the target shared by all choices.
            elif target:
                selections[str(choice)] = {target: values}
            else:
                # An untargeted scalar has no device setting to update.
                selections[str(choice)] = {}
        # All choices now have explicit per-property mappings.
        return selections
    # Invalid or missing choice data have no selectable alternatives.
    return {}


# Attach the hypothesis evidence to a physical value written directly in a choice.
def packing_hypothesis_input(
    assignment: Any,  # assignment = selection (input units) - explicit value record or a bare experiment value - type Any
    entry: UncertaintyEntry,  # entry = hypothesis (1) - correlated device choice and its source declaration - type UncertaintyEntry
) -> (
    dict[str, Any]  # return = input (input units) - value, provenance, device generation and source for this choice - type dict[str, Any]
):
    # A full record can give this input stronger or weaker evidence than the hypothesis as a whole.
    record = assignment if isinstance(assignment, dict) else {"value": assignment}
    # Unspecified evidence belongs to this hypothesis. The original device value can have a different source.
    return {"value": record.get("value"), "provenance": record.get("provenance", entry.fields.get("provenance", "assumed")),
            "generation": record.get("generation", entry.fields.get("generation")), "source": record.get("source", entry.fields.get("source"))}
