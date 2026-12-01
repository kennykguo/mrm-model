# Route the author's overrides to the device or the experiment and record them for replay.
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from mrm.params.configuration.choices import _helper_enum_word
from mrm.params.configuration.serialization import _packing_device_value
from mrm.sim.experiments.settings import (
    ExperimentError, _EXTENSION_BY_NAME, _helper_external_option, _validation_experiment_key, _validation_option_value,
)


# Record an override in the path=value form accepted by both the command line and a replay.
def packing_override_argument(
    path: str,  # path = field (1) - dotted device or run setting to override - type str scalar
    value: Any,  # value = replacement (field units) - decoded value the author supplied - type Any
) -> str:  # return = argument (1) - field and JSON value that can be read back as YAML - type str scalar
    # Quoting strings preserves values such as "001" when the argument is later parsed as YAML.
    try:
        encoded = json.dumps(_packing_device_value(value), allow_nan=False)
    except ValueError as exc:
        # JSON has no representation for a nonfinite number. Replacing it with null could silently choose a default.
        raise ExperimentError(f"override {path!r} needs finite numeric values") from exc
    return f"{path}={encoded}"


# Set a nested runner option, such as the ring list in one recording request.
def _packing_insert_option(
    options: dict,  # options = tree (mixed units) - destination for the runner's settings - type dict
    parts: Sequence[str],  # parts = keys (1) - successive field names below the experiment heading - type Sequence[str]
    value: Any,  # value = replacement (field units) - value assigned to the final key - type Any
) -> None:  # return = None - write the replacement into the supplied options mapping - type None
    parent = options
    # A dotted name can pass through several groups of settings.
    for part in parts[:-1]:
        parent = parent.setdefault(part, {})
        # Two overrides cannot use the same prefix as both a group and a scalar.
        if not isinstance(parent, dict):
            raise ExperimentError(f"cannot set {'.'.join(parts)}: {part} is not a mapping")
    parent[parts[-1]] = value


# Send each override to the component that validates and applies it.
def packing_routed_overrides(
    overrides: Mapping[str, Any],  # overrides = selections (mixed units) - decoded values keyed by dotted input path - type Mapping[str, Any]
) -> tuple[
    list[str],  # return[0] = device (mixed units) - ordered path=value arguments for the parameter loader - type list[str]
    dict,  # return[1] = run_settings (mixed units) - nested experiment controls such as scoring and recording - type dict
]:
    device = []
    options = {}
    # Keep declaration order so the saved arguments reproduce the same sequence of replacements.
    for path, requested in overrides.items():
        parts = path.split(".")
        value = _helper_enum_word(path, requested)
        is_experiment_key = len(parts) >= 2 and parts[0] == "experiment"
        # Diagnose a misspelt run option at the point where the user supplied it.
        if is_experiment_key:
            _validation_experiment_key(parts[1], f"override {path!r}")
            # A whole option can be type-checked immediately. Nested pieces are checked after merging.
            if len(parts) == 2 and parts[1] in _EXTENSION_BY_NAME:
                _validation_option_value(_EXTENSION_BY_NAME[parts[1]], value)
        # Runner-only options do not belong in the physical device schema.
        if is_experiment_key and _helper_external_option(parts[1]):
            _packing_insert_option(options, parts[1:], value)
        else:
            # Device properties and shared settings use the parameter loader's normal unit and range checks.
            device.append(packing_override_argument(path, value))
    return (
        device,
        options,
    )


# Keep the original order and YAML types of the arguments stored in the run manifest.
def packing_override_arguments(
    overrides: Mapping[str, Any],  # overrides = selections (mixed units) - decoded replacements to apply again on a rerun - type Mapping[str, Any]
) -> list[str]:  # return = arguments (mixed units) - ordered path=value strings for the experiment loader - type list[str]
    return [packing_override_argument(path, value) for path, value in overrides.items()]
