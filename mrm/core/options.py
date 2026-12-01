# Read open experiment settings from nested YAML maps or dotted command-line overrides.
from __future__ import annotations

from collections.abc import Mapping, Sequence
from operator import methodcaller
from typing import Any


_ABSENT = object()


# Find the first field of a path, respecting an existing literal key such as a Python builder's dotted module name.
def _helper_option_head(
    values: Mapping[str, Any],  # values = branch (mixed units) - option values at this level in the experiment configuration - type Mapping[str, Any]
    path: str,  # path = key (1) - remaining dotted input path - type str scalar
) -> (
    str  # return = field (1) - longest existing field at the start of the path or its first new segment - type str scalar
):
    # An exact match gives a literal dotted key precedence over interpreting those dots as further nesting.
    if path in values:
        # This field already identifies the complete request.
        return path
    # Match whole fields only. The separating dot distinguishes a parent from a similarly named sibling.
    candidates = (key for key in values if isinstance(key, str) and path.startswith(key + "."))
    # A longer matching key consumes more of the path and preserves any dots that belong to the key itself.
    return max(candidates, key=len, default=path.partition(".")[0])


# Replace one setting, copying only its enclosing dictionaries so the source preset keeps its original values.
def assembly_option_override(
    values: Mapping[str, Any],  # values = base (mixed units) - option mapping before applying this replacement - type Mapping[str, Any]
    path: str,  # path = key (1) - dotted option path relative to this mapping - type str scalar
    value: Any,  # value = replacement (option units) - new value, including a complete nested mapping when supplied - type Any
) -> (
    dict[str, Any]  # return = updated (mixed units) - option mapping containing the final replacement - type dict[str, Any]
):
    # A child override needs named fields even at the root of its option group.
    if not isinstance(values, Mapping):
        # Keeping the scalar would ignore the requested child. Replacing it would lose the original setting.
        raise ValueError(f"conflicting option path {path!r}: parent must be a mapping")
    key = _helper_option_head(values, path)
    updated = dict(values)
    # A complete field assignment replaces all earlier values beneath that field.
    if key == path:
        updated[key] = value
        # The requested leaf or entire group now has its replacement value.
        return updated
    branch = values.get(key, {})
    # A dotted child needs an enclosing mapping at each intermediate field.
    if not isinstance(branch, Mapping):
        # Descending through a scalar would discard a setting the experiment author supplied.
        raise ValueError(f"conflicting option path {path!r}: {key!r} contains a scalar")
    # Skip the matched prefix and its separating dot before descending to the remaining field.
    updated[key] = assembly_option_override(branch, path[len(key) + 1:], value)
    return updated


# Read the setting a complete experiment will use, including more specific dotted overrides on an existing mapping.
def helper_option_value(
    values: Mapping[str, Any],  # values = options (mixed units) - nested or dotted configuration fields - type Mapping[str, Any]
    path: str,  # path = key (1) - full dotted path relative to these settings - type str scalar
    default: Any = None,  # default = fallback (option units) - value to use for a missing setting - type Any
) -> (
    Any  # return = setting (option units) - selected value or assembled subtree from the supplied configuration - type Any
):
    key = _helper_option_head(values, path)
    value = values.get(key, _ABSENT)
    # A field can itself hold a mapping of more specific settings.
    if key != path:
        # A scalar has no child with the requested relative path.
        value = helper_option_value(value, path[len(key) + 1:], _ABSENT) if isinstance(value, Mapping) else _ABSENT
    # A trailing dot restricts overrides to children, so similarly spelled sibling names cannot match.
    prefix = path + "."
    children = {key[len(prefix):]: child for key, child in values.items() if isinstance(key, str) and key.startswith(prefix)}
    # A flat command-line spelling may supply settings beneath a group held in the YAML input.
    if children:
        # A group can start empty. A scalar at the same position would make the requested inputs incompatible.
        if value is _ABSENT:
            value = {}
        # A scalar and a child cannot occupy the same option at once.
        if not isinstance(value, Mapping):
            # Silently discarding either would change the experiment.
            raise ValueError(f"conflicting option path {path!r}: expected a mapping")
        # Apply complete subgroups before their individual overrides to retain all sibling settings.
        for relative in sorted(children, key=methodcaller("count", ".")):
            value = assembly_option_override(value, relative, children[relative])
    # Return the caller’s fallback only when neither a setting nor its descendants supplied a value.
    return default if value is _ABSENT else value


# Reconstruct an option tree used by scenario builders, controller settings and experiment overrides.
def packing_nested_options(
    values: Mapping[str, Any] | None,  # values = options (mixed units) - nested or dotted fields supplied by the experiment - type Mapping[str, Any] | None
    literal_keys: Sequence[str] = (),  # literal_keys = names (1) - first-level field names whose dots belong to an import or parameter name - type Sequence[str]
) -> (
    dict[str, Any]  # return = options (mixed units) - merged option tree suitable for keyword arguments - type dict[str, Any]
):
    # An omitted option map means the builder will use its defaults.
    if values is None:
        # The empty set of keywords selects the builder’s declared defaults.
        return {}
    # A scalar cannot name any keyword arguments.
    if not isinstance(values, Mapping):
        # Keyword arguments need names, which a flat sequence or scalar cannot supply.
        raise ValueError("experiment options must be a mapping")
    result: dict[str, Any] = {}
    # Complete branches precede more specific dotted overrides. Parent maps keep siblings on deep updates.
    fields = {str(raw): value for raw, value in values.items()}
    # Sorting by nesting depth lets a specific option override a value inherited from a complete group.
    for path in sorted(fields, key=methodcaller("count", ".")):
        value = fields[path]
        # Modules in a custom builder name may contain dots. Reserve that complete name as the top-level key.
        for literal in literal_keys:
            # Match an entire field name or its descendants, preserving other optional builders as absent.
            if path == literal or path.startswith(literal + "."):
                result.setdefault(literal, {})
        # Expand dots appearing within a nested mapping using its own local keys.
        if isinstance(value, Mapping):
            value = packing_nested_options(value)
        result = assembly_option_override(result, path, value)
    return result
