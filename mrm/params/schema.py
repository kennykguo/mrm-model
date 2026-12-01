# Look up device fields and check which inputs a particular experiment requires.
from __future__ import annotations

import difflib
from typing import Any, Callable, Iterable

from mrm.params.schema_catalog import (
    DELETED, ENUM_ALIASES, OPEN_PREFIXES, PRESET_FIELDS, SPECIAL_TOP, TOP_SECTIONS,
    Condition, Key, assembly_setting,
)
from mrm.params.units import UnitError, helper_split_unit_suffix

__all__ = ["Key", "SCHEMA", "OPEN_PREFIXES", "SPECIAL_TOP", "DELETED", "ENUM_ALIASES", "TOP_SECTIONS",
           "assembly_setting", "assembly_register_keys", "helper_is_open_field", "helper_suggest_fields",
           "helper_table_field", "validation_unit_suffixes", "validation_required_fields",
           "helper_enum_code", "helper_relation_members"]

SCHEMA: dict[str, Key] = {}


# Add a group of device fields as one change so an invalid extension cannot leave half a schema.
def assembly_register_keys(
    keys: Iterable[Key],  # keys = additions (1) - field declarations to add to the active registry - type Iterable[Key]
) -> (
    None  # return = None - register every new field or raise ValueError before changing the registry - type None
):
    additions = {}
    # A new field must be unique both inside this group and among the declarations already loaded.
    for key in keys:
        # Two meanings for one path make the same YAML input ambiguous.
        if key.path in SCHEMA or key.path in additions:
            raise ValueError(f"schema key {key.path!r} registered twice")
        additions[key.path] = key
    SCHEMA.update(additions)


assembly_register_keys(PRESET_FIELDS)


# Identify fields whose nested structure is checked by the subsystem that consumes them.
def helper_is_open_field(
    path: str,  # path = field (1) - full dotted device or experiment key - type str
) -> (
    bool  # return = delegated (1) - whether this field or its parent has an open schema - type bool
):
    # Include a dot in the prefix so a sibling sharing only the first letters still needs its own declaration.
    return any(path == prefix or path.startswith(prefix + ".") for prefix in OPEN_PREFIXES)


# Suggest existing keys close to an unrecognized input name.
def helper_suggest_fields(
    path: str,  # path = requested (1) - unknown field supplied by an experiment or preset - type str
    n: int = 3,  # n = count (1) - maximum number of suggested names - type int
) -> (
    list[str]  # return = suggestions (1) - similar registered paths with whole-path matches first - type list[str]
):
    # Retired keys have their own migration messages, including the reason for the change.
    if path in DELETED:
        return []
    keys = list(SCHEMA)
    out = difflib.get_close_matches(path, keys, n=n, cutoff=0.75)
    parent, _, last = path.rpartition(".")
    siblings = [key.rpartition(".")[2] for key in keys if key.rpartition(".")[0] == parent]
    # Searching nearby field names also catches a typo hidden by a long shared parent path.
    for candidate in difflib.get_close_matches(last, siblings, n=n, cutoff=0.6):
        # A root-level name has no prefix or separator.
        candidate_path = f"{parent}.{candidate}" if parent else candidate
        # Preserve the priority of whole-path matches when both searches find the same field.
        if candidate_path not in out:
            out.append(candidate_path)
    return out[:n]


# Find the declaration of one column inside a table-valued device field.
def helper_table_field(
    table_key: Key,  # table_key = table (1) - declaration containing the permitted row fields - type Key
    name: str,  # name = column (1) - local column name or its declared path - type str
) -> (
    Key | None  # return = field (1) - matching column declaration or None for an unknown column - type Key or None
):
    # Tables define their columns locally, so a like-named column of another table has no bearing here.
    for field in table_key.fields:
        # A declared full path and its final component identify the same local column.
        if field.helper_field_name == name or field.path == name:
            return field
    return None


# Report unsupported unit suffixes in all registered fields and table columns.
def validation_unit_suffixes() -> (
    list[str]  # return = issues (1) - field-specific suffix parsing errors - type list[str]
):
    errors = []
    # A table may have a unitless name and independently unit-bearing numeric columns.
    for key in SCHEMA.values():
        # A table's own field and its columns all use the same unit grammar.
        for field in (key, *key.fields):
            # Parsing checks suffix grammar while leaving dimensionless names valid.
            try:
                helper_split_unit_suffix(field.path)
            except UnitError as error:
                # A short column name needs the enclosing table for a reader to locate it.
                location = "" if field is key else f"{key.path}[]: "
                errors.append(f"{location}{error}")
    return errors


# Find missing inputs and incompatible settings for the device the experiment will actually use.
def validation_required_fields(
    get: Callable[[str], Any],  # get = lookup (1) - supplies each resolved switch value, or None when absent - type Callable
    present: set[str],  # present = supplied (1) - field paths explicitly supplied by the merged input - type set[str]
) -> (
    list[str]  # return = issues (1) - diagnostics for required or forbidden fields in this configuration - type list[str]
):
    errors = []
    # Each physical field can be unconditionally required or controlled by another hardware setting.
    for key in SCHEMA.values():
        is_set = key.path in present
        # A derived quantity is supplied by an equation and needs no preset value.
        if key.required and not is_set and not key.derived_only:
            errors.append(f"missing required key {key.path!r} ({key.doc})")
        # A conditional input is mandatory only for devices that enable all its prerequisite settings.
        if key.required_if and _helper_matches_condition(key.required_if, get) and not is_set:
            condition_text = ", ".join(f"{p} in {list(v)}" for p, v in key.required_if)
            errors.append(f"missing key {key.path!r}: required when {condition_text}")
        # A forbidden input would specify hardware incompatible with the selected settings.
        if key.forbidden_if and _helper_matches_condition(key.forbidden_if, get) and is_set:
            condition_text = ", ".join(f"{p} in {list(v)}" for p, v in key.forbidden_if)
            errors.append(f"key {key.path!r} is forbidden when {condition_text}")
    return errors


# Encode a hardware setting in the integer array used for the worlds in a simulation.
def helper_enum_code(
    path: str,  # path = field (1) - path of a registered enum setting - type str
    value: Any,  # value = selection (1) - actual enum member to encode for this world - type Any
) -> (
    int  # return = code (1) - zero-based position of the member in the declared enum - type int
):
    return SCHEMA[path].enum.index(value)


# List device inputs linked by a named physical relation.
def helper_relation_members(
    name: str,  # name = relation (1) - registered relation identifier such as R3_geometry - type str
) -> (
    list[str]  # return = fields (1) - full field paths that declare membership in this relation - type list[str]
):
    return [key.path for key in SCHEMA.values() if name in key.relation]


# Evaluate a compound requirement against the resolved settings of this particular device.
def _helper_matches_condition(
    cond: Condition,  # cond = requirements (1) - paths paired with the values that satisfy each condition - type Condition
    get: Callable[[str], Any],  # get = lookup (1) - function returning a resolved setting or None when absent - type Callable
) -> (
    bool  # return = matches (1) - whether every required setting has an allowed value - type bool
):
    # Requirements in one group apply simultaneously to the same physical device.
    for path, values in cond:
        value = get(path)
        # A setting omitted by the author may still have a declared default.
        if value is None:
            key = SCHEMA.get(path)
            # Unknown fields have no default to satisfy the requirement.
            value = key.default if key is not None else None
        # One mismatch is enough to rule out this combination of settings.
        if value not in values:
            return False
    return True
