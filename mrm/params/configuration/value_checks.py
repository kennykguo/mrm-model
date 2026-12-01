# Validate the values of device and experiment fields before allocating the physical arrays.
from __future__ import annotations

import difflib
import math
from typing import Any

import numpy as np

from mrm.params import schema
from mrm.params.schema_catalog import JUNCTION_POSITIVE_INPUTS
from mrm.params.configuration.records import Config
from mrm.params.units import helper_to_si


# Recognize a finite scalar suitable for a physical quantity.
def _validation_finite_number(
    value: Any,  # value = candidate (field units) - decoded scalar from a device field - type Any
) -> (
    bool  # return = valid (1) - whether the candidate is a finite, non-Boolean real number - type bool scalar
):
    # Python booleans inherit from integers, but enabling a setting supplies no physical magnitude.
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool) and math.isfinite(value)


# Check scalar and per-ring or per-line values before applying physical bounds.
def _validation_numeric_value(
    v: Any,  # v = candidate (field units) - scalar or flat sequence supplied by the preset - type Any
) -> (
    bool  # return = valid (1) - whether the value contains at least one finite number - type bool scalar
):
    # Every device element must have a finite magnitude before checking its physical range.
    if isinstance(v, (list, tuple)):
        return bool(v) and all(_validation_finite_number(value) for value in v)
    return _validation_finite_number(v)


# Check the closed physical range for a single value or every element of a list.
def _validation_within_bounds(
    v: Any,  # v = values (field units) - scalar or per-element values to compare - type Any
    lo: float,  # lo = minimum (field units) - smallest admissible value - type float scalar
    hi: float,  # hi = maximum (field units) - largest admissible value - type float scalar
) -> (
    bool  # return = valid (1) - whether all entries lie between the two limits inclusive - type bool scalar
):
    # Compare every ring or line in the field’s native units before combining their decisions.
    values = np.asarray(v, dtype=float)
    return bool(np.all(values >= lo) and np.all(values <= hi))


# Validate list or mapping records recursively so a diagnostic identifies the particular row and field.
def _validation_table_records(
    key: schema.Key,  # key = schema (1) - specification of the table and its allowed fields - type schema.Key
    v: Any,  # v = table (mixed units) - decoded records to validate - type Any
    where: str,  # where = location (1) - path of this table in the device document - type str scalar
    level_sizes: dict[str, int],  # level_sizes = counts (1) - known ring and laser-line counts - type dict[str, int]
    errs: list[str],  # errs = problems (1) - destination for the field diagnostics - type list[str]
) -> (
    None  # return = None - append each malformed row or field to the diagnostics - type None
):
    # List tables identify each record by its position in the device description.
    if key.table_kind == "list":
        # A different container has no row numbering defined by this schema.
        if not isinstance(v, list):
            errs.append(f"{where}: expected a list of records")
            # The table's row fields cannot be checked until the outer container is correct.
            return
        records = [(f"[{index}]", row) for index, row in enumerate(v)]
    # Named tables identify records by a key such as a channel or material name.
    elif key.table_kind == "map":
        # Reject a sequence where stable record names are required.
        if not isinstance(v, dict):
            errs.append(f"{where}: expected a mapping of records")
            # A record name is needed to locate each field in this table.
            return
        # Some maps permit arbitrary record contents.
        if not key.fields:
            return
        records = [(f".{name}", row) for name, row in v.items()]
    else:
        # A table with no specified record layout has no nested requirements.
        return
    # Collect errors for each record so one bad row does not hide problems in its neighbors.
    for tag, record in records:
        # Schema fields can be looked up only in a mapping.
        if not isinstance(record, dict):
            errs.append(f"{where}{tag}: expected a record mapping")
            # A malformed record leaves the other records independently checkable.
            continue
        # Nested tables and scalar entries use the same field rules as top-level values.
        for name, value in record.items():
            field = schema.helper_table_field(key, name)
            # Only fields defined by the table schema have a type and unit interpretation.
            if field is None:
                suggestions = difflib.get_close_matches(str(name), [item.helper_field_name for item in key.fields], n=1)
                # Offer a spelling hint only when a known field resembles the one supplied.
                hint = f" (did you mean {suggestions[0]!r}?)" if suggestions else ""
                errs.append(f"{where}{tag}: unknown field {name!r}{hint}")
            else:
                # Include the record key or row number in errors from deeper fields.
                _validation_field_value(field, value, f"{where}{tag}.{name}", level_sizes, errs)


# Check the decoded type and element count of one device field, collecting problems for the caller.
def _validation_field_value(
    key: schema.Key,  # key = schema (1) - declared type, granularity and allowed choices of this field - type schema.Key
    v: Any,  # v = value (field units) - YAML value or per-element list chosen by the device author - type Any
    where: str,  # where = path (1) - field path used in error messages - type str scalar
    level_sizes: dict[str, int],  # level_sizes = counts (1) - known ring and laser-line counts - type dict[str, int]
    errs: list[str],  # errs = problems (1) - destination for the configuration diagnostics - type list[str]
) -> (
    None  # return = None - append diagnostics for values inconsistent with the field schema - type None
):
    # Missing values may be supplied by a physical relation. Presence is checked separately.
    if v is None:
        return
    kind = key.type
    # A scalar applies to every element. An explicit array must give one value per ring or line.
    if kind in ("float", "int"):
        per_element = key.level in ("ring", "line") and isinstance(v, list)
        # A scalar follows the same numerical checks as each listed value.
        values = v if per_element else [v]
        expected = level_sizes.get(key.level)
        # A short list would otherwise give a value to only part of the bank.
        if per_element and expected is not None and len(values) != expected:
            errs.append(f"{where}: {key.level}-level list has {len(values)} values, expected {expected}")
        # Physical numbers must be finite, and integer registers must represent whole values.
        for value in values:
            # An integer-valued float is acceptable for a register, including 1.0 from a YAML document.
            if kind == "int" and not (_validation_finite_number(value) and int(value) == value):
                errs.append(f"{where}: expected an integer, got {value!r}")
            # Floating-point parameters also accept literal integer values in the specified unit.
            elif kind == "float" and not _validation_finite_number(value):
                errs.append(f"{where}: expected a number, got {value!r}")
            # A junction with zero active length or built-in potential has no finite calibrated voltage response.
            elif key.path in JUNCTION_POSITIVE_INPUTS and value <= 0:
                errs.append(f"{where}: {key.path} must be positive for the analytic junction response")
    # A switch must be stated as a Boolean before it can enable physical hardware.
    elif kind == "bool" and not isinstance(v, bool):
        errs.append(f"{where}: expected true/false, got {v!r}")
    # A named field needs its text representation.
    elif kind == "str" and not isinstance(v, str):
        errs.append(f"{where}: expected a string, got {v!r}")
    # Enum values are constrained by the current device model.
    elif kind == "enum" and v not in key.enum:
        # A field with one supported law may still occur in a historical device description.
        if len(key.enum) == 1:
            message = f"{where}: {v!r} is unsupported. The model uses {key.enum[0]!r} ({key.doc})."
            # Zero resonance splitting describes an unsplit physical ring under the same field equation.
            if key.path == "fidelity.backscatter":
                message += " Set ring.optics.backscatter_splitting_ghz=0 for an unsplit ring."
            errs.append(message)
        else:
            # Show the nearest documented name when one exists.
            suggestions = difflib.get_close_matches(str(v), [str(option) for option in key.enum], n=1)
            # Omitting the hint avoids suggesting an unrelated device setting.
            hint = f" (did you mean {suggestions[0]!r}?)" if suggestions else ""
            errs.append(f"{where}: {v!r} is not one of {list(key.enum)}{hint}")
    # Typed lists describe a sequence even when there is only one item.
    elif kind.startswith("list_"):
        valid = isinstance(v, list)
        # List shape and element type are independently required.
        if valid:
            # Physical measurements may be written as finite integers or floats.
            if kind == "list_float":
                valid = all(_validation_finite_number(item) for item in v)
            # Register lists require literal integers and exclude Boolean switch values.
            elif kind == "list_int":
                valid = all(isinstance(item, int) and not isinstance(item, bool) for item in v)
            else:
                # The remaining list schema contains names.
                valid = all(isinstance(item, str) for item in v)
        # Include the original value so a misplaced scalar is easy to locate.
        if not valid:
            errs.append(f"{where}: expected a list of {kind[5:]}, got {v!r}")
    # Free-form mapping fields still need named keys.
    elif kind == "map" and not isinstance(v, dict):
        errs.append(f"{where}: expected a mapping, got {v!r}")
    # A structured table specifies its own row layout and permitted columns.
    elif kind == "table":
        _validation_table_records(key, v, where, level_sizes, errs)


# Check that hardware events occur at integer plant ticks after converting their units to SI.
def _validation_period_in_ticks(
    path: str,  # path = key (1) - device field identifying its input units - type str scalar
    kind: str,  # kind = representation (1) - whether the field is a period or a rate - type str scalar
    v: Any,  # v = setting (field units) - period or rate in the units of the named key - type Any
    dt: float | None,  # dt = time step (s) - simulated duration of one plant tick - type float or None
    errs: list[str],  # errs = problems (1) - destination for the offending period or rate - type list[str]
) -> (
    None  # return = None - append a diagnostic if an event falls between plant ticks - type None
):
    # Presence, positivity and finiteness are reported by the field checks before a tick count is meaningful.
    if not _validation_numeric_value(v) or not _validation_finite_number(dt) or dt <= 0:
        return
    values = np.atleast_1d(np.asarray(helper_to_si(path, v), dtype=float))
    # Different rings can specify different rates or delays.
    for value in values:
        # The reciprocal converts cycles per second to the time between hardware events.
        if kind == "rate":
            # A disabled or invalid rate has no recurring period to check.
            if value <= 0:
                continue
            # Dividing the period by the simulation increment gives its duration in ticks.
            ticks = 1.0 / value / dt
        else:
            # Periods already represent elapsed seconds after the unit conversion.
            ticks = value / dt
        # Permit small conversion roundoff around a whole tick.
        if abs(ticks - round(ticks)) > 1e-6 * max(1.0, abs(ticks)):
            # Rates are reported with the reciprocal that produced the period.
            prefix = "period 1/" if kind == "rate" else ""
            errs.append(f"{path}: {prefix}{v!r} is not a whole number of ticks of sim.dt_plant_s={dt:g} s "
                        f"({ticks:.6g} ticks)")
            # One failing element establishes that this field cannot use the plant clock.
            return


# Find the expected lengths of device-level vectors wherever the preset supplies the corresponding count.
def _helper_device_axis_sizes(
    cfg: Config,  # cfg = device (mixed units) - configuration whose ring and line counts size its arrays - type Config
) -> (
    dict[str, int]  # return = counts (1) - ring and line dimensions available for length checks - type dict[str, int]
):
    sizes = {}
    # A malformed ring count is reported by its own field check. Other axes remain independently checkable.
    try:
        sizes["ring"] = cfg.helper_ring_count
    except (TypeError, ValueError):
        # Leave the ring axis unavailable until its field has been corrected.
        pass
    # A valid line count can still determine the required length of a laser vector.
    try:
        sizes["line"] = cfg.helper_line_count
    except (TypeError, ValueError):
        # A missing or nonnumeric line count has no usable dimension.
        pass
    return sizes
