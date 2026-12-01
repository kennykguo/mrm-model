"""Format device values without hiding units or changing the recorded number."""
from __future__ import annotations

from typing import Any
import numpy as np
from mrm.params.units import helper_split_unit_suffix


# the unit suffix of a config path as written in the key (`pm_per_k`), or "" when it has none.
def helper_unit_label(
    path: str,  # path = key (1) - full device, derived, diagnostic or uncertainty name to inspect - type str scalar
) -> (
    str  # return = unit (1) - display unit suffix of the field or an empty label for a dimensionless setting - type str scalar
):
    # Only a recognized device-unit suffix can label the value without guessing its units.
    try:
        _, spec = helper_split_unit_suffix(path)
    except ValueError:
        # A setting or derived name without a schema unit gets an empty label.
        return ""
    return spec.expr or ""


# short text of one number — 6 significant digits in [1e-3, 1e5), else 4.
def packing_display_number(
    x: Any,  # x = number (display units) - single integer, floating-point or boolean value to print - type Any
) -> (
    str  # return = number (1) - formatted scalar with its significant digits preserved for inspection - type str scalar
):
    # Boolean flags are printed as logical values even though Python booleans also compare as integers.
    if isinstance(x, (bool, np.bool_)):
        # An explicit True or False preserves the meaning of a device setting.
        return str(bool(x))
    # An exact integer can name a clock tick, code or seed.
    if isinstance(x, (int, np.integer)):
        # Decimal integer text preserves even a seed too large to represent as a float.
        return str(int(x))
    # Floating-point physical values use significant digits suitable for a compact report.
    if isinstance(x, (float, np.floating)):
        x = float(x)
        # Ordinary physical magnitudes and zero fit in six significant digits.
        if x == 0 or (1e-3 <= abs(x) < 1e5):
            # Retain enough precision to distinguish neighboring device settings at familiar scales.
            return f"{x:.6g}"
        # Four significant digits keep very large and small values compact.
        return f"{x:.4g}"
    return str(x)


# format a scalar, list, array, or mapping for a compact text display.
# collapse exactly equal numeric values to one value and a count.
# otherwise show at most `max_items` values.
# summarize structured lists by item count and mappings by their keys.
def packing_display_value(
    v: Any,  # v = value (declared units) - scalar, array or structured device setting to summarize - type Any
    max_items: int = 8,  # max_items = limit (items) - maximum number of entries to print before an ellipsis - type int scalar
) -> (
    str  # return = display (1) - compact value as printed in a parameter table or command - type str scalar
):
    # An unset parameter is meaningful when the relation solver will supply its value.
    if v is None:
        # Use the same null spelling the reader sees in a YAML preset.
        return "null"
    # NumPy scalars and arrays should read the same way as device values supplied in a YAML file.
    if isinstance(v, np.ndarray):
        v = v.tolist()
    # Sequences may represent individual rings or a table of records.
    if isinstance(v, (list, tuple)):
        # A list of hardware records keeps its row count. Flatten numerical axes so ring and world entries can be compared.
        flat = np.asarray(v, dtype=object).ravel().tolist() if v and not isinstance(v[0], dict) else v
        # A numerical sequence can show actual coefficient values in ring or device order.
        if flat and all(isinstance(x, (int, float, np.integer, np.floating)) for x in flat):
            # Collapse a sequence only when its individual values are equal.
            if len(flat) > 1 and all(item == flat[0] for item in flat[1:]):
                # Keep the multiplicity so a shared ring value remains distinguishable from a scalar.
                return f"{packing_display_number(flat[0])} (x{len(flat)})"
            items = [packing_display_number(x) for x in flat[:max_items]]
            # The ellipsis means additional values exist beyond the display limit.
            return "[" + ", ".join(items) + (", ..." if len(flat) > max_items else "") + "]"
        # Named records have a meaningful row count and no single numeric value to print here.
        return f"<{len(v)} items>"
    # A mapping lists the field names available for further inspection.
    if isinstance(v, dict):
        # Cap long maps at the display limit and retain their input order.
        return "{" + ", ".join(list(map(str, v))[:max_items]) + (", ..." if len(v) > max_items else "") + "}"
    return packing_display_number(v)


# text safe for one Markdown table cell (`|` escaped, newlines removed. None gives "").
def packing_markdown_cell(
    s: Any,  # s = text (1) - content of a Markdown table cell before escaping pipes and newlines - type Any
) -> (
    str  # return = cell (1) - single-line text with escaped Markdown separators - type str scalar
):
    # Escape the characters that change table boundaries. An absent optional cell stays blank.
    return str(s).replace("|", "\\|").replace("\n", " ") if s is not None else ""
