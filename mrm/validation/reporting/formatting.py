# Format numbers, cells and nested measurement data for a human reader.
from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np


# format a table value with `sig` significant digits.
# use '-' for None.
# use e-notation below 1e-3 and from 1e5 up.
# Otherwise use Python's `g` format, which also selects e-notation from 10**sig up.
# for example, 12345 with sig 4 gives '1.234e+04'.
def _helper_fmt_num(
    x: object,  # x = value (input units) - value to display as a number or text, including None for a missing value - type object
    sig: int = 4,  # sig = digits (1) - significant digits in the formatted number - type int scalar
) -> str:  # return = text (1) - formatted number, '-' for None, or nan, inf or -inf - type str
    # use '-' for None.
    if x is None:
        return "-"
    # convert the value to a float before choosing its notation.
    try:
        v = float(x)
    except (TypeError, ValueError):
        # a value that float() rejects is shown as its own text.
        return str(x)
    # show a NaN value as nan.
    if math.isnan(v):
        return "nan"
    # show an infinity with its sign.
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    # show zero as 0 without digits or an exponent.
    if v == 0:
        return "0"
    # use e-notation below 1e-3 and from 1e5 up.
    if abs(v) >= 1e5 or abs(v) < 1e-3:
        return f"{v:.{sig - 1}e}"
    # otherwise use Python's g format with sig significant digits.
    return f"{v:.{sig}g}"


# format a scalar, list or mapping as compact text for a table cell.
def _helper_fmt_value(
    x: Any,  # x = value (input units) - scalar, text, sequence, array or mapping to show in one cell - type Any
    max_items: int = 8,  # max_items = limit (1) - entries shown before the remainder is marked '...' - type int scalar
    sig: int = 4,  # sig = digits (1) - significant digits for each number - type int scalar
) -> str:  # return = text (1) - compact cell text, '-' for None - type str
    # use '-' for None.
    if x is None:
        return "-"
    # text is already in its display form.
    if isinstance(x, str):
        return x
    # show a Python or NumPy boolean as True or False.
    if isinstance(x, (bool, np.bool_)):
        return str(bool(x))
    # show a mapping as key-value pairs with nested values formatted the same way.
    if isinstance(x, Mapping):
        # a mapping with t_s and y entries is a trajectory, so show only its sample count.
        if "t_s" in x and "y" in x:
            return f"<trajectory, {len(x['y'])} samples>"
        items = [f"{k}: {_helper_fmt_value(v, max_items, sig)}" for k, v in list(x.items())[:max_items]]
        # mark omitted entries with '...' after the first max_items.
        return "{" + ", ".join(items) + (", ..." if len(x) > max_items else "") + "}"
    # show a list, tuple or array as bracketed elements.
    if isinstance(x, (list, tuple, np.ndarray)):
        # keep a sequence of mappings as whole items, otherwise list every array element.
        flat = list(np.asarray(x, dtype=object).ravel()) if not (len(x) and isinstance(x[0], Mapping)) else list(x)
        s = ", ".join(_helper_fmt_value(v, max_items, sig) for v in flat[:max_items])
        # mark omitted elements with '...' after the first max_items.
        return "[" + s + (", ..." if len(flat) > max_items else "") + "]"
    # format any other value as a number.
    return _helper_fmt_num(x, sig)


# escape pipe characters and remove line breaks for a Markdown table cell.
def _helper_md_cell(
    s: Any,  # s = value (1) - content for one Markdown table cell, or None for an empty cell - type Any
) -> str:  # return = text (1) - cell text with escaped pipes and spaces in place of line breaks - type str
    # None gives an empty cell, and any other value is converted to escaped text.
    return "" if s is None else str(s).replace("|", "\\|").replace("\n", " ")


# return prediction values as a flat numeric array.
# visit mapping keys in sorted order so Jacobian rows stay aligned.
# Represent None or invalid data as [nan].
def _helper_flatten(
    x: Any,  # x = prediction (target units) - scalar, sequence, array or nested mapping of values, or None - type Any
) -> np.ndarray:  # return = values (target units) - flat float array, one element per label from _helper_flat_keys - type float ndarray, length of the flattened data
    # represent None as [nan].
    if x is None:
        return np.array([np.nan])
    # visit mapping keys in sorted order so Jacobian rows stay aligned.
    if isinstance(x, Mapping):
        parts = [_helper_flatten(x[k]) for k in sorted(x)]
        # an empty mapping gives an empty array.
        return np.concatenate(parts) if parts else np.zeros(0)
    # convert numeric data to a flat float array.
    try:
        return np.asarray(x, dtype=float).ravel()
    except (TypeError, ValueError):
        # represent invalid data as [nan].
        return np.array([np.nan])


# return one label per element of `_helper_flatten(x)`.
# mapping labels use `key.subkey`.
# Array labels use zero-based indices.
def _helper_flat_keys(
    x: Any,  # x = prediction (target units) - value whose flattened elements need labels - type Any
    prefix: str = "",  # prefix = path (1) - dotted keys of the enclosing mappings - type str
) -> list[str]:  # return = labels (1) - one label per element of _helper_flatten(x) - type list[str]
    # mapping labels use key.subkey.
    if isinstance(x, Mapping):
        out = []
        # visit keys in the same sorted order as _helper_flatten.
        for k in sorted(x):
            out += _helper_flat_keys(x[k], f"{prefix}{k}.")
        # return the labels collected from every key.
        return out
    # a None or zero-dimensional value has one element.
    n = 1 if x is None or np.ndim(x) == 0 else int(np.asarray(x, dtype=object).size)
    # a single element is labelled by its key path, or 'value' at the top level.
    if n == 1:
        return [prefix.rstrip(".") or "value"]
    # array labels use zero-based indices.
    return [f"{prefix}{i}" for i in range(n)]
