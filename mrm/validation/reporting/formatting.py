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
    x: float,
    sig: int = 4,
) -> str:
    if x is None:
        return "-"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if math.isnan(v):
        return "nan"
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    if v == 0:
        return "0"
    if abs(v) >= 1e5 or abs(v) < 1e-3:
        return f"{v:.{sig - 1}e}"
    return f"{v:.{sig}g}"


# format a scalar, list or mapping as compact text for a table cell.
def _helper_fmt_value(
    x: Any,
    max_items: int = 8,
    sig: int = 4,
) -> str:
    if x is None:
        return "-"
    if isinstance(x, str):
        return x
    if isinstance(x, (bool, np.bool_)):
        return str(bool(x))
    if isinstance(x, Mapping):
        if "t_s" in x and "y" in x:
            return f"<trajectory, {len(x['y'])} samples>"
        items = [f"{k}: {_helper_fmt_value(v, max_items, sig)}" for k, v in list(x.items())[:max_items]]
        return "{" + ", ".join(items) + (", ..." if len(x) > max_items else "") + "}"
    if isinstance(x, (list, tuple, np.ndarray)):
        flat = list(np.asarray(x, dtype=object).ravel()) if not (len(x) and isinstance(x[0], Mapping)) else list(x)
        s = ", ".join(_helper_fmt_value(v, max_items, sig) for v in flat[:max_items])
        return "[" + s + (", ..." if len(flat) > max_items else "") + "]"
    return _helper_fmt_num(x, sig)


# escape pipe characters and remove line breaks for a Markdown table cell.
def _helper_md_cell(s: Any) -> str:
    return "" if s is None else str(s).replace("|", "\\|").replace("\n", " ")


# return prediction values as a flat numeric array.
# visit mapping keys in sorted order so Jacobian rows stay aligned.
# Represent None or invalid data as [nan].
def _helper_flatten(x: Any) -> np.ndarray:
    if x is None:
        return np.array([np.nan])
    if isinstance(x, Mapping):
        parts = [_helper_flatten(x[k]) for k in sorted(x)]
        return np.concatenate(parts) if parts else np.zeros(0)
    try:
        return np.asarray(x, dtype=float).ravel()
    except (TypeError, ValueError):
        return np.array([np.nan])


# return one label per element of `_helper_flatten(x)`.
# mapping labels use `key.subkey`.
# Array labels use zero-based indices.
def _helper_flat_keys(
    x: Any,
    prefix: str = "",
) -> list[str]:
    if isinstance(x, Mapping):
        out = []
        for k in sorted(x):
            out += _helper_flat_keys(x[k], f"{prefix}{k}.")
        return out
    n = 1 if x is None or np.ndim(x) == 0 else int(np.asarray(x, dtype=object).size)
    if n == 1:
        return [prefix.rstrip(".") or "value"]
    return [f"{prefix}{i}" for i in range(n)]
