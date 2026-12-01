# Check one parameter against its type, bounds, time step and shape.
from __future__ import annotations

import difflib
import math
from typing import Any

import numpy as np

from mrm.params import schema
from mrm.params.configuration.records import (
    Config,
)
from mrm.params.units import to_si


# check a value against its schema type and append errors.
# `level_sizes` gives the ring and line counts for list-length checks.
# check table records field by field.
# accept None for later presence checks.
def _check_type(key: schema.Key, v: Any, where: str, level_sizes: dict[str, int], errs: list[str]) -> None:
    type_name = key.type

    def num(x):
        return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))

    if v is None:
        return
    if type_name == "float":
        if key.level in ("ring", "line") and isinstance(v, list):
            expected_length = level_sizes.get(key.level)
            if expected_length is not None and len(v) != expected_length:
                errs.append(f"{where}: {key.level}-level list has {len(v)} values, expected {expected_length}")
            if not all(num(x) for x in v):
                errs.append(f"{where}: expected numbers, got {v!r}")
        elif not num(v):
            errs.append(f"{where}: expected a number, got {v!r}")
    elif type_name == "int":
        values = v if (isinstance(v, list) and key.level in ("ring", "line")) else [v]
        for x in values:
            if not (isinstance(x, int) and not isinstance(x, bool)) and not (isinstance(x, float) and x.is_integer()):
                errs.append(f"{where}: expected an integer, got {x!r}")
    elif type_name == "bool":
        if not isinstance(v, bool):
            errs.append(f"{where}: expected true/false, got {v!r}")
    elif type_name == "str":
        if not isinstance(v, str):
            errs.append(f"{where}: expected a string, got {v!r}")
    elif type_name == "enum":
        if v not in key.enum:
            # A recorded choice may describe retired physics. Give the current law and the physical input to vary.
            if len(key.enum) == 1:
                message = f"{where}: {v!r} is unsupported. The model uses {key.enum[0]!r} ({key.doc})."
                if key.path == "fidelity.backscatter":
                    message += " Set ring.optics.backscatter_splitting_ghz=0 for an unsplit ring."
                errs.append(message)
                return
            suggestions = difflib.get_close_matches(str(v), [str(e) for e in key.enum], n=1)
            errs.append(f"{where}: {v!r} is not one of {list(key.enum)}"
                        + (f" (did you mean {suggestions[0]!r}?)" if suggestions else ""))
    elif type_name.startswith("list_"):
        inner = {"list_float": num, "list_int": lambda x: isinstance(x, int) and not isinstance(x, bool),
                 "list_str": lambda x: isinstance(x, str)}[type_name]
        if not isinstance(v, list) or not all(inner(x) for x in v):
            errs.append(f"{where}: expected a list of {type_name[5:]}, got {v!r}")
    elif type_name == "map":
        if not isinstance(v, dict):
            errs.append(f"{where}: expected a mapping, got {v!r}")
    elif type_name == "table":
        records = None
        if key.table_kind == "list":
            if not isinstance(v, list):
                errs.append(f"{where}: expected a list of records")
                return
            records = [(f"[{i}]", record) for i, record in enumerate(v)]
        elif key.table_kind == "map":
            if not isinstance(v, dict):
                errs.append(f"{where}: expected a mapping of records")
                return
            if not key.fields:
                return
            records = [(f".{k}", record) for k, record in v.items()]
        for tag, record in records or []:
            if not isinstance(record, dict):
                errs.append(f"{where}{tag}: expected a record mapping")
                continue
            for field_name, field_value in record.items():
                field_key = schema.table_field(key, field_name)
                if field_key is None:
                    suggestions = difflib.get_close_matches(field_name, [f.name for f in key.fields], n=1)
                    errs.append(f"{where}{tag}: unknown field {field_name!r}"
                                + (f" (did you mean {suggestions[0]!r}?)" if suggestions else ""))
                else:
                    _check_type(field_key, field_value, f"{where}{tag}.{field_name}", level_sizes, errs)


# true when every element of `v` lies in [lo, hi].
def _in_bounds(v, lo, hi) -> bool:
    arr = np.asarray(v, dtype=float)
    return bool(np.all(arr >= lo) and np.all(arr <= hi))


# true for a finite number or a flat list of finite numbers (bools excluded).
def _numeric(v) -> bool:
    def num(x):
        return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool) and math.isfinite(x)
    if isinstance(v, (list, tuple)):
        return len(v) > 0 and all(num(x) for x in v)
    return num(v)


# check that a hardware period fits an integer number of plant ticks.
# convert the value to SI.
# for a rate, test its reciprocal period.
# `dt` is the plant tick duration in seconds.
# the tick-count tolerance is `1e-6 * max(1, abs(ticks))`.
def _check_tick(path: str, kind: str, v: Any, dt: float, errs: list[str]) -> None:
    if v is None or dt is None:
        return
    arr = np.atleast_1d(np.asarray(to_si(path, v), dtype=float))
    for x in arr:
        if kind == "rate":
            if x <= 0:
                continue
            ticks = 1.0 / x / dt
        else:
            ticks = x / dt
        if abs(ticks - round(ticks)) > 1e-6 * max(1.0, abs(ticks)):
            what = "period 1/" if kind == "rate" else ""
            errs.append(f"{path}: {what}{v!r} is not a whole number of ticks of sim.dt_plant_s={dt:g} s "
                        f"({ticks:.6g} ticks)")
            return


# {'ring' — N, 'line' — L} as far as the config states them (for list-length checks).
def _level_sizes(cfg: Config) -> dict[str, int]:
    sizes = {}
    try:
        sizes["ring"] = cfg.n_rings
    except (TypeError, ValueError):
        pass
    try:
        sizes["line"] = cfg.n_lines
    except (TypeError, ValueError):
        pass
    return sizes
