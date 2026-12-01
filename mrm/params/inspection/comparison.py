"""Compare device definitions and validate a batch with the selected preset."""
from __future__ import annotations

from typing import Any

import numpy as np

from mrm.params.config import Config
from mrm.params.derive import assembly_nominal_diagnostics
from mrm.params.realize import assembly_device_worlds
from .display import packing_display_value


# Report only the settings that differ, with the full path and the before and after values.
def packing_changed_settings(
    prefix: str,  # prefix = parent (1) - parent path of the fields being compared, empty for top-level settings - type str scalar
    left: dict,  # left = before (declared units) - previous values under this path - type dict
    right: dict,  # right = after (declared units) - new values under this path - type dict
    out: list[str],  # out = changes (1) - output lines for the parameter comparison - type list[str]
) -> (
    None  # return = None - append a before-and-after line for every changed setting - type None
):
    # Taking the union includes additions and removals as well as edits to shared keys.
    for name in sorted(left.keys() | right.keys()):
        # A parent prefix preserves the exact setting name inside nested uncertainty or geometry mappings.
        path = f"{prefix}.{name}" if prefix else name
        # A key appearing only in the second device is an addition.
        if name not in left:
            out.append(f"+ {path} = {packing_display_value(right[name])}")
        # A key found only in the first device was removed.
        elif name not in right:
            out.append(f"- {path} = {packing_display_value(left[name])}")
        # Comparing individual fields of a nested specification identifies the distribution or bound that moved.
        elif isinstance(left[name], dict) and isinstance(right[name], dict):
            packing_changed_settings(path, left[name], right[name], out)
        # Equal leaves can be omitted so the report describes only actual edits.
        elif not np.array_equal(left[name], right[name]):
            out.append(f"~ {path}: {left[name]!r} -> {right[name]!r}")


# compare physical values, provenance, selections, settings, and uncertainty.
# also compare device variation and geometry settings.
# return an empty string when these compared fields agree.
# this is not a comparison of every metadata field in the two configs.
def packing_parameter_differences(
    a: Config,  # a = before (declared units) - original resolved device - type Config
    b: Config,  # b = after (declared units) - second resolved device to compare with the first - type Config
) -> (
    str  # return = comparison (1) - added, removed or changed device values and selections, empty when these fields agree - type str scalar
):
    out = []
    # Compare even a property that appears in just one device, in stable path order.
    for p in sorted(set(a.leaves) | set(b.leaves)):
        left_leaf, right_leaf = a.leaves.get(p), b.leaves.get(p)
        # A new physical property carries its own value and source label.
        if left_leaf is None:
            out.append(f"+ {p} = {packing_display_value(right_leaf.value)} [{right_leaf.provenance}]")
        # A removed measurement stops constraining the second device.
        elif right_leaf is None:
            out.append(f"- {p} = {packing_display_value(left_leaf.value)} [{left_leaf.provenance}]")
        else:
            # Preserve each array's shape and exact elements, including integer codes and nonnumeric choices.
            left_value, right_value = np.asarray(left_leaf.value, dtype=object), np.asarray(right_leaf.value,
                dtype=object)
            same = left_value.shape == right_value.shape and bool(np.all(left_value == right_value))
            # Equal numbers from different hypotheses or evidence can represent a materially different device.
            if not same or left_leaf.provenance != right_leaf.provenance or left_leaf.selected_alt != right_leaf.selected_alt:
                # Include the original named alternative when the first preset selected one.
                left_selection = f" alt={left_leaf.selected_alt}" if left_leaf.selected_alt else ""
                # Likewise retain the alternative that supplied the comparison value.
                right_selection = f" alt={right_leaf.selected_alt}" if right_leaf.selected_alt else ""
                out.append(f"~ {p}: {packing_display_value(left_leaf.value)} [{left_leaf.provenance}{left_selection}] -> "
                           f"{packing_display_value(right_leaf.value)} [{right_leaf.provenance}{right_selection}]")
    packing_changed_settings("", a.settings, b.settings, out)
    packing_changed_settings("", a.open_values, b.open_values, out)
    packing_changed_settings("relations", a.relations_cfg, b.relations_cfg, out)
    left_draws = {name: {**entry.fields, "pinned": entry.pinned} for name, entry in a.uncertainty.items()}
    # A fixed world choice can change the experiment even when the set of candidate values stays the same.
    right_draws = {name: {**entry.fields, "pinned": entry.pinned} for name, entry in b.uncertainty.items()}
    packing_changed_settings("uncertainty", left_draws, right_draws, out)
    left_variation = {path: entry.fields for path, entry in a.variation.items()}
    right_variation = {path: entry.fields for path, entry in b.variation.items()}
    packing_changed_settings("variation", left_variation, right_variation, out)
    packing_changed_settings("variation.geometry", a.geometry or {}, b.geometry or {}, out)
    # Empty output means these resolved settings agree.
    return "\n".join(out)


# derive nominal values and realize a small batch using the experiment modes.
# return config and derivation warnings, clipped variation fractions, and the optional defaults used.
# invalid inputs raise their config or relation error.
def validation_preset_worlds(
    cfg: Config,  # cfg = preset (declared units) - resolved device properties, settings and source labels - type Config
    *,
    batch: int = 4,  # batch = worlds (1) - number of sampled devices to realize during validation - type int scalar
    thermal_hook: Any = 'auto',  # thermal_hook = heat model (1) - auto for the live thermal assembly, None for its parameter-only check or a supplied assembly - type Any
) -> (
    list[str]  # return = warnings (1) - nominal physical warnings and defaults used by the sampled devices - type list[str]
):
    messages = list(cfg.warnings)
    nominal_view = assembly_nominal_diagnostics(cfg, thermal_hook=thermal_hook)
    messages += nominal_view.warnings
    params = assembly_device_worlds(cfg, batch, 0, thermal_hook=thermal_hook)
    # Clipped fabrication draws identify a preset whose requested distribution reached a model bound.
    if params.diagnostics.get("clipped"):
        messages.append(f"variation clipped to the leaf range: {params.diagnostics['clipped']}")
    used = params.diagnostics.get("defaults_used", [])
    # Optional defaults matter when assigning physical meaning to a sampled device.
    if used:
        # Include their paths so the reader can supply a measured value in place of a neutral default.
        messages.append(f"{len(used)} optional keys absent (neutral values used): " + "; ".join(used))
    return messages
