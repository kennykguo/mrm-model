# Freeze the physical alternatives behind each named corner so planning, hashing and reruns use the same inputs.
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping, Sequence

import yaml

from mrm.params.config import _io_find_preset
from mrm.sim.experiments.configuration import Experiment
from mrm.sim.experiments.settings import NAMED_CORNERS, ExperimentError
from mrm.sim.experiments.source_files import helper_unique_input_name


# Select the same corner list when planning cases and when choosing source files to record.
def _helper_corner_items(
    exp: Experiment,  # exp = experiment (1) - loaded experiment with a protocol and a resolved corner option - type Experiment
    default: Sequence[str],  # default = names (1) - corners used by this protocol when the author omits the option - type Sequence[str]
) -> list:  # return = items (1) - ordered list of preset names, file references or inline alternatives - type list
    items = exp.helper_extension_option("corners")
    # An explicit empty list requests the nominal device without the protocol's default corners.
    return list(default if items is None else items)


# Copy just the files needed by this protocol. A run created from a loaded Experiment retains its frozen corner bytes.
def io_capture_corner_inputs(
    exp: Experiment,  # exp = experiment (1) - experiment whose source record receives the portable corner copies - type Experiment
    restored: Mapping[str, str | Path] | None = None,  # restored = files (1) - saved input paths keyed by the original corner reference for a rerun - type Mapping | None
) -> None:  # return = None - attach the selected bytes and hashes to this experiment - type None
    kind = exp.helper_experiment_kind
    # Comparisons and robustness studies include the published corner set unless the author supplies a list.
    if kind in ("robust", "compare"):
        items = _helper_corner_items(exp, NAMED_CORNERS)
    elif kind in ("acceptance", "locked_steady_state"):
        # These two protocols only run corners the author requested.
        items = _helper_corner_items(exp, ())
    elif kind == "sweep":
        # A sweep uses the points on its corner axis, alongside any other grid axes.
        items = exp.helper_sweep_grid.get("corner") or ()
    else:
        # Ordinary trajectories and Monte Carlo batches do not run a named corner list.
        items = ()
    # Preserve the input ancestry while replacing the corner list for this particular run.
    saved = exp.source.get("corner_copies", {})
    copies = [row for row in exp.source.get("input_copies", []) if "corner" not in row]
    selected = {}
    source = exp.source.get("path")
    # Relative corner files travel with the experiment. A resolved Config can also have no entry file.
    base = Path(source).parent if source else None
    for item in items:
        # Inline alternatives are part of the experiment itself. Repeated references need only one copy.
        if isinstance(item, Mapping) or str(item) in selected:
            continue
        name = str(item)
        # A rerun may supply its own copy when the original file is gone. A loaded experiment already owns its bytes.
        if name in saved:
            record = saved[name].copy()
        else:
            # A new reference is resolved once, before any case needs the alternatives.
            path = Path(restored[name]) if restored and name in restored else _io_find_preset(name, base)
            raw = path.read_bytes()
            record = {"original": str(path.resolve()), "text": raw.decode(), "sha256": hashlib.sha256(raw).hexdigest(),
                      "corner": name}
        basename = Path(name).name
        # Bare preset names omit the YAML extension. Use the original reference to keep rerun filenames stable.
        if not basename.lower().endswith((".yaml", ".yml")):
            basename += ".yaml"
        record["name"] = helper_unique_input_name(f"_corner_{len(copies)}_{basename}", copies)
        copies.append(record)
        selected[name] = record
    # Publish the two views together. A run with different options owns its own source dictionary.
    exp.source.update(input_copies=copies, corner_copies=selected)


# Resolve a corner to the alternative values that the device loader will apply to this experiment's own base device.
def helper_corner_name_and_alts(
    exp: Experiment,  # exp = experiment (1) - source of any frozen corner file referenced by the item - type Experiment
    item: str | Path | Mapping,  # item = selection (1) - inline name and alternatives, shipped preset name, or corner path - type str | Path | Mapping
) -> tuple[
    str,  # return[0] = name (1) - corner label carried into the case list and experiment hash - type str
    dict,  # return[1] = alternatives (declared units) - path-to-choice mapping applied to this device - type dict
]:
    # An inline corner supplies its own identifying label and its full set of alternatives.
    if isinstance(item, Mapping):
        # A label alone cannot describe which physical conditions the case uses.
        if "name" not in item or "alts" not in item:
            raise ExperimentError(f"corner {item!r}: needs name and alts")
        # The inline record already contains everything the case loader needs.
        return (
            str(item["name"]),
            dict(item["alts"]),
        )
    name = str(item)
    saved = exp.source.get("corner_copies", {}).get(name)
    # Directly constructed experiments may request a corner for the first time outside a public run.
    if saved is None:
        source = exp.source.get("path")
        # A named package corner can also be loaded without an entry file.
        path = _io_find_preset(name, Path(source).parent if source else None)
        text = path.read_text()
    else:
        # Saved bytes keep this calculation independent of later edits to the installed or local file.
        path, text = saved["original"], saved["text"]
    corner = yaml.safe_load(text)
    # Only 'alts' affects a corner case. Reject device settings that would otherwise be silently ignored.
    if not isinstance(corner, dict) or (corner.get("meta") or {}).get("kind") != "corner" or set(corner) - {"extends", "meta", "alts"}:
        raise ExperimentError(f"corner {name!r}: {path} is not a corner preset (meta.kind corner, only alts)")
    return (
        name,
        dict(corner.get("alts") or {}),
    )


# Expand each requested protocol corner in the same order as its cases.
def helper_experiment_corners(
    exp: Experiment,  # exp = experiment (1) - experiment containing the author's corner choices - type Experiment
    default: Sequence[str],  # default = names (1) - ordered corners to use when this protocol has no explicit selection - type Sequence[str]
) -> list[tuple[str, dict]]:  # return = corners (declared units) - case labels and device alternative mappings - type list[tuple[str, dict]]
    # Each resolved pair identifies both the case and the physical changes to apply.
    return [helper_corner_name_and_alts(exp, item) for item in _helper_corner_items(exp, default)]


# Include the actual corner choices in the fingerprint, even when the experiment names only a preset.
def helper_hashed_corner_contents(
    exp: Experiment,  # exp = experiment (1) - source of the protocol, sweep grid and captured corner values - type Experiment
) -> list[list]:  # return = records (declared units) - ordered label and alternatives for every corner used by the protocol - type list[list]
    kind = exp.helper_experiment_kind
    # These protocols may run named or inline corners. Their defaults match the case planner.
    if kind in ("compare", "robust", "acceptance", "locked_steady_state"):
        # Acceptance and steady-state surveys start with the nominal device alone.
        default = NAMED_CORNERS if kind in ("compare", "robust") else ()
        # Each fingerprint row pairs the case label with the physical inputs it actually changes.
        return [[name, alts] for name, alts in helper_experiment_corners(exp, default)]
    # Other protocols only use corners when a sweep explicitly names a corner axis.
    if kind == "sweep":
        axis = exp.helper_sweep_grid.get("corner")
        # The grid validator handles malformed axes. An absent axis contributes no corner data to the hash.
        if isinstance(axis, (list, tuple)):
            return [list(helper_corner_name_and_alts(exp, item)) for item in axis]
    # Omitting the optional hash field preserves the identity of experiments with no corners.
    return []
