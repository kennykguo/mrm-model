# Read presets in inheritance order and merge their settings and parameter records.
from __future__ import annotations

import copy
import difflib
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from mrm.params import schema
from mrm.params.configuration.definitions import (
    _STRICT_KINDS,
    LEAF_FIELDS,
    PACKAGE_DIR,
    PRESET_DIR,
    SOURCES_FILE,
    ConfigError,
)
from mrm.params.configuration.yaml_reader import (
    io_read_yaml,
)


# Resolve a device reference from its parent directory, working directory or the shipped preset collection.
# A named preset can use the package copy. An explicit directory identifies the intended device file.
def _io_find_preset(
    name: str | Path,  # name = name (1) - shipped preset name or YAML file requested by the experiment - type str | Path
    base: Path | None = None,  # base = directory (1) - directory containing the referring child preset - type Path | None
) -> (
    Path  # return = file (1) - absolute path of the first matching preset - type Path
):
    path = Path(name)
    candidates = []
    # An explicit extension identifies a file, including relative references copied with an experiment.
    if path.suffix in (".yaml", ".yml"):
        # Check the child’s directory first so a copied experiment uses its sibling preset.
        candidates = [base / path, path] if base and not path.is_absolute() else [path]
        # Only a bare filename can stand for a shipped preset of the same name.
        if path.parent == Path("."):
            # The built-in filename is looked up under the package preset directory.
            candidates.append(PRESET_DIR / path.name)
    else:
        # A bare name selects a shipped public or private preset.
        candidates += [PRESET_DIR / f"{name}.yaml", PRESET_DIR / "private" / f"{name}.yaml"]
        # A sibling device of the same name takes precedence in a custom setup.
        if base:
            # Use the directory of the file that declares this parent.
            candidates.insert(0, base / f"{name}.yaml")
    # Search in the defined precedence order to make inherited inputs reproducible.
    for candidate in candidates:
        # Stop as soon as the file the loader would actually read is identified.
        if candidate.is_file():
            return candidate.resolve()
    # Show all attempted locations so an experiment can be moved with its inputs.
    raise ConfigError(f"preset or file {str(name)!r} not found (looked in {[str(candidate) for candidate in candidates]})")


# the top-level mapping of a YAML file (an empty file gives {}).
def _io_read_device_document(
    path: Path,  # path = file (1) - filename of the device document on disk - type Path
) -> (
    dict  # return = document (mixed units) - parsed device mapping or an empty mapping for an empty file - type dict
):
    data = io_read_yaml(path.read_text())
    # An empty document contributes no overrides. Other YAML values must still have a top-level mapping.
    if data is None:
        return {}
    # Device fields must have names at the top level.
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return data


# source keys of `mrm/params/sources.yaml` (a mapping key -> citation, a list of keys, or a list of {key — ...}).
# returns None when the file does not exist yet.
def io_read_source_names(
    path: Path | None = None,  # path = file (1) - optional source register, defaulting to the package register - type Path | None
) -> (
    set[str] | None  # return = sources (1) - allowed citation keys, or None when there is no source register - type set[str] | None
):
    # The package provides the source register unless the caller supplies a different one.
    path = Path(path) if path else SOURCES_FILE
    # An absent register means source membership cannot be checked here.
    if not path.exists():
        return None
    data = io_read_yaml(path.read_text()) or {}
    # A register can group citations under the sources key or present them directly.
    if isinstance(data, dict):
        # Unwrap only a recognizable citation collection to preserve direct source names.
        if "sources" in data and isinstance(data["sources"], (dict, list)):
            data = data["sources"]
        # Mapping keys already are the citation identifiers.
        if isinstance(data, dict):
            return set(map(str, data))
    keys = set()
    # List-style registers give either names or records containing the name.
    for item in data:
        # A bare string is a complete citation key.
        if isinstance(item, str):
            keys.add(item)
        # A record can name its key explicitly or use the first field as its citation key.
        elif isinstance(item, dict):
            keys.add(str(item.get("key") or next(iter(item))))
    return keys


# true for a provenance leaf — a mapping with `value` or `from`.
def _helper_is_physical_leaf(
    v: Any,  # v = value (mixed units) - YAML value at the current location in the device tree - type Any
) -> (
    bool  # return = leaf (1) - whether this mapping supplies a value or a reference to a solver result - type bool scalar
):
    return isinstance(v, dict) and ("value" in v or "from" in v)


# a flattened value during merging — a leaf mapping (`leaf`) or a bare value (`bare`).
@dataclass
class _FlatNode:
    leaf: dict | None = None
    bare: Any = None
    is_bare: bool = False
    origin: list[str] = field(default_factory=list)


# one file (or a merged chain of files) flattened to dotted paths, plus its special sections.
@dataclass
class _FlatTree:
    nodes: dict[str, _FlatNode] = field(default_factory=dict)
    uncertainty: dict[str, dict] = field(default_factory=dict)
    uncertainty_origin: dict[str, list[str]] = field(default_factory=dict)
    variation: dict[str, dict] = field(default_factory=dict)
    variation_origin: dict[str, list[str]] = field(default_factory=dict)
    geometry: dict | None = None
    alts: dict[str, str] = field(default_factory=dict)
    relations: dict[str, dict] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    files: list[str] = field(default_factory=list)


# collect the uncertainty entries (mappings with `kind`) of a nested tree by dotted name.
def _packing_uncertainty_entries(
    tree: dict,  # tree = subtree (mixed units) - nested uncertainty entries and grouping dictionaries - type dict
    prefix: str,  # prefix = prefix (1) - dotted name shared by the entries of this subtree - type str scalar
    out: dict,  # out = entries (mixed units) - destination mapping keyed by full uncertainty name - type dict
    errs: list[str],  # errs = errors (1) - destination for problems found while reading this device - type list[str]
    where: str,  # where = location (1) - file or device path to include in diagnostics - type str scalar
) -> (
    None  # return = None - append named uncertainties to the destination - type None
):
    # One named distribution can cover several device quantities.
    for k, v in tree.items():
        name = f"{prefix}{k}"
        # The kind identifies an actual distribution or hypothesis entry.
        if isinstance(v, dict) and "kind" in v:
            out[name] = copy.deepcopy(v)
        # A grouping dictionary only extends the common dotted prefix.
        elif isinstance(v, dict):
            # A period separates the group name from the nested entry name.
            _packing_uncertainty_entries(v, name + ".", out, errs, where)
        else:
            # A scalar at this location defines neither a group nor a distribution.
            errs.append(f"{where}: uncertainty.{name} must be an entry mapping with 'kind', got {v!r}")


# Validate the document kind before it can determine which physical inputs need evidence.
def _validation_document_kind(
    data: dict,  # data = document (1) - top-level device fields from YAML or a Python mapping - type dict
    filename: str,  # filename = source (1) - location of the document used in diagnostics - type str scalar
) -> (
    str  # return = kind (1) - registered classification that determines the evidence rules for this document - type str scalar
):
    meta = data.get("meta")
    # Missing metadata denotes an ordinary device preset.
    if meta is None:
        return "preset"
    # Named metadata fields cannot be recovered from an anonymous value or sequence.
    if not isinstance(meta, dict):
        raise ConfigError(f"{filename}: meta must be a mapping")
    # Sources are looked up by citation key when checking physical leaf values.
    if meta.get("sources") is not None and not isinstance(meta["sources"], dict):
        raise ConfigError(f"{filename}: meta.sources must map citation keys to sources")
    kind = meta.get("kind", "preset")
    # An unrecognized kind could silently bypass evidence checks for a physical device.
    if kind not in schema.SCHEMA["meta.kind"].enum:
        raise ConfigError(f"{filename}: meta.kind {kind!r} is not one of {schema.SCHEMA['meta.kind'].enum}")
    # A corner may select hypotheses of its parent device but has no independent physical inputs.
    if kind == "corner":
        # Removing the three permitted sections exposes any changes to the physical device.
        extra = set(data) - {"extends", "meta", "alts"}
        # New physical fields would change the underlying device at the same time as the corner.
        if extra:
            raise ConfigError(f"{filename}: a corner preset may contain only extends, meta and alts; found {sorted(extra)}")
    return kind


# flatten one file's tree into path -> node (leaf mapping or bare value).
def _packing_device_document(
    data: dict,  # data = document (mixed units) - parsed top-level YAML mapping before inheritance - type dict
    fname: str,  # fname = filename (1) - input source retained in the resolved fields and diagnostics - type str scalar
    errs: list[str],  # errs = errors (1) - destination for problems found while reading this device - type list[str]
) -> (
    _FlatTree  # return = flat (mixed units) - indexed values, uncertainty, variation and source metadata of one file - type _FlatTree
):
    flat = _FlatTree(files=[fname])
    # Special top-level sections have different inheritance rules from device values.
    for top, v in data.items():
        # The file loader processes the parent chain before merging device fields.
        if top == "extends":
            continue
        # Named alternative selections apply after leaf values have been read.
        if top == "alts":
            # Each alternative needs a destination path and a name.
            if not isinstance(v, dict):
                errs.append(f"{fname}: alts must be a mapping {{path: alternative}}")
            else:
                # Copy the path and name as text so a choice keeps its exact spelling.
                flat.alts.update({str(a): str(b) for a, b in v.items()})
            # Alternatives are stored separately from the parameter values they later select.
            continue
        # Relation settings control consistency checks on the resolved device.
        if top == "relations":
            # Each relation needs its own named group of options.
            if not isinstance(v, dict):
                errs.append(f"{fname}: relations must be a mapping {{relation: {{tolerance_rel: ...}}}}")
            else:
                # Keep the relation options intact for validation against that relation.
                flat.relations.update(copy.deepcopy(v))
            # A relation option is metadata for the solver, rather than a physical leaf.
            continue
        # Uncertainty and variation entries are addressed by name in later overrides and world draws.
        if top in ("uncertainty", "variation") and v is not None and not isinstance(v, dict):
            errs.append(f"{fname}: {top} must be a mapping")
            # A malformed collection cannot supply any of its constituent distributions.
            continue
        # Uncertainty entries need their own names and source history.
        if top == "uncertainty":
            # An empty uncertainty section contributes no distributions.
            if v:
                _packing_uncertainty_entries(v, "", flat.uncertainty, errs, fname)
                # Record where each uncertainty was declared for later world provenance.
                for n in flat.uncertainty:
                    flat.uncertainty_origin.setdefault(n, []).append(fname)
            # The physical tree does not contain the distribution definitions.
            continue
        # Fabrication variation describes deviations around the device chosen for each world.
        if top == "variation":
            # Ordinary variation entries are keyed by the physical quantity they affect.
            for p, e in (v or {}).items():
                # Correlated geometry changes need one shared group across several dimensions.
                if p == "geometry":
                    flat.geometry = copy.deepcopy(e)
                # A per-property distribution must carry its parameters together.
                elif isinstance(e, dict):
                    flat.variation[str(p)] = copy.deepcopy(e)
                    flat.variation_origin.setdefault(str(p), []).append(fname)
                else:
                    # An old scalar magnitude cannot specify the device level or distribution.
                    errs.append(f"{fname}: variation.{p} must be an entry mapping keyed by config path, e.g. "
                                f"variation.ring.optics.resonance_offset_nm: {{die_sigma: 6.0, ring_sigma: 2.0, "
                                f"provenance: ...}} (the old *_sigma_* keys are replaced by such entries)")
            # Variation definitions are consumed later when drawing the physical arrays.
            continue
        # Document metadata describes the device as a whole.
        if top == "meta":
            flat.meta = copy.deepcopy(v or {})
            # Metadata keys do not represent physical inputs.
            continue
        # An unknown section has no parameter schema or merging rules.
        if top not in schema.TOP_SECTIONS:
            # Search both physical sections and reserved configuration sections for a likely spelling.
            sugg = difflib.get_close_matches(top, list(schema.TOP_SECTIONS) + list(schema.SPECIAL_TOP), n=1)
            # A nearby known name can make a misspelled top-level section easier to find.
            hint = f" (did you mean {sugg[0]!r}?)" if sugg else ""
            msg = schema.DELETED.get(top)
            # Retired sections can also have an explanation of the current replacement.
            errs.append(f"{fname}: unknown top-level section {top!r}{hint}" + (f": {msg}" if msg else ""))
            # An unknown section cannot be interpreted as physical input.
            continue
        _packing_device_section(v, top, flat, fname, errs)
    return flat


# flatten one section — stop at a provenance leaf, a table, an open subtree or a bare value.
def _packing_device_section(
    v: Any,  # v = value (mixed units) - YAML value at the current location in the device tree - type Any
    path: str,  # path = key (1) - dotted location of this section within the device - type str scalar
    flat: _FlatTree,  # flat = device (mixed units) - destination for the flattened values and their origins - type _FlatTree
    fname: str,  # fname = filename (1) - input source retained in the resolved fields and diagnostics - type str scalar
    errs: list[str],  # errs = errors (1) - destination for problems found while reading this device - type list[str]
) -> (
    None  # return = None - store the section at its dotted path or descend into its fields - type None
):
    # Older resolved presets recorded the number of terms in the retired optical approximation.
    if path == "ring.optics.tcmt_orders":
        warnings.warn(f"{fname}: {path} is a retired setting and has no effect on exact ring optics", stacklevel=2)
        # The obsolete optical order count supplies no property to current worlds.
        return
    key = schema.SCHEMA.get(path)
    # Open objects and map-valued settings must retain their internal keys.
    if schema.helper_is_open_field(path) or (key is not None and key.type == "map" and not key.physical):
        flat.nodes[path] = _FlatNode(bare=copy.deepcopy(v), is_bare=True, origin=[fname])
        # The entire mapping belongs to one setting at this path.
        return
    # An evidence-bearing value is one leaf even when the value itself is structured.
    if _helper_is_physical_leaf(v):
        # Subtract permitted evidence fields to isolate the unrecognized keys.
        bad = set(v) - LEAF_FIELDS
        # Only recognized leaf keys can carry units, source information and alternatives.
        if bad:
            # List every unsupported field so corrections can be made together.
            for b in sorted(bad):
                s = difflib.get_close_matches(b, sorted(LEAF_FIELDS), n=1)
                # Offer a nearby valid spelling when the unsupported name resembles one.
                errs.append(f"{fname}: {path}: unknown leaf field {b!r}" + (f" (did you mean {s[0]!r}?)" if s else ""))
        flat.nodes[path] = _FlatNode(leaf=copy.deepcopy(v), origin=[fname])
        # The stored leaf retains its own nested value and evidence.
        return
    # Ordinary dictionaries introduce subpaths, whereas a physical table is one value.
    if isinstance(v, dict) and not (key is not None and key.type == "table"):
        # An empty grouping contains no descendant fields to store.
        if not v:
            return
        # Append each child name to the full path for later schema lookup.
        for k, sub in v.items():
            _packing_device_section(sub, f"{path}.{k}", flat, fname, errs)
        # Only descendants of a grouping become parameter entries.
        return
    flat.nodes[path] = _FlatNode(bare=copy.deepcopy(v), is_bare=True, origin=[fname])


# merge the child over the parent and retain the source history.
# a changed physical value must restate provenance and generation.
# remove the old value reference before merging its replacement.
# merge alternatives by name.
# a null child alternative removes that inherited alternative.
def _assembly_inherited_device(
    parent: _FlatTree,  # parent = base (mixed units) - accumulated device inputs from earlier files - type _FlatTree
    child: _FlatTree,  # child = changes (mixed units) - fields and metadata supplied by the overriding file - type _FlatTree
    child_kind: str,  # child_kind = kind (1) - classification determining the required physical evidence - type str scalar
    errs: list[str],  # errs = errors (1) - destination for problems found while reading this device - type list[str]
) -> (
    _FlatTree  # return = device (mixed units) - child selections applied to the parent with their source history - type _FlatTree
):
    # Copy the parent collections so merging a child cannot alter the original preset.
    out = _FlatTree(nodes=dict(parent.nodes), uncertainty=copy.deepcopy(parent.uncertainty),
                    uncertainty_origin={k: list(v) for k, v in parent.uncertainty_origin.items()},
                    variation=copy.deepcopy(parent.variation),
                    variation_origin={k: list(v) for k, v in parent.variation_origin.items()},
                    geometry=copy.deepcopy(parent.geometry), alts=dict(parent.alts),
                    relations=copy.deepcopy(parent.relations), meta=copy.deepcopy(parent.meta),
                    files=parent.files + child.files)
    filename = child.files[0]
    # Apply child fields in declaration order while retaining the prior source record.
    for path, node in child.nodes.items():
        previous = out.nodes.get(path)
        # A new field or a bare value replaces the complete entry.
        if previous is None or previous.is_bare or node.is_bare:
            # A strict preset must continue to say where a changed physical value came from.
            if previous is not None and not previous.is_bare and node.is_bare and child_kind in _STRICT_KINDS:
                key = schema.SCHEMA.get(path)
                # Nonphysical settings may legitimately use a bare scalar.
                if key is not None and key.physical:
                    errs.append(f"{filename}: {path}: bare value replaces a provenance leaf; restate it as "
                                f"{{value, provenance, generation, source}}")
            # New and replaced nodes receive both the inherited and child source locations.
            new = _FlatNode(leaf=copy.deepcopy(node.leaf), bare=copy.deepcopy(node.bare), is_bare=node.is_bare,
                            origin=(previous.origin if previous else []) + node.origin)
            out.nodes[path] = new
            # The whole entry has already been replaced, so no leaf fields remain to merge.
            continue
        merged = dict(previous.leaf)
        changed = False
        # A lookup coordinate can alter the physical value just as changing its file or literal can.
        for value_field in ("value", "from", "at"):
            # Only supplied child fields can change the inherited selection.
            if value_field in node.leaf and node.leaf[value_field] != previous.leaf.get(value_field):
                changed = True
        # Changing the physical value invalidates evidence bound to the old selection.
        if changed:
            missing = [f for f in ("provenance", "generation") if f not in node.leaf]
            # The new physical selection must identify its own evidence and device generation.
            if missing:
                errs.append(f"{filename}: {path}: changes the value of a parent leaf without restating "
                            f"{' and '.join(missing)}")
            # Remove every mutually exclusive old value representation before installing the new one.
            for value_field in ("value", "from", "at"):
                merged.pop(value_field, None)
        # Named alternatives can be extended or explicitly removed by the child.
        if "alternatives" in node.leaf and "alternatives" in previous.leaf:
            alternatives = dict(previous.leaf["alternatives"] or {})
            alternatives.update(node.leaf["alternatives"] or {})
            # a null child alternative removes an inherited choice whose meaning no longer applies.
            for alternative_name in [alternative_name for alternative_name,
                a in (node.leaf["alternatives"] or {}).items() if a is None]:
                # Removing an undefined name usually signals a stale preset or a spelling error.
                if alternative_name not in (previous.leaf["alternatives"] or {}):
                    errs.append(f"{filename}: {path}: alternative {alternative_name!r} is null, but the parent has no such alternative")
                alternatives.pop(alternative_name, None)
            merged.update(node.leaf)
            merged["alternatives"] = alternatives
        else:
            # Without two alternative tables the ordinary child fields can be merged directly.
            merged.update(node.leaf)
        # Record whether this source changed the value so later provenance remains interpretable.
        out.nodes[path] = _FlatNode(leaf=merged,
                                    origin=previous.origin + [f"{filename}" + (" (value changed)" if changed else "")])
    # World-level hypotheses can inherit settings from a parent distribution.
    for n, e in child.uncertainty.items():
        # Only a distribution of the same kind can meaningfully inherit its fields.
        if n in out.uncertainty and e.get("kind", out.uncertainty[n].get("kind")) == out.uncertainty[n].get("kind"):
            out.uncertainty[n].update(e)
        else:
            # A new distribution kind needs its own set of parameters.
            out.uncertainty[n] = e
        out.uncertainty_origin.setdefault(n, []).append(filename)
    # Fabrication entries inherit per-property settings independently.
    for p, e in child.variation.items():
        out.variation.setdefault(p, {}).update(e)
        out.variation_origin.setdefault(p, []).append(filename)
    # Geometry is a structured source of correlated variation.
    if child.geometry is not None:
        # A new geometry group needs no inherited dimensions.
        if out.geometry is None:
            out.geometry = child.geometry
        else:
            # Where a group is inherited, a child can replace just one dimension.
            for k, v in child.geometry.items():
                # Two mappings can combine the inherited spread with a new local parameter.
                if isinstance(v, dict) and isinstance(out.geometry.get(k), dict):
                    out.geometry[k].update(v)
                else:
                    # A scalar or new group replaces the corresponding inherited value.
                    out.geometry[k] = v
    out.alts.update(child.alts)
    # Each relation has its own tolerance and explanatory metadata.
    for r, d in child.relations.items():
        # A bare child value is retained for the later relation-format diagnostic.
        out.relations.setdefault(r, {}).update(d if isinstance(d, dict) else {"value": d})
    sources = dict(out.meta.get("sources") or {})
    sources.update(child.meta.get("sources") or {})
    out.meta.update(child.meta)
    # Preserve the complete list of inherited citations when either file supplies sources.
    if sources:
        out.meta["sources"] = sources
    return out


# load parents recursively, then merge the child.
# return the tree and file kind.
# merge multiple parents from left to right.
# `stack` detects inheritance cycles.
# validate each file's bare physical values before inheritance can hide them.
def _io_read_preset_chain(
    path: Path,  # path = file (1) - filename of the device document on disk - type Path
    stack: tuple[Path, ...],  # stack = parents (1) - files on the active path through the inheritance chain - type tuple[Path, ...]
    errs: list[str],  # errs = errors (1) - destination for problems found while reading this device - type list[str]
    origins: Mapping[Path, str] | None = None,  # origins = filenames (1) - original names to report for prepared experiment files - type Mapping[Path, str] | None
) -> tuple[
    _FlatTree,  # return[0] = device (mixed units) - merged inputs in inheritance order - type _FlatTree
    str,  # return[1] = kind (1) - classification of the requested leaf document - type str scalar
]:
    # A file already on this recursion path would extend itself indefinitely.
    if path in stack:
        raise ConfigError(f"extends cycle: {' -> '.join(str(p.name) for p in stack + (path,))}")
    data = _io_read_device_document(path)
    kind = _validation_document_kind(data, path.name)
    # Prefer a portable repository-relative source path in saved provenance.
    try:
        source_path = str(path.relative_to(PACKAGE_DIR.parent.parent))
    except ValueError:
        # A local experiment outside the repository requires its own source path.
        source_path = str(path)
    # A prepared device file belongs to the original experiment in every parameter history.
    if origins and path in origins:
        source_path = origins[path]
    flat = _packing_device_document(data, source_path, errs)
    # Validate the source file before a child could hide an unsupported physical value.
    for p, node in flat.nodes.items():
        # Experiment overrides may set bare values, while device presets require evidence.
        if node.is_bare and kind in _STRICT_KINDS:
            key = schema.SCHEMA.get(p)
            # Only nonempty physical values require the source and generation fields.
            if key is not None and key.physical and node.bare is not None:
                errs.append(f"{source_path}: {p}: bare value in a preset; write {{value, provenance, generation, source}} "
                            f"(bare numbers are allowed only in overrides)")
    extends = data.get("extends")
    # A single parent name is shorthand for a one-element inheritance list.
    parents = [extends] if isinstance(extends, str) else list(extends or [])
    merged: _FlatTree | None = None
    # Later parents take precedence when more than one parent is specified.
    for parent_name in parents:
        parent_path = _io_find_preset(parent_name, path.parent)
        # The active ancestry distinguishes a true cycle from a shared ancestor.
        parent_tree, _ = _io_read_preset_chain(parent_path, stack + (path,), errs, origins)
        # The first parent initializes the base for the remaining parents.
        merged = parent_tree if merged is None else _assembly_inherited_device(merged, parent_tree, "preset", errs)
    # A root preset supplies all its own values.
    if merged is None:
        return (
            flat,
            kind,
        )
    # The requested file has final precedence over its assembled parents.
    return (
        _assembly_inherited_device(merged, flat, kind, errs),
        kind,
    )
