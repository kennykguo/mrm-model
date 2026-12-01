# Read presets in inheritance order and merge their settings and parameter records.
from __future__ import annotations

import copy
import difflib
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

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
    yaml_load,
)


# path of a preset name or a YAML file.
# a name `x` is tried as `<base>/x.yaml`, `presets/x.yaml`, then `presets/private/x.yaml`.
# a relative `.yaml` path is tried beside `base` first (the directory of the file that extends it), then as given (relative to the working directory), then as `presets/<file name>`.
# an absolute path is tried as given, then as `presets/<file name>`.
def _resolve_file(name: str | Path, base: Path | None = None) -> Path:
    path = Path(name)
    candidates = []
    if path.suffix in (".yaml", ".yml"):
        candidates += ([base / path] if base and not path.is_absolute() else []) + [path] + [PRESET_DIR / path.name]
    else:
        candidates += [PRESET_DIR / f"{name}.yaml", PRESET_DIR / "private" / f"{name}.yaml"]
        if base:
            candidates.insert(0, base / f"{name}.yaml")
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise ConfigError(f"preset or file {str(name)!r} not found (looked in {[str(candidate) for candidate in candidates]})")


# the top-level mapping of a YAML file (an empty file gives {}).
def _read_yaml(path: Path) -> dict:
    with open(path) as stream:
        data = yaml_load(stream.read()) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return data


# source keys of `mrm/params/sources.yaml` (a mapping key -> citation, a list of keys, or a list of {key — ...}).
# returns None when the file does not exist yet.
def load_sources(path: Path | None = None) -> set[str] | None:
    path = Path(path) if path else SOURCES_FILE
    if not path.exists():
        return None
    data = yaml_load(path.read_text()) or {}
    if isinstance(data, dict):
        if "sources" in data and isinstance(data["sources"], (dict, list)):
            data = data["sources"]
        if isinstance(data, dict):
            return set(map(str, data))
    keys = set()
    for item in data:
        if isinstance(item, str):
            keys.add(item)
        elif isinstance(item, dict):
            keys.add(str(item.get("key") or next(iter(item))))
    return keys


# true for a provenance leaf — a mapping with `value` or `from`.
def _is_leaf_mapping(v: Any) -> bool:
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
def _flatten_uncertainty(tree: dict, prefix: str, out: dict, errs: list[str], where: str) -> None:
    for k, v in tree.items():
        name = f"{prefix}{k}"
        if isinstance(v, dict) and "kind" in v:
            out[name] = copy.deepcopy(v)
        elif isinstance(v, dict):
            _flatten_uncertainty(v, name + ".", out, errs, where)
        else:
            errs.append(f"{where}: uncertainty.{name} must be an entry mapping with 'kind', got {v!r}")


# flatten one file's tree into path -> node (leaf mapping or bare value).
def _flatten_file(data: dict, fname: str, errs: list[str]) -> _FlatTree:
    flat = _FlatTree(files=[fname])
    for top, v in data.items():
        if top == "extends":
            continue
        if top == "alts":
            if not isinstance(v, dict):
                errs.append(f"{fname}: alts must be a mapping {{path: alternative}}")
            else:
                flat.alts.update({str(a): str(b) for a, b in v.items()})
            continue
        if top == "relations":
            if not isinstance(v, dict):
                errs.append(f"{fname}: relations must be a mapping {{relation: {{tolerance_rel: ...}}}}")
            else:
                flat.relations.update(copy.deepcopy(v))
            continue
        if top == "uncertainty":
            if v:
                _flatten_uncertainty(v, "", flat.uncertainty, errs, fname)
                for n in flat.uncertainty:
                    flat.uncertainty_origin.setdefault(n, []).append(fname)
            continue
        if top == "variation":
            for p, e in (v or {}).items():
                if p == "geometry":
                    flat.geometry = copy.deepcopy(e)
                elif isinstance(e, dict):
                    flat.variation[str(p)] = copy.deepcopy(e)
                    flat.variation_origin.setdefault(str(p), []).append(fname)
                else:
                    errs.append(f"{fname}: variation.{p} must be an entry mapping keyed by config path, e.g. "
                                f"variation.ring.optics.resonance_offset_nm: {{die_sigma: 6.0, ring_sigma: 2.0, "
                                f"provenance: ...}} (the old *_sigma_* keys are replaced by such entries)")
            continue
        if top == "meta":
            flat.meta = copy.deepcopy(v or {})
            continue
        if top not in schema.TOP_SECTIONS:
            sugg = difflib.get_close_matches(top, list(schema.TOP_SECTIONS) + list(schema.SPECIAL_TOP), n=1)
            hint = f" (did you mean {sugg[0]!r}?)" if sugg else ""
            msg = schema.DELETED.get(top)
            errs.append(f"{fname}: unknown top-level section {top!r}{hint}" + (f": {msg}" if msg else ""))
            continue
        _flatten_tree(v, top, flat, fname, errs)
    return flat


# flatten one section — stop at a provenance leaf, a table, an open subtree or a bare value.
def _flatten_tree(v: Any, path: str, flat: _FlatTree, fname: str, errs: list[str]) -> None:
    # Older resolved presets recorded the number of terms in the retired optical approximation.
    if path == "ring.optics.tcmt_orders":
        warnings.warn(f"{fname}: {path} is a retired setting and has no effect on exact ring optics", stacklevel=2)
        return
    key = schema.lookup(path)
    if schema.is_open(path) or (key is not None and key.type == "map" and not key.physical):
        flat.nodes[path] = _FlatNode(bare=copy.deepcopy(v), is_bare=True, origin=[fname])
        return
    if _is_leaf_mapping(v):
        bad = set(v) - LEAF_FIELDS
        if bad:
            for b in sorted(bad):
                s = difflib.get_close_matches(b, sorted(LEAF_FIELDS), n=1)
                errs.append(f"{fname}: {path}: unknown leaf field {b!r}" + (f" (did you mean {s[0]!r}?)" if s else ""))
        flat.nodes[path] = _FlatNode(leaf=copy.deepcopy(v), origin=[fname])
        return
    if isinstance(v, dict) and not (key is not None and key.type == "table"):
        if not v:
            return
        for k, sub in v.items():
            _flatten_tree(sub, f"{path}.{k}", flat, fname, errs)
        return
    flat.nodes[path] = _FlatNode(bare=copy.deepcopy(v), is_bare=True, origin=[fname])


# merge the child over the parent and retain the source history.
# a changed physical value must restate provenance and generation.
# remove the old value reference before merging its replacement.
# merge alternatives by name.
# a null child alternative removes that inherited alternative.
def _merge(parent: _FlatTree, child: _FlatTree, child_kind: str, errs: list[str]) -> _FlatTree:
    out = _FlatTree(nodes=dict(parent.nodes), uncertainty=copy.deepcopy(parent.uncertainty),
                    uncertainty_origin={k: list(v) for k, v in parent.uncertainty_origin.items()},
                    variation=copy.deepcopy(parent.variation),
                    variation_origin={k: list(v) for k, v in parent.variation_origin.items()},
                    geometry=copy.deepcopy(parent.geometry), alts=dict(parent.alts),
                    relations=copy.deepcopy(parent.relations), meta=copy.deepcopy(parent.meta),
                    files=parent.files + child.files)
    filename = child.files[0]
    for path, node in child.nodes.items():
        previous = out.nodes.get(path)
        if previous is None or previous.is_bare or node.is_bare:
            if previous is not None and not previous.is_bare and node.is_bare and child_kind in _STRICT_KINDS:
                key = schema.lookup(path)
                if key is not None and key.physical:
                    errs.append(f"{filename}: {path}: bare value replaces a provenance leaf; restate it as "
                                f"{{value, provenance, generation, source}}")
            new = _FlatNode(leaf=copy.deepcopy(node.leaf), bare=copy.deepcopy(node.bare), is_bare=node.is_bare,
                            origin=(previous.origin if previous else []) + node.origin)
            out.nodes[path] = new
            continue
        merged = dict(previous.leaf)
        changed = False
        for value_field in ("value", "from", "at"):
            if value_field in node.leaf and node.leaf[value_field] != previous.leaf.get(value_field):
                changed = True
        if changed:
            missing = [f for f in ("provenance", "generation") if f not in node.leaf]
            if missing:
                errs.append(f"{filename}: {path}: changes the value of a parent leaf without restating "
                            f"{' and '.join(missing)}")
            for value_field in ("value", "from", "at"):
                merged.pop(value_field, None)
        if "alternatives" in node.leaf and "alternatives" in previous.leaf:
            alternatives = dict(previous.leaf["alternatives"] or {})
            alternatives.update(node.leaf["alternatives"] or {})
            # a null child alternative removes an inherited choice whose meaning no longer applies.
            for alternative_name in [alternative_name for alternative_name,
                a in (node.leaf["alternatives"] or {}).items() if a is None]:
                if alternative_name not in (previous.leaf["alternatives"] or {}):
                    errs.append(f"{filename}: {path}: alternative {alternative_name!r} is null, but the parent has no such alternative")
                alternatives.pop(alternative_name, None)
            merged.update(node.leaf)
            merged["alternatives"] = alternatives
        else:
            merged.update(node.leaf)
        out.nodes[path] = _FlatNode(leaf=merged,
                                    origin=previous.origin + [f"{filename}" + (" (value changed)" if changed else "")])
    for n, e in child.uncertainty.items():
        if n in out.uncertainty and e.get("kind", out.uncertainty[n].get("kind")) == out.uncertainty[n].get("kind"):
            out.uncertainty[n].update(e)
        else:
            out.uncertainty[n] = e
        out.uncertainty_origin.setdefault(n, []).append(filename)
    for p, e in child.variation.items():
        out.variation.setdefault(p, {}).update(e)
        out.variation_origin.setdefault(p, []).append(filename)
    if child.geometry is not None:
        if out.geometry is None:
            out.geometry = child.geometry
        else:
            for k, v in child.geometry.items():
                if isinstance(v, dict) and isinstance(out.geometry.get(k), dict):
                    out.geometry[k].update(v)
                else:
                    out.geometry[k] = v
    out.alts.update(child.alts)
    for r, d in child.relations.items():
        out.relations.setdefault(r, {}).update(d if isinstance(d, dict) else {"value": d})
    sources = dict(out.meta.get("sources") or {})
    sources.update(child.meta.get("sources") or {})
    out.meta.update(child.meta)
    if sources:
        out.meta["sources"] = sources
    return out


# load parents recursively, then merge the child.
# return the tree and file kind.
# merge multiple parents from left to right.
# `stack` detects inheritance cycles.
# validate each file's bare physical values before inheritance can hide them.
def _load_chain(path: Path, stack: tuple[Path, ...], errs: list[str]) -> tuple[_FlatTree, str]:
    if path in stack:
        raise ConfigError(f"extends cycle: {' -> '.join(str(p.name) for p in stack + (path,))}")
    data = _read_yaml(path)
    kind = (data.get("meta") or {}).get("kind", "preset")
    if kind not in schema.SCHEMA["meta.kind"].enum:
        errs.append(f"{path.name}: meta.kind {kind!r} is not one of {schema.SCHEMA['meta.kind'].enum}")
    if kind == "corner":
        extra = set(data) - {"extends", "meta", "alts"}
        if extra:
            errs.append(f"{path.name}: a corner preset may contain only extends, meta and alts; "
                        f"found {sorted(extra)}")
    try:
        source_path = str(path.relative_to(PACKAGE_DIR.parent.parent))
    except ValueError:
        source_path = str(path)
    flat = _flatten_file(data, source_path, errs)
    for p, node in flat.nodes.items():
        if node.is_bare and kind in _STRICT_KINDS:
            key = schema.lookup(p)
            if key is not None and key.physical and node.bare is not None:
                errs.append(f"{source_path}: {p}: bare value in a preset; write {{value, provenance, generation, source}} "
                            f"(bare numbers are allowed only in overrides)")
    extends = data.get("extends")
    parents = [extends] if isinstance(extends, str) else list(extends or [])
    merged: _FlatTree | None = None
    for parent_name in parents:
        parent_path = _resolve_file(parent_name, path.parent)
        parent_tree, _ = _load_chain(parent_path, stack + (path,), errs)
        merged = parent_tree if merged is None else _merge(merged, parent_tree, "preset", errs)
    if merged is None:
        return flat, kind
    return _merge(merged, flat, kind, errs), kind
