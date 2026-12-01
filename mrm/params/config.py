# load and check the physical parameters and settings used by a simulation.
# `load` accepts a preset name, a YAML path, or a mapping.
# it returns a `Config`.
# a physical parameter is stored as a `Leaf` with its value and provenance — the record of where that value came from.
# the load order is inheritance, artefact resolution, alternative selection, overrides, then validation.
# later stages take precedence.
# parents merge from left to right before the child is applied.
# a changed physical value must state its provenance and generation again in a preset.
# values in `Config` keep the units named by their key suffix.
# `Config.si` returns an SI conversion without changing the stored value.
# `realize` builds the SI arrays that the plant uses.
# validation checks names, types, bounds, provenance, uncertainty, variation, and periods expressed in plant ticks.
from __future__ import annotations

import copy
import warnings
from pathlib import Path
from typing import Any, Iterable, Mapping

from mrm.params import schema
from mrm.params.configuration.artifacts import (
    io_read_solver_value,
    io_sidecar_paths,
)
from mrm.params.configuration.checks import (
    _validation_resolved_device,
)
from mrm.params.configuration.choices import (
    _helper_update_setting_names,
    _assembly_hypothesis_choices,
    _helper_parse_alternatives,
    helper_parse_overrides,
)
from mrm.params.configuration.definitions import (
    _ALTERNATIVE_FIELDS,
    _STRICT_KINDS,
    ARTEFACT_FALLBACK_ALT,
    DATA_ROOT,
    GENERATIONS,
    LEAF_FIELDS,
    PRESET_DIR,
    PROVENANCE_RANK,
    PROVENANCE_WORDS,
    ArtefactError,
    ConfigError,
    helper_evidence_rank,
    helper_weakest_evidence,
)
from mrm.params.configuration.inheritance import (
    _packing_device_document,
    _io_read_preset_chain,
    _io_read_device_document,
    _io_find_preset,
    io_read_source_names,
)
from mrm.params.configuration.overrides import (
    _apply_alt,
    _apply_override,
    _make_leaf,
    _pin_for_leaf_override,
    _resolve_label_entries,
)
from mrm.params.configuration.records import (
    Config,
    Leaf,
    UncertaintyEntry,
    VariationEntry,
)
from mrm.params.configuration.yaml_reader import (
    io_read_yaml,
)

__all__ = [
    'ARTEFACT_FALLBACK_ALT',
    'ArtefactError',
    'Config',
    'ConfigError',
    'DATA_ROOT',
    'GENERATIONS',
    'LEAF_FIELDS',
    'Leaf',
    'PRESET_DIR',
    'PROVENANCE_RANK',
    'PROVENANCE_WORDS',
    'UncertaintyEntry',
    'VariationEntry',
    '_ALTERNATIVE_FIELDS',
    '_assembly_hypothesis_choices',
    '_make_leaf',
    '_helper_parse_alternatives',
    '_io_read_device_document',
    '_io_find_preset',
    'load',
    'io_read_source_names',
    'helper_parse_overrides',
    'helper_evidence_rank',
    'io_read_solver_value',
    'io_sidecar_paths',
    'helper_weakest_evidence',
    'io_read_yaml',
]


# load a config, apply selections and overrides, then validate it.
# `preset` is a preset name, YAML path, or parsed mapping.
# mappings cannot use inheritance.
# `alts` selects a leaf alternative or pins an uncertainty choice.
# `overrides` sets values last and holds them in every world.
# both arguments accept mappings or lists of `path=value` strings.
# `sources` supplies allowed citation keys.
# its default is the source registry plus keys in the file metadata.
# `data_root` locates extracted artefacts and defaults to `mrm/data`.
# physical values remain in config units.
# collect validation errors in `ConfigError`.
# use `ArtefactError` when all reported errors concern artefact resolution.
def load(preset: str | Path | Mapping, overrides: Mapping[str, Any] | Iterable[str] | None = None,
         alts: Mapping[str, str] | Iterable[str] | None = None, *, sources: Iterable[str] | Path | None = None,
         data_root: str | Path | None = None) -> Config:
    errors: list[str] = []
    cfg = Config()
    cfg.data_root = Path(data_root) if data_root else DATA_ROOT
    if isinstance(preset, Mapping):
        data = copy.deepcopy(dict(preset))
        kind = (data.get("meta") or {}).get("kind", "preset")
        if data.get("extends"):
            raise ConfigError("a mapping preset cannot use extends:; write it to a file")
        flat = _packing_device_document(data, "<mapping>", errors)
        for p, node in flat.nodes.items():
            key = schema.lookup(p)
            if node.is_bare and kind in _STRICT_KINDS and key is not None and key.physical and node.bare is not None:
                errors.append(f"<mapping>: {p}: bare value in a preset")
        cfg.name = str((data.get("meta") or {}).get("name", "<mapping>"))
    else:
        path = _io_find_preset(preset)
        flat, kind = _io_read_preset_chain(path, (), errors)
        cfg.name = str(flat.meta.get("name", path.stem))
    cfg.kind = kind
    cfg.files = flat.files
    cfg.meta = flat.meta
    cfg.relations_cfg = flat.relations

    # sources
    if sources is None:
        source_keys = io_read_source_names()
    elif isinstance(sources, (str, Path)):
        source_keys = io_read_source_names(Path(sources))
    else:
        source_keys = set(sources)
    extra_source_keys = set((flat.meta.get("sources") or {}).keys())
    if source_keys is None and kind == "test" and extra_source_keys:
        cfg.sources = extra_source_keys                        # a self-contained test preset checks against its own keys
    elif source_keys is None:
        cfg.sources = None
        cfg.warnings.append("mrm/params/sources.yaml does not exist yet: source keys are not checked")
    else:
        cfg.sources = source_keys | extra_source_keys

    # leaves and settings
    for path, node in flat.nodes.items():
        key = schema.lookup(path)
        if schema.is_open(path):
            cfg.open_values[path] = node.bare
            continue
        if not node.is_bare and key is not None and not key.physical:
            setting_leaf = _make_leaf(path, node.leaf, node.origin, cfg, errors)
            cfg.settings[path] = setting_leaf.value
            cfg.setting_leaves[path] = setting_leaf
            continue
        if node.is_bare:
            if key is not None and key.physical and node.bare is not None:
                cfg.leaves[path] = Leaf(path=path, value=node.bare, provenance="override",
                                        origin=node.origin + ["bare value in an experiment file (tagged override)"])
            else:
                cfg.settings[path] = node.bare
            continue
        cfg.leaves[path] = _make_leaf(path, node.leaf, node.origin, cfg, errors)

    cfg.uncertainty = {n: UncertaintyEntry(n, e, flat.uncertainty_origin.get(n, []))
                       for n, e in flat.uncertainty.items()}
    cfg.variation = {p: VariationEntry(p, e, flat.variation_origin.get(p, [])) for p, e in flat.variation.items()}
    cfg.geometry = flat.geometry
    # bare physical values in experiments are overrides.
    # hold them in every world.
    for path, leaf in cfg.leaves.items():
        if leaf.provenance == "override" and leaf.value is not None:
            _pin_for_leaf_override(cfg, path)

    # select alternatives from files, then from the argument
    for p, name in list(flat.alts.items()) + list(_helper_parse_alternatives(alts).items()):
        _apply_alt(cfg, p, name, errors)
    # overrides
    for p, v in helper_parse_overrides(overrides).items():
        _apply_override(cfg, p, v, errors)
    # a pinned label entry pins (or restricts) the entry it follows
    _resolve_label_entries(cfg, errors)
    _helper_update_setting_names(cfg)

    try:
        _validation_resolved_device(cfg, errors)
    except Exception as e:  # noqa: BLE001 - a broken config may break validation - report what was found
        if not errors:
            raise
        errors.append(f"(validation stopped early: {type(e).__name__}: {e})")
    if errors:
        if any("artefact" in m for m in errors) and all(("artefact" in m) or ("from:" in m) for m in errors):
            raise ArtefactError(errors)
        raise ConfigError(errors)
    for w in cfg.warnings:
        warnings.warn(w, stacklevel=2)
    return cfg
