# load and check the physical parameters and settings used by a simulation.
# `io_load_device` accepts a preset name, a YAML path, or a mapping.
# it returns a `Config`.
# a physical parameter is stored as a `Leaf` with its value and provenance — the record of where that value came from.
# the load order is inheritance, artefact resolution, alternative selection, overrides, then validation.
# later stages take precedence.
# parents merge from left to right before the child is applied.
# a changed physical value must state its provenance and generation again in a preset.
# values in `Config` keep the units named by their key suffix.
# `Config.helper_value_in_si` returns an SI conversion without changing the stored value.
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
    _validation_document_kind,
    _io_read_preset_chain,
    _io_read_device_document,
    _io_find_preset,
    io_read_source_names,
)
from mrm.params.configuration.leaves import _assembly_device_leaf
from mrm.params.configuration.overrides import _assembly_apply_override
from mrm.params.configuration.pins import (
    _assembly_pin_alternative,
    _assembly_hold_overridden_leaf,
    _assembly_resolve_labels,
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
    '_assembly_device_leaf',
    '_helper_parse_alternatives',
    '_io_read_device_document',
    '_io_find_preset',
    'io_load_device',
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
def io_load_device(
    preset: str | Path | Mapping,  # preset = input (1) - shipped device name, file path or self-contained parsed device mapping - type str | Path | Mapping
    overrides: Mapping[str, Any] | Iterable[str] | None = None,  # overrides = replacements (field units) - physical values and settings held fixed by the experiment - type Mapping[str, Any] | Iterable[str] | None
    alts: Mapping[str, str] | Iterable[str] | None = None,  # alts = choices (1) - named physical alternatives or hypothesis choices to pin - type Mapping[str, str] | Iterable[str] | None
    *,
    sources: Iterable[str] | Path | None = None,  # sources = citations (1) - source register, iterable of allowed identifiers or default project register - type Iterable[str] | Path | None
    data_root: str | Path | None = None,  # data_root = directory (1) - base path for relative solver tables, defaulting to the shipped data folder - type str | Path | None
    _input_origins: Mapping[Path, str] | None = None,  # _input_origins = filenames (1) - original paths for prepared experiment documents in input histories - type Mapping[Path, str] | None
) -> (
    Config  # return = device (mixed units) - validated physical inputs and sampling rules in the original preset units - type Config
):
    errors: list[str] = []
    cfg = Config()
    # A custom solver directory allows a device to reference its own studies.
    cfg.data_root = Path(data_root) if data_root else DATA_ROOT
    # A parsed mapping can describe a complete device without a preset file.
    if isinstance(preset, Mapping):
        data = copy.deepcopy(dict(preset))
        kind = _validation_document_kind(data, "<mapping>")
        # Relative inheritance needs a file location from which to resolve its parent.
        if data.get("extends"):
            raise ConfigError("a mapping preset cannot use extends:; write it to a file")
        flat = _packing_device_document(data, "<mapping>", errors)
        # Check raw numbers before the loader tags bare experiment values as overrides.
        for p, node in flat.nodes.items():
            key = schema.SCHEMA.get(p)
            # A shipped physical value needs an evidence record to identify its source.
            if node.is_bare and kind in _STRICT_KINDS and key is not None and key.physical and node.bare is not None:
                errors.append(f"<mapping>: {p}: bare value in a preset")
        cfg.name = str((data.get("meta") or {}).get("name", "<mapping>"))
    else:
        # For a named or file-based device, follow the whole inheritance chain before resolving any physics.
        path = _io_find_preset(preset)
        flat, kind = _io_read_preset_chain(path, (), errors, _input_origins)
        cfg.name = str(flat.meta.get("name", path.stem))
    # Preserve the input files and relation tolerances for the run record.
    cfg.kind = kind
    cfg.files = flat.files
    cfg.meta = flat.meta
    cfg.relations_cfg = flat.relations

    # sources
    # The package source register supplies the default citation vocabulary.
    if sources is None:
        source_keys = io_read_source_names()
    # A file argument supplies a separate citation register for this device.
    elif isinstance(sources, (str, Path)):
        source_keys = io_read_source_names(Path(sources))
    else:
        # A Python caller may provide the accepted citation keys directly.
        source_keys = set(sources)
    extra_source_keys = set((flat.meta.get("sources") or {}).keys())
    # A test device can carry a complete source list even when the package register is unavailable.
    if source_keys is None and kind == "test" and extra_source_keys:
        cfg.sources = extra_source_keys                        # a self-contained test preset checks against its own keys
    # Without either source list the loader can only warn that citation membership is unchecked.
    elif source_keys is None:
        cfg.sources = None
        cfg.warnings.append("mrm/params/sources.yaml does not exist yet: source keys are not checked")
    else:
        # A child device can cite both the common register and sources declared in its own metadata.
        cfg.sources = source_keys | extra_source_keys

    # leaves and settings
    # Each merged key becomes a physical input, fixed setting or open scenario/controller value.
    for path, node in flat.nodes.items():
        key = schema.SCHEMA.get(path)
        # The schema permits controller and scenario records to carry their own fields.
        if schema.helper_is_open_field(path):
            cfg.open_values[path] = node.bare
            # The open subtree has no physical-unit or provenance record to resolve.
            continue
        # Some settings include a source record even though they do not describe a physical quantity.
        if not node.is_bare and key is not None and not key.physical:
            setting_leaf = _assembly_device_leaf(path, node.leaf, node.origin, cfg, errors)
            cfg.settings[path] = setting_leaf.value
            cfg.setting_leaves[path] = setting_leaf
            # The setting and its evidence are both stored before moving to the next input.
            continue
        # Bare values do not supply an independent source for a physical quantity.
        if node.is_bare:
            # An explicit numeric experiment override takes precedence over the device’s nominal value.
            if key is not None and key.physical and node.bare is not None:
                # Append the override to its loading history so the origin of the explicit number remains visible.
                cfg.leaves[path] = Leaf(path=path, value=node.bare, provenance="override",
                                        origin=node.origin + ["bare value in an experiment file (tagged override)"])
            else:
                # Other bare entries are ordinary run settings or empty placeholders.
                cfg.settings[path] = node.bare
            # A bare input has no full physical record to build.
            continue
        cfg.leaves[path] = _assembly_device_leaf(path, node.leaf, node.origin, cfg, errors)

    # Keep world uncertainty separate from variation within a device and retain the file that introduced each.
    cfg.uncertainty = {n: UncertaintyEntry(n, e, flat.uncertainty_origin.get(n, []))
                       for n, e in flat.uncertainty.items()}
    cfg.variation = {p: VariationEntry(p, e, flat.variation_origin.get(p, [])) for p, e in flat.variation.items()}
    cfg.geometry = flat.geometry
    # bare physical values in experiments are overrides.
    # hold them in every world.
    for path, leaf in cfg.leaves.items():
        # A realized world must keep a nonempty value explicitly overridden by the experiment.
        if leaf.provenance == "override" and leaf.value is not None:
            _assembly_hold_overridden_leaf(cfg, path)

    # A command-line selection replaces a file selection for the same input. Different inputs constrain one world.
    selections = flat.alts | _helper_parse_alternatives(alts)
    # Apply each final selection once so a replaced choice cannot constrain the world.
    for p, name in selections.items():
        # Selecting a choice also reconciles any correlated hypothesis that controls the same property.
        _assembly_pin_alternative(cfg, p, name, errors)
    # overrides
    for p, v in helper_parse_overrides(overrides).items():
        # A final numeric override fixes the input for the resulting world draws.
        _assembly_apply_override(cfg, p, v, errors)
    # a pinned label entry pins (or restricts) the entry it follows
    _assembly_resolve_labels(cfg, errors)
    _helper_update_setting_names(cfg)

    # Check the complete merged configuration after all requested changes have taken effect.
    try:
        _validation_resolved_device(cfg, errors)
    except Exception as e:  # noqa: BLE001 - a broken config may break validation - report what was found
        # Unexpected validator faults must surface directly when the input has no earlier diagnostic.
        if not errors:
            raise
        # When malformed inputs stop further validation, keep the original problems along with the stopping reason.
        errors.append(f"(validation stopped early: {type(e).__name__}: {e})")
    # A configuration with any unresolved problem cannot be used to start a reproducible run.
    if errors:
        # Expose a solver-input error separately when every reported problem concerns a referenced physical table.
        if any("artefact" in m for m in errors) and all(("artefact" in m) or ("from:" in m) for m in errors):
            raise ArtefactError(errors)
        # Mixed or ordinary preset errors retain all paths and their reasons.
        raise ConfigError(errors)
    # Return usable devices with explicit warnings about any fallbacks or missing source checks.
    for w in cfg.warnings:
        warnings.warn(w, stacklevel=2)
    return cfg
