# Capture the YAML an experiment reads and prepare the same inputs for a rerun.
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import yaml

from mrm.params.config import PRESET_DIR, _io_find_preset, io_read_yaml
from mrm.params.configuration.inheritance import _validation_document_kind
from mrm.sim.experiments.settings import ExperimentError, _helper_external_option, _validation_experiment_key
from mrm.sim.records.directories import io_pending_run_file


_WORKSPACE_LOCK = Lock()


@dataclass
class ExperimentInputs:
    # The first copy is the entry file. Later copies are its custom parents in declaration order.
    formats: dict = field(default_factory=dict)
    copies: list[dict] = field(default_factory=list)
    chain: list[dict] = field(default_factory=list)
    # The device loader reads simple YAML. Every prepared filename points back to its author's file.
    origins: dict[Path, str] = field(default_factory=dict)
    raw: dict[Path, bytes] = field(default_factory=dict)


# Keep prepared device files available to later sweep points until this Python process exits.
@cache
def _io_experiment_workspace() -> TemporaryDirectory:  # return = workspace (1) - process-owned directory removed at shutdown - type TemporaryDirectory
    # Caching the owner keeps the directory alive after the experiment has loaded.
    return TemporaryDirectory(prefix="mrm-exp-")


# A shipped parent can be reopened by its stable preset name on another machine.
def helper_is_shipped_preset(
    path: Path,  # path = file (1) - candidate device or corner file - type Path
) -> bool:  # return = shipped (1) - whether the resolved file lies in the package preset collection - type bool scalar
    # Resolve symlinks before deciding whether the file travels with the package.
    return path.resolve().is_relative_to(PRESET_DIR.resolve())


# Separate the run controls from the device fields in a shallow copy of a YAML document.
def _packing_device_options(
    document: dict,  # document = declarations (mixed units) - original device and experiment fields from one YAML file - type dict
    path: Path,  # path = source (1) - original filename to show for an unknown option - type Path
) -> tuple[
    dict,  # return[0] = device (mixed units) - document containing only settings the device loader accepts - type dict
    dict,  # return[1] = options (mixed units) - runner-specific settings from this file alone - type dict
]:
    device = dict(document)
    options = {}
    section = device.get("experiment")
    # A nonmapping section is left for the device schema to diagnose.
    if isinstance(section, dict):
        remaining = dict(section)
        # Extract run settings before the physical parameter schema sees them.
        for key, value in section.items():
            name = str(key)
            # Dotted paths have their own validation when the overrides are resolved.
            if "." not in name:
                _validation_experiment_key(name, str(path))
            # The runner owns extensions such as recording and scoring.
            if _helper_external_option(name):
                options[name] = value
                del remaining[key]
        # The device loader should only receive settings it can apply.
        if remaining:
            device["experiment"] = remaining
        else:
            # An empty experiment section contributes no device settings.
            del device["experiment"]
    return (
        device,
        options,
    )


# Write the device-only document under a name that distinguishes both its contents and its source.
def _io_prepared_device(
    document: dict,  # document = device (mixed units) - device fields with absolute references to prepared parents - type dict
    source: Path,  # source = original (1) - absolute path of the file the experiment author supplied - type Path
    original_text: str | None,  # original_text = input (1) - original YAML when the document needs no edits - type str | None
) -> Path:  # return = prepared (1) - stable path readable by the parameter loader in this process - type Path
    # Retain the original bytes of an unchanged leaf. Large shipped device tables need no YAML rewrite.
    meta = document.get("meta")
    # An explicit device name survives the move to a content-addressed filename.
    if original_text is not None and isinstance(meta, dict) and meta.get("name"):
        text = original_text
    else:
        # Prepared filenames are content hashes. Preserve the default device name from the author's filename.
        document["meta"] = dict(meta) if isinstance(meta, dict) else {}
        document["meta"].setdefault("name", source.stem)
        text = yaml.safe_dump(document, sort_keys=False, default_flow_style=None, width=120)
    # Two parents can share a filename and every device field while declaring different run options.
    digest = hashlib.sha256(bytes(source) + b"\0" + text.encode()).hexdigest()
    # Concurrent first loads must share the same directory owner throughout their experiments.
    with _WORKSPACE_LOCK:
        # An absolute filename lets the device loader follow this prepared parent from any working directory.
        path = Path(_io_experiment_workspace().name, f"{digest}.yaml")
    # A complete existing copy describes the same source and settings.
    if not path.exists():
        # Publish after close so another simultaneous load can only read a complete document.
        with io_pending_run_file(path) as pending:
            pending.write_text(text, encoding="utf-8")
    return path


# Give each saved input a filename the run directory has not already assigned.
def helper_unique_input_name(
    name: str,  # name = candidate (1) - proposed filename for a copied parent or corner - type str scalar
    copies: list[dict],  # copies = reserved (1) - input records whose filenames are already in use - type list[dict]
) -> str:  # return = filename (1) - unused sibling name for the copied YAML file - type str scalar
    # A saved run may be opened on a filesystem that treats upper- and lowercase names as identical.
    taken = {entry["name"].casefold() for entry in copies}
    # The user can name an entry file exactly like a generated parent or corner copy.
    while name.casefold() in taken:
        # A leading underscore distinguishes this copy without hiding its original basename.
        name = "_" + name
    return name


# Follow one input and its parents, preserving the actual bytes used for both the loader and the replay copy.
def _io_capture_input(
    path: Path,  # path = original (1) - resolved filename of this experiment or custom parent - type Path
    name: str | None,  # name = copy (1) - replay filename or None for a parent installed with the model - type str | None
    parents: tuple[Path, ...],  # parents = ancestry (1) - active chain used to distinguish an inheritance cycle from a shared parent - type tuple[Path, ...]
    inputs: ExperimentInputs,  # inputs = snapshot (mixed units) - source bytes, hashes, output copies and original filenames for this load - type ExperimentInputs
) -> tuple[
    Path,  # return[0] = prepared (1) - device-only YAML with resolvable parent paths - type Path
    dict,  # return[1] = options (mixed units) - inherited experiment settings with this file taking precedence - type dict
]:
    # Seeing a source twice on the current path means its inheritance can never finish.
    if path in parents:
        raise ExperimentError(f"extends cycle at {path}")
    # Shared parents must supply exactly the same bytes wherever they enter this experiment.
    if path not in inputs.raw:
        inputs.raw[path] = path.read_bytes()
    raw = inputs.raw[path]
    text = raw.decode()
    parsed = io_read_yaml(text)
    # Only an empty YAML document represents an empty mapping.
    document = {} if parsed is None else parsed
    # A list or scalar has no device or experiment field names.
    if not isinstance(document, dict):
        raise ExperimentError(f"{path}: top level must be a mapping")
    # Validate original metadata before a generated filename can hide a malformed device declaration.
    _validation_document_kind(document, str(path))
    digest = hashlib.sha256(raw).hexdigest()
    # Reserve the child's position before descending so inputs[0] always starts a rerun.
    copy = {"name": name, "original": str(path), "sha256": digest, "text": text}
    # Shipped parents can be reopened by name. Their hashes still belong in the run history.
    if name is not None:
        inputs.copies.append(copy)
    inputs.chain.append({"file": str(path), "sha256": digest})
    source_document = document
    # Versioned experiments keep the whole timeline here and inherit only a device preset.
    if {"setup_version", "export_version", "device"}.intersection(document):
        # Only the entry file defines a contract, and both versions must have supported readers.
        if parents or (document.get("setup_version"), document.get("export_version")) != ("v1", "v2"):
            # Mixing versioned documents would leave two competing recording contracts.
            raise ExperimentError(f"{path}: expected a standalone setup_version: v1 and export_version: v2")
        preset = document.get("device")
        # The physical preset is the only parent the author needs to open.
        if "extends" in document or not isinstance(preset, str) or not preset:
            # A second parent could silently replace the timeline.
            raise ExperimentError(f"{path}: name one device preset under device")
        # Require the two sections that describe changes within a run and between runs.
        if not isinstance(document.get("scenario"), dict) or not isinstance(document.get("experiment"), dict):
            # The device preset alone cannot describe an experiment.
            raise ExperimentError(f"{path}: declare the scenario and experiment in this file")
        kind = document["experiment"].get("kind")
        # These two modes both produce one full nominal trajectory.
        if kind not in ("run", "mc"):
            # A direct grid solve has no physical timeline to record.
            raise ExperimentError(f"{path}: experiment.kind must be run or mc")
        # Keep the authored versions and device name for the export manifest.
        inputs.formats = {k: document[k] for k in ("setup_version", "export_version", "device")}
        document = {k: v for k, v in document.items() if k not in inputs.formats}
        document["extends"] = preset
    # A device preset can itself extend another device preset. Experiment policies stay in the entry file.
    elif parents and inputs.formats and document.get("meta", {}).get("kind") == "experiment":
        raise ExperimentError(f"{path}: device must refer to a device preset")
    device, own_options = _packing_device_options(document, path)
    inherited = {}
    extends = document.get("extends")
    # A single parent name and an ordered list are both valid YAML forms.
    references = [extends] if isinstance(extends, str) else list(extends or [])
    device_parents = []
    copy_parents = []
    # Later parents override earlier ones, then the current file gets the last word.
    for reference in references:
        parent = _io_find_preset(reference, path.parent)
        # A shipped preset travels with the model. A custom parent must travel with the run.
        if helper_is_shipped_preset(parent):
            copy_name = None
            # Explicit paths to package files must become portable names in a replay copy.
            if str(reference).endswith((".yaml", ".yml")):
                copy_parents.append(str(parent.relative_to(PRESET_DIR.resolve()).with_suffix("")))
            else:
                # A preset name already resolves on another machine.
                copy_parents.append(reference)
        else:
            # Numbering parents prevents unrelated files with the same basename from overwriting each other.
            copy_name = helper_unique_input_name(f"_extends_{len(inputs.copies)}_{parent.name}", inputs.copies)
            copy_parents.append(copy_name)
        # Follow shipped ancestry as well. Later sweep points must see exactly the same resolved device.
        prepared, options = _io_capture_input(parent, copy_name, parents + (path,), inputs)
        inherited.update(options)
        device_parents.append(str(prepared))
    # Preserve the author's scalar or list form when substituting parent filenames.
    if references:
        # A list preserves precedence when several parents supply the same field.
        device["extends"] = device_parents if isinstance(extends, list) else device_parents[0]
    # A file that already uses portable names keeps its original text, comments and whitespace.
    if name is not None and copy_parents != references:
        portable = dict(source_document)
        # A scalar parent must remain a scalar after it receives its copied filename.
        portable["extends"] = copy_parents if isinstance(extends, list) else copy_parents[0]
        # Keep a portable preset path under the key used by the author.
        if "device" in source_document:
            portable["device"] = portable.pop("extends")
        # Save the relocated reference so a rerun finds its own copy of the preset.
        copy["text"] = ("# copied by mrm.sim.experiment: extends: names the copies in this folder (or preset names)\n"
                        + yaml.safe_dump(portable, sort_keys=False, default_flow_style=None, width=120))
    # A direct copy is sufficient when the loader can consume every byte of the original document.
    raw_leaf = text if not references and not own_options else None
    prepared = _io_prepared_device(device, path, raw_leaf)
    # Keep repository-relative names for installed ancestors and the author's full path for copied inputs.
    inputs.origins[prepared.resolve()] = str(path) if name is not None else str(path.relative_to(PRESET_DIR.resolve().parents[2]))
    return (
        prepared,
        {**inherited, **own_options},
    )


# Prepare one experiment and freeze the source files its run directory will record.
def io_prepare_experiment_inputs(
    path: Path,  # path = experiment (1) - entry YAML the user selected - type Path
) -> tuple[
    Path,  # return[0] = device (1) - entry file the device loader can read - type Path
    dict,  # return[1] = options (mixed units) - effective experiment settings inherited from the input files - type dict
    ExperimentInputs,  # return[2] = evidence (mixed units) - original filenames, hashes and portable YAML copies - type ExperimentInputs
]:
    original = path.resolve()
    inputs = ExperimentInputs()
    prepared, options = _io_capture_input(original, original.name, (), inputs)
    return (
        prepared,
        options,
        inputs,
    )
