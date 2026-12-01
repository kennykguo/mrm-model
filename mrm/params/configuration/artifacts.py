# Read a value from saved solver output and carry its evidence into the resolved device.
from __future__ import annotations

import copy
import hashlib
import json
from io import BytesIO
from pathlib import Path
from typing import Any, Mapping
from zipfile import BadZipFile

import numpy as np
import yaml

from mrm.params.configuration.definitions import ArtefactError, MissingArtefactError
from mrm.params.configuration.yaml_reader import io_read_yaml

# Keep only the latest verified payload for each path. Reading a value returns an independent copy.
_ARTEFACT_CACHE: dict[Path, tuple[str, Any]] = {}


# List the supported metadata filenames in the order used by the device loader.
def io_sidecar_paths(
    path: Path,  # path = file (1) - physical table or solver output named by the device preset - type Path
) -> (
    list[Path]  # return = candidates (1) - possible metadata paths in lookup order - type list[Path]
):
    # Prefer metadata attached to the full filename before trying the shared stem.
    candidates = [path.with_name(path.name + ".sidecar.json"), path.with_name(path.stem + ".sidecar.json"),
                  path.with_name(path.name + ".meta.json"), path.with_name(path.stem + ".meta.json")]
    # Thermal studies pair the binary response with a JSON record of the same stem.
    if path.suffix != ".json":
        candidates.append(path.with_suffix(".json"))
    return candidates


# Decode the exact bytes whose digest matched the metadata, reusing a decoded copy when possible.
def _cache_solver_table(
    path: Path,  # path = source (1) - file path specifying the serialization format - type Path
    data: bytes,  # data = payload (1) - complete serialized solver output - type bytes
    digest: str,  # digest = sha256 (1) - content hash verified against the companion metadata - type str scalar
) -> (
    Any  # return = table (mixed units) - decoded values accessible by key or sequence index - type Any
):
    previous = _ARTEFACT_CACHE.get(path)
    # A timestamp can survive a copy or a restore. Content equality establishes that the decoded data still applies.
    if previous is not None and previous[0] == digest:
        return previous[1]
    # The extension is the format specified by the producer of this table.
    if path.suffix == ".json":
        table = json.loads(data)
    # YAML data use the same scientific notation rules as the device preset.
    elif path.suffix in (".yaml", ".yml"):
        table = io_read_yaml(data.decode("utf-8"))
    # NPZ stores named arrays rather than a text document.
    elif path.suffix == ".npz":
        # Materialize the members while the archive is open.
        with np.load(BytesIO(data), allow_pickle=False) as archive:
            table = {key: archive[key] for key in archive.files}
    else:
        # An unrecognized format has no defined mapping from a key to a physical value.
        raise ArtefactError(f"artefact {path.name!r}: unsupported format {path.suffix}")
    _ARTEFACT_CACHE[path] = (digest, table)
    return table


# Interpolate a one-dimensional solver table at a coordinate in its recorded units.
def _helper_interpolate_solver_table(
    spec: str,  # spec = source (1) - filename and key used in diagnostics - type str scalar
    table: Any,  # table = samples (mixed units) - object selected by that key in the solver output - type Any
    at: Mapping,  # at = coordinate (table axis units) - single axis name and requested coordinate - type Mapping
) -> (
    float  # return = estimate (table value units) - linearly interpolated physical value - type float scalar
):
    # One scalar lookup needs exactly one axis and its paired value samples.
    if not isinstance(table, dict) or "value" not in table or len(at) != 1:
        raise ArtefactError(f"{spec}: 'at' needs a table with one axis and a value array")
    (name, coordinate), = at.items()
    # A misspelled axis could select a different physical coordinate.
    if name not in table:
        raise ArtefactError(f"{spec}: table has no axis {name!r}")
    # Reject nonnumeric coordinates and samples at the point where the loader can identify their source.
    try:
        axis = np.asarray(table[name], dtype=float)
        values = np.asarray(table["value"], dtype=float)
        position = float(coordinate)
    except (TypeError, ValueError, OverflowError) as error:
        # A physical lookup requires numeric samples and a scalar coordinate.
        raise ArtefactError(f"{spec}: {name} and its values must be numeric") from error
    # Pair each finite axis sample with exactly one finite table value.
    if axis.ndim != 1 or axis.size == 0 or axis.shape != values.shape or not (
        np.isfinite(axis).all() and np.isfinite(values).all() and np.isfinite(position)
    ):
        raise ArtefactError(f"{spec}: {name} needs matching finite, nonempty one-dimensional samples")
    # A descending sweep has the same interpolation intervals when both arrays are reversed together.
    if axis[-1] < axis[0]:
        axis, values = axis[::-1], values[::-1]
    # Repeated or reversed intervals make the interpolation coordinate ambiguous.
    if np.any(np.diff(axis) <= 0):
        raise ArtefactError(f"{spec}: {name} must be strictly monotonic")
    # The table provides no evidence beyond its endpoints.
    if position < axis[0] or position > axis[-1]:
        raise ArtefactError(f"{spec}: {name}={position} is outside the table range [{axis[0]}, {axis[-1]}]")
    # Interpolate between adjacent measurements on their recorded coordinate scale.
    return float(np.interp(position, axis, values))


# Resolve a preset's file and key, verify its contents and preserve the assumptions that limit its evidence.
def io_read_solver_value(
    spec: str,  # spec = reference (1) - solver table path and dotted key separated by a colon - type str scalar
    at: Mapping | None,  # at = location (table axis units) - optional single coordinate for interpolation - type Mapping or None
    data_root: Path,  # data_root = directory (1) - base directory used for the preset's relative table paths - type Path
) -> tuple[
    Any,  # return[0] = value (table units) - independent copy of the selected physical value or table - type Any
    dict,  # return[1] = evidence (1) - file, key, hash, provenance and lookup coordinate - type dict
]:
    # A preset must identify both the file and the value it supplies.
    if not isinstance(spec, str) or ":" not in spec:
        raise ArtefactError(f"from: expects 'extracted/<file>:<dotted.key>', got {spec!r}")
    relative_path, key = spec.rsplit(":", 1)
    # References in a preset are relative to its data directory.
    path = (Path(data_root) / relative_path).resolve()
    # A missing source can trigger an explicitly named fallback in the device preset.
    try:
        data = path.read_bytes()
    except FileNotFoundError as error:
        # Only this failed read establishes that the physical table is missing.
        raise MissingArtefactError(f"artefact {relative_path!r} not found under {data_root}") from error
    except OSError as error:
        # An inaccessible or invalid file path supplies no evidence for using a fallback.
        raise ArtefactError(f"artefact {relative_path!r} cannot be read: {error}") from error
    candidates = io_sidecar_paths(path)
    sidecar = next((candidate for candidate in candidates if candidate.is_file()), None)
    # An existing table requires the producer's digest and evidence.
    if sidecar is None:
        raise ArtefactError(f"artefact {relative_path!r} has no sidecar (tried {[p.name for p in candidates]})")
    # Parse the evidence independently so an invalid sidecar identifies the file that needs repair.
    try:
        metadata = json.loads(sidecar.read_bytes())
    except (OSError, ValueError) as error:
        # The table exists, but its producer’s metadata cannot certify its contents.
        raise ArtefactError(f"artefact {relative_path!r}: unreadable metadata in {sidecar.name}: {error}") from error
    # The checksum and input evidence are identified by name in the metadata record.
    if not isinstance(metadata, dict) or not isinstance(metadata.get("inputs", {}), dict):
        raise ArtefactError(f"artefact {relative_path!r}: {sidecar.name} must contain a mapping with named inputs")
    digest = hashlib.sha256(data).hexdigest()
    # Verify the bytes used for this lookup even if a previous version had the same modification time.
    if metadata.get("sha256") != digest:
        raise ArtefactError(f"artefact {relative_path!r}: sha256 {digest[:12]}... does not match its sidecar "
                            f"{str(metadata.get('sha256'))[:12]}... ({sidecar.name})")
    # A checksum covers bytes. It cannot establish that the saved table can actually be decoded.
    try:
        node = _cache_solver_table(path, data, digest)
    except ArtefactError:
        # Preserve a more specific diagnostic such as an unsupported table format.
        raise
    except (ValueError, OSError, EOFError, BadZipFile, yaml.YAMLError) as error:
        # The producer must repair the verified but unreadable data before this preset can run.
        raise ArtefactError(f"artefact {relative_path!r}: cannot decode solver output: {error}") from error
    # A dotted key can pass through a dictionary or an indexed list in the saved output.
    for part in key.split("."):
        # Mapping keys can name physical quantities or nested groups.
        if isinstance(node, dict) and part in node:
            node = node[part]
        # A numeric path component can select one existing element in a stored sequence.
        elif isinstance(node, (list, tuple)) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        else:
            # Include the first missing component to identify the mismatched table version.
            raise ArtefactError(f"artefact {relative_path!r}: key {key!r} not found (failed at {part!r})")
    # Some device inputs use one temperature or wavelength from a whole response curve.
    if at:
        node = _helper_interpolate_solver_table(spec, node, at)
    # Convert array values to the list representation expected by the YAML parameter loader.
    if isinstance(node, np.ndarray):
        node = node.tolist()
    qualifiers = []
    # A solver value inherits the evidence quality of its geometry and material assumptions.
    for name, record in (metadata.get("inputs") or {}).items():
        # Only explicitly labelled inputs can contribute a provenance category.
        if isinstance(record, dict) and isinstance(record.get("provenance"), str):
            qualifiers.append(f"{record['provenance']}-{name}")
    # An unqualified result still records the solver as its immediate source.
    provenance = f"solver({', '.join(qualifiers)})" if qualifiers else "solver"
    info = {"file": relative_path, "key": key, "sha256": digest, "sidecar": sidecar.name,
            "provenance": provenance, "schema": metadata.get("schema"),
            "at": dict(at) if at else None}  # Keep the lookup coordinate when the preset specified one.
    # The preset can modify its own copy without contaminating the shared decoded table.
    return (
        copy.deepcopy(node),
        info,
    )
