# Resolve a solver table or sidecar into a parameter value and evidence record.
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from mrm.params.configuration.definitions import (
    ArtefactError,
)
from mrm.params.configuration.yaml_reader import (
    yaml_load,
)

# cache key — absolute path and file/sidecar modification times cache value — data, sidecar metadata, and SHA-256
_ARTEFACT_CACHE: dict[tuple, tuple] = {}


# sha256 hex digest of a file.
def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# sidecar file names accepted for an artefact, in the order they are tried.
def sidecar_candidates(path: Path) -> list[Path]:
    out = [path.with_name(path.name + ".sidecar.json"), path.with_name(path.stem + ".sidecar.json"),
           path.with_name(path.name + ".meta.json"), path.with_name(path.stem + ".meta.json")]
    if path.suffix != ".json":
        out.append(path.with_suffix(".json"))      # thermal artefacts store <stem>.json beside the .npz
    return out


# verify an artefact and return its value plus file and provenance metadata.
# `spec` contains a file path and a dotted key, separated by a colon.
# the JSON sidecar must match the file SHA-256.
# cached data is reused while the file and sidecar modification times stay the same.
# return a copy of the value.
# `at` selects one coordinate of a table by linear interpolation.
# coordinates and values keep the table units.
# values outside the axis range are rejected.
def resolve_from(spec: str, at: Mapping | None, data_root: Path) -> tuple[Any, dict]:
    if not isinstance(spec, str) or ":" not in spec:
        raise ArtefactError(f"from: expects 'extracted/<file>:<dotted.key>', got {spec!r}")
    relative_path, key = spec.rsplit(":", 1)
    path = (Path(data_root) / relative_path).resolve()
    if not path.exists():
        raise ArtefactError(f"artefact {relative_path!r} not found under {data_root}")
    sidecar = next((p for p in sidecar_candidates(path) if p.exists()), None)
    if sidecar is None:
        raise ArtefactError(f"artefact {relative_path!r} has no sidecar (tried {[p.name for p in sidecar_candidates(path)]})")
    mtime = (path.stat().st_mtime_ns, sidecar.stat().st_mtime_ns)
    cache_key = (str(path), mtime)
    if cache_key in _ARTEFACT_CACHE:
        data, metadata, digest = _ARTEFACT_CACHE[cache_key]
    else:
        metadata = json.loads(sidecar.read_text())
        digest = _sha256(path)
        if metadata.get("sha256") != digest:
            raise ArtefactError(f"artefact {relative_path!r}: sha256 {digest[:12]}... does not match its sidecar "
                                f"{str(metadata.get('sha256'))[:12]}... ({sidecar.name})")
        if path.suffix == ".json":
            data = json.loads(path.read_text())
        elif path.suffix in (".yaml", ".yml"):
            data = yaml_load(path.read_text())
        elif path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as archive:
                data = {k: archive[k] for k in archive.files}
        else:
            raise ArtefactError(f"artefact {relative_path!r}: unsupported format {path.suffix}")
        _ARTEFACT_CACHE[cache_key] = (data, metadata, digest)
    node: Any = data
    for part in key.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        elif isinstance(node, (list, tuple)) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        else:
            raise ArtefactError(f"artefact {relative_path!r}: key {key!r} not found (failed at {part!r})")
    if at:
        if not isinstance(node, dict) or "value" not in node or len(at) != 1:
            raise ArtefactError(f"{spec}: 'at' needs a table {{x: [...], value: [...]}} and one x")
        (axis_name, x), = at.items()
        if axis_name not in node:
            raise ArtefactError(f"{spec}: table has no axis {axis_name!r}")
        axis_values = np.asarray(node[axis_name], float)
        table_values = np.asarray(node["value"], float)
        if x < axis_values.min() or x > axis_values.max():
            raise ArtefactError(f"{spec}: {axis_name}={x} is outside the table range [{axis_values.min()}, {axis_values.max()}]")
        node = float(np.interp(x, axis_values, table_values))
    if isinstance(node, np.ndarray):
        node = node.tolist()
    qualifiers = []
    for input_name, input_record in (metadata.get("inputs") or {}).items():
        if isinstance(input_record, dict) and isinstance(input_record.get("provenance"), str):
            qualifiers.append(f"{input_record['provenance']}-{input_name}")
    provenance = f"solver({', '.join(qualifiers)})" if qualifiers else "solver"
    info = {"file": relative_path, "key": key, "sha256": digest, "sidecar": sidecar.name, "provenance": provenance,
            "schema": metadata.get("schema"), "at": dict(at) if at else None}
    return copy.deepcopy(node), info
