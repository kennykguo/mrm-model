# Save optical extraction results together with their geometry, materials and solver versions.
from __future__ import annotations

from mrm.core.files import io_sha256_file

import datetime
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Mapping

import numpy as np

from mrm.params.extraction.mode_study.geometry import DATA_DIR, FSR_DESIGN_HZ, XSec
from mrm.units import C0


# python, platform and solver package versions, for the sidecar.
def helper_tool_versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for p in ("numpy", "scipy", "femwell", "scikit-fem", "gmsh", "shapely", "tidy3d", "meshio"):
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = None
    return out




# convert arrays, numpy scalars, and complex values to JSON-compatible types.
# complex numbers become {re, im}.
# non-finite Python floats become None.
# containers are copied recursively.
# numpy floating scalars are cast to float.
def _helper_jsonable(
    o,
):
    if isinstance(o, dict):
        return {str(k): _helper_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_helper_jsonable(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return _helper_jsonable(o.tolist())
    if isinstance(o, complex):
        return {"re": o.real, "im": o.imag}
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


# write `<name>.json` and its sidecar `<name>.sidecar.json`.
# returns both paths.
# the sidecar holds the schema, the sha256 of the data file, the inputs, the tool versions, the mesh or resolution, the validation numbers and created_utc (docs/ARCHITECTURE.md, '5. Artefact formats').
def io_write_artefact(
    name: str,
    data: Mapping,
    sidecar: Mapping,
    *,
    out_dir: Path | None = None,
) -> tuple[
    Path,
    Path,
]:
    directory = Path(out_dir) if out_dir is not None else DATA_DIR
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.json"
    path.write_text(json.dumps(_helper_jsonable(dict(data)), indent=1, sort_keys=False) + "\n")
    sidecar_data = dict(_helper_jsonable(dict(sidecar)))
    sidecar_data["sha256"] = io_sha256_file(path)
    sidecar_data["data_file"] = path.name
    sidecar_data.setdefault("created_utc", datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    sidecar_data.setdefault("tool_versions", helper_tool_versions())
    sidecar_path = directory / f"{name}.sidecar.json"
    sidecar_path.write_text(json.dumps(_helper_jsonable(sidecar_data), indent=1) + "\n")
    return (
        path,
        sidecar_path,
    )


# Saved in the sidecars as inputs.geometry.provenance_note (its text is part of the data).
GEOMETRY_PROVENANCE_NOTE = ("one provenance word for the whole cross-section (the weakest of its parts): every "
                            "hypothesis has at least one unpublished dimension (slab depth, rib width, sidewall "
                            "angle or cladding), so it is 'assumed'; per-field provenance is in provenance_by_field")


# record geometry assumptions separately from numerical solver provenance.
# the whole cross-section is labelled assumed because some dimensions are not public.
# retain each field's provenance and list assumptions without ranges.
# the runtime loader uses this record to label values from the artifact.
def packing_geometry_input(
    xs: XSec,
) -> dict:
    d = xs.packing_artefact_record()
    d["provenance_by_field"] = d.pop("provenance")
    d["provenance"] = "assumed"
    d["provenance_note"] = GEOMETRY_PROVENANCE_NOTE
    d["ranges_not_assigned"] = packing_unranged_assumptions(xs)
    return d


# the assumed geometry values that have NO range in `ranges_nm`.
# Neither a Jacobian nor `realize` propagates their uncertainty.
# they are the sidewall angle, every other field whose provenance starts with 'assumed', and the cladding stack.
def packing_unranged_assumptions(
    xs: XSec,
) -> dict:
    prov = dict(xs.provenance)
    out = {}
    if "sidewall_deg" not in xs.ranges_nm:
        out["sidewall_deg"] = (f"{xs.sidewall_deg:g} deg ({prov.get('sidewall_deg', 'assumed: vertical walls')}); "
                               "no range assigned and no sensitivity computed; realize has no sidewall dimension")
    for k, v in prov.items():
        if k in ("note", "sidewall_deg") or k in xs.ranges_nm or not str(v).startswith("assumed"):
            continue
        out[k] = f"{v}; no range assigned and no sensitivity computed"
    out["clad"] = (f"SiO2 ({xs.top_kind}) above and beside the core, SiO2 ({xs.box_kind}) BOX, indices from "
                   "mrm.materials: the cladding stack (no liner, no index spread, thickness) is assumed and has no "
                   "range")
    return out


# sidecar `inputs.materials` — the mrm.materials record with the provenance word 'literature'.
def packing_materials_input() -> dict:
    from mrm import materials
    return {**materials.packing_material_sources(), "provenance": "literature"}


# read `<name>.json` and its sidecar.
# with `verify`, raise ValueError if the sha256 does not match.
def io_load_artefact(
    name: str,
    *,
    verify: bool = True,
    out_dir: Path | None = None,
) -> tuple[
    dict,
    dict,
]:
    directory = Path(out_dir) if out_dir is not None else DATA_DIR
    path = directory / f"{name}.json"
    sidecar = json.loads((directory / f"{name}.sidecar.json").read_text())
    if verify and sidecar.get("sha256") != io_sha256_file(path):
        raise ValueError(f"{path.name}: sha256 does not match its sidecar")
    return (
        json.loads(path.read_text()),
        sidecar,
    )


# ring radius, um, that gives the FSR (Hz) — the round-trip length is L = c / (n_g FSR), and r = L / (2 pi).
def physics_radius_for_fsr_um(
    n_g: float,
    fsr_hz: float = FSR_DESIGN_HZ,
) -> float:
    return C0 / (n_g * fsr_hz) / (2 * math.pi) * 1e6


# print a progress line with the wall-clock time.
def io_log_progress(
    msg: str,
) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
