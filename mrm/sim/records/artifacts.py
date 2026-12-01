"""Record the measured, fitted and alternative input files attached to a device."""
from __future__ import annotations

from pathlib import Path
from typing import Any
from mrm.core.device_inputs import helper_design_getter
from mrm.core.files import io_sha256_file
from mrm.material_properties.source import io_material_digest
from .identity import DATA_ROOT


# record that config path `path` uses the file `rel` (relative to the data root).
def packing_artifact_use(
    found: dict,  # found = sources (1) - file records indexed by the solver data path - type dict
    rel: str | None,  # rel = file (1) - solver file relative to the data root or an explicit absolute path - type str | None
    path: str,  # path = consumer (1) - full parameter or model name that uses the referenced input - type str scalar
    selected: bool,  # selected = active (1) - true when the resolved nominal input uses this file - type bool scalar
    recorded: str | None = None,  # recorded = digest (1) - checksum verified by the loader when the file was read, when available - type str | None
) -> (
    None  # return = None - merge this input file and its use into the device evidence record - type None
):
    # A literal preset value can have no backing solver file.
    if not rel:
        # Such a value belongs in the resolved parameters and has no file digest to record.
        return
    entry = found.setdefault(rel, {"file": rel, "used_by": [], "selected": False, "recorded_sha256": None})
    # Multiple physical parameters can use different entries in one solver table.
    if path not in entry["used_by"]:
        entry["used_by"].append(path)
    entry["selected"] = entry["selected"] or selected
    # Keep the checksum seen by the loader for a later comparison with the file on disk.
    if recorded and not entry["recorded_sha256"]:
        entry["recorded_sha256"] = recorded


# Split a reference such as extracted/modes_rib160.json:jacobian into its filename and in-file lookup.
def helper_artifact_path(
    spec: Any,  # spec = reference (1) - a device artifact reference such as extracted/file.json:key, or an absent selection - type Any
) -> (
    str | None  # return = file (1) - filename without the in-file quantity, or None for an absent source - type str | None
):
    # A constant or absent selection has no file reference to split.
    if not isinstance(spec, str) or not spec:
        # Leave its source path absent from the list of solver files.
        return None
    return spec.split(":", 1)[0]


# collect selected and alternative data dependencies with their current checksums.
# include leaf artefacts, alternative references, the active thermal ROM, realized thermal inputs, and materials data.
# selected distinguishes a current value from a possible alternative.
# used_by records config paths.
# compare the current checksum with any checksum verified earlier by the loader and retain sidecar checksums when present.
def io_run_artifacts(
    cfg: Any,  # cfg = device (declared units) - resolved device or compatible historical input record - type Any
    pp: Any = None,  # pp = plant (SI units) - optional realized device, including the thermal source that was actually loaded - type Any
    *,
    data_root: str | Path | None = None,  # data_root = directory (1) - resolved device data folder, or its configured default - type str | Path | None
) -> (
    list[dict]  # return = files (1) - source files with the selecting parameters, current and recorded checksums and sidecar evidence - type list[dict]
):
    # An explicit data root locates a user-supplied set of extracted device inputs.
    root = Path(data_root) if data_root is not None else Path(getattr(cfg, "data_root", DATA_ROOT))
    found: dict[str, dict] = {}

    # Each resolved parameter may have a selected file and additional uncertainty candidates.
    for p, leaf in sorted(getattr(cfg, "leaves", {}).items()):
        artefact = getattr(leaf, "artefact", None)
        # Record the file selected for the nominal parameter and the digest seen at load time.
        if artefact:
            packing_artifact_use(found, artefact.get("file"), p, True, artefact.get("sha256"))
        # An uncertainty draw can select a different measured geometry from the nominal device.
        for alt_name, alt in sorted((getattr(leaf, "alternatives", None) or {}).items()):
            alternative_artefact = alt.get("artefact") or alt.get("_resolved_artefact")
            # A resolved candidate already carries the source and sometimes the checksum.
            if alternative_artefact:
                packing_artifact_use(found, alternative_artefact.get("file"), f"{p}#{alt_name}", False, alternative_artefact.get("sha256"))
            spec = alt.get("from")
            # Some preset versions put the source reference inside a value object.
            if spec is None and isinstance(alt.get("value"), dict):
                spec = alt["value"].get("from")
            packing_artifact_use(found, helper_artifact_path(spec), f"{p}#{alt_name}", False)
    # record the thermal ROM file when its setting selects an external model.
    get_setting = helper_design_getter(cfg)
    # Historical configurations could select a saved thermal response by filename.
    if get_setting is not None and get_setting("fidelity.thermal_model") == "rom":
        rom = get_setting("ring.thermal.rom_file")
        # Only a named file can contribute evidence for that setting.
        if rom:
            packing_artifact_use(found, helper_artifact_path(str(rom)), "ring.thermal.rom_file", True)
    # Historical run records may be available without their realized plant object.
    thermal_inputs = getattr(pp, "thermal_inputs", None)
    # The realized heat path records which file this particular device consumed.
    if thermal_inputs is not None and getattr(thermal_inputs, "rom_path", None):
        rom_path = Path(thermal_inputs.rom_path)
        # Prefer a path relative to the extraction root so the manifest can travel with its inputs.
        try:
            rel = str(rom_path.relative_to(root))
        except ValueError:
            # Keep the full path for an external response outside the extraction root.
            rel = str(rom_path)
        packing_artifact_use(found, rel, "thermal_rom", True, getattr(thermal_inputs, "sha256", None))
    # Material constants come from the installed package even when extracted device artifacts use another data root.
    materials = DATA_ROOT / "materials.json"
    # Use the absolute material path when a custom extraction root would point to a different file.
    material_name = "materials.json" if root.resolve() == DATA_ROOT.resolve() else str(materials.resolve())
    packing_artifact_use(found, material_name, "mrm.materials", True, io_material_digest())
    out = []
    from mrm.params.config import io_sidecar_paths
    # Record a stable file order independent of parameter traversal.
    for rel, e in sorted(found.items()):
        # Absolute sources are external. Resolve other files against this device's data root.
        p = Path(rel) if Path(rel).is_absolute() else root / rel
        e["exists"] = p.exists()
        # A missing file has no current digest to compare with the loader's original digest.
        e["sha256"] = io_sha256_file(p) if p.is_file() else None
        sidecar = None
        # Some formats keep geometry and solver metadata in a companion JSON file.
        for c in io_sidecar_paths(p):
            # A candidate counts only if it exists and is distinct from the primary file.
            if c.is_file() and c != p:
                sidecar = c
                # The loader uses the first available companion in this search order.
                break
        # Keep the companion name beside the primary source it describes.
        e["sidecar"] = sidecar.name if sidecar is not None else None
        # Hash the companion too because changed study conditions can affect interpretation of the primary data.
        e["sidecar_sha256"] = io_sha256_file(sidecar) if sidecar is not None else None
        # A mismatch means the stored input no longer matches the bytes seen when the model loaded it.
        if e["recorded_sha256"] and e["sha256"] and e["recorded_sha256"] != e["sha256"]:
            e["mismatch"] = True
        out.append(e)
    # Return one entry per source, even when several parameters depend on that file.
    return out
