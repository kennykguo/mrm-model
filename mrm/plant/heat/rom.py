# Load and verify saved thermal responses from the finite-element study.
from __future__ import annotations

from typing import Any
from typing import Mapping
from pathlib import Path
from dataclasses import dataclass
from dataclasses import field
import hashlib
import json
import numpy as np
from functools import partial
import warnings
from mrm.plant.heat.constants import (
    Float64Array, OBSERVER_KINDS, ROM_FREQ_DB_MAX, ROM_FREQ_DEG_MAX, ROM_STEP_ERR_MAX, ROM_SUPERPOSITION_MAX,
    ROM_TAU_FAST_MAX_S, ROM_TAU_SLOW_MIN_S, RomIntegrityError, SCHEMA_ROM, SOURCE_KINDS,
)


# section 3 - saved thermal model
# a ThermalRom holds lag gains and time constants fitted to a finite-element heat solve.
# the file format is thermal_rom/1 - see docs/ARCHITECTURE.md, 5.3 "Thermal ROM".
# apart from the ThermalRom record, this section reads, writes, and checks files. it holds no heat equation.

# hex sha256 of a file's bytes.
def io_sha256_file(
    path: str | Path,  # path = path (1) - thermal artifact path - type str or Path
) -> (
    str  # return = digest (1) - hexadecimal SHA-256 checksum - type str
):
    digest = hashlib.sha256()
    # hash the bytes that will be loaded as the thermal model.
    with open(path, "rb") as stream:
        # read bounded chunks so the model can exceed the available working memory.
        for chunk in iter(partial(stream.read, 1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# `<stem>.sidecar.json` (the convention of mrm/extraction/common.py).
# `<name>.sidecar.json` and `<stem>.json` (the name mrm/extraction/thermal_fem.artefact_paths writes) are also read.
# x all these helpers can be moved somewhere else?
def io_build_rom_sidecar_path(
    path: str | Path,  # path = path (1) - thermal artifact path - type str or Path
) -> (
    Path  # return = path (1) - canonical sidecar artifact path - type Path
):
    # give the metadata the same stem as the numeric archive so the loader can pair them.
    return path.with_name(path.stem + ".sidecar.json")


# find the first existing sidecar path.
def io_find_rom_sidecar_path(
    path: str | Path,  # path = path (1) - thermal artifact path - type str or Path
) -> (
    Path | None  # return = path (1) - existing sidecar path or no match - type Path or None
):
    # same candidates as mrm.params.config.sidecar_candidates (minus the .meta.json names)
    for candidate in (io_build_rom_sidecar_path(path), path.with_name(path.name + ".sidecar.json"), path.with_suffix(".json")):
        # use the first existing metadata file in the supported search order.
        if candidate.exists():
            return candidate
    return None


# default artefact path `mrm/data/extracted/thermal_rom_<family>_<film>.npz`.
def io_build_thermal_rom_path(
    family: str,  # family = family (1) - heater-family artifact name - type str
    film_nm: float,  # film_nm = d_film (nm) - silicon-film thickness - type float scalar
    root: str | Path | None = None,  # root = root (1) - optional artifact directory - type str, Path, or None
) -> (
    Path  # return = path (1) - thermal ROM artifact path - type Path
):
    # use the packaged extraction directory when the caller supplies no root.
    base = Path(root) if root is not None else Path(__file__).resolve().parents[2] / "data" / "extracted"
    return base / f"thermal_rom_{family}_{int(round(float(film_nm)))}.npz"


# store a thermal_rom/1 model for heat paths on the same ring and between rings.
# S is the number of source kinds, O is the number of observer kinds, D is the number of distances, and K is the number of thermal lags.
# the cross-ring table assumes radial symmetry and applies at centre distances greater than two ring radii.
@dataclass(frozen=True, eq=False)
class ThermalRom:
    taus_s: Float64Array  # tau_k (s) - lag time constants shared by all heat paths - shape (K,)
    sources: tuple[str, ...]  # heat source kinds in table order - length S
    observers: tuple[str, ...]  # temperature observer kinds in table order - length O
    self_res: Float64Array  # r_self (K/W) - lag gains for sites on the same ring - shape (S, O, K)
    cross_r_um: Float64Array  # d (um) - ring centre distances in the cross-ring table - shape (D,)
    cross_res: Float64Array  # r_cross (K/W) - lag gains between rings at each distance - shape (S, O, D, K)
    site_offsets_um: dict[str, Any] = field(default_factory=dict)  # (x, y) (um) - driver, PD, and sensor offsets used for the same-ring table
    meta: dict[str, Any] = field(default_factory=dict)  # sidecar provenance, schema, checksum, mesh details, and validation results

    # check that the residue tables match their axes and that the model values are valid.
    def __post_init__(
        self: ThermalRom,  # self = self (1) - extracted thermal model to validate - type ThermalRom
    ) -> (
        None  # return = None - raises RomIntegrityError if a validation check fails - type None
    ):
        source_kind_count = len(self.sources)
        observer_kind_count = len(self.observers)
        lag_count = np.asarray(self.taus_s).shape[0]

        same_ring_residues = np.asarray(self.self_res)
        expected_same_ring_shape = (source_kind_count, observer_kind_count, lag_count)
        # the same-ring table needs one fitted gain per source, observer and time constant.
        if same_ring_residues.shape != expected_same_ring_shape:
            raise RomIntegrityError(
                f"self_res shape {same_ring_residues.shape} must be (S, O, K) = {expected_same_ring_shape}"
            )

        # cross-ring gains also depend on the separation between ring centres.
        distance_count = np.asarray(self.cross_r_um).shape[0]
        cross_ring_residues = np.asarray(self.cross_res)
        expected_cross_ring_shape = (source_kind_count, observer_kind_count, distance_count, lag_count)
        # each sampled distance needs a complete source-by-observer set of fitted gains.
        if cross_ring_residues.shape != expected_cross_ring_shape:
            raise RomIntegrityError(
                f"cross_res shape {cross_ring_residues.shape} must be (S, O, D, K) = {expected_cross_ring_shape}"
            )

        unknown_sources = [source for source in self.sources if source not in SOURCE_KINDS]
        unknown_observers = [observer for observer in self.observers if observer not in OBSERVER_KINDS]
        # routing depends on recognized heat sources and temperature observers.
        if unknown_sources or unknown_observers:
            raise RomIntegrityError(
                f"unknown source/observer kinds - sources {unknown_sources}, observers {unknown_observers}"
            )

        time_constants_s = np.asarray(self.taus_s, dtype=float)
        # positive ordered time constants give decaying modes in fast-to-slow order.
        if not np.all(time_constants_s > 0) or np.any(np.diff(time_constants_s) <= 0):
            raise RomIntegrityError("taus_s must be positive and strictly increasing")

        # a model with a distance table must support unambiguous interpolation.
        if distance_count:
            centre_distances_um = np.asarray(self.cross_r_um, dtype=float)
            # each successive sample must be farther from the heated ring.
            if np.any(np.diff(centre_distances_um) <= 0):
                raise RomIntegrityError("cross_r_um must be strictly increasing")

        # an invalid local gain would corrupt every temperature calculated on that path.
        if not np.all(np.isfinite(same_ring_residues)):
            raise RomIntegrityError("self_res contains non-finite values")
        # a nonfinite cross-ring gain would propagate across the layout during interpolation.
        if not np.all(np.isfinite(cross_ring_residues)):
            raise RomIntegrityError("cross_res contains non-finite values")

    # established method names and Python hooks share the same descriptors.


# write the thermal ROM arrays and their checksum sidecar.
# keep the thermal_rom/1 field names and sidecar naming convention.
# add schema, SHA-256, and the data filename to the supplied provenance.
def io_save_rom(
    path: str | Path,  # path = path (1) - thermal artifact path - type str or Path
    rom: ThermalRom,  # rom = model (mixed units) - extracted poles, thermal residues, and site metadata - type ThermalRom record
    sidecar: Mapping[str, Any] | None = None,  # sidecar = metadata (mixed units) - optional artifact provenance and validation fields - type mapping or None
) -> (
    Path  # return = path (1) - written ROM artifact path - type Path
):
    path = Path(path)
    names = sorted(rom.site_offsets_um)
    offs = np.array([rom.site_offsets_um[n] for n in names], dtype=np.float64).reshape(len(names), 2)
    # write the numerical arrays before hashing their exact file representation.
    with open(path, "wb") as f:
        np.savez(f, taus_s=np.asarray(rom.taus_s, np.float64), sources=np.array(rom.sources, dtype="U32"),
                 observers=np.array(rom.observers, dtype="U32"), self_res=np.asarray(rom.self_res, np.float64),
                 cross_r_um=np.asarray(rom.cross_r_um, np.float64), cross_res=np.asarray(rom.cross_res, np.float64),
                 site_offset_names=np.array(names, dtype="U32"), site_offsets_um=offs)
    side = dict(sidecar or {})
    side["schema"] = SCHEMA_ROM
    # record the digest so the loader can check which numerical data the metadata describes.
    side["sha256"] = io_sha256_file(path)
    side["data_file"] = path.name
    # store validation and provenance alongside the numerical data.
    with open(io_build_rom_sidecar_path(path), "w") as f:
        json.dump(side, f, indent=2, sort_keys=True, default=str)
    return path


# load thermal ROM arrays and their sidecar metadata.
# verify=True requires the expected schema and the SHA-256 of the data file.
# warn=True reports validation limits or required time scales that are missing.
# accept the flat writer format and the nested FEM extraction format.
def io_load_rom(
    path: str | Path,  # path = path (1) - thermal artifact path - type str or Path
    *,
    verify: bool = True,  # verify = verify (1) - require schema and checksum verification - type bool scalar
    warn: bool = True,  # warn = warn (1) - emit warnings for missing or failed validation metrics - type bool scalar
) -> (
    ThermalRom  # return = model (mixed units) - validated poles, residues, and sidecar metadata - type ThermalRom record
):
    path = Path(path)
    side_path = io_find_rom_sidecar_path(path)
    meta: dict = {}
    # read the sidecar when present so its coordinate and validation data survive loading.
    if side_path is not None:
        meta = json.loads(side_path.read_text())
    # verification requires the metadata that identifies the expected file.
    elif verify:
        raise RomIntegrityError(f"missing sidecar {io_build_rom_sidecar_path(path)}")
    # verify metadata compatibility and file integrity before trusting the extracted gains.
    if verify:
        # the schema identifies how to interpret the recorded fields.
        if meta.get("schema") != SCHEMA_ROM:
            raise RomIntegrityError(f"{side_path}: schema {meta.get('schema')!r} != {SCHEMA_ROM!r}")
        digest = io_sha256_file(path)
        # a digest mismatch means the metadata describes different bytes.
        if meta.get("sha256") != digest:
            raise RomIntegrityError(f"{path}: sha256 {digest} does not match the sidecar ({meta.get('sha256')})")
    # load only numerical data from the model archive.
    with np.load(path, allow_pickle=False) as z:
        taus = np.asarray(z["taus_s"], np.float64)
        sources = tuple(str(s) for s in z["sources"])
        observers = tuple(str(s) for s in z["observers"])
        self_res = np.asarray(z["self_res"], np.float64)
        cross_r = np.asarray(z["cross_r_um"], np.float64)
        cross_res = np.asarray(z["cross_res"], np.float64)
        # collect optional site positions separately from the required gain tables.
        offsets = {}
        # names key - 'site_offset_names' (what both writers write).
        # 'site_names' is accepted as a fallback
        name_key = next((k for k in ("site_offset_names", "site_names") if k in z.files), None)
        # pair each stored offset with its recorded site name.
        if name_key is not None and "site_offsets_um" in z.files:
            # each row supplies one site's displacement from its ring centre.
            for n, xy in zip(z[name_key], np.asarray(z["site_offsets_um"], np.float64).reshape(-1, 2)):
                offsets[str(n)] = (float(xy[0]), float(xy[1]))
    # sidecar fallbacks - a top-level site_offsets_um dict, or the extraction config (inputs.config.site_offsets_um)
    cfg_offs = ((meta.get("inputs") or {}).get("config") or {}).get("site_offsets_um") or {}
    # merge the offset sources in precedence order.
    for src in (meta.get("site_offsets_um") or {}, cfg_offs):
        offsets.update({k: tuple(map(float, v)) for k, v in src.items() if k not in offsets})
    meta = dict(meta)
    meta["path"] = str(path)
    rom = ThermalRom(taus, sources, observers, self_res, cross_r, cross_res, offsets, meta)
    # quality warnings are optional because a caller may inspect an incomplete extraction.
    if warn:
        validation_warn_about_rom_quality(rom)
    # the record now contains both the numerical model and its metadata.
    return rom


# read step, magnitude, phase, and superposition validation errors from sidecar metadata.
# use the larger self-path or nearest-neighbour error in the nested FEM format.
# return None for a metric that is absent.
# extract the largest reported errors across the measured heat paths.
def helper_read_rom_validation_metrics(
    meta: dict[str, Any],  # meta = metadata (mixed units) - provenance and validation fields - type dict with string keys and metadata values
) -> (
    dict[str, float | None]  # return = metrics (mixed units) - relative step error, magnitude error in dB, phase error in deg, and relative superposition error - type dict of named floats or None
):
    v = dict(meta.get("validation") or {})
    out = {k: v.get(k) for k in ("step_max_rel_err", "freq_max_db_err", "freq_max_deg_err", "superposition_rel_err")}
    nested = {"step_max_rel_err": "max_time_err_frac_of_dc", "freq_max_db_err": "max_db",
              "freq_max_deg_err": "max_deg"}
    # recover reported errors from older nested validation records.
    for key, sub in nested.items():
        # use the worst group error when a top-level error is absent.
        if out[key] is None:
            vals = [float(v[g][sub]) for g in ("self", "nearest_neighbour")
                    if isinstance(v.get(g), Mapping) and v[g].get(sub) is not None]
            # report the worst measured group error and keep a missing measurement distinguishable from zero error.
            out[key] = max(vals) if vals else None
    # older extractions can store the superposition test inside a stage.
    if out["superposition_rel_err"] is None:
        # inspect the extraction stages for a recorded superposition test.
        for st in (meta.get("stages") or {}).values():
            # a stage contributes only when it actually reports the metric.
            if isinstance(st, Mapping) and st.get("superposition_rel_err") is not None:
                out["superposition_rel_err"] = float(st["superposition_rel_err"])
    return out


# warn (RuntimeWarning) when a ROM misses an acceptance target or a required pole.
def validation_warn_about_rom_quality(
    rom: ThermalRom,  # rom = model (mixed units) - extracted poles, thermal residues, and site metadata - type ThermalRom record
) -> (
    None  # return = None - issue warnings for missing metrics or pole coverage - type None
):
    v = helper_read_rom_validation_metrics(rom.meta)
    checks = (("step_max_rel_err", ROM_STEP_ERR_MAX), ("freq_max_db_err", ROM_FREQ_DB_MAX),
              ("freq_max_deg_err", ROM_FREQ_DEG_MAX), ("superposition_rel_err", ROM_SUPERPOSITION_MAX))
    # compare each reported error with its own acceptance limit.
    for key, lim in checks:
        val = v.get(key)
        # a missing measurement leaves this quality check unevaluated.
        if val is None:
            warnings.warn(f"thermal ROM {rom.meta.get('path')}: sidecar lacks validation.{key}",
                          RuntimeWarning, stacklevel=3)
        # report a measurement outside its allowed magnitude.
        elif not (abs(float(val)) <= lim):
            warnings.warn(f"thermal ROM {rom.meta.get('path')}: validation.{key} = {val} exceeds {lim}",
                          RuntimeWarning, stacklevel=3)
    # a model without a fast pole can miss the initial waveguide temperature rise.
    if rom.taus_s[0] > ROM_TAU_FAST_MAX_S:
        warnings.warn(f"thermal ROM has no pole below {ROM_TAU_FAST_MAX_S} s; the optical self-heating solve needs "
                      "the fast poles of the waveguide core", RuntimeWarning, stacklevel=3)
    # a model without a slow pole can miss heat transport between rings.
    if rom.taus_s[-1] < ROM_TAU_SLOW_MIN_S:
        warnings.warn(f"thermal ROM has no pole above {ROM_TAU_SLOW_MIN_S} s; the crosstalk needs the ms poles",
                      RuntimeWarning, stacklevel=3)
