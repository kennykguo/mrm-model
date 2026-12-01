# Record the device inputs, files, code and environment behind each saved result.
from __future__ import annotations

import datetime
import hashlib
import json
import math
import os
import resource
import sys
import time
import warnings
from pathlib import Path
from urllib.parse import quote
from typing import Any, Mapping

import numpy as np

from mrm.validation import targets_io
from mrm.validation.reporting.definitions import (
    ARCHIVED_REPORTS,
    CODE_DEPS,
    DATA_ROOT,
    G25_DEFAULT,
    PARTS,
    PRESETS_DIR,
    REPO,
    SCHEMA,
    STAMP_RE,
)
from mrm.validation.reporting.formatting import (
    _helper_fmt_num,
)


# small helpers
# return the current UTC time as an ISO 8601 string, to the second.
def _helper_utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# return the commit, dirty flag and diff hash for the current repository.
# commit and diff_sha256 use 12 and 16 hex digits, respectively.
def _io_git_stamp() -> dict:
    from mrm.sim.manifest import io_git_identity
    git = io_git_identity(REPO)
    return {"commit": (git.get("commit") or "")[:12] or None, "dirty": git.get("dirty"),
            "diff_sha256": (git.get("diff_sha256") or "")[:16] or None}


# return peak resident memory so far in GB.
# ru_maxrss uses bytes on macOS and kB on Linux.
def _helper_peak_rss_gb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss / (1024 ** 3 if sys.platform == "darwin" else 1024 ** 2), 3)


# copy `x` into JSON-compatible values.
# keep NaN and infinities as 'nan', 'inf' and '-inf'.
def _helper_json_safe(x: Any) -> Any:
    if isinstance(x, Mapping):
        return {str(k): _helper_json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_helper_json_safe(v) for v in x]
    if isinstance(x, np.ndarray):
        return _helper_json_safe(x.tolist())
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        if math.isnan(v):
            return "nan"
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        return v
    if isinstance(x, Path):
        return str(x)
    return x


# restore 'nan', 'inf' and '-inf' strings as floats, recursively.
def _helper_json_restore(x: Any) -> Any:
    if isinstance(x, Mapping):
        return {k: _helper_json_restore(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_helper_json_restore(v) for v in x]
    if isinstance(x, str) and x in ("nan", "inf", "-inf"):
        return float(x)
    return x


# load a preset with `mrm.params.io_load_device` and silence its warnings.
def _io_load_cfg(
    name: str,
    *,
    alts: Mapping | None = None,
    overrides: Mapping | None = None,
):
    from mrm import params
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return params.io_load_device(name, overrides=dict(overrides) if overrides else None,
                           alts=dict(alts) if alts else None)


# select the G25 bench preset for `preset`.
# use `g25` when supplied.
# Otherwise replace the first g26 in the name with g25_test_vehicle if that preset exists.
# Fall back to g25_test_vehicle.
def helper_companion_g25(
    preset: str,
    g25: str | None = None,
) -> str:
    if g25:
        return g25
    if preset == "g26":
        return G25_DEFAULT
    candidate = preset.replace("g26", G25_DEFAULT, 1)
    if candidate != preset and (PRESETS_DIR / f"{candidate}.yaml").exists():
        return candidate
    return G25_DEFAULT


# return the named corner presets used for the prediction band in section 1.
def _helper_named_corners() -> tuple[str, ...]:
    from mrm.sim.experiment import NAMED_CORNERS
    return tuple(NAMED_CORNERS)


# read the alternatives selected by a corner preset.
# a corner may select alternatives but may not set leaf values.
def _io_corner_alts(name: str) -> dict:
    import yaml
    doc = yaml.safe_load((PRESETS_DIR / f"{name}.yaml").read_text()) or {}
    extra = set(doc) - {"extends", "meta", "alts"}
    if extra:
        raise ValueError(f"corner preset {name} sets {sorted(extra)}: only alts are supported in the report band")
    return {str(k): str(v) for k, v in (doc.get("alts") or {}).items()}


# return the sha256 hash for each calibration, validation and bounds target file.
def _io_target_files_sha() -> dict:
    return {r: targets_io.io_file_sha256(r) for r in targets_io.TARGET_ROLES}


# Identify the model, saved inputs and measurement protocol behind a cached result.
def io_validation_input_hashes(
    part: str,  # part = part (1) - name of the computed report section - type str scalar
) -> (
    dict[str, str]  # return = hashes (1) - repository path and content hash for each input - type dict[str, str]
):
    from mrm.sim.manifest import io_engine_input_files

    # Imported comparisons carry the source run record. A new calculation needs a known list of dependencies.
    if not CODE_DEPS.get(part):
        return {}
    # The simulated measurement changes when either its protocol or the device calculation changes.
    paths = set(io_engine_input_files())
    paths.update(REPO / filename for filename in CODE_DEPS[part])
    # Report computations and target units now live in separate modules. An edit to either can change the comparison.
    for folder in ("reporting", "target_measurements"):
        paths.update((REPO / "mrm/validation" / folder).glob("*.py"))
    # Only the prediction and Jacobian sections call the named measurement protocols.
    if part in ("predictions", "identifiability"):
        paths.update((REPO / "mrm/validation/measurements").glob("*.py"))
    # Sorting paths gives stable metadata and the same SHA-256 prefix as older reports.
    return {path.relative_to(REPO).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()[:16]
            for path in sorted(paths)}


# build metadata for a computed part.
# record time, commit, presets, config and target hashes, and `extra` fields.
# Wall time since `t0` is in s.
# Peak resident memory is in GB.
def _packing_part_meta(
    presets: Mapping[str, str],
    t0: float,
    **extra,
) -> dict:
    config_hash = {}
    for k, name in presets.items():
        try:
            config_hash[name] = _io_load_cfg(name).helper_device_fingerprint()[:16]
        except Exception as e:                                          # noqa: BLE001
            config_hash[name] = f"error: {e.__class__.__name__}"
    metadata = {"computed_utc": _helper_utc_now(), "git": _io_git_stamp(), "presets": dict(presets), "config_hash": config_hash,
                "targets_sha256": _io_target_files_sha(), "wall_s": round(time.perf_counter() - t0, 1),
                "peak_rss_gb": _helper_peak_rss_gb()}
    metadata.update(extra)
    return metadata


# write a compute-progress message to standard error.
def _io_log_to_stderr(s: str) -> None:
    print(s, file=sys.stderr, flush=True)


# Choose a run directory for each shipped device or local preset file.
def helper_default_report_path(
    preset: str,  # preset = device (1) - shipped preset name or path to a device file - type str
) -> (
    Path  # return = report (1) - default Markdown file inside the validation run directory - type Path
):
    source = Path(preset)
    # Distinct private files can share a basename. Match them by absolute path while keeping results under runs/.
    if source.name != preset or source.suffix or source.is_file():
        digest = hashlib.sha256(os.fsencode(source.resolve())).hexdigest()[:12]
        return DATA_ROOT / f"{source.stem}-{digest}" / "report.md"
    # A shipped preset has a unique name in the repository.
    return DATA_ROOT / preset / "report.md"


# Keep each report's intermediate results and charts together, including when two reports share a folder.
def helper_report_assets(
    report: Path,  # report = destination (1) - Markdown file that will link to the charts - type Path
) -> (
    Path  # return = directory (1) - sibling folder for the calculation cache and chart files - type Path
):
    return report.parent / (report.stem + ".data")


# Read the last local calculation or, for a shipped study, start with its dated cache.
def io_load_report_data(
    preset: str,  # preset = device (1) - requested bank preset named in the report - type str
    directory: Path,  # directory = assets (1) - location to search for a saved report_data.json - type Path
) -> (
    dict  # return = sections (mixed) - cache header and completed calculations with their source records - type dict
):
    path = directory / "report_data.json"
    # Only these named studies ship with calculated results. A custom device must supply its own evidence.
    if not path.is_file() and preset in {"g26", "g26_calibrated"}:
        path = ARCHIVED_REPORTS / preset / "report_data.json"
    # A first run for a new device starts with zero computed sections.
    if not path.is_file():
        return {"schema": SCHEMA, "preset": preset}
    data = _helper_json_restore(json.loads(path.read_text(encoding="utf-8")))
    # Mixing another device's cache into a partial recomputation could silently misattribute its measurements.
    if data.get("schema") != SCHEMA or data.get("preset") != preset:
        raise ValueError(f"{path}: expected {SCHEMA} for {preset!r}, found {data.get('schema')!r} for {data.get('preset')!r}")
    return data


# Save each completed calculation so an interrupted study can reuse it.
def io_save_report_data(
    directory: Path,  # directory = assets (1) - destination shared with this report's charts - type Path
    data: Mapping,  # data = sections (mixed) - measurement results and the inputs used to compute them - type Mapping
) -> (
    Path  # return = cache (1) - file containing the saved JSON data - type Path
):
    path = directory / "report_data.json"
    directory.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_helper_json_safe(dict(data)), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    return path


# Resolve a chart from the location where the reader opens the report.
def helper_chart_link(
    path: Path,  # path = chart (1) - image file produced by this report - type Path
    report_dir: Path,  # report_dir = directory (1) - folder containing the Markdown document - type Path
) -> (
    str  # return = link (1) - relative URL for the image even when its filename contains a space - type str
):
    return quote(Path(os.path.relpath(path.resolve(), report_dir.resolve())).as_posix())


# copy the frozen-targets block from report text, including both markers.
def _helper_frozen_block(doc_text: str) -> str:
    a = doc_text.find(targets_io.FROZEN_BEGIN)
    b = doc_text.find(targets_io.FROZEN_END)
    if a < 0 or b < 0 or b < a:
        raise ValueError("docs/VALIDATION.md has no frozen-targets block: restore it from git (the report never "
                         "writes it; mrm/validation/targets/README.md)")
    return doc_text[a:b + len(targets_io.FROZEN_END)]


# read the report-stamp record - preset, g25_preset, date, commit and dirty.
def io_read_stamp(text: str) -> dict | None:
    m = STAMP_RE.search(text)
    return json.loads(m.group(1)) if m else None


# format one header-table row with a cached part's computation time, commit, cost and presets.
def _helper_part_table_row(
    name: str,
    part: Mapping | None,
) -> str:
    if not part:
        return f"| {name} | not computed | | | | |"
    meta = part.get("meta", {})
    git = meta.get("git") or {}
    return (f"| {name} | {meta.get('computed_utc', '')} | `{git.get('commit')}`"
            f"{' (dirty)' if git.get('dirty') else ''} | "
            f"{_helper_fmt_num(meta.get('wall_s'))} | {_helper_fmt_num(meta.get('peak_rss_gb'))} | "
            f"{', '.join(f'{k} `{v}`' for k, v in (meta.get('config_hash') or {}).items())} |")


# list cache mismatches with current presets, target files and protocol source files.
# compare config hashes and the source hashes in `CODE_DEPS`.
# return an empty list when all parts match.
def _validation_staleness(
    data: Mapping,
    presets: Mapping[str, str],
) -> list[str]:
    out = []
    target_sha_now = _io_target_files_sha()
    config_hash_now = {}
    for name in set(presets.values()):
        try:
            config_hash_now[name] = _io_load_cfg(name).helper_device_fingerprint()[:16]
        except Exception as e:                                          # noqa: BLE001
            config_hash_now[name] = f"error: {e.__class__.__name__}"
    for p in PARTS:
        part = data.get(p)
        if not part:
            continue
        meta = part.get("meta", {})
        # A copied comparison has its own device, code revision and controller settings, as recorded in the source run.
        if meta.get("imported"):
            continue
        for name, h in (meta.get("config_hash") or {}).items():
            if name in config_hash_now and config_hash_now[name] != h:
                out.append(f"{p}: preset {name} changed since it was computed (config hash {h} -> "
                           f"{config_hash_now[name]})")
        # A G25 companion can change names while the former bench still exists and has the same hash.
        expected_roles = ("G26", "G25") if p in ("predictions", "identifiability") else ("G26",)
        recorded_devices = meta.get("presets") or {}
        for role in expected_roles:
            if role in presets and recorded_devices.get(role) != presets[role]:
                previous = recorded_devices.get(role, "unrecorded")
                out.append(f"{p}: used {role} device {previous}, requested {presets[role]}")
        for r, h in (meta.get("targets_sha256") or {}).items():
            if target_sha_now.get(r) != h:
                out.append(f"{p}: targets file {r}.yaml changed since it was computed")
        code_sha_now = io_validation_input_hashes(p)
        recorded = meta.get("code_sha256") or {}
        missing = sorted(code_sha_now.keys() - recorded.keys())
        if missing:
            out.append(f"{p}: the cached report lacks hashes for {len(missing)} current inputs "
                       f"(including {missing[0]}). Recompute this section before quoting it for the current model.")
        for filename, old_hash in recorded.items():
            if filename not in code_sha_now:
                out.append(f"{p}: {filename} was removed from the inputs since this section was computed")
            elif old_hash != code_sha_now[filename]:
                out.append(f"{p}: {filename} changed since it was computed")
    return out
