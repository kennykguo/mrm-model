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
from mrm.params import Config
from mrm.validation.reporting.definitions import (
    ARCHIVED_REPORTS,
    CODE_DEPS,
    DATA_ROOT,
    LIGHTMATTER_2025_DEFAULT,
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
def _helper_utc_now() -> str:  # return = timestamp (1) - current UTC time in ISO 8601 form, to the second - type str
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# return the commit, dirty flag and diff hash for the current repository.
# commit and diff_sha256 use 12 and 16 hex digits, respectively.
def _io_git_stamp() -> dict:  # return = stamp (1) - commit, dirty flag and diff hash of the repository, each None when unknown - type dict
    from mrm.sim.manifest import io_git_identity
    git = io_git_identity(REPO)
    return {"commit": (git.get("commit") or "")[:12] or None, "dirty": git.get("dirty"),
            "diff_sha256": (git.get("diff_sha256") or "")[:16] or None}


# return peak resident memory so far in GB.
# ru_maxrss uses bytes on macOS and kB on Linux.
def _helper_peak_rss_gb() -> float:  # return = peak (GB) - peak resident memory of this process so far - type float scalar
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss uses bytes on macOS and kB on Linux, so divide by the factor that gives GB.
    return round(rss / (1024 ** 3 if sys.platform == "darwin" else 1024 ** 2), 3)


# copy `x` into JSON-compatible values.
# keep NaN and infinities as 'nan', 'inf' and '-inf'.
def _helper_json_safe(
    x: Any,  # x = value (input units) - nested report data to store as JSON - type Any
) -> Any:  # return = copy (input units) - JSON-compatible values with NaN and infinities as strings - type Any
    # copy a mapping with its keys as strings.
    if isinstance(x, Mapping):
        return {str(k): _helper_json_safe(v) for k, v in x.items()}
    # copy a list or tuple as a JSON list.
    if isinstance(x, (list, tuple)):
        return [_helper_json_safe(v) for v in x]
    # copy an array through its nested list form.
    if isinstance(x, np.ndarray):
        return _helper_json_safe(x.tolist())
    # store a Python or NumPy boolean as bool.
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    # store a NumPy integer as int.
    if isinstance(x, (np.integer,)):
        return int(x)
    # store a Python or NumPy float as float, with non-finite values as text.
    if isinstance(x, (float, np.floating)):
        v = float(x)
        # keep NaN as 'nan'.
        if math.isnan(v):
            return "nan"
        # keep an infinity as 'inf' or '-inf' by its sign.
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        # a finite float is stored as a number.
        return v
    # store a path as text.
    if isinstance(x, Path):
        return str(x)
    # return any other value unchanged.
    return x


# restore 'nan', 'inf' and '-inf' strings as floats, recursively.
def _helper_json_restore(
    x: Any,  # x = value (input units) - data read from a JSON cache - type Any
) -> Any:  # return = copy (input units) - the same data with 'nan', 'inf' and '-inf' strings as floats - type Any
    # restore each value of a mapping.
    if isinstance(x, Mapping):
        return {k: _helper_json_restore(v) for k, v in x.items()}
    # restore each item of a list.
    if isinstance(x, list):
        return [_helper_json_restore(v) for v in x]
    # convert the stored non-finite strings back to floats.
    if isinstance(x, str) and x in ("nan", "inf", "-inf"):
        return float(x)
    # return any other value unchanged.
    return x


# load a preset with `mrm.params.io_load_device` and silence its warnings.
def _io_load_cfg(
    name: str,  # name = preset (1) - shipped device name or device file path passed to io_load_device - type str
    *,
    alts: Mapping | None = None,  # alts = choices (1) - alternative name to select for each path, or None - type Mapping | None
    overrides: Mapping | None = None,  # overrides = replacements (field units) - value to hold fixed for each config path, or None - type Mapping | None
) -> Config:  # return = cfg (declared units) - loaded device configuration - type Config
    from mrm import params
    # silence the warnings raised while the preset loads.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # pass copies of non-empty alternatives and overrides, and None when either is empty.
        return params.io_load_device(name, overrides=dict(overrides) if overrides else None,
                           alts=dict(alts) if alts else None)


# select the LIGHTMATTER_2025 bench preset for `preset`.
# use `lightmatter_2025` when supplied.
# Otherwise replace the first lightmatter_2026_eight_ring_transmitter in the name with lightmatter_2025_single_ring_test_device if that preset exists.
# Fall back to lightmatter_2025_single_ring_test_device.
def helper_companion_lightmatter_2025(
    preset: str,  # preset = device (1) - LIGHTMATTER_2026 preset named in the report - type str
    lightmatter_2025: str | None = None,  # lightmatter_2025 = bench (1) - explicit LIGHTMATTER_2025 preset, or None to choose one from the LIGHTMATTER_2026 name - type str | None
) -> str:  # return = bench (1) - LIGHTMATTER_2025 bench preset for the LIGHTMATTER_2025 targets - type str
    # use lightmatter_2025 when supplied.
    if lightmatter_2025:
        return lightmatter_2025
    # lightmatter_2026_eight_ring_transmitter uses the default LIGHTMATTER_2025 bench preset.
    if preset == "lightmatter_2026_eight_ring_transmitter":
        return LIGHTMATTER_2025_DEFAULT
    # replace the first lightmatter_2026_eight_ring_transmitter in the name with lightmatter_2025_single_ring_test_device.
    candidate = preset.replace("lightmatter_2026_eight_ring_transmitter", LIGHTMATTER_2025_DEFAULT, 1)
    # use the renamed preset when the name changed and that preset file exists.
    if candidate != preset and (PRESETS_DIR / f"{candidate}.yaml").exists():
        return candidate
    # fall back to lightmatter_2025_single_ring_test_device.
    return LIGHTMATTER_2025_DEFAULT


# return the named corner presets used for the prediction band in section 1.
def _helper_named_corners() -> tuple[str, ...]:  # return = corners (1) - named corner preset names for the section 1 band - type tuple[str, ...]
    from mrm.sim.experiment import NAMED_CORNERS
    return tuple(NAMED_CORNERS)


# read the alternatives selected by a corner preset.
# a corner may select alternatives but may not set leaf values.
def _io_corner_alts(
    name: str,  # name = corner (1) - corner preset name in the presets folder - type str
) -> dict:  # return = alts (1) - selected alternative name for each path, as strings - type dict
    import yaml
    # read the corner preset file, treating an empty file as having no keys.
    doc = yaml.safe_load((PRESETS_DIR / f"{name}.yaml").read_text()) or {}
    # find top-level keys other than extends, meta and alts.
    extra = set(doc) - {"extends", "meta", "alts"}
    # a corner may select alternatives but may not set leaf values.
    if extra:
        raise ValueError(f"corner preset {name} sets {sorted(extra)}: only alts are supported in the report band")
    return {str(k): str(v) for k, v in (doc.get("alts") or {}).items()}


# return the sha256 hash for each calibration, validation and bounds target file.
def _io_target_files_sha() -> dict:  # return = hashes (1) - sha256 of the calibration, validation and bounds target file by role - type dict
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
        # add every Python module in that folder.
        paths.update((REPO / "mrm/validation" / folder).glob("*.py"))
    # Only the prediction and Jacobian sections call the named measurement protocols.
    if part in ("predictions", "identifiability"):
        # add every measurement protocol module.
        paths.update((REPO / "mrm/validation/measurements").glob("*.py"))
    # Sorting paths gives stable metadata and the same SHA-256 prefix as older reports.
    return {path.relative_to(REPO).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()[:16]
            for path in sorted(paths)}


# build metadata for a computed part.
# record time, commit, presets, config and target hashes, and `extra` fields.
# Wall time since `t0` is in s.
# Peak resident memory is in GB.
def _packing_part_meta(
    presets: Mapping[str, str],  # presets = devices (1) - preset name for each plant role, such as LIGHTMATTER_2026 and LIGHTMATTER_2025 - type Mapping[str, str]
    t0: float,  # t0 = start (s) - perf_counter reading when the computation started - type float scalar
    **extra: Any,  # extra = fields (1) - additional metadata entries for this part - type Any
) -> dict:  # return = meta (mixed units) - time, commit, presets, config and target hashes, wall time in s, peak memory in GB and extra fields - type dict
    config_hash = {}
    # record a 16-digit fingerprint for each preset.
    for k, name in presets.items():
        # a preset that fails to load records the exception class instead.
        try:
            config_hash[name] = _io_load_cfg(name).helper_device_fingerprint()[:16]
        except Exception as e:                                          # noqa: BLE001
            # name the exception class in place of the fingerprint.
            config_hash[name] = f"error: {e.__class__.__name__}"
    # wall time since t0 is in s and peak resident memory is in GB.
    metadata = {"computed_utc": _helper_utc_now(), "git": _io_git_stamp(), "presets": dict(presets), "config_hash": config_hash,
                "targets_sha256": _io_target_files_sha(), "wall_s": round(time.perf_counter() - t0, 1),
                "peak_rss_gb": _helper_peak_rss_gb()}
    metadata.update(extra)
    return metadata


# write a compute-progress message to standard error.
def _io_log_to_stderr(
    s: str,  # s = message (1) - compute-progress text - type str
) -> None:  # return = None - print the message to standard error and flush it - type None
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
        # name the run directory by the file stem and a 12-digit hash of its absolute path.
        return DATA_ROOT / f"{source.stem}-{digest}" / "report.md"
    # A shipped preset has a unique name in the repository.
    return DATA_ROOT / preset / "report.md"


# Keep each report's intermediate results and charts together, including when two reports share a folder.
def helper_report_assets(
    report: Path,  # report = destination (1) - Markdown file that will link to the charts - type Path
) -> (
    Path  # return = directory (1) - sibling folder for the calculation cache and chart files - type Path
):
    # place the folder beside the report and name it after the report with a .data suffix.
    return report.parent / (report.stem + ".data")


# Read the last local calculation or, for a shipped study, start with its dated cache.
def io_load_report_data(
    preset: str,  # preset = device (1) - requested bank preset named in the report - type str
    directory: Path,  # directory = assets (1) - location to search for a saved report_data.json - type Path
) -> (
    dict  # return = sections (mixed) - cache header and completed calculations with their source records - type dict
):
    # look for the cache inside the assets folder first.
    path = directory / "report_data.json"
    # Only these named studies ship with calculated results. A custom device must supply its own evidence.
    if not path.is_file() and preset in {"lightmatter_2026_eight_ring_transmitter", "lightmatter_2026_eight_ring_transmitter_calibrated"}:
        # fall back to the archived cache of that study.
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
    # write the cache inside the assets folder, creating the folder when missing.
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
    # express the chart path relative to the report folder and quote it for use as a URL.
    return quote(Path(os.path.relpath(path.resolve(), report_dir.resolve())).as_posix())


# copy the frozen-targets block from report text, including both markers.
def _helper_frozen_block(
    doc_text: str,  # doc_text = guide (1) - text of the validation guide that holds the frozen targets - type str
) -> str:  # return = block (1) - text from the begin marker through the end marker - type str
    a = doc_text.find(targets_io.FROZEN_BEGIN)
    b = doc_text.find(targets_io.FROZEN_END)
    # a missing marker, or an end marker before the begin marker, leaves no block to copy.
    if a < 0 or b < 0 or b < a:
        raise ValueError("docs/results/HARDWARE-COMPARISON.md has no frozen-targets block: restore it from git (the report never "
                         "writes it; mrm/validation/targets/README.md)")
    # include the end marker in the copied text.
    return doc_text[a:b + len(targets_io.FROZEN_END)]


# read the report-stamp record - preset, lightmatter_2025_preset, date, commit and dirty.
def io_read_stamp(
    text: str,  # text = report (1) - Markdown report that may contain a report-stamp comment - type str
) -> dict | None:  # return = stamp (1) - preset, lightmatter_2025_preset, date, commit and dirty, or None without a stamp - type dict | None
    m = STAMP_RE.search(text)
    # a report without a stamp gives None.
    return json.loads(m.group(1)) if m else None


# format one header-table row with a cached part's computation time, commit, cost and presets.
def _helper_part_table_row(
    name: str,  # name = section (1) - computed part named in the first column - type str
    part: Mapping | None,  # part = cache (mixed units) - cached part with its meta record, or None when not computed - type Mapping | None
) -> str:  # return = row (1) - Markdown table row for the report header - type str
    # a part that has not been computed has an empty row.
    if not part:
        return f"| {name} | not computed | | | | |"
    meta = part.get("meta", {})
    git = meta.get("git") or {}
    # mark a dirty commit and list each preset's config hash.
    return (f"| {name} | {meta.get('computed_utc', '')} | `{git.get('commit')}`"
            f"{' (dirty)' if git.get('dirty') else ''} | "
            f"{_helper_fmt_num(meta.get('wall_s'))} | {_helper_fmt_num(meta.get('peak_rss_gb'))} | "
            f"{', '.join(f'{k} `{v}`' for k, v in (meta.get('config_hash') or {}).items())} |")


# list cache mismatches with current presets, target files and protocol source files.
# compare config hashes and the source hashes in `CODE_DEPS`.
# return an empty list when all parts match.
def _validation_staleness(
    data: Mapping,  # data = sections (mixed units) - cached report data keyed by computed part - type Mapping
    presets: Mapping[str, str],  # presets = devices (1) - requested preset for each plant role - type Mapping[str, str]
) -> list[str]:  # return = mismatches (1) - one message per changed input, empty when all parts match - type list[str]
    out = []
    target_sha_now = _io_target_files_sha()
    config_hash_now = {}
    # compute the current 16-digit fingerprint of each requested preset.
    for name in set(presets.values()):
        # a preset that fails to load records the exception class instead.
        try:
            config_hash_now[name] = _io_load_cfg(name).helper_device_fingerprint()[:16]
        except Exception as e:                                          # noqa: BLE001
            # name the exception class in place of the fingerprint.
            config_hash_now[name] = f"error: {e.__class__.__name__}"
    # compare each cached part with the current inputs.
    for p in PARTS:
        part = data.get(p)
        # a part that was never computed has no record to compare.
        if not part:
            continue
        meta = part.get("meta", {})
        # A copied comparison has its own device, code revision and controller settings, as recorded in the source run.
        if meta.get("imported"):
            continue
        for name, h in (meta.get("config_hash") or {}).items():
            # report a requested preset whose fingerprint differs from the recorded one.
            if name in config_hash_now and config_hash_now[name] != h:
                out.append(f"{p}: preset {name} changed since it was computed (config hash {h} -> "
                           f"{config_hash_now[name]})")
        # A LIGHTMATTER_2025 companion can change names while the former bench still exists and has the same hash.
        expected_roles = ("LIGHTMATTER_2026", "LIGHTMATTER_2025") if p in ("predictions", "identifiability") else ("LIGHTMATTER_2026",)
        recorded_devices = meta.get("presets") or {}
        for role in expected_roles:
            # report a role whose recorded device differs from the requested preset.
            if role in presets and recorded_devices.get(role) != presets[role]:
                previous = recorded_devices.get(role, "unrecorded")
                out.append(f"{p}: used {role} device {previous}, requested {presets[role]}")
        for r, h in (meta.get("targets_sha256") or {}).items():
            # report a target file whose hash differs from the recorded one.
            if target_sha_now.get(r) != h:
                out.append(f"{p}: targets file {r}.yaml changed since it was computed")
        code_sha_now = io_validation_input_hashes(p)
        recorded = meta.get("code_sha256") or {}
        # list current inputs that have no recorded hash.
        missing = sorted(code_sha_now.keys() - recorded.keys())
        # a cache without those hashes must be recomputed before it describes the current model.
        if missing:
            out.append(f"{p}: the cached report lacks hashes for {len(missing)} current inputs "
                       f"(including {missing[0]}). Recompute this section before quoting it for the current model.")
        # compare each recorded input hash with the current file.
        for filename, old_hash in recorded.items():
            # report a recorded input that is no longer among the current inputs.
            if filename not in code_sha_now:
                out.append(f"{p}: {filename} was removed from the inputs since this section was computed")
            # report a recorded input whose content hash differs.
            elif old_hash != code_sha_now[filename]:
                out.append(f"{p}: {filename} changed since it was computed")
    return out
