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
from typing import Any, Mapping

import numpy as np

from mrm.validation import targets_io
from mrm.validation.reporting.definitions import (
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
    _fmt_num,
)


# small helpers
# return the current UTC time as an ISO 8601 string, to the second.
def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# return the commit, dirty flag and diff hash for the current repository.
# commit and diff_sha256 use 12 and 16 hex digits, respectively.
def _git_stamp() -> dict:
    from mrm.sim.manifest import io_git_identity
    git = io_git_identity(REPO)
    return {"commit": (git.get("commit") or "")[:12] or None, "dirty": git.get("dirty"),
            "diff_sha256": (git.get("diff_sha256") or "")[:16] or None}


# return peak resident memory so far in GB.
# ru_maxrss uses bytes on macOS and kB on Linux.
def _peak_rss_gb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss / (1024 ** 3 if sys.platform == "darwin" else 1024 ** 2), 3)


# copy `x` into JSON-compatible values.
# keep NaN and infinities as 'nan', 'inf' and '-inf'.
def _json_safe(x: Any) -> Any:
    if isinstance(x, Mapping):
        return {str(k): _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if isinstance(x, np.ndarray):
        return _json_safe(x.tolist())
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
def _json_restore(x: Any) -> Any:
    if isinstance(x, Mapping):
        return {k: _json_restore(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_json_restore(v) for v in x]
    if isinstance(x, str) and x in ("nan", "inf", "-inf"):
        return float(x)
    return x


# load a preset with `mrm.params.io_load_device` and silence its warnings.
def _load_cfg(name: str, *, alts: Mapping | None = None, overrides: Mapping | None = None):
    from mrm import params
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return params.io_load_device(name, overrides=dict(overrides) if overrides else None,
                           alts=dict(alts) if alts else None)


# select the G25 bench preset for `preset`.
# use `g25` when supplied.
# Otherwise replace the first g26 in the name with g25_test_vehicle if that preset exists.
# Fall back to g25_test_vehicle.
def companion_g25(preset: str, g25: str | None = None) -> str:
    if g25:
        return g25
    if preset == "g26":
        return G25_DEFAULT
    candidate = preset.replace("g26", G25_DEFAULT, 1)
    if candidate != preset and (PRESETS_DIR / f"{candidate}.yaml").exists():
        return candidate
    return G25_DEFAULT


# return the named corner presets used for the prediction band in section 1.
def _named_corners() -> tuple[str, ...]:
    from mrm.sim.experiment import NAMED_CORNERS
    return tuple(NAMED_CORNERS)


# read the alternatives selected by a corner preset.
# a corner may select alternatives but may not set leaf values.
def _corner_alts(name: str) -> dict:
    import yaml
    doc = yaml.safe_load((PRESETS_DIR / f"{name}.yaml").read_text()) or {}
    extra = set(doc) - {"extends", "meta", "alts"}
    if extra:
        raise ValueError(f"corner preset {name} sets {sorted(extra)}: only alts are supported in the report band")
    return {str(k): str(v) for k, v in (doc.get("alts") or {}).items()}


# return the sha256 hash for each calibration, validation and bounds target file.
def _target_files_sha() -> dict:
    return {r: targets_io.file_sha256(r) for r in targets_io.TARGET_ROLES}


# Identify the model, saved inputs and measurement protocol behind a cached result.
def io_validation_input_hashes(
    part: str,  # part = part (1) - name of the computed report section - type str scalar
) -> (
    dict[str, str]  # return = hashes (1) - repository path and content hash for each input - type dict[str, str]
):
    from mrm.sim.manifest import io_engine_input_files

    # Rankings import an existing experiment whose source run is recorded separately.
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
def _part_meta(presets: Mapping[str, str], t0: float, **extra) -> dict:
    config_hash = {}
    for k, name in presets.items():
        try:
            config_hash[name] = _load_cfg(name).helper_device_fingerprint()[:16]
        except Exception as e:                                          # noqa: BLE001
            config_hash[name] = f"error: {e.__class__.__name__}"
    metadata = {"computed_utc": _utc_now(), "git": _git_stamp(), "presets": dict(presets), "config_hash": config_hash,
                "targets_sha256": _target_files_sha(), "wall_s": round(time.perf_counter() - t0, 1),
                "peak_rss_gb": _peak_rss_gb()}
    metadata.update(extra)
    return metadata


# write a compute-progress message to standard error.
def _log_to_stderr(s: str) -> None:
    print(s, file=sys.stderr, flush=True)


# the data file (report_data.json)
# return docs/validation/<preset>/, the report cache and chart folder.
def data_dir(preset: str) -> Path:
    return DATA_ROOT / preset


# return the path to docs/validation/<preset>/report_data.json.
def data_path(preset: str) -> Path:
    return data_dir(preset) / "report_data.json"


# load cached report data for `preset`.
# return an empty cache header when the file is absent.
def load_data(preset: str) -> dict:
    path = data_path(preset)
    if not path.exists():
        return {"schema": SCHEMA, "preset": preset}
    data = _json_restore(json.loads(path.read_text()))
    if data.get("schema") != SCHEMA:
        raise ValueError(f"{path}: schema {data.get('schema')!r}, expected {SCHEMA}")
    return data


# write report data with NaN and infinities encoded as strings.
# return the file path.
def save_data(preset: str, data: Mapping) -> Path:
    path = data_path(preset)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(dict(data)), separators=(",", ":"), allow_nan=False) + "\n")
    return path


# render - header and staleness
# return a path relative to docs/ with forward slashes for links from docs/VALIDATION.md.
def _docs_relpath(path: Path) -> str:
    return Path(os.path.relpath(Path(path).resolve(), (REPO / "docs").resolve())).as_posix()


# copy the frozen-targets block from report text, including both markers.
def _frozen_block(doc_text: str) -> str:
    a = doc_text.find(targets_io.FROZEN_BEGIN)
    b = doc_text.find(targets_io.FROZEN_END)
    if a < 0 or b < 0 or b < a:
        raise ValueError("docs/VALIDATION.md has no frozen-targets block: restore it from git (the report never "
                         "writes it; mrm/validation/targets/README.md)")
    return doc_text[a:b + len(targets_io.FROZEN_END)]


# read the report-stamp record - preset, g25_preset, date, commit and dirty.
def read_stamp(text: str) -> dict | None:
    m = STAMP_RE.search(text)
    return json.loads(m.group(1)) if m else None


# format one header-table row with a cached part's computation time, commit, cost and presets.
def _part_table_row(name: str, part: Mapping | None) -> str:
    if not part:
        return f"| {name} | not computed | | | | |"
    meta = part.get("meta", {})
    git = meta.get("git") or {}
    return (f"| {name} | {meta.get('computed_utc', '')} | `{git.get('commit')}`"
            f"{' (dirty)' if git.get('dirty') else ''} | "
            f"{_fmt_num(meta.get('wall_s'))} | {_fmt_num(meta.get('peak_rss_gb'))} | "
            f"{', '.join(f'{k} `{v}`' for k, v in (meta.get('config_hash') or {}).items())} |")


# list cache mismatches with current presets, target files and protocol source files.
# compare config hashes and the source hashes in `CODE_DEPS`.
# return an empty list when all parts match.
def _staleness(data: Mapping, presets: Mapping[str, str]) -> list[str]:
    out = []
    target_sha_now = _target_files_sha()
    config_hash_now = {}
    for name in set(presets.values()):
        try:
            config_hash_now[name] = _load_cfg(name).helper_device_fingerprint()[:16]
        except Exception as e:                                          # noqa: BLE001
            config_hash_now[name] = f"error: {e.__class__.__name__}"
    for p in PARTS:
        part = data.get(p)
        if not part:
            continue
        meta = part.get("meta", {})
        for name, h in (meta.get("config_hash") or {}).items():
            if name in config_hash_now and config_hash_now[name] != h:
                out.append(f"{p}: preset {name} changed since it was computed (config hash {h} -> "
                           f"{config_hash_now[name]})")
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
