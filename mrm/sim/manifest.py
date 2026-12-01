# save run provenance and exact arrays, then compare a run with its reproduction.
# experiment code uses these helpers to create `runs/<UTC>_<hash8>`.
# the directory contains resolved experiment YAML, manifest.json, metrics.json, trace.h5, copied inputs, and a report.
# compressed runs also keep their `convergence.json` report or reused certificate.
# repeated names get numeric suffixes.
# the manifest records code identity, environment, seeds, input hashes, and per-case runner details.
# JSON is human-readable.
# HDF5 preserves exact arrays, including dtype, signed zero, and NaN bits.
# `compare_runs` compares stored HDF5 values while ignoring explicitly volatile run attributes.
# rerun input copies include non-preset inheritance and corner files, with references redirected to their copies.
# preset dependencies still resolve by preset name.
# inheritance copies use `inputs/_extends_<i>_<name>`.
# corner files use `inputs/_corner_<i>_<name>`.
# the experiment module manages the copies and rerun loading.
# bit-identical results also need matching code, numerical environment, config, and seeds.
# `code_fingerprint` hashes executed source and data bytes plus numerical environment entries.
# comment edits change that fingerprint too, so an old compression certificate cannot silently validate changed source.

from __future__ import annotations

from mrm.core.device_inputs import helper_design_getter

import datetime
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

__all__ = ["MANIFEST_SCHEMA", "TRACE_SCHEMA", "REPO_ROOT", "git_state", "environment", "artefacts_used",
           "file_sha256", "new_run_dir", "to_jsonable", "write_json", "write_trace_h5", "read_trace_h5",
           "read_run", "compare_runs", "runs_root", "code_fingerprint", "code_fingerprint_files"]

MANIFEST_SCHEMA = "mrm.run/1"   # the format of manifest.json
TRACE_SCHEMA = "mrm.trace/1"    # the format of trace.h5
# the repository root (the directory that holds the `mrm` package)
REPO_ROOT = Path(__file__).resolve().parents[2]
# data root of the solver artefacts (`extracted/<file>` in a config resolves under it)
DATA_ROOT = REPO_ROOT / "mrm" / "data"

# a run executes experiment, plant, engine, control, scenarios, and params code.
# these runtime packages do not import validation, calibration, extraction, or waveform.
# fingerprint their Python sources, the top-level modules below, and every file under mrm/data.
# Presets are config - the plant fingerprint covers them.
CODE_PACKAGES = ("core", "plant", "sim", "control", "scenarios", "params", "material_properties")
CODE_MODULES = ("__init__.py", "units.py", "materials.py")
# the environment entries that change floating-point results
CODE_ENVIRONMENT = ("python", "implementation", "numpy", "scipy", "numba", "llvmlite", "machine", "byteorder")


# hashes - code, environment, artefacts
# sha256 hex digest of a file's bytes.
def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# (return code, stdout) of `git <args>` in `root`.
# (1, b"") when git is missing or hangs.
def _git(args: list[str], root: Path) -> tuple[int, bytes]:
    try:
        process = subprocess.run(["git", *args], cwd=root, capture_output=True, timeout=60)
        return process.returncode, process.stdout
    except (OSError, subprocess.TimeoutExpired):
        return 1, b""


# record commit, branch, dirty status, and a checksum of repository changes.
# hash the tracked binary diff plus paths and checksums of untracked files.
# ignore git-ignored files.
# retain at most 200 status lines.
# if git or a work tree is unavailable, report available false with empty identity fields.
def git_state(root: str | Path | None = None) -> dict:
    root = Path(root) if root is not None else REPO_ROOT
    exit_code, out = _git(["rev-parse", "HEAD"], root)
    if exit_code != 0:
        return {"available": False, "commit": None, "dirty": None, "diff_sha256": None, "branch": None,
                "status": []}
    commit = out.decode().strip()
    _, branch = _git(["rev-parse", "--abbrev-ref", "HEAD"], root)
    _, diff = _git(["diff", "HEAD", "--binary"], root)
    _, porcelain = _git(["status", "--porcelain", "--untracked-files=all"], root)
    status = [line for line in porcelain.decode(errors="replace").splitlines() if line.strip()]
    digest = hashlib.sha256(diff)
    for line in sorted(status):
        if line.startswith("??"):
            relative_path = line[3:].strip().strip('"')
            path = root / relative_path
            digest.update(b"\0untracked\0" + relative_path.encode())
            if path.is_file():
                try:
                    digest.update(file_sha256(path).encode())
                except OSError:
                    pass
    return {"available": True, "commit": commit, "branch": branch.decode().strip() or None, "dirty": bool(status),
            "diff_sha256": digest.hexdigest(), "status": status[:200]}


# versions and platform (recorded because numba, llvmlite and numpy versions change floating-point results).
def environment() -> dict:
    def ver(mod):
        try:
            return __import__(mod).__version__
        except Exception:                                   # noqa: BLE001 - a missing package is recorded as None
            return None
    return {"python": sys.version.split()[0], "implementation": platform.python_implementation(),
            "numpy": ver("numpy"), "scipy": ver("scipy"), "numba": ver("numba"), "llvmlite": ver("llvmlite"),
            "h5py": ver("h5py"), "pyyaml": ver("yaml"), "mrm": ver("mrm"),
            "platform": platform.platform(), "machine": platform.machine(), "processor": platform.processor(),
            "cpu_count": os.cpu_count(), "byteorder": sys.byteorder,
            "numba_disable_jit": os.environ.get("NUMBA_DISABLE_JIT", "0"),
            "numba_num_threads": os.environ.get("NUMBA_NUM_THREADS")}



# the files `code_fingerprint` hashes, sorted (CODE_PACKAGES, CODE_MODULES, mrm/data).
def code_fingerprint_files() -> list[Path]:
    package_root = REPO_ROOT / "mrm"
    files = [package_root / module for module in CODE_MODULES if (package_root / module).is_file()]
    for package in CODE_PACKAGES:
        files += [p for p in (package_root / package).rglob("*.py") if "__pycache__" not in p.parts]
    files += [p for p in DATA_ROOT.rglob("*") if p.is_file() and "__pycache__" not in p.parts
              and not p.name.startswith(".")]
    return sorted(set(files))


# hash the source, data, and numerical environment used by a run.
# include each selected file's relative path and byte checksum in sorted order.
# compression certificates require this identity.
# any byte edit counts, including comments, because the checksum cannot judge its effect on convergence.
def code_fingerprint() -> str:
    digest = hashlib.sha256()
    for path in code_fingerprint_files():
        digest.update(str(path.relative_to(REPO_ROOT)).encode() + b"\0" + file_sha256(path).encode() + b"\n")
    versions = environment()
    digest.update(json.dumps({k: versions.get(k) for k in CODE_ENVIRONMENT}, sort_keys=True, default=str).encode())
    return digest.hexdigest()


# 'extracted/modes_rib160.json —jacobian' -> 'extracted/modes_rib160.json'.
def _artefact_file(spec: str) -> str | None:
    if not isinstance(spec, str) or not spec:
        return None
    return spec.split(":", 1)[0]


# collect selected and alternative data dependencies with their current checksums.
# include leaf artefacts, alternative references, the active thermal ROM, realized thermal inputs, and materials data.
# selected distinguishes a current value from a possible alternative.
# used_by records config paths.
# compare the current checksum with any checksum verified earlier by the loader and retain sidecar checksums when present.
def artefacts_used(cfg, pp=None, *, data_root: str | Path | None = None) -> list[dict]:
    root = Path(data_root) if data_root is not None else Path(getattr(cfg, "data_root", DATA_ROOT))
    found: dict[str, dict] = {}

    # record that config path `path` uses the file `rel` (relative to the data root).
    def add(rel: str | None, path: str, selected: bool, recorded: str | None = None):
        if not rel:
            return
        entry = found.setdefault(rel, {"file": rel, "used_by": [], "selected": False, "recorded_sha256": None})
        if path not in entry["used_by"]:
            entry["used_by"].append(path)
        entry["selected"] = entry["selected"] or selected
        if recorded and not entry["recorded_sha256"]:
            entry["recorded_sha256"] = recorded

    for p, leaf in sorted(getattr(cfg, "leaves", {}).items()):
        artefact = getattr(leaf, "artefact", None)
        if artefact:
            add(artefact.get("file"), p, True, artefact.get("sha256"))
        for alt_name, alt in sorted((getattr(leaf, "alternatives", None) or {}).items()):
            alternative_artefact = alt.get("artefact") or alt.get("_resolved_artefact")
            if alternative_artefact:
                add(alternative_artefact.get("file"), f"{p}#{alt_name}", False, alternative_artefact.get("sha256"))
            spec = alt.get("from")
            if spec is None and isinstance(alt.get("value"), dict):
                spec = alt["value"].get("from")
            add(_artefact_file(spec), f"{p}#{alt_name}", False)
    # record the thermal ROM file when its setting selects an external model.
    get_setting = helper_design_getter(cfg)
    if get_setting is not None and get_setting("fidelity.thermal_model") == "rom":
        rom = get_setting("ring.thermal.rom_file")
        if rom:
            add(_artefact_file(str(rom)), "ring.thermal.rom_file", True)
    thermal_inputs = getattr(pp, "thermal_inputs", None) if pp is not None else None
    if thermal_inputs is not None and getattr(thermal_inputs, "rom_path", None):
        rom_path = Path(thermal_inputs.rom_path)
        try:
            rel = str(rom_path.relative_to(root))
        except ValueError:
            rel = str(rom_path)
        add(rel, "thermal_rom", True, getattr(thermal_inputs, "sha256", None))
    materials = root / "materials.json"
    if materials.exists():
        add("materials.json", "mrm.materials", True)
    out = []
    from mrm.params.config import io_sidecar_paths
    for rel, e in sorted(found.items()):
        p = Path(rel) if Path(rel).is_absolute() else root / rel
        e["exists"] = p.exists()
        e["sha256"] = file_sha256(p) if p.is_file() else None
        sidecar = None
        for c in io_sidecar_paths(p):
            if c.is_file() and c != p:
                sidecar = c
                break
        e["sidecar"] = sidecar.name if sidecar is not None else None
        e["sidecar_sha256"] = file_sha256(sidecar) if sidecar is not None else None
        if e["recorded_sha256"] and e["sha256"] and e["recorded_sha256"] != e["sha256"]:
            e["mismatch"] = True
        out.append(e)
    return out


# run directories
# the directory that holds run directories — `runs_dir`, else $MRM_RUNS_DIR, else ./runs (the current working directory. the repository's runs/ is git-ignored).
def runs_root(runs_dir: str | Path | None = None) -> Path:
    if runs_dir is not None:
        return Path(runs_dir)
    env = os.environ.get("MRM_RUNS_DIR")
    return Path(env) if env else Path.cwd() / "runs"


# create `<runs_dir>/<UTC>_<hash8>/` (`_2`, `_3` ... when it exists) and its `inputs/` folder.
def new_run_dir(runs_dir: str | Path | None, hash8: str, *, now: datetime.datetime | None = None) -> Path:
    root = runs_root(runs_dir)
    root.mkdir(parents=True, exist_ok=True)
    timestamp = (now or datetime.datetime.now(datetime.timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    base = f"{timestamp}_{hash8}"
    directory = root / base
    suffix = 2
    while True:
        try:
            directory.mkdir()
            break
        except FileExistsError:
            directory = root / f"{base}_{suffix}"
            suffix += 1
    (directory / "inputs").mkdir()
    return directory


# JSON
# convert values to strict JSON-compatible data.
# convert NumPy values and arrays to Python values and lists.
# NaN becomes null.
# infinities become the strings inf and -inf.
# mappings, containers, dataclasses, and to_dict results are converted recursively.
# stringify remaining objects.
def to_jsonable(x: Any) -> Any:
    if x is None or isinstance(x, (bool, str)):
        return x
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        if math.isnan(v):
            return None
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        return v
    if isinstance(x, np.ndarray):
        if x.ndim == 0:
            return to_jsonable(x.item())
        if x.dtype.kind in "fc":
            return [to_jsonable(v) for v in x.tolist()] if x.ndim == 1 else [to_jsonable(v) for v in x]
        return [to_jsonable(v) for v in x] if x.ndim > 1 else [to_jsonable(v) for v in x.tolist()]
    if isinstance(x, Mapping):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [to_jsonable(v) for v in x]
    if hasattr(x, "packing_device_tree"):
        return to_jsonable(x.packing_device_tree())
    if hasattr(x, "to_dict") and callable(x.to_dict):
        return to_jsonable(x.to_dict())
    import dataclasses
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return to_jsonable(dataclasses.asdict(x))
    if isinstance(x, Path):
        return str(x)
    return str(x)


# write `to_jsonable(obj)` as indented JSON (strict — no NaN tokens).
def write_json(path: str | Path, obj: Any) -> None:
    with open(path, "w") as stream:
        json.dump(to_jsonable(obj), stream, indent=1, sort_keys=False, allow_nan=False)
        stream.write("\n")


# HDF5
# store a value as an HDF5 dataset, subgroup, or attribute.
# numeric arrays keep their exact dtype and bytes.
# mappings become subgroups.
# strings and structured lists use attributes.
# replace slashes in names with vertical bars so a stored name does not create an unintended nested path.
def _h5_put(g, name: str, v: Any) -> None:
    name = str(name).replace("/", "|")
    if v is None:
        g.attrs[name] = "null"
        return
    if isinstance(v, Mapping):
        subgroup = g.require_group(name)
        for k, x in v.items():
            _h5_put(subgroup, k, x)
        return
    if isinstance(v, str):
        g.attrs[name] = v
        return
    if isinstance(v, (bool, np.bool_, int, float, np.integer, np.floating)):
        g.create_dataset(name, data=np.asarray(v))
        return
    if isinstance(v, np.ndarray):
        if v.dtype.kind in "biufc":
            g.create_dataset(name, data=v)
        else:
            g.attrs[name] = json.dumps(to_jsonable(v))
        return
    if isinstance(v, (list, tuple)):
        try:
            array = np.asarray(v)
        except (ValueError, TypeError):
            array = None
        if array is not None and array.dtype.kind in "biuf" and array.dtype != object:
            g.create_dataset(name, data=array)
        else:
            g.attrs[name] = json.dumps(to_jsonable(v))
        return
    g.attrs[name] = json.dumps(to_jsonable(v))


# write the exact arrays of a run to HDF5 (trace.h5, with h5py).
# `groups` — {top-level name — nested mapping of arrays}.
# Datasets keep their dtype and every bit (NaN, the sign of zero).
def write_trace_h5(path: str | Path, groups: Mapping[str, Any], *, attrs: Mapping[str, Any] | None = None) -> None:
    import h5py
    with h5py.File(path, "w") as file:
        file.attrs["schema"] = TRACE_SCHEMA
        for k, v in (attrs or {}).items():
            file.attrs[str(k)] = v if isinstance(v, (str, int, float)) else json.dumps(to_jsonable(v))
        for name, tree in groups.items():
            if tree is None:
                continue
            _h5_put(file, name, tree)


# nested dict of an HDF5 group — datasets as arrays, sub-groups as dicts, attributes under '@name'.
def _h5_get(g) -> dict:
    import h5py
    out: dict = {}
    for k, v in g.items():
        out[k] = _h5_get(v) if isinstance(v, h5py.Group) else v[()]
    for k, v in g.attrs.items():
        out.setdefault(f"@{k}", v)
    return out


# every dataset of a trace.h5 as nested dicts of numpy arrays (attributes under '@name').
def read_trace_h5(path: str | Path) -> dict:
    import h5py
    with h5py.File(path, "r") as file:
        return _h5_get(file)


# reading and comparing runs
# load manifest, optional metrics, HDF5 data, and resolved YAML from a run directory.
# require manifest.json.
# return missing optional metrics or YAML as None and missing HDF5 content as an empty mapping.
def read_run(run_dir: str | Path) -> dict:
    directory = Path(run_dir)
    if not (directory / "manifest.json").exists():
        raise FileNotFoundError(f"{directory}: not a run directory (no manifest.json)")
    with open(directory / "manifest.json") as stream:
        manifest = json.load(stream)
    metrics = None
    if (directory / "metrics.json").exists():
        with open(directory / "metrics.json") as stream:
            metrics = json.load(stream)
    trace = read_trace_h5(directory / "trace.h5") if (directory / "trace.h5").exists() else {}
    resolved_yaml = (directory / "experiment.resolved.yaml").read_text() if (directory / "experiment.resolved.yaml").exists() else None
    return {"dir": directory, "manifest": manifest, "metrics": metrics, "trace": trace, "resolved_yaml": resolved_yaml}


# {'a/b/c' — leaf} of a nested mapping.
def _flat_arrays(tree: Mapping, prefix: str = "") -> dict[str, Any]:
    out = {}
    for k, v in tree.items():
        path = f"{prefix}/{k}" if prefix else str(k)
        if isinstance(v, Mapping):
            out.update(_flat_arrays(v, path))
        else:
            out[path] = v
    return out


# compare shape, dtype, and exact numeric bytes.
# floating arrays and scalars retain signed-zero and NaN-payload differences.
# object arrays compare list values.
# other arrays use element equality.
def _bit_equal(a, b) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        if a.dtype.kind in "fc":
            return a.tobytes() == b.tobytes()
        if a.dtype == object:
            return a.tolist() == b.tolist()
        return np.array_equal(a, b)
    if isinstance(a, float) and isinstance(b, float):
        return np.asarray(a).tobytes() == np.asarray(b).tobytes()
    return a == b


# trace.h5 attributes that legitimately differ between a run and its rerun
_VOLATILE_ATTRS = {"@run_id", "@created_utc", "@wall_s", "@rerun_of"}


# normalize legacy experiment-kind names in stored HDF5 paths and kind attributes.
# use the schema alias map so old quasi_static run data can be compared with the locked_steady_state layout.
# retain suffixes after a vertical bar.
def _canonical_names(flat: Mapping[str, Any]) -> dict[str, Any]:
    from mrm.params.schema import ENUM_ALIASES
    aliases = ENUM_ALIASES["experiment.kind"]

    def segment(p: str) -> str:
        head, sep, rest = p.partition("|")
        return aliases[head] + sep + rest if head in aliases else p
    out = {}
    for k, v in flat.items():
        if k.rsplit("/", 1)[-1] == "@kind" and isinstance(v, str):
            v = aliases.get(v, v)
        out["/".join(segment(p) for p in k.split("/"))] = v
    return out


# compare HDF5 values from two directories or already loaded run records.
# normalize legacy kind names and ignore volatile run attributes and requested path prefixes.
# compare metrics, traces, final Truth, and kind-specific arrays bit for bit.
# report missing paths, differing paths, and numeric maximum differences where calculable.
# JSON manifests and wall times are not compared.
def compare_runs(a: str | Path | Mapping, b: str | Path | Mapping, *, ignore: Iterable[str] = ()) -> dict:
    run_a = read_run(a) if not isinstance(a, Mapping) else a
    run_b = read_run(b) if not isinstance(b, Mapping) else b
    flat_a = {k: v for k, v in _canonical_names(_flat_arrays(run_a["trace"])).items()
              if k.rsplit("/", 1)[-1] not in _VOLATILE_ATTRS}
    flat_b = {k: v for k, v in _canonical_names(_flat_arrays(run_b["trace"])).items()
              if k.rsplit("/", 1)[-1] not in _VOLATILE_ATTRS}
    ignored = tuple(ignore)
    keys_a = {k for k in flat_a if not any(k.startswith(i) for i in ignored)}
    keys_b = {k for k in flat_b if not any(k.startswith(i) for i in ignored)}
    differences, max_differences = [], {}
    for k in sorted(keys_a & keys_b):
        if not _bit_equal(flat_a[k], flat_b[k]):
            differences.append(k)
            try:
                x, y = np.asarray(flat_a[k], float), np.asarray(flat_b[k], float)
                if x.shape == y.shape:
                    with np.errstate(invalid="ignore"):
                        max_differences[k] = float(np.nanmax(np.abs(x - y))) if x.size else 0.0
            except (TypeError, ValueError):
                pass
    return {"identical": not differences and keys_a == keys_b, "n_compared": len(keys_a & keys_b),
        "differing": differences,
            "only_in_a": sorted(keys_a - keys_b), "only_in_b": sorted(keys_b - keys_a), "max_abs_diff": max_differences}
