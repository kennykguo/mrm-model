"""Create a run directory and write its human-readable records."""
from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Iterator
from tempfile import TemporaryDirectory
import datetime
import json
import os
import math
from pathlib import Path
from typing import Any, Mapping
import numpy as np


# run directories
# the directory that holds run directories — `runs_dir`, else $MRM_RUNS_DIR, else ./runs (the current working directory. the repository's runs/ is git-ignored).
def io_runs_root(
    runs_dir: str | Path | None = None,  # runs_dir = directory (1) - parent folder for saved runs, or the environment default when absent - type str | Path | None
) -> (
    Path  # return = root (1) - folder containing experiment directories - type Path
):
    # An explicit CLI or API directory takes precedence over the environment.
    if runs_dir is not None:
        # Use that location directly, including when it is a relative path.
        return Path(runs_dir)
    env = os.environ.get("MRM_RUNS_DIR")
    # With neither an argument nor an environment setting, put results under the caller's current directory.
    return Path(env) if env else Path.cwd() / "runs"


# create `<runs_dir>/<UTC>_<hash8>/` (`_2`, `_3` ... when it exists) and its `inputs/` folder.
def io_create_run_directory(
    runs_dir: str | Path | None,  # runs_dir = directory (1) - parent folder for saved runs, or the environment default when absent - type str | Path | None
    hash8: str,  # hash8 = identity (1) - short hash of the experiment inputs used in its directory name - type str scalar
    *,
    now: datetime.datetime | None = None,  # now = time (UTC) - optional clock reading for the run name, or current time - type datetime.datetime | None
) -> (
    Path  # return = directory (1) - new unique run location with its input folder - type Path
):
    root = io_runs_root(runs_dir)
    root.mkdir(parents=True, exist_ok=True)
    clock = now or datetime.datetime.now(datetime.timezone.utc)
    # The on-disk naming convention treats a supplied clock without an offset as UTC.
    if clock.tzinfo is None:
        clock = clock.replace(tzinfo=datetime.timezone.utc)
    timestamp = clock.astimezone(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = f"{timestamp}_{hash8}"
    # Combine the UTC second and input hash in the configured run folder.
    directory = root / base
    suffix = 2
    # Concurrent runs can request the same name down to the second.
    while True:
        # Directory creation reserves a name atomically across processes.
        try:
            directory.mkdir()
            # This process owns the new directory and can now write the input record.
            break
        except FileExistsError:
            # A prior or concurrent run already owns that name. Try the next suffix.
            directory = root / f"{base}_{suffix}"
            suffix += 1
    # Keep original input files beside the outputs produced from them.
    (directory / "inputs").mkdir()
    return directory


# A stable representation sorts mixed sets before they enter an experiment hash or JSON report.
def helper_json_sort_key(
    value: Any,  # value = value (native units) - already converted JSON value used to order an unordered result - type Any
) -> (
    str  # return = key (1) - deterministic JSON representation for ordering an unordered input collection - type str scalar
):
    return json.dumps(value, sort_keys=True, allow_nan=False)


# JSON
# convert values to strict JSON-compatible data.
# convert NumPy values and arrays to Python values and lists.
# NaN becomes null.
# infinities become the strings inf and -inf.
# mappings, containers, dataclasses, and to_dict results are converted recursively.
# stringify remaining objects.
def packing_json_value(
    x: Any,  # x = value (native units) - scalar, array, record or nested container to store - type Any
) -> (
    Any  # return = value (native units) - JSON-compatible data with explicit representations for infinities and missing values - type Any
):
    # Null, booleans and text already have exact native JSON equivalents.
    if x is None or isinstance(x, (bool, str)):
        # Keep the value and its type as supplied.
        return x
    # NumPy boolean scalars need conversion before Python's JSON writer recognizes them.
    if isinstance(x, (np.bool_,)):
        # Preserve a JSON boolean rather than encoding the logical state as a counter.
        return bool(x)
    # Integer metrics can exceed the exact integer range of a binary floating-point number.
    if isinstance(x, (int, np.integer)):
        # A Python integer retains the full count in the serialized JSON text.
        return int(x)
    # Nonfinite floating results have no standard numeric JSON spelling.
    if isinstance(x, (float, np.floating)):
        v = float(x)
        # An undefined score is represented by a missing JSON value.
        if math.isnan(v):
            # Consumers can distinguish this absent reading from a score of zero.
            return None
        # A signed infinity can carry a physical bound distinct from an undefined score.
        if math.isinf(v):
            # Store its sign in a text value readable by strict JSON parsers.
            return "inf" if v > 0 else "-inf"
        # Finite scores remain JSON numbers in their original units.
        return v
    # NumPy data may have any number of axes, including a scalar with zero axes.
    if isinstance(x, np.ndarray):
        # Convert the shape first and apply the same missing-value policy to each element.
        return packing_json_value(x.tolist())
    # Nested result records use text keys in JSON.
    if isinstance(x, Mapping):
        # Preserve each field name while converting its contents by the same rules.
        return {str(k): packing_json_value(v) for k, v in x.items()}
    # Unordered collections need a reproducible representation for run hashes.
    if isinstance(x, (set, frozenset)):
        items = [packing_json_value(item) for item in x]
        # Serialized keys also give mixed numeric and text entries a stable ordering.
        return sorted(items, key=helper_json_sort_key)
    # Sequences carry meaningful order, for example ring index or sample time.
    if isinstance(x, (list, tuple)):
        # Retain that order and convert each contained quantity.
        return [packing_json_value(v) for v in x]
    # A resolved device exposes the parameter tree actually passed to the simulator.
    if hasattr(x, "packing_device_tree"):
        # Serialize that tree so units, sources and nested settings survive.
        return packing_json_value(x.packing_device_tree())
    # Some report objects provide an explicit mapping of the fields meant for storage.
    if hasattr(x, "to_dict") and callable(x.to_dict):
        # Use the author's mapping to preserve field names and declared values.
        return packing_json_value(x.to_dict())
    import dataclasses
    # A dataclass instance has named fields that can be converted recursively.
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        # Flatten those fields before converting contained arrays or paths.
        return packing_json_value(dataclasses.asdict(x))
    # Paths and remaining descriptive objects have a text representation in run JSON.
    return str(x)


# Publish a record only after its writer finishes. Interrupted writes leave an existing trace or metrics file intact.
@contextmanager
def io_pending_run_file(
    path: str | Path,  # path = file (1) - filesystem path of the saved run record - type str | Path
) -> (
    Iterator[Path]  # return = pending (1) - temporary sibling path yielded while writing, published when the context succeeds - type Iterator[Path]
):
    destination = Path(path)
    # A private directory on the same filesystem lets writers use their usual file mode and publish atomically.
    with TemporaryDirectory(dir=destination.parent, prefix=f".{destination.name}.") as temporary:
        # Use the original suffix so format-aware writers can infer the file type.
        pending = Path(temporary) / destination.name
        yield pending
        # Replacing a shared result should retain its existing access permissions.
        if destination.exists():
            # Keep just the original read, write and execute flags.
            pending.chmod(destination.stat().st_mode & 0o777)
        os.replace(pending, destination)


# Write an indented JSON record that a strict parser can open.
def io_write_run_json(
    path: str | Path,  # path = file (1) - filesystem path of the saved run record - type str | Path
    obj: Any,  # obj = record (native units) - experiment values and metadata to serialize as strict JSON - type Any
) -> (
    None  # return = None - publish the complete JSON record at the requested path - type None
):
    # Finish writing and closing the strict JSON document before publishing it to readers.
    with io_pending_run_file(path) as pending, pending.open("w", encoding="utf-8") as stream:
        json.dump(packing_json_value(obj), stream, indent=1, sort_keys=False, allow_nan=False)
        stream.write("\n")
