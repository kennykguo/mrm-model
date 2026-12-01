"""Compare exact saved physical quantities across model runs."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping
import numpy as np
from .reader import io_read_run


# {'a/b/c' — leaf} of a nested mapping.
def packing_trace_paths(
    tree: Mapping,  # tree = group (native units) - nested trace data and metadata from one saved run - type Mapping
    prefix: str = '',  # prefix = parent (1) - path from the HDF5 root to the enclosing group, initially empty - type str scalar
) -> (
    dict[str, Any]  # return = records (native units) - each leaf quantity keyed by its full HDF5 path - type dict[str, Any]
):
    out = {}
    # A dataset name is unique only inside its enclosing case, world or metric group.
    for k, v in tree.items():
        # Join its path to the parent, leaving root-level names relative to the HDF5 root.
        path = f"{prefix}/{k}" if prefix else str(k)
        # Each subgroup can contain further named quantities to compare.
        if isinstance(v, Mapping):
            out.update(packing_trace_paths(v, path))
        else:
            # A leaf already contains the quantity or attribute itself.
            out[path] = v
    return out


# compare shape, dtype, and exact numeric bytes.
# floating arrays and scalars retain signed-zero and NaN-payload differences.
# Text and structured metadata use element equality.
def validation_equal_bits(
    a: Any,  # a = first (native units) - quantity recorded by the original run - type Any
    b: Any,  # b = second (native units) - corresponding quantity recorded by the repeated run - type Any
) -> (
    bool  # return = equal (1) - whether shape, dtype and the bits of corresponding numerical values agree - type bool scalar
):
    left, right = np.asarray(a), np.asarray(b)
    # Identical bytes can represent different physical arrays when the shape or numerical type changes.
    if left.shape != right.shape or left.dtype != right.dtype:
        # Stop before comparing incompatible representations.
        return False
    # Integer, floating and complex arrays all have exact numerical byte representations.
    if left.dtype.kind in "biufc":
        # Byte equality catches signed zero and NaN payload changes that numeric equality would miss.
        return left.tobytes() == right.tobytes()
    return bool(np.array_equal(left, right))


# trace.h5 attributes that legitimately differ between a run and its rerun
_VOLATILE_ATTRS = {"@run_id", "@created_utc", "@wall_s", "@rerun_of"}


# Map a historical experiment kind to its current spelling while preserving any case-name suffix.
def helper_legacy_segment(
    p: str,  # p = segment (1) - a case or kind name optionally followed by a vertical bar and suffix - type str scalar
    aliases: Mapping,  # aliases = names (1) - mapping from an older experiment kind to its current spelling - type Mapping
) -> (
    str  # return = segment (1) - current spelling of the kind with the historical case suffix retained - type str scalar
):
    head, sep, rest = p.partition("|")
    # Translate the experiment kind while preserving the case name attached after the first vertical bar.
    return aliases[head] + sep + rest if head in aliases else p

# normalize legacy experiment-kind names in stored HDF5 paths and kind attributes.
# use the schema alias map so old quasi_static run data can be compared with the locked_steady_state layout.
# retain suffixes after a vertical bar.
def packing_historical_paths(
    flat: Mapping[str, Any],  # flat = records (native units) - HDF5 path to scalar, array or metadata for one run - type Mapping[str, Any]
) -> (
    dict[str, Any]  # return = records (native units) - recorded values referenced by comparable current experiment-kind paths - type dict[str, Any]
):
    from mrm.params.schema import ENUM_ALIASES
    aliases = ENUM_ALIASES["experiment.kind"]

    out = {}
    # Stored runs can use old kind names in group paths or in case metadata.
    for k, v in flat.items():
        # Only kind attributes use the experiment-kind vocabulary.
        if k.rsplit("/", 1)[-1] == "@kind" and isinstance(v, str):
            v = aliases.get(v, v)
        canonical = "/".join(helper_legacy_segment(p, aliases) for p in k.split("/"))
        # Two distinct physical records must never collapse to one key during a comparison.
        if canonical in out:
            # Report the ambiguous path so neither original value disappears from the evidence.
            raise ValueError(f"two recorded quantities map to {canonical!r} after resolving historical experiment names")
        out[canonical] = v
    return out


# Report the largest change in native numeric units, retaining integer counts and both components of complex fields.
def helper_largest_change(
    a: Any,  # a = first (native units) - quantity recorded by the original run - type Any
    b: Any,  # b = second (native units) - corresponding quantity recorded by the repeated run - type Any
) -> (
    int | float | None  # return = difference (native units) - largest numeric magnitude of the change, or None when no comparable difference exists - type int | float | None
):
    left, right = np.asarray(a), np.asarray(b)
    # A difference magnitude needs numerical quantities with matching axes.
    if left.shape != right.shape or left.dtype.kind not in "biufc" or right.dtype.kind not in "biufc":
        # The comparison can still report unequal data types, shapes and labels.
        return None
    # Empty arrays have no differing element.
    if left.size == 0:
        # A zero maximum reports that no entry contributed an excursion.
        return 0
    # An unsigned counter can differ by one even beyond the precision of a double.
    if left.dtype.kind in "biu" and right.dtype.kind in "biu":
        # Python integer subtraction retains the count and cannot wrap at either dtype boundary.
        return int(np.max(np.abs(left.astype(object) - right.astype(object))))
    # Use at least double precision when subtracting low-precision input, and preserve complex components.
    common = np.result_type(left.dtype, right.dtype, np.float64)
    # Nonfinite data can yield an undefined difference at only some elements.
    with np.errstate(invalid="ignore", over="ignore"):
        # Take magnitude after subtraction so a change in either complex field component contributes.
        magnitude = np.abs(left.astype(common, copy=False) - right.astype(common, copy=False))
    comparable = magnitude[~np.isnan(magnitude)]
    # If every difference is undefined there is no numeric maximum to report.
    return float(comparable.max()) if comparable.size else None


# compare HDF5 values from two directories or already loaded run records.
# normalize legacy kind names and ignore volatile run attributes and requested path prefixes.
# compare metrics, traces, final Truth, and kind-specific arrays bit for bit.
# report missing paths, differing paths, and numeric maximum differences where calculable.
# JSON manifests and wall times are not compared.
def validation_run_reproduction(
    a: str | Path | Mapping,  # a = original (1) - saved run directory or an already loaded run record - type str | Path | Mapping
    b: str | Path | Mapping,  # b = repeat (1) - second run directory or an already loaded run record - type str | Path | Mapping
    *,
    ignore: Iterable[str] = (),  # ignore = prefixes (1) - explicitly excluded trace paths or prefixes for this comparison - type Iterable[str]
) -> (
    dict  # return = comparison (native units) - exact-reproduction decision, differing or missing paths and measurable maximum differences - type dict
):
    # Load the original from disk unless the caller has already opened it.
    run_a = io_read_run(a) if not isinstance(a, Mapping) else a
    # Apply the same loading rule to the repeated run.
    run_b = io_read_run(b) if not isinstance(b, Mapping) else b
    flat_a = {k: v for k, v in packing_historical_paths(packing_trace_paths(run_a["trace"])).items()
              if k.rsplit("/", 1)[-1] not in _VOLATILE_ATTRS}
    flat_b = {k: v for k, v in packing_historical_paths(packing_trace_paths(run_b["trace"])).items()
              if k.rsplit("/", 1)[-1] not in _VOLATILE_ATTRS}
    ignored = tuple(ignore)
    keys_a = {k for k in flat_a if not any(k.startswith(i) for i in ignored)}
    # Exclude the same explicitly requested prefixes on both sides before counting evidence.
    keys_b = {k for k in flat_b if not any(k.startswith(i) for i in ignored)}
    differences, max_differences = [], {}
    # Only shared paths can have a measured difference. Missing paths are listed separately.
    for k in sorted(keys_a & keys_b):
        # Shape, type or value differences each break exact reproduction.
        if not validation_equal_bits(flat_a[k], flat_b[k]):
            differences.append(k)
            change = helper_largest_change(flat_a[k], flat_b[k])
            # A text, shape or undefined numeric discrepancy still belongs in the differing list.
            if change is not None:
                max_differences[k] = change
    # Both runs need at least one recorded dataset. Matching metadata alone cannot establish reproduction.
    shared = keys_a & keys_b
    trace_present = all(any(not name.rsplit("/", 1)[-1].startswith("@") for name in keys) for keys in (keys_a, keys_b))
    return {
        "identical": trace_present and not differences and keys_a == keys_b,
        "n_compared": len(shared),
        "trace_present": trace_present,
        "differing": differences,
        "only_in_a": sorted(keys_a - keys_b),
        "only_in_b": sorted(keys_b - keys_a),
        "max_abs_diff": max_differences,
    }
