"""Store and read the physical trace and metrics in HDF5 without rounding their values."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping
import json
import h5py
import numpy as np
from .directories import packing_json_value, io_pending_run_file


TRACE_SCHEMA = "mrm.trace/1"


# HDF5
# store a value as an HDF5 dataset, subgroup, or attribute.
# numeric arrays keep their exact dtype and bytes.
# mappings become subgroups.
# strings and structured lists use attributes.
# replace slashes in names with vertical bars so a stored name does not create an unintended nested path.
def io_store_trace_value(
    g: h5py.Group,  # g = group (native units) - open HDF5 file or group containing the physical record - type h5py.Group
    name: str,  # name = key (1) - physical channel, case, metric or metadata field name - type str scalar
    v: Any,  # v = value (native units) - scalar, array, mapping or metadata entry to store - type Any
) -> (
    None  # return = None - store the original numeric values or descriptive metadata in the open HDF5 group - type None
):
    name = str(name).replace("/", "|")
    # The public reader uses a leading at-sign for attributes. Reserve it at the beginning of physical field names.
    if name.startswith("@"):
        # An apparent dataset named @schema would otherwise be mistaken for metadata when comparing runs.
        raise ValueError(f"HDF5 field {name!r} begins with the reserved attribute prefix @")
    # Distinct input names can become identical after converting a slash to a vertical bar.
    if name in g or name in g.attrs:
        # Losing either quantity would make the trace unreliable.
        raise ValueError(f"two recorded quantities share the HDF5 name {g.name}/{name}")
    # HDF5 attributes have no native missing-value sentinel for these records.
    if v is None:
        g.attrs[name] = "null"
        # The explicit null attribute accounts for this field.
        return
    # A mapping groups related signals or metrics under a common path.
    if isinstance(v, Mapping):
        subgroup = g.require_group(name)
        # Preserve the nesting so cases and worlds with the same signal names remain distinct.
        for k, x in v.items():
            io_store_trace_value(subgroup, k, x)
        # The subgroup now contains all the entries of this mapping.
        return
    # Text supplies metadata such as a unit or case label.
    if isinstance(v, str):
        g.attrs[name] = v
        # Leave the label on the group containing the value it describes.
        return
    # Preserve the dtype even for a single measured sample or counter.
    if isinstance(v, (bool, np.bool_, int, float, complex, np.integer, np.floating, np.complexfloating)):
        g.create_dataset(name, data=np.asarray(v))
        # The scalar dataset now carries the original bits.
        return
    # Arrays may hold a physical channel or descriptive text.
    if isinstance(v, np.ndarray):
        # Numeric dtypes can be stored natively with time, ring and world axes intact.
        if v.dtype.kind in "biufc":
            g.create_dataset(name, data=v)
        else:
            # Keep structured or textual arrays readable as JSON metadata.
            g.attrs[name] = json.dumps(packing_json_value(v))
        # The array has been fully represented in its chosen HDF5 form.
        return
    # A Python sequence may describe a numeric waveform or structured metadata.
    if isinstance(v, (list, tuple)):
        # Converting to an array tests whether all entries share a regular numerical shape.
        try:
            array = np.asarray(v)
        except (ValueError, TypeError):
            # Ragged lists have no single rectangular dataset representation.
            array = None
        # A rectangular numeric sequence can use the same layout as a sampled array.
        if array is not None and array.dtype.kind in "biufc":
            g.create_dataset(name, data=array)
        else:
            # Preserve nested or mixed entries as JSON so the original ordering remains available.
            g.attrs[name] = json.dumps(packing_json_value(v))
        # The whole sequence now has one HDF5 representation.
        return
    g.attrs[name] = json.dumps(packing_json_value(v))


# write the exact arrays of a run to HDF5 (trace.h5, with h5py).
# `groups` — {top-level name — nested mapping of arrays}.
# Datasets keep their dtype and every bit (NaN, the sign of zero).
def io_write_trace(
    path: str | Path,  # path = file (1) - filesystem path of the saved run record - type str | Path
    groups: Mapping[str, Any],  # groups = records (native units) - named top-level HDF5 groups containing exact recorded channels and metrics - type Mapping[str, Any]
    *,
    attrs: Mapping[str, Any] | None = None,  # attrs = attributes (1) - optional run identity or other descriptive HDF5 metadata - type Mapping[str, Any] | None
) -> (
    None  # return = None - save exact physical arrays and metadata in a complete HDF5 file - type None
):
    # Closing the HDF5 file must finish before the destination becomes visible to other readers.
    with io_pending_run_file(path) as pending, h5py.File(pending, "w") as file:
        file.attrs["schema"] = TRACE_SCHEMA
        # Run identity and timing metadata belong to the root group.
        for k, v in (attrs or {}).items():
            # Simple metadata uses native attributes. Encode structured metadata as JSON.
            file.attrs[str(k)] = v if isinstance(v, (str, int, float)) else json.dumps(packing_json_value(v))
        # Each top-level group collects a different kind of evidence from the run.
        for name, tree in groups.items():
            # An optional result can be absent for a given experiment kind.
            if tree is None:
                # Leave that group absent so a reader can distinguish it from a recorded empty dataset.
                continue
            io_store_trace_value(file, name, tree)


# nested dict of an HDF5 group — datasets as arrays, sub-groups as dicts, attributes under '@name'.
def io_read_trace_group(
    g: h5py.Group,  # g = group (native units) - open HDF5 file or group containing the physical record - type h5py.Group
) -> (
    dict  # return = values (native units) - nested numerical arrays, scalar datasets and attributes keyed by name - type dict
):
    out: dict = {}
    # Read all datasets while the file is open so the resulting arrays can outlive the file handle.
    for k, v in g.items():
        # Descend into groups and preserve rank and dtype at scalar and array leaves.
        out[k] = io_read_trace_group(v) if isinstance(v, h5py.Group) else v[()]
    # Attribute names receive a leading at-sign to keep metadata distinct from channel names.
    for k, v in g.attrs.items():
        key = f"@{k}"
        # A user-created dataset may already occupy the lookup name reserved for this attribute.
        if key in out:
            # A comparison that silently dropped either value could falsely report an exact repeat.
            raise ValueError(f"ambiguous HDF5 path {g.name}/{key}: both a dataset or group and an attribute")
        out[key] = v
    return out


# every dataset of a trace.h5 as nested dicts of numpy arrays (attributes under '@name').
def io_read_trace(
    path: str | Path,  # path = file (1) - filesystem path of the saved run record - type str | Path
) -> (
    dict  # return = trace (native units) - recorded arrays and metadata organized by group and dataset name - type dict
):
    # Keep ownership of the HDF5 file handle inside the reader.
    with h5py.File(path, "r") as file:
        # Materialize the nested physical records before closing the file.
        return io_read_trace_group(file)
