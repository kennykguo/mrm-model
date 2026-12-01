# the controller-edge arrays of one vector recording, their checksum and the saved-file format tag.
# mrm.sim.vectors records, saves, loads and replays these streams and re-exports the public names below.
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

FORMAT = "mrm.vectors/1"        # the file format tag in meta_json - io_load_vectors refuses any other
# the array names in the .npz file, in the order io_array_checksum() hashes them.
# Saved files depend on both - do not rename or reorder.
_ARRAY_NAMES = ("ticks", "obs", "act", "written", "reset_before", "act_in", "spec_i64", "spec_f64")


# a vector file of another format or version, a corrupted file, or a layout that does not match.
class VectorError(ValueError):
    pass


# the stream
# controller-edge arrays and the interface needed to interpret them.
# obs and act have shape `(K, B, vector_size)` for K edges and B worlds.
# ticks has K entries.
# written has one boolean per edge and action channel.
# reset_before has K booleans.
# optional act_in holds entry commands and spec arrays support compiled replay.
# other numeric arrays use int64 except spec_f64.
# fingerprints and layout rows identify the recorded interface.
@dataclass
class VectorStream:
    ticks: np.ndarray
    obs: np.ndarray
    act: np.ndarray
    written: np.ndarray
    reset_before: np.ndarray
    layout_rows: list
    layout_fingerprint: str
    spec_fingerprint: str
    act_in: np.ndarray | None = None
    spec_i64: np.ndarray | None = None
    spec_f64: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    # k — the number of recorded controller edges.
    @property
    def helper_record_count(
        self: VectorStream,  # self = stream (1) - recorded controller-edge arrays and their interface - type VectorStream
    ) -> (
        int  # K = K (edges) - number of recorded controller edges - type int scalar
    ):
        # edges are the leading axis of ticks.
        return int(self.ticks.shape[0])

    # b — the number of worlds.
    @property
    def helper_world_count(
        self: VectorStream,  # self = stream (1) - recorded controller-edge arrays and their interface - type VectorStream
    ) -> (
        int  # B = B (worlds) - number of worlds - type int scalar
    ):
        # worlds are the second axis of obs.
        return int(self.obs.shape[1])

    # length of one obs_i64 vector.
    @property
    def packing_obs_size(
        self: VectorStream,  # self = stream (1) - recorded controller-edge arrays and their interface - type VectorStream
    ) -> (
        int  # obs_size = n_obs (words) - length of one obs_i64 vector - type int scalar
    ):
        # the observation words are the last axis of obs.
        return int(self.obs.shape[2])

    # length of one act_i64 vector.
    @property
    def packing_act_size(
        self: VectorStream,  # self = stream (1) - recorded controller-edge arrays and their interface - type VectorStream
    ) -> (
        int  # act_size = n_act (words) - length of one act_i64 vector - type int scalar
    ):
        # the action words are the last axis of act.
        return int(self.act.shape[2])

    # rows of the action vector, in order (name, offset, size, shape, dtype, id).
    @property
    def packing_act_rows(
        self: VectorStream,  # self = stream (1) - recorded controller-edge arrays and their interface - type VectorStream
    ) -> (
        list[dict]  # rows = rows (1) - action-vector layout rows in order - type list of dict
    ):
        return [r for r in self.layout_rows if r["vector"] == "act"]

    # the layout row of `name` in `vector` ('obs', 'new' or 'act').
    def packing_layout_row(
        self: VectorStream,  # self = stream (1) - recorded controller-edge arrays and their interface - type VectorStream
        name: str,  # name = channel (1) - channel name - type str scalar
        vector: str = "obs",  # vector = vector (1) - 'obs', 'new' or 'act' - type str scalar
    ) -> (
        dict  # row = row (1) - layout row with name, offset, size, shape, dtype and id - type dict
    ):
        # scan the layout rows for this channel in the requested vector.
        for row in self.layout_rows:
            # the first matching row is the channel's layout.
            if row["vector"] == vector and row["name"] == name:
                return row
        raise KeyError(f"{vector} channel {name!r} is not in these vectors")

    # (K, B, size) slice of one channel ('obs' and 'new' read obs, 'act' reads act).
    # axes - K = recorded controller edges, B = worlds.
    def packing_channel_words(
        self: VectorStream,  # self = stream (1) - recorded controller-edge arrays and their interface - type VectorStream
        name: str,  # name = channel (1) - channel name - type str scalar
        vector: str = "obs",  # vector = vector (1) - 'obs', 'new' or 'act' - type str scalar
    ) -> (
        np.ndarray  # values = values (codes) - channel words, shape (K, B, size) - type int64 ndarray
    ):
        row = self.packing_layout_row(name, vector)
        # 'act' rows index the action vector, while 'obs' and 'new' rows index the observation vector.
        source = self.act if vector == "act" else self.obs
        # take the channel's words from offset to offset + size.
        return source[:, :, row["offset"]:row["offset"] + row["size"]]

    # the arrays that the sha256 covers, in a fixed order (absent optional arrays left out).
    def packing_hashed_arrays(
        self: VectorStream,  # self = stream (1) - recorded controller-edge arrays and their interface - type VectorStream
    ) -> (
        dict[str, np.ndarray]  # arrays = arrays (1) - present arrays keyed by name in hash order - type dict of str to ndarray, each with its recorded shape
    ):
        out = {}
        # visit the arrays in the fixed hash order.
        for name in _ARRAY_NAMES:
            value = getattr(self, name)
            # absent optional arrays are left out.
            if value is not None:
                out[name] = np.ascontiguousarray(value)
        return out

    # sha256 of every array (name, dtype, shape and bytes), hex.
    def io_array_checksum(
        self: VectorStream,  # self = stream (1) - recorded controller-edge arrays and their interface - type VectorStream
    ) -> (
        str  # digest = sha256 (1) - hex digest of every array's name, dtype, shape and bytes - type str
    ):
        digest = hashlib.sha256()
        # hash each array's name, dtype and shape before its bytes.
        for name, value in self.packing_hashed_arrays().items():
            digest.update(f"{name}|{value.dtype.str}|{value.shape}|".encode())
            digest.update(value.tobytes())
        return digest.hexdigest()
