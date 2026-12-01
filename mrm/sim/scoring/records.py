# Reduce chosen trace channels into windows and store their endpoint times.
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
from numba import njit

from mrm.sim.scoring.fields import (
    TR,
    TRUTH_FIELDS,
)

# record specs
# record reducers — window mean, extrema, or final value
REDUCERS = ("mean", "min", "max", "last")

# Columns of RecordSet.rec_i (R, 5), one row per record.
# mrm.sim.kernel defines the same _REC_* indices - keep the two in step.
_REC_FIELD = 0          # Truth row the record reads (TR index)
_REC_DECIMATION = 1     # ticks per window
_REC_REDUCER = 2        # reducer code (position in REDUCERS)
_REC_FIRST_SLOT = 3     # first trace slot of the record
_REC_SAMPLES = 4        # windows (trace slots) the record holds
# Reducer codes - positions in REDUCERS
_RED_MEAN = 0
_RED_MIN = 1
_RED_MAX = 2


# one Truth signal reduced over windows of decimation ticks.
# choose mean, min, max, or last.
# envelope creates a min/max pair.
# records are for visualization and analysis.
# streaming metrics do not use decimated traces.
@dataclass(frozen=True)
class RecordSpec:
    channel: str
    decimation: int = 1
    reducer: str = "mean"

    def __post_init__(self):
        if self.channel not in TR:
            raise ValueError(f"record channel {self.channel!r} is not a Truth field; known: {TRUTH_FIELDS}")
        if int(self.decimation) < 1:
            raise ValueError("record decimation must be >= 1 tick")
        if self.reducer not in REDUCERS:
            raise ValueError(f"record reducer {self.reducer!r} not in {REDUCERS}")

    # the record key of the trace — 'channel@decimation —reducer'.
    @property
    def key(self) -> str:
        return f"{self.channel}@{int(self.decimation)}:{self.reducer}"


# a min/max envelope of one channel at one decimation (two RecordSpec).
def envelope(channel: str, decimation: int) -> list[RecordSpec]:
    return [RecordSpec(channel, decimation, "min"), RecordSpec(channel, decimation, "max")]


# a list of RecordSpec from RecordSpec objects, channel names, {channel, decimation, reducer} mappings or (channel, decimation[, reducer]) tuples.
# Duplicate keys raise ValueError.
def _as_record_specs(record) -> list[RecordSpec]:
    if record is None:
        return []
    out = []
    for r in record:
        if isinstance(r, RecordSpec):
            out.append(r)
        elif isinstance(r, str):
            out.append(RecordSpec(r))
        elif isinstance(r, Mapping):
            out.append(RecordSpec(r["channel"], int(r.get("decimation", 1)), r.get("reducer", "mean")))
        else:
            channel, decimation, *reducer = r
            out.append(RecordSpec(channel, int(decimation), reducer[0] if reducer else "mean"))
    keys = [r.key for r in out]
    if len(set(keys)) != len(keys):
        raise ValueError(f"duplicate record specs: {keys}")
    return out


# record definitions, packed kernel table, trace buffer, and open-window state.
# rec_i has one row per record with Truth index, window ticks, reducer, first trace slot, and slot count.
# trace has shape `(B, total_slots, N)`.
# acc stores window values, cnt counts window ticks, and idx counts completed windows.
# only completed windows are exposed by traces.
@dataclass
class RecordSet:
    specs: list
    rec_i: np.ndarray
    trace: np.ndarray
    acc: np.ndarray
    cnt: np.ndarray
    idx: np.ndarray

    # allocate the arrays (record — anything `_as_record_specs` takes).
    # raises MemoryError above 2 GiB.
    @classmethod
    def build(cls, record, batch: int, n_rings: int, n_ticks: int) -> "RecordSet":
        specs = _as_record_specs(record)
        R = len(specs)
        rec_i = np.zeros((max(R, 1), 5), np.int64)
        slot = 0
        for r, spec in enumerate(specs):
            n_slots = int(n_ticks) // int(spec.decimation)
            rec_i[r] = (TR[spec.channel], int(spec.decimation), REDUCERS.index(spec.reducer), slot, n_slots)
            slot += n_slots
        buffer_bytes = batch * max(slot, 1) * n_rings * 8
        if buffer_bytes > 2 * 1024 ** 3:
            raise MemoryError(f"record buffers need {buffer_bytes / 1e9:.1f} GB; decimate more or record fewer channels "
                              "(Monte Carlo runs record metrics only)")
        return cls(specs=specs, rec_i=rec_i[:R] if R else np.zeros((0, 5), np.int64),
                   trace=np.zeros((batch, max(slot, 1), n_rings)), acc=np.zeros((batch, max(R, 1), n_rings)),
                   cnt=np.zeros((batch, max(R, 1)), np.int64), idx=np.zeros((batch, max(R, 1)), np.int64))

    # clear the trace and the window state (a plant reset).
    def reset(self) -> None:
        self.trace[:] = 0.0
        self.acc[:] = 0.0
        self.cnt[:] = 0
        self.idx[:] = 0

    # return completed record windows with end times in seconds.
    # each value array is shaped `(samples, B, N)`.
    # use the number of completed windows shared by all worlds, bounded by the record's allocated slots.
    def traces(self, dt_s: float, t0_tick: int = 0) -> dict[str, dict[str, np.ndarray]]:
        out = {}
        for r, spec in enumerate(self.specs):
            _, window_ticks, _, first_slot, allocated_slots = (int(x) for x in self.rec_i[r])
            done = int(self.idx[:, r].min()) if self.idx.shape[0] else 0
            done = min(done, allocated_slots)
            end_times_s = (t0_tick + window_ticks * (np.arange(done) + 1)) * float(dt_s)
            out[spec.key] = {"t_s": end_times_s, "value": np.moveaxis(self.trace[:, first_slot:first_slot + done,
                :], 1, 0).copy()}
        return out


# add one world's endpoint Truth values to each open record window.
# h gives the represented tick count.
# mean uses tick weights.
# min and max keep extrema.
# last keeps the endpoint.
# emit a sample when the window completes.
# automatic steps are bounded by record windows, and fixed steps use h = 1.
# this function assigns the entire step to the current window.
@njit(cache=True, _nrt=False)
def record_tick_row(h, tv, rec_i, acc, cnt, idx, trace):
    for r in range(rec_i.shape[0]):
        truth_field = rec_i[r, _REC_FIELD]
        window_ticks = rec_i[r, _REC_DECIMATION]
        reducer = rec_i[r, _REC_REDUCER]
        if idx[r] >= rec_i[r, _REC_SAMPLES]:
            continue
        window_count = cnt[r]                       # ticks already in the current window
        for n in range(tv.shape[1]):
            value = tv[truth_field, n]
            if reducer == _RED_MEAN:
                if window_count == 0:
                    acc[r, n] = value * h
                else:
                    acc[r, n] += value * h
            elif reducer == _RED_MIN:
                if window_count == 0 or value < acc[r, n]:
                    acc[r, n] = value
            elif reducer == _RED_MAX:
                if window_count == 0 or value > acc[r, n]:
                    acc[r, n] = value
            else:                        # last
                acc[r, n] = value
        window_count += h
        if window_count >= window_ticks:
            slot = rec_i[r, _REC_FIRST_SLOT] + idx[r]
            for n in range(tv.shape[1]):
                trace[slot, n] = acc[r, n] / window_count if reducer == _RED_MEAN else acc[r, n]
            idx[r] += 1
            window_count = 0
        cnt[r] = window_count
