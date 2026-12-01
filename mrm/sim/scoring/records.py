# Reduce chosen trace channels into windows and store their endpoint times.
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping
from mrm.core.channel_layout.channel import validation_channel_integer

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


# Read a whole, positive window length representable in the engine's signed 64-bit tick table.
def validation_record_window_ticks(
    value: object,  # value = width (ticks) - requested number of plant steps represented by one recorded sample - type object
) -> (
    int  # return = width (ticks) - exact positive integer stored in the native recording table - type int scalar
):
    # Text fields use decimal counts. Numeric YAML fields may already be integers or whole-valued floats.
    try:
        ticks = int(value)
    except (TypeError, ValueError, OverflowError):
        # Nonfinite or nonnumeric values cannot identify an endpoint on the plant clock.
        raise ValueError(f"record decimation must be a positive whole number of ticks, got {value!r}") from None
    # A Boolean is a switch. Rounding a fractional width would silently change a trace's averaging interval.
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (str, int, float, np.integer, np.floating))
            or (not isinstance(value, str) and ticks != value) or not 1 <= ticks <= np.iinfo(np.int64).max):
        # The compiled table uses positive signed 64-bit tick counts.
        raise ValueError(f"record decimation must be a positive whole number of ticks, got {value!r}")
    return ticks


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

    # Validate the signal, window and reduction before allocating the numerical trace.
    def __post_init__(
        self: RecordSpec,  # self = request (1) - one channel, positive clock window and reduction method - type RecordSpec
    ) -> (
        None  # return = None - validate and freeze the exact window width of the recorded channel - type None
    ):
        # The native trace table stores a numeric field index for each named physical signal.
        if not isinstance(self.channel, str) or self.channel not in TR:
            # Unknown names cannot be mapped to a column of physical measurements.
            raise ValueError(f"record channel {self.channel!r} is not a Truth field; known: {TRUTH_FIELDS}")
        object.__setattr__(self, "decimation", validation_record_window_ticks(self.decimation))
        # Only reductions implemented by the compiled recorder can be requested.
        if self.reducer not in REDUCERS:
            # Report the accepted names before a run allocates its trace buffers.
            raise ValueError(f"record reducer {self.reducer!r} not in {REDUCERS}")

    # Join the channel, window and reduction in the exact name used by trace.h5.
    @property
    def packing_record_key(
        self: RecordSpec,  # self = request (1) - the physical channel and its declared averaging or sampling window - type RecordSpec
    ) -> (
        str  # return = name (1) - stable key used to locate this channel, window and reducer in a trace - type str scalar
    ):
        return f"{self.channel}@{self.decimation}:{self.reducer}"


# a min/max envelope of one channel at one decimation (two RecordSpec).
def assembly_record_envelope(
    channel: str,  # channel = signal (1) - Truth channel whose observed extrema will be recorded - type str scalar
    decimation: int,  # decimation = width (ticks) - number of plant intervals represented by one envelope sample - type int scalar
) -> (
    list[RecordSpec]  # return = records (1) - minimum and maximum recordings on identical time windows - type list[RecordSpec]
):
    return [RecordSpec(channel, decimation, "min"), RecordSpec(channel, decimation, "max")]


# a list of RecordSpec from RecordSpec objects, channel names, {channel, decimation, reducer} mappings or (channel, decimation[, reducer]) tuples.
# Duplicate keys raise ValueError.
def assembly_record_specs(
    record: Iterable[RecordSpec | str | Mapping | tuple] | None,  # record = requests (1) - chosen physical channels and their window definitions - type Iterable[RecordSpec | str | Mapping | tuple] | None
) -> (
    list[RecordSpec]  # return = records (1) - ordered, validated and uniquely named trace requests - type list[RecordSpec]
):
    # An experiment may request metrics alone and save no time series.
    if record is None:
        # Such a run needs no trace channels in the compiled table.
        return []
    out = []
    # Convert every supported input form to the same validated window specification.
    for r in record:
        # A RecordSpec already contains a checked numerical width and reduction.
        if isinstance(r, RecordSpec):
            out.append(r)
        # A bare signal name requests the default one-tick mean.
        elif isinstance(r, str):
            out.append(RecordSpec(r))
        # A mapping spells out the signal and optional width and reduction.
        elif isinstance(r, Mapping):
            # Typos in a window or operation setting must not silently change the plotted quantity.
            if "channel" not in r or set(r) - {"channel", "decimation", "reducer"}:
                # Identify the keys used to describe a complete recording request.
                raise ValueError("a trace requires channel and accepts only decimation and reducer as extra fields")
            out.append(RecordSpec(r["channel"], r.get("decimation", 1), r.get("reducer", "mean")))
        else:
            # A tuple supplies the signal, tick count and optional reduction by position.
            channel, decimation, *reducer = r
            # A fourth entry has no defined meaning in a recording window.
            if len(reducer) > 1:
                # Report the supported form before discarding any of the supplied choices.
                raise ValueError("a record tuple is (channel, decimation[, reducer])")
            # Use the mean when the tuple omits a reduction.
            out.append(RecordSpec(channel, decimation, reducer[0] if reducer else "mean"))
    keys = [r.packing_record_key for r in out]
    # The trace stores one entry per combination of channel, width and reduction.
    if len(set(keys)) != len(keys):
        # Two identical keys cannot identify separate arrays in the saved file.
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

    # allocate the arrays (record — anything `assembly_record_specs` takes).
    # raises MemoryError above 2 GiB.
    @classmethod
    def assembly_record_buffers(
        cls: type[RecordSet],  # cls = type (1) - recorder class whose buffers will hold the experiment - type type[RecordSet]
        record: Iterable[RecordSpec | str | Mapping | tuple] | None,  # record = requests (1) - chosen physical channels and their window definitions - type Iterable[RecordSpec | str | Mapping | tuple] | None
        batch: int,  # batch = worlds (devices) - number of separate devices sharing this recording layout - type int scalar
        n_rings: int,  # n_rings = rings (rings) - number of physical rings recorded in each device - type int scalar
        n_ticks: int,  # n_ticks = duration (ticks) - total plant-clock intervals for which to allocate complete windows - type int scalar
    ) -> (
        RecordSet  # return = recorder (channel units) - allocated trace storage and initial accumulation state for each device - type RecordSet
    ):
        batch = validation_channel_integer(batch, "record worlds")
        n_rings = validation_channel_integer(n_rings, "record rings")
        n_ticks = validation_channel_integer(n_ticks, "record duration")
        # Empty axes can represent no work. Negative dimensions have no physical meaning.
        if min(batch, n_rings, n_ticks) < 0:
            # Reject those values before computing slot counts or allocating numerical storage.
            raise ValueError("record dimensions and duration must be nonnegative")
        specs = assembly_record_specs(record)
        record_count = len(specs)
        # One row describes how each channel occupies the shared trace buffer.
        rec_i = np.zeros((record_count, 5), dtype=np.int64)
        slot = 0
        # Different channels can use different window widths and therefore have different numbers of samples.
        for r, spec in enumerate(specs):
            # Integer division counts only windows completed before the last simulated tick.
            n_slots = n_ticks // spec.decimation
            rec_i[r] = (TR[spec.channel], spec.decimation, REDUCERS.index(spec.reducer), slot, n_slots)
            slot += n_slots
        # A one-element storage axis keeps a valid numeric buffer even with no completed window.
        trace_slots, state_slots = max(slot, 1), max(record_count, 1)
        # Each world holds the trace, one accumulator per ring and record, and two counters per record.
        buffer_bytes = rec_i.nbytes + 8 * batch * (trace_slots * n_rings + state_slots * (n_rings + 2))
        # Apply the two-gibibyte budget to all recording storage before allocating the large arrays.
        if buffer_bytes > 2 * 1024 ** 3:
            # Express the estimate in decimal gigabytes and identify which input choices reduce it.
            raise MemoryError(f"record buffers need {buffer_bytes / 1e9:.1f} GB; use wider windows or fewer channels")
        return cls(specs=specs, rec_i=rec_i, trace=np.zeros((batch, trace_slots, n_rings)),
                   acc=np.zeros((batch, state_slots, n_rings)), cnt=np.zeros((batch, state_slots), np.int64),
                   idx=np.zeros((batch, state_slots), np.int64))

    # clear the trace and the window state (a plant reset).
    def packing_clear_records(
        self: RecordSet,  # self = recorder (channel units) - allocated trace, open-window accumulators and completed-window counters - type RecordSet
    ) -> (
        None  # return = None - clear all recorded samples and unfinished windows when the plant resets - type None
    ):
        self.trace[:] = 0.0
        self.acc[:] = 0.0
        self.cnt[:] = 0
        self.idx[:] = 0

    # return completed record windows with end times in seconds.
    # each value array is shaped `(samples, B, N)`.
    # use the number of completed windows shared by all worlds, bounded by the record's allocated slots.
    def packing_completed_windows(
        self: RecordSet,  # self = recorder (channel units) - allocated trace, open-window accumulators and completed-window counters - type RecordSet
        dt_s: float,  # dt_s = dt (s/tick) - duration of one plant-clock interval - type float scalar
        t0_tick: int = 0,  # t0_tick = origin (ticks) - absolute plant tick at which the recording began - type int scalar
    ) -> (
        dict[str, dict[str, np.ndarray]]  # return = channels (s and channel units) - each channel with time of shape (samples,) and values of shape (samples, worlds, rings) - type dict[str, dict[str, np.ndarray]]
    ):
        out = {}
        # Each requested channel has its own block of slots and its own sample times.
        for r, spec in enumerate(self.specs):
            _, window_ticks, _, first_slot, allocated_slots = (int(x) for x in self.rec_i[r])
            # Only publish complete samples shared by every world. An empty world axis supplies no samples.
            done = int(self.idx[:, r].min()) if self.idx.shape[0] else 0
            done = min(done, allocated_slots)
            # Sample one ends one full window after reset. Convert each subsequent endpoint from ticks to seconds.
            end_times_s = (t0_tick + window_ticks * (np.arange(done) + 1)) * float(dt_s)
            out[spec.packing_record_key] = {"t_s": end_times_s, "value": np.moveaxis(self.trace[:, first_slot:first_slot + done,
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
def packing_record_step(
    h: int,  # h = step (ticks) - plant-clock intervals represented by this endpoint, bounded by the open window - type int scalar
    tv: np.ndarray,  # tv = readings (channel units) - current physical data with shape (Truth fields, rings) for one world - type np.ndarray
    rec_i: np.ndarray,  # rec_i = layout (mixed units) - int64 table of shape (records, 5) giving field, width, operation, start and capacity - type np.ndarray
    acc: np.ndarray,  # acc = window (channel units or channel units times ticks) - open-window storage of shape (records, rings) - type np.ndarray
    cnt: np.ndarray,  # cnt = elapsed (ticks) - int64 counters of shape (records,) for the current window - type np.ndarray
    idx: np.ndarray,  # idx = completed (windows) - int64 write positions of shape (records,) for completed samples - type np.ndarray
    trace: np.ndarray,  # trace = output (channel units) - stored readings of shape (all channel windows, rings) for this world - type np.ndarray
) -> (
    None  # return = None - update sample windows and store the completed physical values for one world - type None
):
    # Each channel can finish its window on a different simulation step.
    for r in range(rec_i.shape[0]):
        truth_field = rec_i[r, _REC_FIELD]
        window_ticks = rec_i[r, _REC_DECIMATION]
        reducer = rec_i[r, _REC_REDUCER]
        # The allocated sample slots cover only complete windows within the experiment duration.
        if idx[r] >= rec_i[r, _REC_SAMPLES]:
            # Leave an unfinished trailing window out of the published trace.
            continue
        window_count = cnt[r]                       # ticks already in the current window
        # The rings in one world share the window clock but retain independent values.
        for n in range(tv.shape[1]):
            value = tv[truth_field, n]
            # A mean includes one contribution for every represented plant tick.
            if reducer == _RED_MEAN:
                # A new window has no prior sample time to carry over.
                if window_count == 0:
                    # Weight this endpoint value by the number of ticks represented in the numerical step.
                    acc[r, n] = value * h
                else:
                    # Add each later endpoint with the same physical-time weighting.
                    acc[r, n] += value * h
            # The minimum retains the smallest measured endpoint over the entire window.
            elif reducer == _RED_MIN:
                # A missing reading makes the window minimum unknown regardless of sample order.
                if window_count == 0 or np.isnan(value) or value < acc[r, n]:
                    acc[r, n] = value
            # The maximum retains the largest endpoint, including short excursions hidden by the mean.
            elif reducer == _RED_MAX:
                # Preserve a missing reading in the window maximum just as in the minimum and mean.
                if window_count == 0 or np.isnan(value) or value > acc[r, n]:
                    acc[r, n] = value
            else:                        # last
                # For a last-value trace the most recent endpoint is the reading to publish.
                acc[r, n] = value
        window_count += h
        # The stepping schedule ends exactly on the nearest active recording boundary.
        if window_count >= window_ticks:
            # Use the channel's offset and completed-window count to locate its next sample.
            slot = rec_i[r, _REC_FIRST_SLOT] + idx[r]
            # Write every ring at the same physical endpoint into its own trace column.
            for n in range(tv.shape[1]):
                # Divide only integrated means by the elapsed ticks. Extrema and final values already have signal units.
                trace[slot, n] = acc[r, n] / window_count if reducer == _RED_MEAN else acc[r, n]
            idx[r] += 1
            window_count = 0
        cnt[r] = window_count
