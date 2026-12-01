# measure lock behavior and link performance while the simulation runs.
# `metrics_tick_row` updates fixed-size accumulators for one world's rings.
# `summarize` converts them to saved run metrics.
# `MetricsSpec` defines thresholds and references.
# `metrics_from_trace` independently checks the streaming results using full per-tick traces.
# detuning means resonance wavelength minus declared laser wavelength, positive on the red side.
# lock error subtracts a chosen operating-point reference.
# keep those quantities distinct because a useful modulation point can sit hundreds of pm from the laser while its lock error stays near zero.
# streaming preserves short lock excursions without storing every sample.
# full traces for 256 worlds, eight rings, ten signals, and one second at 1 us would use about 164 GB.
# optional `RecordSpec` windows retain selected means, extrema, or last values.
# `envelope` pairs minima and maxima to retain spikes.
# the kernels update arrays in place.
# an automatic h-tick step weights its end-of-step values by h.
# fixed stepping has h equal to one.
# accumulator and Truth indices below are shared with the compiled kernel and saved outputs.

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
from numba import njit

__all__ = [
    "MetricsSpec", "MetricsState", "RecordSpec", "RecordSet", "TRUTH_FIELDS", "TR", "N_TR",
    "metrics_tick_row", "metrics_reset_row", "record_tick_row", "summarize", "metrics_from_trace",
    "envelope", "NAF", "NAI", "N_RUNHIST", "REDUCERS", "LOCK_REFERENCES",
]

# truth fields
# Per-ring Truth fields that the kernel writes every tick (mrm.plant.plant.Truth - the index is the position in this tuple).
# the unit is in the name.
TRUTH_FIELDS: tuple[str, ...] = (
    "t_ring_k",            # 0  mode-weighted ring temperature (ROM observer ring_mode_weighted), K
    "t_heater_k",          # 1  heater-resistor observer temperature, K
    "t_pd_k",              # 2  monitor PD observer temperature, K
    "p_heater_w",          # 3  heater electrical power (tick average), W
    "p_abs_w",             # 4  absorbed (heat) optical power, every line, order and direction, W
    "lam_res_m",           # 5  resonance of the order nearest the declared line (mean of the two NRZ levels), m
    "detuning_m",          # 6  lam_res - lam_line of the declared line, m (positive = resonance red of the line)
    "detuning_hwhm",       # 7  detuning in half-linewidths (HWHM = lam_line^2 fwhm_hz / (2 c))
    "p_drop_w",            # 8  monitor optical input (CW drop, every line and order, NRZ averaged), W
    "i_monitor_a",         # 9  monitor photocurrent incl. dark current at the PD temperature, A
    "p_in_w",              # 10 power at the ring input at its declared line, W
    "oma_w",               # 11 bus-output OMA of the declared line (|P_out,1 - P_out,0|), W
    "reloma",              # 12 relOMA = |P_thru,1 - P_thru,0| / P_in at the ring's own through port, linear
    "er_db",               # 13 extinction ratio at the ring's through port, 10 log10(max/min level), dB
    "il_db",               # 14 insertion loss of the high level at the ring's through port, dB
    "heater_code",         # 15 latched heater DAC register (applied code)
    "bias_v",              # 16 tick-average bias voltage at the junction (reverse positive), V
    "order",               # 17 longitudinal order index of the resonance nearest the declared line
    "line_on",             # 18 line the ring sits on within the wrong-line window (-1 none)
    "t_base_k",            # 19 base temperature incl. the XPU rise (die level, replicated per ring), K
    "monitor_code",        # 20 latest released monitor ADC code (sensor, for records)
    "oracle_reloma",       # 21 oracle relOMA (stable points) at the last oracle evaluation, linear
    "ber",                 # 22 instantaneous BER of the declared line from oma_w
    "declared_line",       # 23 declared line index of the ring (tx.assignment or channel_plan.ring_to_line)
)
TR = {name: i for i, name in enumerate(TRUTH_FIELDS)}      # Truth field name -> row index
N_TR = len(TRUTH_FIELDS)   # number of Truth fields

# accumulator slots
# Float accumulators af (B, N, NAF).
# "x h" means weighted by the ticks h of the step (a tick-weighted sum).
AF_SUM_DET = 0          # sum of detuning d x h, m ticks
AF_SUM_DET2 = 1         # sum of d^2 x h, m^2 ticks
AF_MAX_ABS_DET = 2      # max |d|, m
AF_SUM_RELOMA = 3       # sum of relOMA x h, relOMA linear
AF_SUM_ORACLE = 4       # sum of oracle relOMA x h - oracle relOMA - the best relOMA among the open-loop-stable points
AF_SUM_ORACLE_UNR = 5   # sum of unrestricted oracle relOMA x h - the best relOMA over every point
AF_HEATER_ENERGY = 6    # heater energy, sum of P_heater x dt, J
AF_EXP_ERRORS = 7       # expected bit errors, sum of BER x bits
AF_BITS = 8             # bits sent
AF_WIN_ERRORS = 9       # expected errors in the current BER window
AF_WIN_BITS = 10        # bits in the current BER window
AF_MAX_WIN_BER = 11     # largest BER of a complete window
AF_PEAK_SLEW = 12       # demanded peak slew of the heater register, codes/s
AF_SUM_PABS = 13        # sum of P_abs x h, W ticks
AF_MAX_ABS_ERR = 14     # max |lock error|, m
AF_SUM_ERR2 = 15        # sum of lock error^2 x h, m^2 ticks
NAF = 16                # number of AF_* float accumulators per ring
# Integer accumulators ai (B, N, NAI)
AI_TICKS = 0            # ticks counted since the reset
AI_LOCKED = 1           # lock state with hysteresis, 0/1
AI_EVER_LOCKED = 2      # 1 after the first lock
AI_EXC_COUNT = 3        # excursions - locked -> unlocked after the first lock
AI_RUN_CUR = 4          # length of the current excursion, ticks
AI_RUN_MAX = 5          # longest completed excursion, ticks
AI_TICKS_UNLOCKED = 6   # ticks unlocked after the first lock
AI_FIRST_LOCK = 7       # tick of the first lock entry, -1 before it
AI_LAST_LOCK = 8        # tick at which the current / last locked run started, -1 before the first lock
AI_WRONG_TICKS = 9      # ticks on a foreign line
AI_WRONG_EVENTS = 10    # entries onto a foreign line
AI_WRONG_STATE = 11     # on a foreign line now, 0/1
AI_ORDER_LOCK = 12      # resonance order of the previous lock
AI_FSR_HOPS = 13        # locks on an order other than the one of the previous lock
AI_SAT_HI = 14          # ticks with the heater register at code_max
AI_SAT_LO = 15          # ticks with the heater register at code_min
AI_CODE_MIN = 16        # lowest heater register seen
AI_CODE_MAX = 17        # highest heater register seen
AI_PREV_POP_REG = 18    # heater register at the previous controller latch
AI_PREV_POP_TICK = 19   # tick of the previous controller latch
AI_BER_WINDOWS = 20     # complete BER windows
AI_BER_OVER = 21        # complete BER windows above ber_limit
AI_WIN_TICKS = 22       # ticks in the current BER window
AI_T0 = 23              # reset tick
AI_ABOVE0 = 24          # ticks above time_above threshold i at AI_ABOVE0 + i, up to N_ABOVE_MAX
N_ABOVE_MAX = 4         # the most time_above thresholds
AI_ORDER_PREV = AI_ABOVE0 + N_ABOVE_MAX     # order nearest the declared line at the end of the previous step
AI_ORDER_CHANGES = AI_ORDER_PREV + 1        # steps whose order differs from the previous step's, lock or not
NAI = AI_ORDER_CHANGES + 1                  # number of AI_* integer accumulators per ring
N_RUNHIST = 48          # log2 run-length bins (2^47 ticks = 4.5 years at 1 us)

# metric settings
# Float settings mpf (NMP_F,), SI units
MP_DT = 0               # plant tick, s
MP_THR = 1              # lock threshold, m
MP_HYST = 2             # lock hysteresis, m
MP_BER_LIMIT = 3        # BER limit of one window
MP_FINE_W = 4           # histogram fine half-width, m
MP_FINE_BIN = 5         # histogram fine bin width, m
MP_COARSE_W = 6         # histogram coarse half-width, m
MP_COARSE_BIN = 7       # histogram coarse bin width, m
MP_ABOVE0 = 8           # time_above threshold i at MP_ABOVE0 + i (m, up to N_ABOVE_MAX)
NMP_F = MP_ABOVE0 + N_ABOVE_MAX # number of MP_* float settings
# Integer settings mpi (NMP_I,)
MPI_HIST = 0            # 1 - histogram on
MPI_NFINE = 1           # fine histogram bins over -fine_w..+fine_w (both sides together)
MPI_NCOARSE = 2         # coarse histogram bins per side
MPI_BER_WIN = 3         # ticks per BER window (0 - none)
MPI_N_ABOVE = 4         # number of time_above thresholds
MPI_CODE_LO = 5         # heater code_min
MPI_CODE_HI = 6         # heater code_max
NMP_I = 8               # integer settings - MPI_* use columns 0-6 - column 7 is spare (always 0)

_INT_MIN = -(2 ** 62)   # "no order recorded yet" (AI_ORDER_LOCK, AI_ORDER_PREV)


# per-tick kernels
# clear the accumulators of one world at the reset tick k0.
# reg (N,) — the initial heater registers.
@njit(cache=True)
def metrics_reset_row(k0, reg, af, ai, hist, runhist):
    for n in range(af.shape[0]):
        for j in range(af.shape[1]):
            af[n, j] = 0.0
        for j in range(ai.shape[1]):
            ai[n, j] = 0
        ai[n, AI_FIRST_LOCK] = -1
        ai[n, AI_LAST_LOCK] = -1
        ai[n, AI_ORDER_LOCK] = _INT_MIN
        ai[n, AI_ORDER_PREV] = _INT_MIN
        ai[n, AI_CODE_MIN] = reg[n]
        ai[n, AI_CODE_MAX] = reg[n]
        ai[n, AI_PREV_POP_REG] = reg[n]
        ai[n, AI_PREV_POP_TICK] = k0
        ai[n, AI_T0] = k0
        for j in range(hist.shape[1]):
            hist[n, j] = 0
        for j in range(runhist.shape[1]):
            runhist[n, j] = 0


# locate detuning in a fine central region, coarse tails, or an overflow bin.
# fine bins span plus or minus two bank-maximum linewidths.
# coarse bins extend to the bank-maximum half FSR.
# widths and counts come from the metric settings.
@njit(cache=True)
def _hist_bin(d, mpf, mpi):
    fine_bins = mpi[MPI_NFINE]
    coarse_bins = mpi[MPI_NCOARSE]
    fine_half_width = mpf[MP_FINE_W]
    if d >= -fine_half_width and d < fine_half_width:
        j = int(math.floor((d + fine_half_width) / mpf[MP_FINE_BIN]))
        if j >= fine_bins:
            j = fine_bins - 1
        return 1 + coarse_bins + j
    if d < -fine_half_width:
        j = int(math.floor((-fine_half_width - d) / mpf[MP_COARSE_BIN]))      # 0 next to the fine region
        if j >= coarse_bins:
            return 0                                            # underflow
        return coarse_bins - j
    j = int(math.floor((d - fine_half_width) / mpf[MP_COARSE_BIN]))
    if j >= coarse_bins:
        return 1 + coarse_bins + fine_bins + coarse_bins                                 # overflow
    return 1 + coarse_bins + fine_bins + j


# bin of a run length of n ticks in the log2 histogram — floor(log2 n) (0 for n <= 1), at most N_RUNHIST - 1.
@njit(cache=True)
def _log2_bin(n):
    j = 0
    while n > 1 and j < N_RUNHIST - 1:
        n >>= 1
        j += 1
    return j


# update one world's ring metrics with the state at the end of [k, k+h).
# mpf and mpi hold MP and MPI settings.
# af and ai hold per-ring AF and AI accumulators.
# hist and runhist count detuning ticks and excursion lengths.
# all per-ring inputs have N values.
# det and ref are in m.
# powers are in W.
# reg is the latched heater code.
# popped marks a controller latch.
# count h ticks at the endpoint value.
# detect lock entries and exits with hysteresis, then track excursions only after the first lock.
# count hops on relock separately from order changes independent of lock.
# integrate relOMA, absorbed power, heater energy, expected errors, rails, and threshold durations.
# only complete BER windows contribute to window acceptance metrics.
@njit(cache=True, _nrt=False, inline="always")
def metrics_tick_row(k, h, mpf, mpi, det, ref, order, wrong, reloma, oracle, oracle_unr, p_heater, p_abs, reg,
                     popped, ber, bits, af, ai, hist, runhist):
    dt_s = mpf[MP_DT]
    threshold_m = mpf[MP_THR]
    hysteresis_m = mpf[MP_HYST]
    n_above = mpi[MPI_N_ABOVE]
    hist_on = mpi[MPI_HIST] != 0
    ber_window_ticks = mpi[MPI_BER_WIN]
    code_lo = mpi[MPI_CODE_LO]
    code_hi = mpi[MPI_CODE_HI]
    tick_weight = float(h)                            # the tick weight of this step
    end_tick = k + h
    for n in range(det.shape[0]):
        d = det[n]
        abs_d = abs(d)
        ai[n, AI_TICKS] += h
        af[n, AF_SUM_DET] += d * tick_weight
        af[n, AF_SUM_DET2] += d * d * tick_weight
        if abs_d > af[n, AF_MAX_ABS_DET]:
            af[n, AF_MAX_ABS_DET] = abs_d
        err = d - ref[n]                     # lock error about the lock reference
        abs_err = abs(err)
        af[n, AF_SUM_ERR2] += err * err * tick_weight
        if abs_err > af[n, AF_MAX_ABS_ERR]:
            af[n, AF_MAX_ABS_ERR] = abs_err
        for i in range(n_above):
            if abs_err > mpf[MP_ABOVE0 + i]:
                ai[n, AI_ABOVE0 + i] += h
        # use separate entry and exit thresholds to prevent lock-state chatter.
        # count excursions only after this ring has acquired lock at least once.
        if ai[n, AI_LOCKED] == 0:
            entry_threshold_m = threshold_m if ai[n, AI_EVER_LOCKED] == 0 else threshold_m - hysteresis_m
            if abs_err <= entry_threshold_m:
                ai[n, AI_LOCKED] = 1
                ai[n, AI_LAST_LOCK] = end_tick
                if ai[n, AI_EVER_LOCKED] == 0:
                    ai[n, AI_EVER_LOCKED] = 1
                    ai[n, AI_FIRST_LOCK] = end_tick
                else:
                    excursion_ticks = ai[n, AI_RUN_CUR]
                    if excursion_ticks > ai[n, AI_RUN_MAX]:
                        ai[n, AI_RUN_MAX] = excursion_ticks
                    runhist[n, _log2_bin(excursion_ticks)] += 1
                    ai[n, AI_RUN_CUR] = 0
                previous_lock_order = ai[n, AI_ORDER_LOCK]
                if previous_lock_order != _INT_MIN and previous_lock_order != order[n]:
                    ai[n, AI_FSR_HOPS] += 1
                ai[n, AI_ORDER_LOCK] = order[n]
            elif ai[n, AI_EVER_LOCKED] != 0:
                ai[n, AI_RUN_CUR] += h
                ai[n, AI_TICKS_UNLOCKED] += h
        else:
            if abs_err > threshold_m:
                ai[n, AI_LOCKED] = 0
                ai[n, AI_EXC_COUNT] += 1
                ai[n, AI_RUN_CUR] = h
                ai[n, AI_TICKS_UNLOCKED] += h
        # order changes (lock-independent FSR hops of the order nearest the declared line)
        current_order = order[n]
        if ai[n, AI_ORDER_PREV] != _INT_MIN and current_order != ai[n, AI_ORDER_PREV]:
            ai[n, AI_ORDER_CHANGES] += 1
        ai[n, AI_ORDER_PREV] = current_order
        # wrong line (decided by the kernel against the declared assignment)
        if wrong[n]:
            ai[n, AI_WRONG_TICKS] += h
            if ai[n, AI_WRONG_STATE] == 0:
                ai[n, AI_WRONG_EVENTS] += 1
            ai[n, AI_WRONG_STATE] = 1
        else:
            ai[n, AI_WRONG_STATE] = 0
        # OMA
        af[n, AF_SUM_RELOMA] += reloma[n] * tick_weight
        af[n, AF_SUM_ORACLE] += oracle[n] * tick_weight
        af[n, AF_SUM_ORACLE_UNR] += oracle_unr[n] * tick_weight
        af[n, AF_SUM_PABS] += p_abs[n] * tick_weight
        # expected errors and BER windows
        expected_errors = ber[n] * bits[n]
        af[n, AF_EXP_ERRORS] += expected_errors
        af[n, AF_BITS] += bits[n]
        if ber_window_ticks > 0:
            af[n, AF_WIN_ERRORS] += expected_errors
            af[n, AF_WIN_BITS] += bits[n]
            ai[n, AI_WIN_TICKS] += h
            if ai[n, AI_WIN_TICKS] >= ber_window_ticks:
                ai[n, AI_BER_WINDOWS] += 1
                window_ber = af[n, AF_WIN_ERRORS] / af[n, AF_WIN_BITS] if af[n, AF_WIN_BITS] > 0.0 else 0.0
                if window_ber > af[n, AF_MAX_WIN_BER]:
                    af[n, AF_MAX_WIN_BER] = window_ber
                if window_ber > mpf[MP_BER_LIMIT]:
                    ai[n, AI_BER_OVER] += 1
                af[n, AF_WIN_ERRORS] = 0.0
                af[n, AF_WIN_BITS] = 0.0
                ai[n, AI_WIN_TICKS] = 0
        # integrate heater energy and rail time.
        # measure demanded slew between command latches.
        af[n, AF_HEATER_ENERGY] += p_heater[n] * tick_weight * dt_s
        code = reg[n]
        if code >= code_hi:
            ai[n, AI_SAT_HI] += h
        if code <= code_lo:
            ai[n, AI_SAT_LO] += h
        if code < ai[n, AI_CODE_MIN]:
            ai[n, AI_CODE_MIN] = code
        if code > ai[n, AI_CODE_MAX]:
            ai[n, AI_CODE_MAX] = code
        if popped[n]:
            span = k - ai[n, AI_PREV_POP_TICK]
            if span > 0:
                slew = abs(code - ai[n, AI_PREV_POP_REG]) / (span * dt_s)
                if slew > af[n, AF_PEAK_SLEW]:
                    af[n, AF_PEAK_SLEW] = slew
            ai[n, AI_PREV_POP_REG] = code
            ai[n, AI_PREV_POP_TICK] = k
        if hist_on:
            hist[n, _hist_bin(d, mpf, mpi)] += h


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


# settings and state
# references of the lock error (module comments)
LOCK_REFERENCES = ("line", "oracle", "target")


# lock references, acceptance thresholds, and optional metric settings.
# lock error is detuning minus reference.
# line uses zero.
# oracle follows the best stable relOMA point, reevaluated periodically.
# target uses the supplied lock_target_pm array.
# oracle mode needs oracle evaluation enabled.
# a fringe lock needs oracle or target reference to make a narrow error budget meaningful.
# lock_threshold_pm and hysteresis_pm set lock detection.
# first entry uses the threshold.
# reentry uses threshold minus hysteresis.
# exit uses the threshold.
# the default 5 pm budget comes from the textbook and is not independently verified.
# time_above_pm counts error above each threshold without hysteresis.
# ber_sample_period_s sets complete BER windows and ber_limit their acceptance limit.
# defaults are 2 s and 1e-9.
# relOMA means through-port OMA divided by ring input power.
# wrong_line_window_fwhm and allowed_assignments set wrong-line rules.
# optional histograms use 0.1 pm fine bins and 10 pm coarse bins by default.
# oracle_points samples plus or minus 1.5 linewidths.
# oracle_period_ticks defaults to 1000.
# these options set reporting and oracle resolution, not controller gains.
@dataclass
class MetricsSpec:
    lock_threshold_pm: float = 5.0
    hysteresis_pm: float = 1.0
    ber_sample_period_s: float = 2.0
    reloma_definition: str = "oma_over_pin"
    allowed_assignments: str = "fixed"
    time_above_pm: tuple = ()
    histogram: bool = True
    fine_bin_pm: float = 0.1
    coarse_bin_pm: float = 10.0
    wrong_line_window_fwhm: float = 1.0
    ber_limit: float = 1e-9
    oracle_period_ticks: int = 1000
    oracle_points: int = 151
    oracle: bool = True
    lock_reference: str = "line"
    lock_target_pm: Any = None

    def __post_init__(self):
        if self.reloma_definition != "oma_over_pin":
            raise ValueError("metrics.reloma_definition: only oma_over_pin (relOMA = OMA / P_in) is defined")
        if self.allowed_assignments not in ("fixed", "cyclic", "any"):
            raise ValueError("metrics.allowed_assignments must be fixed, cyclic or any")
        if not (self.lock_threshold_pm > 0 and 0 <= self.hysteresis_pm < self.lock_threshold_pm):
            raise ValueError("need lock_threshold_pm > 0 and 0 <= hysteresis_pm < lock_threshold_pm")
        if self.lock_reference not in LOCK_REFERENCES:
            raise ValueError(f"metrics.lock_reference must be one of {LOCK_REFERENCES}")
        if self.lock_reference == "oracle" and not self.oracle:
            raise ValueError("lock_reference='oracle' needs the oracle (oracle=True)")
        if self.lock_reference == "target" and self.lock_target_pm is None:
            raise ValueError("lock_reference='target' needs lock_target_pm (pm, scalar or (B, N))")
        thresholds = tuple(float(x) for x in (self.time_above_pm or (self.lock_threshold_pm,)))
        if len(thresholds) > N_ABOVE_MAX:
            raise ValueError(f"at most {N_ABOVE_MAX} time_above thresholds")
        object.__setattr__(self, "time_above_pm", thresholds)

    # 0 — a fixed reference (line or target, from MetricsState.ref). 1 — the oracle's operating point.
    @property
    def lock_reference_mode(self) -> int:
        return 1 if self.lock_reference == "oracle" else 0

    # the fixed lock reference (B, N) in m — zeros for 'line' and 'oracle' (the kernel fills the oracle's), lock_target_pm for 'target'.
    def reference_m(self, batch: int, n_rings: int) -> np.ndarray:
        if self.lock_reference != "target":
            return np.zeros((batch, n_rings))
        return np.ascontiguousarray(np.broadcast_to(np.asarray(self.lock_target_pm, float) * 1e-12,
                                                    (batch, n_rings)), dtype=np.float64).copy()

    # read metrics.* from a Config (or a mapping).
    # keyword arguments override.
    @classmethod
    def from_config(cls, cfg, **overrides) -> "MetricsSpec":
        def val(key, default):
            try:
                v = cfg.get(key, None) if hasattr(cfg, "get") else None
            except Exception:              # noqa: BLE001 - a Config raises for unknown keys in some modes
                v = None
            if isinstance(v, Mapping) and "value" in v:
                v = v["value"]
            return default if v is None else v
        settings = dict(lock_threshold_pm=float(val("metrics.lock_threshold_pm", 5.0)),
                  hysteresis_pm=float(val("metrics.hysteresis_pm", 1.0)),
                  ber_sample_period_s=float(val("metrics.ber_sample_period_s", 2.0)),
                  reloma_definition=str(val("metrics.reloma_definition", "oma_over_pin")),
                  allowed_assignments=str(val("metrics.allowed_assignments", "fixed")),
                  lock_reference=str(val("metrics.lock_reference", "line")),
                  lock_target_pm=val("metrics.lock_target_pm", None))
        settings.update(overrides)
        return cls(**settings)

    # allowed_assignments as the kernel's code — 0 fixed, 1 cyclic, 2 any.
    @property
    def assignment_mode(self) -> int:
        return ("fixed", "cyclic", "any").index(self.allowed_assignments)


# settings and metric accumulators for B worlds and N rings.
# mpf and mpi are packed float/integer settings.
# af and ai have shapes `(B, N, NAF)` and `(B, N, NAI)`.
# hist counts detuning ticks per bin.
# runhist counts excursions in log2 duration bins.
# ref holds the lock reference in m and can be updated by the oracle.
@dataclass
class MetricsState:
    spec: MetricsSpec
    mpf: np.ndarray
    mpi: np.ndarray
    af: np.ndarray
    ai: np.ndarray
    hist: np.ndarray
    runhist: np.ndarray
    dt_s: float
    hist_edges_m: np.ndarray | None = None
    ref: np.ndarray | None = None            # (B, N) lock reference detuning (m) - the kernel updates it ('oracle')

    # allocate settings, accumulators, and a common detuning histogram layout.
    # use the bank's largest linewidth for the fine region and half its largest FSR for the coarse tails.
    # add underflow and overflow bins.
    # reject a histogram buffer above 1 GiB.
    # code_lo and code_hi define the reported heater rails.
    @classmethod
    def build(cls, spec: MetricsSpec, batch: int, n_rings: int, dt_s: float, *, fwhm_max_m: float,
              fsr_max_m: float, code_lo: int, code_hi: int, histogram: bool | None = None) -> "MetricsState":
        hist_on = spec.histogram if histogram is None else bool(histogram)
        mpf = np.zeros(NMP_F)
        mpi = np.zeros(NMP_I, np.int64)
        mpf[MP_DT] = dt_s
        mpf[MP_THR] = spec.lock_threshold_pm * 1e-12
        mpf[MP_HYST] = spec.hysteresis_pm * 1e-12
        mpf[MP_BER_LIMIT] = spec.ber_limit
        fine_bin = spec.fine_bin_pm * 1e-12
        coarse_bin = spec.coarse_bin_pm * 1e-12
        fine_half_width = math.ceil(2.0 * fwhm_max_m / fine_bin) * fine_bin
        coarse_half_width = max(0.5 * fsr_max_m, fine_half_width + coarse_bin)
        fine_bins = int(round(2.0 * fine_half_width / fine_bin))
        coarse_bins = int(math.ceil((coarse_half_width - fine_half_width) / coarse_bin))
        mpf[MP_FINE_W] = fine_half_width
        mpf[MP_FINE_BIN] = fine_bin
        mpf[MP_COARSE_W] = fine_half_width + coarse_bins * coarse_bin
        mpf[MP_COARSE_BIN] = coarse_bin
        for i, t in enumerate(spec.time_above_pm):
            mpf[MP_ABOVE0 + i] = t * 1e-12
        mpi[MPI_HIST] = int(hist_on)
        mpi[MPI_NFINE] = fine_bins
        mpi[MPI_NCOARSE] = coarse_bins
        ber_window_ticks = spec.ber_sample_period_s / dt_s
        mpi[MPI_BER_WIN] = int(round(ber_window_ticks)) if spec.ber_sample_period_s > 0 else 0
        mpi[MPI_N_ABOVE] = len(spec.time_above_pm)
        mpi[MPI_CODE_LO] = int(code_lo)
        mpi[MPI_CODE_HI] = int(code_hi)
        histogram_bins = (fine_bins + 2 * coarse_bins + 2) if hist_on else 1
        buffer_bytes = batch * n_rings * histogram_bins * 8
        if hist_on and buffer_bytes > 1024 ** 3:
            raise MemoryError(f"detuning histogram needs {buffer_bytes / 1e9:.1f} GB; pass histogram=False")
        edges = None
        if hist_on:
            left = -fine_half_width - coarse_bin * np.arange(coarse_bins, 0, -1)
            fine = -fine_half_width + fine_bin * np.arange(fine_bins + 1)
            right = fine_half_width + coarse_bin * np.arange(1, coarse_bins + 1)
            edges = np.concatenate([[-np.inf], left, fine, right, [np.inf]])
        return cls(spec=spec, mpf=mpf, mpi=mpi, af=np.zeros((batch, n_rings, NAF)),
                   ai=np.zeros((batch, n_rings, NAI), np.int64), hist=np.zeros((batch, n_rings, histogram_bins),
                       np.int64),
                   runhist=np.zeros((batch, n_rings, N_RUNHIST), np.int64), dt_s=float(dt_s), hist_edges_m=edges,
                   ref=spec.reference_m(batch, n_rings))

    # clear every world's accumulators at the reset tick k0.
    # reg (B, N) — the initial heater registers.
    def reset(self, k0: int, reg) -> None:
        reg = np.asarray(reg, np.int64)
        if self.ref is not None:
            self.ref[...] = self.spec.reference_m(*self.ref.shape)
        for b in range(self.af.shape[0]):
            metrics_reset_row(np.int64(k0), reg[b], self.af[b], self.ai[b], self.hist[b], self.runhist[b])

    # restart scoring at k0 while preserving reference and controller-latch history.
    # retain the current oracle reference so errors do not temporarily use the line.
    # retain the previous latch tick and code so the first scored code change uses its actual elapsed time.
    # clear the other accumulators as for reset.
    def restart(self, k0: int, reg) -> None:
        saved_reference = self.ref.copy() if self.ref is not None and self.spec.lock_reference_mode == 1 else None
        saved_latch = self.ai[:, :, AI_PREV_POP_REG:AI_PREV_POP_TICK + 1].copy()
        self.reset(k0, reg)
        self.ai[:, :, AI_PREV_POP_REG:AI_PREV_POP_TICK + 1] = saved_latch
        if saved_reference is not None:
            self.ref[...] = saved_reference


# summary
# a / b as float arrays, without divide warnings (x / 0 gives inf or nan).
def _ratio(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(a, float) / np.asarray(b, float)


# 10 log10(x), without divide warnings.
def _db(x):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10.0 * np.log10(x)


# convert streaming accumulators to per-ring and world-level run metrics.
# per-ring arrays have shape `(B, N)`.
# world summaries reduce across rings.
# detuning metrics describe distance from the laser.
# lock-error metrics describe distance from the selected operating reference.
# first_lock_s is the first entry.
# time_to_lock_s starts the locked interval still active at the end, or is NaN if unlocked.
# times are relative to scoring reset.
# include any unfinished excursion when reporting its maximum length.
# completed-excursion histograms remain counts of completed runs.
# OMA penalty is `10*log10(sum_oracle / sum_reloma)`.
# mean BER uses total expected errors divided by total bits.
# heater energy integrates power over time.
# peak slew is requested register change per time between controller latches, not a hardware slew limit.
# retain all metric keys for saved-file compatibility.
# k_now is accepted but unused.
def summarize(state: MetricsState, *, k_now: int | None = None) -> dict[str, Any]:
    af, ai, dt, spec = state.af, state.ai, state.dt_s, state.spec
    ticks = ai[:, :, AI_TICKS].astype(float)
    nonzero_ticks = np.where(ticks > 0, ticks, np.nan)
    t0 = ai[:, :, AI_T0]
    out: dict[str, Any] = {}
    out["duration_s"] = ticks * dt
    out["max_abs_detuning_pm"] = af[:, :, AF_MAX_ABS_DET] * 1e12
    out["mean_detuning_pm"] = _ratio(af[:, :, AF_SUM_DET], nonzero_ticks) * 1e12
    out["rms_detuning_pm"] = np.sqrt(_ratio(af[:, :, AF_SUM_DET2], nonzero_ticks)) * 1e12
    out["max_abs_lock_error_pm"] = af[:, :, AF_MAX_ABS_ERR] * 1e12
    out["rms_lock_error_pm"] = np.sqrt(_ratio(af[:, :, AF_SUM_ERR2], nonzero_ticks)) * 1e12
    if state.ref is not None:
        out["lock_reference_pm"] = state.ref * 1e12
    out["time_above_s"] = {f"{t:g}pm": ai[:, :, AI_ABOVE0 + i] * dt for i, t in enumerate(spec.time_above_pm)}
    out["locked_final"] = ai[:, :, AI_LOCKED].astype(bool)
    out["ever_locked"] = ai[:, :, AI_EVER_LOCKED].astype(bool)
    out["excursion_count"] = ai[:, :, AI_EXC_COUNT].copy()
    run_max = np.maximum(ai[:, :, AI_RUN_MAX], np.where(ai[:, :, AI_LOCKED] == 0, ai[:, :, AI_RUN_CUR], 0))
    out["excursion_max_s"] = run_max * dt
    out["time_unlocked_s"] = ai[:, :, AI_TICKS_UNLOCKED] * dt
    out["excursion_run_hist_log2"] = state.runhist.copy()
    first_lock_tick = ai[:, :, AI_FIRST_LOCK]
    last_lock_tick = ai[:, :, AI_LAST_LOCK]
    out["first_lock_s"] = np.where(first_lock_tick >= 0, (first_lock_tick - t0) * dt, np.nan)
    out["time_to_lock_s"] = np.where((last_lock_tick >= 0) & (ai[:, :, AI_LOCKED] == 1), (last_lock_tick - t0) * dt,
        np.nan)
    out["wrong_line_s"] = ai[:, :, AI_WRONG_TICKS] * dt
    out["wrong_line_events"] = ai[:, :, AI_WRONG_EVENTS].copy()
    out["wrong_line_final"] = ai[:, :, AI_WRONG_STATE].astype(bool)
    out["fsr_hop_events"] = ai[:, :, AI_FSR_HOPS].copy()
    out["order_changes"] = ai[:, :, AI_ORDER_CHANGES].copy()
    reloma_sum, oracle_sum, unrestricted_sum = af[:, :, AF_SUM_RELOMA], af[:, :, AF_SUM_ORACLE], af[:, :,
        AF_SUM_ORACLE_UNR]
    out["mean_reloma"] = _ratio(reloma_sum, nonzero_ticks)
    out["mean_reloma_db"] = _db(_ratio(reloma_sum, nonzero_ticks))
    out["oracle_reloma_db"] = _db(_ratio(oracle_sum, nonzero_ticks))
    out["oracle_reloma_unrestricted_db"] = _db(_ratio(unrestricted_sum, nonzero_ticks))
    out["oma_penalty_db"] = _db(_ratio(oracle_sum, reloma_sum))
    out["oma_penalty_unrestricted_db"] = _db(_ratio(unrestricted_sum, reloma_sum))
    out["mean_p_abs_w"] = _ratio(af[:, :, AF_SUM_PABS], nonzero_ticks)
    bits = af[:, :, AF_BITS]
    out["expected_errors"] = af[:, :, AF_EXP_ERRORS].copy()
    out["bits"] = bits.copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        out["ber_mean"] = np.where(bits > 0, af[:, :, AF_EXP_ERRORS] / bits, np.nan)
    out["ber_windows"] = ai[:, :, AI_BER_WINDOWS].copy()
    out["ber_windows_over_limit"] = ai[:, :, AI_BER_OVER].copy()
    out["max_window_ber"] = af[:, :, AF_MAX_WIN_BER].copy()
    out["heater_energy_j"] = af[:, :, AF_HEATER_ENERGY].copy()
    out["heater_sat_s"] = ai[:, :, AI_SAT_HI] * dt
    out["heater_low_rail_s"] = ai[:, :, AI_SAT_LO] * dt
    out["peak_slew_codes_per_s"] = af[:, :, AF_PEAK_SLEW].copy()
    out["code_min_used"] = ai[:, :, AI_CODE_MIN].copy()
    out["code_max_used"] = ai[:, :, AI_CODE_MAX].copy()
    out["heater_range_used_codes"] = ai[:, :, AI_CODE_MAX] - ai[:, :, AI_CODE_MIN]
    if state.hist_edges_m is not None:
        out["detuning_histogram"] = {"edges_pm": state.hist_edges_m * 1e12, "counts": state.hist.copy()}
    out["world"] = {
        "max_abs_detuning_pm": out["max_abs_detuning_pm"].max(axis=1),
        "wrong_line_events": out["wrong_line_events"].sum(axis=1),
        "fsr_hop_events": out["fsr_hop_events"].sum(axis=1),
        "order_changes": out["order_changes"].sum(axis=1),
        "heater_range_used_codes": out["heater_range_used_codes"].max(axis=1),
        "integrated_errors": out["expected_errors"].sum(axis=1),
        "excursion_count": out["excursion_count"].sum(axis=1),
        "time_unlocked_s": out["time_unlocked_s"].sum(axis=1),
    }
    out["settings"] = {"lock_threshold_pm": spec.lock_threshold_pm, "hysteresis_pm": spec.hysteresis_pm,
                       "ber_sample_period_s": spec.ber_sample_period_s, "ber_limit": spec.ber_limit,
                       "allowed_assignments": spec.allowed_assignments,
                       "wrong_line_window_fwhm": spec.wrong_line_window_fwhm,
                       "reloma_definition": spec.reloma_definition, "lock_reference": spec.lock_reference}
    return out


# independently compute comparable metrics from full per-tick `(T, B, N)` traces.
# repeat lock-state and latch accounting in NumPy without calling the streaming kernel.
# lock_ref_m is a per-tick reference in m, broadcastable to the trace.
# None uses the laser line.
# decimated traces cannot verify short excursions.
def metrics_from_trace(spec: MetricsSpec, dt_s: float, *, det_m, order, wrong, reloma, oracle, oracle_unr,
                       p_heater_w, p_abs_w, reg, popped, ber, bits, code_lo: int, code_hi: int,
                       reg0, k0: int = 0, lock_ref_m=None) -> dict[str, np.ndarray]:
    det = np.asarray(det_m, float)
    T, B, N = det.shape
    thr = spec.lock_threshold_pm * 1e-12
    hyst = spec.hysteresis_pm * 1e-12
    err = det - (0.0 if lock_ref_m is None else np.broadcast_to(np.asarray(lock_ref_m, float), det.shape))
    abs_error = np.abs(err)
    out = {"max_abs_detuning_pm": np.abs(det).max(axis=0) * 1e12, "mean_detuning_pm": det.mean(axis=0) * 1e12,
           "rms_detuning_pm": np.sqrt((det ** 2).mean(axis=0)) * 1e12,
           "max_abs_lock_error_pm": abs_error.max(axis=0) * 1e12,
               "rms_lock_error_pm": np.sqrt((err ** 2).mean(axis=0)) * 1e12}
    out["time_above_s"] = {f"{t:g}pm": (abs_error > t * 1e-12).sum(axis=0) * dt_s for t in spec.time_above_pm}
    excursions = np.zeros((B, N), np.int64)
    unlocked_ticks = np.zeros((B, N), np.int64)
    run_max = np.zeros((B, N), np.int64)
    first = np.full((B, N), -1, np.int64)
    last = np.full((B, N), -1, np.int64)
    locked_final = np.zeros((B, N), bool)
    hops = np.zeros((B, N), np.int64)
    for b in range(B):
        for n in range(N):
            locked, ever, run, previous_order = False, False, 0, None
            for t in range(T):
                x = abs_error[t, b, n]
                k = k0 + t
                if not locked:
                    if x <= (thr if not ever else thr - hyst):
                        locked = True
                        last[b, n] = k + 1
                        if not ever:
                            ever = True
                            first[b, n] = k + 1
                        else:
                            run_max[b, n] = max(run_max[b, n], run)
                            run = 0
                        if previous_order is not None and previous_order != order[t, b, n]:
                            hops[b, n] += 1
                        previous_order = order[t, b, n]
                    elif ever:
                        run += 1
                        unlocked_ticks[b, n] += 1
                else:
                    if x > thr:
                        locked = False
                        excursions[b, n] += 1
                        run = 1
                        unlocked_ticks[b, n] += 1
            if not locked:
                run_max[b, n] = max(run_max[b, n], run)
            locked_final[b, n] = locked
    out["excursion_count"] = excursions
    out["time_unlocked_s"] = unlocked_ticks * dt_s
    out["excursion_max_s"] = run_max * dt_s
    out["first_lock_s"] = np.where(first >= 0, (first - k0) * dt_s, np.nan)
    out["time_to_lock_s"] = np.where((last >= 0) & locked_final, (last - k0) * dt_s, np.nan)
    out["locked_final"] = locked_final
    out["fsr_hop_events"] = hops
    o = np.asarray(order, np.int64)
    out["order_changes"] = (o[1:] != o[:-1]).sum(axis=0).astype(np.int64)
    w = np.asarray(wrong, bool)
    out["wrong_line_s"] = w.sum(axis=0) * dt_s
    entries = w.copy()
    entries[1:] &= ~w[:-1]
    out["wrong_line_events"] = entries.sum(axis=0)
    out["wrong_line_final"] = w[-1]
    rel, oracle_values, unrestricted_values = (np.asarray(x, float) for x in (reloma, oracle, oracle_unr))
    out["mean_reloma"] = rel.mean(axis=0)
    out["oma_penalty_db"] = _db(_ratio(oracle_values.sum(axis=0), rel.sum(axis=0)))
    out["oma_penalty_unrestricted_db"] = _db(_ratio(unrestricted_values.sum(axis=0), rel.sum(axis=0)))
    out["mean_p_abs_w"] = np.asarray(p_abs_w, float).mean(axis=0)
    expected_errors = np.asarray(ber, float) * np.asarray(bits, float)
    out["expected_errors"] = expected_errors.sum(axis=0)
    out["heater_energy_j"] = np.asarray(p_heater_w, float).sum(axis=0) * dt_s
    registers = np.asarray(reg, np.int64)
    out["heater_sat_s"] = (registers >= code_hi).sum(axis=0) * dt_s
    out["heater_low_rail_s"] = (registers <= code_lo).sum(axis=0) * dt_s
    out["code_min_used"] = registers.min(axis=0)
    out["code_max_used"] = registers.max(axis=0)
    out["heater_range_used_codes"] = registers.max(axis=0) - registers.min(axis=0)
    peak_slew = np.zeros((B, N))
    latches = np.asarray(popped, bool)
    initial_registers = np.asarray(reg0, np.int64)
    for b in range(B):
        for n in range(N):
            previous_latch_tick, previous_register = k0, int(initial_registers[b, n])
            for t in np.flatnonzero(latches[:, b, n]):
                register = int(registers[t, b, n])
                span = (k0 + t) - previous_latch_tick
                if span > 0:
                    peak_slew[b, n] = max(peak_slew[b, n], abs(register - previous_register) / (span * dt_s))
                previous_latch_tick, previous_register = k0 + t, register
    out["peak_slew_codes_per_s"] = peak_slew
    return out

