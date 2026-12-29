# define integer-tick time, controller-edge order, and delayed sample queues.
# one tick is sim.dt_plant_s, normally 1 us. 0.1 us is also supported.
# repeated float additions drift —
# t += 1e-6 accumulates about 1.9 ms of error after 1e10 steps, enough to lose or duplicate samples in a 30.4 h soak.
# convert hardware periods, integration windows, and latencies once at load time.
# validation_duration_ticks rejects fractional ticks and names the config key.
# derive seconds as tick*dt_s.
# tick k is the end of interval [k-1, k).
# events occur in this order.
# 1.
# finish plant substeps and take ADC samples ending at k.
# a window W covers (k-W, k].
# 2.
# release samples with sample_tick+adc_latency<=k.
# fast_kernel runs once per released sample, in sample-tick order when enabled.
# 3.
# run controller.step with obs.tick=k.
# 4.
# queue the command.
# latch the DAC register at k_latch=k+controller_latency.
# 5.
# apply DAC latency, then slew and settling.
# the analog response starts over [k_act, k_act+1), with k_act=k_latch+dac_latency.
# with zero latency, a command from edge k first affects the sample ending at k+1.
# applied codes are latched registers, not the analog value after slew and settling.
# push a queue entry before popping at the same tick.
# helper_delay_queue_capacity assumes this order.
# SensorBank and ActuatorBank own integration, converter latency, DAC latency, slew, and settling.
# controllers own only their digital pipeline — Controller.latency_ticks.
# the runner schedules ticks.
# nominal edges satisfy (k-phase)%period=0.
# helper_schedule_edge_delay delays each edge by 0..J ticks, with J<period.
# all edge events move to that actual tick.
# see helper_first_observable_response_tick for the resulting observation delay.
# validation_duration_ticks and validation_timing_table validate config.
# helper_is_schedule_edge, helper_next_schedule_edge, and helper_schedule_edge_delay schedule runtime events.
# assembly_delay_queues, io_enqueue_delayed_value, and io_release_ready_value store and release delayed values.
# tests/verification/test_engine_timing.py checks the loop-delay consequences.
from __future__ import annotations

import enum
import math
from collections.abc import Iterable, Mapping

import numba as nb
import numpy as np
from numpy.typing import ArrayLike, DTypeLike, NDArray

from mrm.core import rng

__all__ = [
    "TimingError", "EventPhase", "validation_duration_ticks", "validation_rate_period_ticks", "helper_elapsed_seconds", "validation_timing_table",
    "helper_is_schedule_edge", "helper_next_schedule_edge", "helper_schedule_edge_index", "helper_first_observable_response_tick", "helper_schedule_edge_delay",
    "assembly_delay_queues", "helper_delay_queue_capacity", "io_enqueue_delayed_value", "io_release_ready_value", "helper_oldest_queued_value", "helper_delay_queue_count", "io_clear_delay_queues",
    "io_release_ready_values",
    "TICK_ATOL", "MAX_TICKS",
]

TICK_ATOL = 1e-9   # largest |value/dt - round(value/dt)| accepted as "a whole number of ticks" (design choice)
MAX_TICKS = 2**62  # largest tick count accepted - keeps tick + latency sums inside an int64 (design choice)


# a period or latency is not a whole number of plant ticks (or is negative or not finite).
class TimingError(ValueError):
    pass


# name the five controller-edge stages, in the order listed above.
class EventPhase(enum.IntEnum):
    PLANT_SUBSTEPS_DONE = 1
    SENSOR_RELEASE = 2
    CONTROLLER_STEP = 3
    COMMAND_LATCH = 4
    DAC_PIPELINE = 5


# seconds and rates -> ticks

# convert a duration in s to whole plant ticks.
# report invalid values with key.
# accept integer n when |value_s/dt_s-n|<=TICK_ATOL+4*eps*|value_s/dt_s|.
# n must be non-negative, or positive when allow_zero=False.
# at dt_s=1e-6, 2e-6 s gives two ticks. 2.5e-6 s raises TimingError.
def validation_duration_ticks(
    value_s: float,  # value_s = t (s) - requested duration - type float scalar
    dt_s: float,  # dt_s = dt (s) - duration of one plant tick - type float scalar
    key: str,  # key = key (1) - configuration field to identify in an error - type str scalar
    *,
    allow_zero: bool = True,  # allow_zero = allow_zero (1) - whether a zero-tick delay is permitted - type bool scalar
) -> (
    int  # return = n (ticks) - duration expressed as a whole number of ticks - type int scalar
):
    dt = _validation_tick_duration(dt_s)
    # accept scalar values that can be expressed in seconds.
    try:
        duration_s = float(value_s)
    except (TypeError, ValueError):
        # include the setting name when its value cannot represent time.
        raise TimingError(f"{key}: expected a duration in seconds, got {value_s!r}") from None
    # a duration must be finite and cannot run backward.
    if not math.isfinite(duration_s) or duration_s < 0.0:
        # the scheduler needs a time on or after its origin.
        raise TimingError(f"{key} = {value_s!r} s: must be finite and >= 0")
    # dividing by seconds per tick gives the possibly fractional tick count.
    tick_ratio = duration_s / dt
    # reserve integer headroom for adding later delays.
    if tick_ratio > MAX_TICKS:
        # this duration would leave the supported range when offsets are added.
        raise TimingError(f"{key} = {duration_s!r} s is {tick_ratio:.3g} ticks of {dt!r} s, beyond the int64 tick range (2**62)")
    rounded_ticks = round(tick_ratio)
    # allow rounding error from the floating-point division, while rejecting a genuinely fractional tick.
    if abs(tick_ratio - rounded_ticks) > TICK_ATOL + 4.0 * np.finfo(np.float64).eps * abs(tick_ratio):
        # the neighboring grid points are the two durations the scheduler can represent.
        raise TimingError(
            f"{key} = {duration_s!r} s is {tick_ratio:.9g} plant ticks of sim.dt_plant_s = {dt!r} s, not a whole number; "
            f"use {math.floor(tick_ratio) * dt!r} s or {math.ceil(tick_ratio) * dt!r} s, or change sim.dt_plant_s")
    # delays can be zero, but a periodic event needs at least one tick between occurrences.
    if rounded_ticks == 0 and not allow_zero:
        # a zero period cannot define a sequence of distinct edges.
        raise TimingError(f"{key} = {duration_s!r} s rounds to 0 ticks of {dt!r} s; it must be at least one tick")
    return int(rounded_ticks)


# convert a positive finite rate in Hz to a whole-tick period of at least one.
# at a 1 us tick, 100 kHz gives ten ticks. 3 MHz fails because its period is one-third of a tick.
def validation_rate_period_ticks(
    rate_hz: float,  # rate_hz = f (Hz) - requested events per second - type float scalar
    dt_s: float,  # dt_s = dt (s) - duration of one plant tick - type float scalar
    key: str,  # key = key (1) - configuration field to identify in an error - type str scalar
) -> (
    int  # return = P (ticks) - whole ticks between events - type int scalar
):
    # convert the configured rate before taking its reciprocal.
    try:
        frequency_hz = float(rate_hz)
    except (TypeError, ValueError):
        # identify the setting whose value could not be interpreted as a frequency.
        raise TimingError(f"{key}: expected a rate in Hz, got {rate_hz!r}") from None
    # only a finite positive frequency defines a repeating event.
    if not (math.isfinite(frequency_hz) and frequency_hz > 0.0):
        # zero and negative rates cannot give a forward period.
        raise TimingError(f"{key} = {rate_hz!r} Hz: must be a positive finite rate")
    # one cycle lasts the reciprocal of the rate and must span at least one whole tick.
    return validation_duration_ticks(1.0 / frequency_hz, dt_s, f"{key} (period 1/{frequency_hz!r} Hz)", allow_zero=False)


# Seconds of `ticks` (int or int array) - ticks * dt_s, as float64.
# a derived quantity only.
def helper_elapsed_seconds(
    ticks: ArrayLike,  # ticks = k (ticks) - tick count or array of tick counts - type integer scalar or integer array with the shape of the input
    dt_s: float,  # dt_s = dt (s) - duration of one plant tick - type float scalar
) -> (
    float | NDArray[np.float64]  # return = t (s) - elapsed time at each supplied tick - type float scalar or float64 ndarray with the input shape
):
    # multiply by the tick duration elementwise, preserving a scalar result for one tick.
    return np.asarray(ticks, dtype=np.float64) * _validation_tick_duration(dt_s) if np.ndim(ticks) else float(ticks) * _validation_tick_duration(dt_s)


# convert multiple timing entries and report all invalid keys in one TimingError.
# entries supplies (key, value, kind) tuples or a key-to-(value, kind) mapping.
# 's' permits zero duration.
# 's+' requires at least one tick.
# 'hz' converts a rate.
# return a key-to-tick-count mapping.
def validation_timing_table(
    entries: Iterable[tuple[str, float, str]] | Mapping[str, tuple[float, str]],  # entries = entries (mixed units) - keys paired with a rate in Hz or a duration in seconds and its kind - type iterable of triples or mapping
    dt_s: float,  # dt_s = dt (s) - duration of one plant tick - type float scalar
) -> (
    dict[str, int]  # return = table (ticks) - validated tick count for each setting - type dict[str, int]
):
    # both accepted input forms supply the same pairs of keys and timing settings.
    items = entries.items() if isinstance(entries, Mapping) else ((k, (v, kind)) for k, v, kind in entries)
    out: dict[str, int] = {}
    errors: list[str] = []
    # check each setting so one invalid period cannot hide another.
    for key, (value, kind) in items:
        # collect an error against its own field while the other fields are still checked.
        try:
            # a frequency specifies the reciprocal of a period.
            if kind == "hz":
                out[key] = validation_rate_period_ticks(value, dt_s, key)
            # a duration is already in seconds, and s+ forbids zero length.
            elif kind in ("s", "s+"):
                out[key] = validation_duration_ticks(value, dt_s, key, allow_zero=(kind == "s"))
            else:
                # an unknown unit or kind leaves the conversion undefined.
                raise TimingError(f"{key}: unknown kind {kind!r} (use 's', 's+' or 'hz')")
        except TimingError as e:
            # save this field’s error and continue through the other settings.
            errors.append(str(e))
    # any invalid field prevents the table from serving as a complete schedule.
    if errors:
        # report all rejected fields together so the schedule can be corrected in one edit.
        raise TimingError("timing check failed:\n  " + "\n  ".join(errors))
    return out


# dt_s (s) as a float, or TimingError if it is not a positive finite number.
def _validation_tick_duration(
    dt_s: float,  # dt_s = dt (s) - duration of one plant tick - type float scalar
) -> (
    float  # return = dt (s) - validated positive tick duration - type float scalar
):
    dt = float(dt_s)
    # the common time base must advance by a finite positive duration.
    if not (math.isfinite(dt) and dt > 0.0):
        # a zero, negative or infinite tick cannot define the simulation grid.
        raise TimingError(f"sim.dt_plant_s must be a positive finite number of seconds, got {dt_s!r}")
    return dt


# edges (numba)
# the tick, period, phase and latency arguments of these functions are tick counts (int).
# helper_schedule_edge_delay also takes an RNG stream key (uint64) and an edge index.

# True if `tick` is a controller (or ADC) edge - (tick - phase) % period == 0 and tick >= phase.
@nb.njit(cache=True)
def helper_is_schedule_edge(
    tick: int,  # tick = k (ticks) - tick at which to inspect the schedule - type int scalar
    period: int,  # period = P (ticks) - number of ticks between consecutive edges - type int scalar
    phase: int,  # phase = k_0 (ticks) - tick of the first edge - type int scalar
) -> (
    bool  # return = at_edge (1) - whether this tick is a scheduled event - type bool scalar
):
    # edges start at the phase offset and recur after each complete period.
    return tick >= phase and (tick - phase) % period == 0


# smallest edge tick >= `tick`.
@nb.njit(cache=True)
def helper_next_schedule_edge(
    tick: int,  # tick = k (ticks) - tick at which to inspect the schedule - type int scalar
    period: int,  # period = P (ticks) - number of ticks between consecutive edges - type int scalar
    phase: int,  # phase = k_0 (ticks) - tick of the first edge - type int scalar
) -> (
    int  # return = k_next (ticks) - first scheduled event at or after the requested tick - type int scalar
):
    # before the schedule starts, its phase is the earliest available event.
    if tick <= phase:
        # the first scheduled edge already satisfies the requested lower bound.
        return phase
    # the remainder measures how far the current tick lies past the preceding edge.
    remainder = (tick - phase) % period
    # keep an exact edge, otherwise add the unused part of this period.
    return tick if remainder == 0 else tick + (period - remainder)


# index j of the edge tick = phase + j * period (the floor for ticks between edges - -1 before the first).
@nb.njit(cache=True)
def helper_schedule_edge_index(
    tick: int,  # tick = k (ticks) - tick at which to inspect the schedule - type int scalar
    period: int,  # period = P (ticks) - number of ticks between consecutive edges - type int scalar
    phase: int,  # phase = k_0 (ticks) - tick of the first edge - type int scalar
) -> (
    int  # return = j (1) - most recent edge index or minus one before the first edge - type int scalar
):
    # no event has occurred before the phase offset.
    if tick < phase:
        # minus one distinguishes a missing event from the first event at index zero.
        return -1
    # integer division counts full periods since the first edge.
    return (tick - phase) // period


# return the first controller edge that can observe a command from edge_tick.
# the command acts at k_act=edge_tick+ctrl_latency+dac_latency.
# the first affected ADC sample is the first grid tick s>=k_act+1.
# it releases at s+adc_latency.
# the first controller edge at or after that release can observe it.
# assume a settle filter responding within one tick and no slew limit.
# plant timing tests handle additional analog delays separately.
@nb.njit(cache=True)
def helper_first_observable_response_tick(
    edge_tick: int,  # edge_tick = k_cmd (ticks) - controller edge at which the command was issued - type int scalar
    ctrl_latency_ticks: int,  # ctrl_latency_ticks = d_ctrl (ticks) - delay before latching the command - type int scalar
    dac_latency_ticks: int,  # dac_latency_ticks = d_dac (ticks) - delay from latch to the start of the analog response - type int scalar
    adc_period_ticks: int,  # adc_period_ticks = P_adc (ticks) - interval between sample completions - type int scalar
    adc_phase_ticks: int,  # adc_phase_ticks = k_adc0 (ticks) - first sample edge - type int scalar
    adc_latency_ticks: int,  # adc_latency_ticks = d_adc (ticks) - conversion delay between acquisition and release - type int scalar
    ctrl_period_ticks: int,  # ctrl_period_ticks = P_ctrl (ticks) - interval between controller steps - type int scalar
    ctrl_phase_ticks: int,  # ctrl_phase_ticks = k_ctrl0 (ticks) - first controller edge - type int scalar
) -> (
    int  # return = k_obs (ticks) - first controller edge that can see a response - type int scalar
):
    # dac -> actuation, sample -> adc, controller reads
    # the digital pipeline and converter delays occur in sequence before the command acts.
    actuation_tick = edge_tick + ctrl_latency_ticks + dac_latency_ticks
    # a sample ending at the actuation tick covers an earlier interval, so start one tick later.
    sample_tick = helper_next_schedule_edge(actuation_tick + 1, adc_period_ticks, adc_phase_ticks)
    # the controller can read the sample only on an edge after its conversion finishes.
    return helper_next_schedule_edge(sample_tick + adc_latency_ticks, ctrl_period_ticks, ctrl_phase_ticks)


# return a repeatable whole-tick edge delay in [0, max_jitter_ticks].
# use floor(u*(J+1)), with u=rng.helper_uniform_draw(key, ring=0, tick=edge_idx, slot=0).
# key comes from the world's SCHEDULE stream.
# edge_idx must be non-negative.
# the nominal edge phase+j*period moves to that tick plus the delay.
# sensor release, controller step, and command issue move together.
# obs.tick is the actual tick.
# ControllerSpec requires J<period so edges stay ordered.
# jitter only delays an edge.
@nb.njit(cache=True)
def helper_schedule_edge_delay(
    key: np.uint64,  # key = key (1) - random stream assigned to this world’s schedule - type uint64 scalar
    edge_idx: int,  # edge_idx = j (1) - index of this nominal edge in its random stream - type int scalar
    max_jitter_ticks: int,  # max_jitter_ticks = J (ticks) - largest allowed edge delay - type int scalar
) -> (
    np.int64  # return = d (ticks) - repeatable delay for this event - type int64 scalar
):
    # a zero jitter allowance leaves every nominal edge in place.
    if max_jitter_ticks <= 0:
        # the schedule is deterministic when no delay is available.
        return np.int64(0)
    # using the edge index fixes the draw independently of how worlds are scheduled.
    u = rng.helper_uniform_draw(key, 0, edge_idx, 0)
    # partition the unit interval into J+1 equal-probability integer delays.
    return np.int64(u * (max_jitter_ticks + 1))


# latency FIFOs (numba)

# return the worst-case number of entries in flight with push before pop.
# push every push_period_ticks.
# drain all ready entries every pop_period_ticks, default one tick.
# an entry pushed at t0 can wait until t0+latency+pop_period-1.
# just before a pop at t, queued push times lie in [t-latency-pop_period+1, t].
# capacity is (latency+pop_period-1)//push_period+1, or latency//push_period+1 for per-tick pops.
# this bound is tight over grid phases.
# one fewer slot can overflow.
# sensors released only at controller edges must use that controller period as pop_period_ticks.
def helper_delay_queue_capacity(
    latency_ticks: int,  # latency_ticks = d (ticks) - time from an entry arriving until it is ready - type int scalar
    push_period_ticks: int,  # push_period_ticks = P_in (ticks) - spacing between entries - type int scalar
    pop_period_ticks: int = 1,  # pop_period_ticks = P_out (ticks) - spacing between checks for ready entries - type int scalar
) -> (
    int  # return = C (entries) - maximum queue occupancy over all phase alignments - type int scalar
):
    latency, push_period, pop_period = int(latency_ticks), int(push_period_ticks), int(pop_period_ticks)
    # a negative delay or a nonpositive event spacing cannot define the queue occupancy.
    if latency < 0 or push_period < 1 or pop_period < 1:
        # invalid intervals would make the capacity estimate unusable.
        raise TimingError(f"helper_delay_queue_capacity: latency {latency} must be >= 0, push period {push_period} and pop period {pop_period} "
                          f">= 1 tick")
    # count the arrivals in the longest undrained interval, including the push at its end.
    return (latency + pop_period - 1) // push_period + 1


# allocate width independent queues, each holding capacity entries.
# return (vals, release_ticks, meta).
# vals has shape (width, capacity) and the supplied dtype.
# release_ticks has the same shape in int64.
# meta has shape (width, 2) in int64 and stores head/count.
# entries leave in push order when their release tick is no later than now.
# constant latency preserves release order.
# the kernels can run inside numba.
# axes - Q = independent queues, C = slots per queue, M = delivery buffer slots.
def assembly_delay_queues(
    width: int,  # width = Q (1) - number of independent queues - type int scalar
    capacity: int,  # capacity = C (entries) - slots available in each queue - type int scalar
    dtype: DTypeLike = np.int64,  # dtype = dtype (1) - storage type for each queued value - type numpy-compatible dtype
) -> tuple[
    np.ndarray,  # return[0] = v (channel units) - value storage - type ndarray, shape (Q,C)
    NDArray[np.int64],  # return[1] = k_ready (ticks) - release time for each slot - type int64 ndarray, shape (Q,C)
    NDArray[np.int64],  # return[2] = m (1) - front slot and occupied length - type int64 ndarray, shape (Q,2)
]:
    # each queue needs a front slot and at least one queue must exist.
    if width < 1 or capacity < 1:
        # a zero-sized ring buffer has no legal read or write index.
        raise ValueError(f"assembly_delay_queues: width {width} and capacity {capacity} must be >= 1")
    # allocate matching value and release-time slots and mark every queue empty.
    return (
        np.zeros((width, capacity), dtype=dtype),
        np.zeros((width, capacity), dtype=np.int64),
        np.zeros((width, 2), dtype=np.int64),
    )


# Append (value, release_tick) to queue i.
# returns False (and drops the entry) if the queue is full.
# axes - Q = independent queues, C = slots per queue, M = delivery buffer slots.
@nb.njit(cache=True)
def io_enqueue_delayed_value(
    vals: np.ndarray,  # vals = v (channel units) - queued values in insertion order modulo the buffer width - type ndarray, shape (Q,C)
    release_ticks: NDArray[np.int64],  # release_ticks = k_ready (ticks) - scheduled release time for each occupied slot - type int64 ndarray, shape (Q,C)
    meta: NDArray[np.int64],  # meta = m (1) - front slot and occupied length for each queue - type int64 ndarray, shape (Q,2)
    i: int,  # i = i (1) - index of the selected queue - type int scalar
    value: np.generic | int | float,  # value = v_new (channel units) - value to append - type numeric scalar of the queue dtype
    release_tick: int,  # release_tick = k_ready (ticks) - tick at which the new value may be read - type int scalar
) -> (
    bool  # return = stored (1) - whether space was available for the entry - type bool scalar
):
    capacity = vals.shape[1]
    count = meta[i, 1]
    # all slots are occupied when the count reaches the buffer width.
    if count >= capacity:
        # preserve queued entries and report that the new value did not fit.
        return False
    # the tail follows the occupied slots and wraps at the buffer boundary.
    tail = (meta[i, 0] + count) % capacity
    vals[i, tail] = value
    release_ticks[i, tail] = release_tick
    # publish the increased occupancy after storing the value and release tick.
    meta[i, 1] = count + 1
    return True


# Number of entries in queue i.
# axes - Q = independent queues, C = slots per queue, M = delivery buffer slots.
@nb.njit(cache=True)
def helper_delay_queue_count(
    meta: NDArray[np.int64],  # meta = m (1) - front slot and occupied length for each queue - type int64 ndarray, shape (Q,2)
    i: int,  # i = i (1) - index of the selected queue - type int scalar
) -> (
    int  # return = n (entries) - number of queued values - type int scalar
):
    # the second metadata column holds the number of occupied slots.
    return meta[i, 1]


# (has_entry, value, release_tick) of the oldest entry of queue i, without removing it.
# axes - Q = independent queues, C = slots per queue, M = delivery buffer slots.
@nb.njit(cache=True)
def helper_oldest_queued_value(
    vals: np.ndarray,  # vals = v (channel units) - queued values in insertion order modulo the buffer width - type ndarray, shape (Q,C)
    release_ticks: NDArray[np.int64],  # release_ticks = k_ready (ticks) - scheduled release time for each occupied slot - type int64 ndarray, shape (Q,C)
    meta: NDArray[np.int64],  # meta = m (1) - front slot and occupied length for each queue - type int64 ndarray, shape (Q,2)
    i: int,  # i = i (1) - index of the selected queue - type int scalar
) -> tuple[
    bool,  # return[0] = ok (1) - whether the queue contains an entry - type bool scalar
    np.generic,  # return[1] = v_front (channel units) - front value, valid only when ok is true - type scalar of the value-array dtype
    np.int64,  # return[2] = k_front (ticks) - scheduled release time, valid only when ok is true - type int64 scalar
]:
    head = meta[i, 0]
    # the presence flag tells the caller whether the front slot holds a live entry.
    return (
        meta[i, 1] > 0,
        vals[i, head],
        release_ticks[i, head],
    )


# remove queue i's oldest entry if its release tick is no later than now.
# return (popped, value, release_tick).
# value and release_tick are meaningful only when popped=True.
# axes - Q = independent queues, C = slots per queue, M = delivery buffer slots.
@nb.njit(cache=True)
def io_release_ready_value(
    vals: np.ndarray,  # vals = v (channel units) - queued values in insertion order modulo the buffer width - type ndarray, shape (Q,C)
    release_ticks: NDArray[np.int64],  # release_ticks = k_ready (ticks) - scheduled release time for each occupied slot - type int64 ndarray, shape (Q,C)
    meta: NDArray[np.int64],  # meta = m (1) - front slot and occupied length for each queue - type int64 ndarray, shape (Q,2)
    i: int,  # i = i (1) - index of the selected queue - type int scalar
    now: int,  # now = k_now (ticks) - latest release time eligible for delivery - type int scalar
) -> tuple[
    bool,  # return[0] = ok (1) - whether an entry was ready and was removed - type bool scalar
    np.generic,  # return[1] = v_front (channel units) - front value, valid only when ok is true - type scalar of the value-array dtype
    np.int64,  # return[2] = k_front (ticks) - scheduled release time, valid only when ok is true - type int64 scalar
]:
    head = meta[i, 0]
    # an empty queue or a future release cannot deliver its front value.
    if meta[i, 1] == 0 or release_ticks[i, head] > now:
        # leave the queue untouched and mark the returned slot data invalid.
        return (
            False,
            vals[i, head],
            release_ticks[i, head],
        )
    value = vals[i, head]
    release_tick = release_ticks[i, head]
    # advance the front modulo the queue width after removing its oldest value.
    meta[i, 0] = (head + 1) % vals.shape[1]
    # removing the front entry frees exactly one slot.
    meta[i, 1] -= 1
    return (
        True,
        value,
        release_tick,
    )


# copy ready entries from queue i into output buffers in order.
# return the count.
# stop when the output value buffer is full.
# remaining entries stay queued.
# axes - Q = independent queues, C = slots per queue, M = delivery buffer slots.
@nb.njit(cache=True)
def io_release_ready_values(
    vals: np.ndarray,  # vals = v (channel units) - queued values in insertion order modulo the buffer width - type ndarray, shape (Q,C)
    release_ticks: NDArray[np.int64],  # release_ticks = k_ready (ticks) - scheduled release time for each occupied slot - type int64 ndarray, shape (Q,C)
    meta: NDArray[np.int64],  # meta = m (1) - front slot and occupied length for each queue - type int64 ndarray, shape (Q,2)
    i: int,  # i = i (1) - index of the selected queue - type int scalar
    now: int,  # now = k_now (ticks) - latest release time eligible for delivery - type int scalar
    out_vals: np.ndarray,  # out_vals = v_out (channel units) - storage for the released values - type ndarray, shape (M,)
    out_release_ticks: NDArray[np.int64],  # out_release_ticks = k_out (ticks) - release times paired with the delivered values - type int64 ndarray, shape (M,)
) -> (
    int  # return = n (entries) - number of output slots filled - type int scalar
):
    count = 0
    # stop before the next value would overrun the caller’s output buffer.
    while count < out_vals.shape[0]:
        popped, value, release_tick = io_release_ready_value(vals, release_ticks, meta, i, now)
        # ordered release times mean later entries must also wait.
        if not popped:
            # return to the caller with the ready prefix already written.
            break
        out_vals[count] = value
        out_release_ticks[count] = release_tick
        # the count identifies the next unused output slot.
        count += 1
    return count


# Empty every queue (head = count = 0).
# axes - Q = independent queues, C = slots per queue, M = delivery buffer slots.
@nb.njit(cache=True)
def io_clear_delay_queues(
    meta: NDArray[np.int64],  # meta = m (1) - front slot and occupied length for each queue - type int64 ndarray, shape (Q,2)
) -> (
    None  # return = None - reset the front and occupied count for every queue - type None
):
    # reset each queue independently so stale values are outside the occupied region.
    for i in range(meta.shape[0]):
        meta[i, 0] = 0
        meta[i, 1] = 0
