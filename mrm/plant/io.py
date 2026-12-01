# connect controller channels to plant sensors, command queues, and registers.
# ChannelMaps maps named channels to the compiled controller's flat observation and action arrays.
# ActuatorBank queues controller commands.
# SensorBank releases measurements and their new-sample flags.
# the compiled engine uses the same row helpers on its own arrays.
# a command calculated at edge k latches at k + Controller.latency_ticks.
# this module owns that digital pipeline.
# mrm.plant.electrical owns subsequent DAC delay, slew, and settling.
# sensing and datapath own measurement windows and release latency.
# each delay is applied once.
# clip commands to their channel range before casting.
# otherwise a negative code could wrap to a large unsigned value.
# heater and bias commands go to their DACs.
# assignment, threshold, gain-selection, and laser-tuning registers hold the most recently latched value.
# latest channels hold their last value.
# new flags identify deliveries at the current edge.
# interval counts report events since the preceding release.
# pack_obs_row defines the flags for each channel.
# B denotes worlds and N rings per world.
# compiled helpers take arrays and scalars and also run without numba.
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from numpy.typing import ArrayLike, NDArray

from mrm.control.api import ControllerSpec
from mrm.plant.datapath import DatapathBank
from mrm.plant.sensing import MonitorBank, ReadbackBank, TempSensorBank

import numpy as np
from numba import njit

from mrm.core.channels import OBS_ACTIVE_RING, OBS_TICK
from mrm.core.timing import fifo_capacity

__all__ = [
    "SRC_NAMES", "DST_NAMES", "ChannelMaps", "pack_obs_row", "clip_act_row", "pipe_push_row", "pipe_pop_row",
    "apply_act_row", "pipe_capacity", "ActuatorBank", "SensorBank",
    "OM_SRC", "OM_VAL_OFFSET", "OM_VAL_SIZE", "OM_NEW_OFFSET", "OM_NEW_SIZE", "OM_AUX",
    "AM_DST", "AM_OFFSET", "AM_SIZE", "AM_MIN", "AM_MAX", "AM_PER_RING",
]

# sensor sources (obs_map column 0)
SRC_MON_SAMPLES = 0     # tx.monitor.samples - the released monitor codes (N, M)
SRC_MON_TICKS = 1       # tx.monitor.sample_ticks - their sample ticks (N, M)
SRC_MON_COUNT = 2       # tx.monitor.count - samples released per ring
SRC_MON_LATEST = 3      # tx.monitor.latest - the newest code (held)
SRC_MON_VALID = 4       # monitor_valid
SRC_ADC_OVER = 5        # adc_overrange
SRC_TEMP = 6            # temp.<name> - aux = sensor index
SRC_RB_V = 7            # heater.readback_v (codes)
SRC_RB_I = 8            # heater.readback_i (codes)
SRC_ONES = 9            # tx.ones_count
SRC_BITS = 10           # tx.bits
SRC_BITSTAT = 11        # datapath.bitstat_above
SRC_ERR = 12            # rx.error_count
SRC_ERR_VALID = 13      # rx.error_count_valid
SRC_HEATER_APPLIED = 14  # tx.heater.applied - the latched heater register
SRC_BIAS_APPLIED = 15   # tx.bias.applied - the latched bias register
SRC_NAMES = {"tx.monitor.samples": SRC_MON_SAMPLES, "tx.monitor.sample_ticks": SRC_MON_TICKS,
             "tx.monitor.count": SRC_MON_COUNT, "tx.monitor.latest": SRC_MON_LATEST, "monitor_valid": SRC_MON_VALID,
             "adc_overrange": SRC_ADC_OVER, "heater.readback_v": SRC_RB_V, "heater.readback_i": SRC_RB_I,
             "tx.ones_count": SRC_ONES, "tx.bits": SRC_BITS, "datapath.bitstat_above": SRC_BITSTAT,
             "rx.error_count": SRC_ERR, "rx.error_count_valid": SRC_ERR_VALID,
             "tx.heater.applied": SRC_HEATER_APPLIED, "tx.bias.applied": SRC_BIAS_APPLIED}
# actuator destinations (act_map column 0)
DST_HEATER = 0          # tx.heater - heater DAC command (valid flag set)
DST_BIAS = 1            # tx.bias - bias DAC command (valid flag set)
DST_ASSIGN = 2          # tx.assignment - which line each ring locks to (register)
DST_BS_THR = 3          # datapath.bitstat_threshold - bit-statistics threshold code (register)
DST_PGA = 4             # monitor.pga_select - PGA gain index (register)
DST_TUNE = 5            # laser.tune - laser tune codes per line (register)
DST_NAMES = {"tx.heater": DST_HEATER, "tx.bias": DST_BIAS, "tx.assignment": DST_ASSIGN,
             "datapath.bitstat_threshold": DST_BS_THR, "monitor.pga_select": DST_PGA, "laser.tune": DST_TUNE}

# columns of the ABI maps
# obs_map (F, 6) int64, one row per sensor channel
OM_SRC = 0              # source SRC_*
OM_VAL_OFFSET = 1       # offset of the values in obs_i64
OM_VAL_SIZE = 2         # number of values
OM_NEW_OFFSET = 3       # offset of the new-sample flags in obs_i64
OM_NEW_SIZE = 4         # number of new-sample flags
OM_AUX = 5              # source-specific index (SRC_TEMP - the sensor)
# act_map (A, 6) int64, one row per actuator channel
AM_DST = 0              # destination DST_*
AM_OFFSET = 1           # offset of the values in act_i64
AM_SIZE = 2             # number of values
AM_MIN = 3              # channel minimum (clip)
AM_MAX = 4              # channel maximum (clip)
AM_PER_RING = 5         # 1 for a (B, N) channel (round_robin applies only the active ring's element)


# hold the fixed channel-to-array mapping for one ControllerSpec.
# obs_map has one row per readable sensor and OM_* columns.
# its offsets locate values and new flags in obs_i64.
# act_map has one row per bound actuator and AM_* columns.
# act_init stores initial codes.
# a per-ring actuator updates only the active ring under round-robin scheduling.
# all mapping arrays use int64.
# offsets and sizes count array entries, not bytes.
@dataclass(frozen=True)
class ChannelMaps:
    obs_map: np.ndarray     # (F, 6) int64, columns OM_*
    act_map: np.ndarray     # (A, 6) int64, columns AM_*
    obs_size: int           # length of obs_i64
    act_size: int           # length of act_i64
    act_init: np.ndarray    # (act_size,) int64 channel init values
    m: int                  # monitor samples per step (spec.samples_per_step)

    # build flat channel maps and initial actuator codes from spec.
    # reject channels without a plant source or destination.
    # preserve the order and offsets in spec.layout.
    @classmethod
    def packing_channel_maps(
        cls: type[ChannelMaps],  # cls = maps_type (1) - class used to construct the channel maps - type type[ChannelMaps]
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> (
        ChannelMaps  # return = M (mixed units) - compiled sensor and actuator maps with reset codes - type ChannelMaps
    ):
        layout = spec.layout
        temperature_channel_indices = {ts.channel: i for i, ts in enumerate(spec.temp_sensors)}
        sensor_rows = []
        # pair each value field with its delivery flag using the controller’s observation layout.
        for f in layout.obs:
            new_field = layout.new_field(f.name)
            if f.name in SRC_NAMES:
                # built-in sensors use the same source selector for every ring.
                source, aux = SRC_NAMES[f.name], 0
            elif f.name in temperature_channel_indices:
                # temperature channel names select a site through the auxiliary column.
                source, aux = SRC_TEMP, temperature_channel_indices[f.name]
            else:
                # an unknown source has no sensor value to write at the advertised offset.
                raise ValueError(f"sensor channel {f.name!r} has no plant source in mrm.plant.io (optional channels "
                                 "such as the reference tap need an io entry first)")
            sensor_rows.append((source, f.offset, f.size, new_field.offset, new_field.size, aux))
        actuator_rows = []
        initial_codes = np.zeros(layout.act_size, np.int64)
        # actuator rows use the controller’s field order so flattened codes keep their channel identity.
        for f in layout.act:
            channel = spec.channels[f.name]
            # reject an unmapped channel before it can fall through to the laser-tuning register.
            if f.name not in DST_NAMES:
                raise ValueError(f"actuator channel {f.name!r} has no plant destination in mrm.plant.io")
            actuator_rows.append((DST_NAMES[f.name], f.offset, f.size, int(channel.min), int(channel.max),
                          int(tuple(channel.shape[:2]) == ("B", "N") and len(channel.shape) == 2)))
            # every element of a channel starts at its declared reset code.
            initial_codes[f.offset:f.offset + f.size] = int(channel.init)
        return cls(obs_map=np.array(sensor_rows, np.int64).reshape(-1, 6), act_map=np.array(actuator_rows,
            np.int64).reshape(-1, 6),
                   obs_size=int(layout.obs_size), act_size=int(layout.act_size), act_init=initial_codes,
                   m=int(spec.samples_per_step))

    from_spec = packing_channel_maps


# return the command slots needed for one push per controller edge and a pop every plant tick.
def helper_command_queue_capacity(
    latency_ticks: int,  # latency_ticks = d (ticks) - controller computation delay before latching a command - type int scalar
    period_ticks: int,  # period_ticks = T_edge (ticks) - interval between controller edges - type int scalar
) -> (
    int  # return = D (slots) - required circular queue depth - type int scalar
):
    # a command can arrive at each edge while earlier commands are waiting to latch.
    return fifo_capacity(int(latency_ticks), max(int(period_ticks), 1), 1)

pipe_capacity = helper_command_queue_capacity


# write one world's obs_i64 (AbiLayout of mrm.core.channels) from the released sensor values.
# new-sample flags follow mrm.plant.sensing and mrm.plant.datapath.
# samples, sample_ticks, and latest are new when a sample arrives.
# count, monitor_valid, adc_overrange, ones, bits, and error_count_valid are always new.
# applied registers are always new.
# temperature and readback channels are new on delivery.
# bitstat_above is new when its window runs, and rx.error_count is new on count delivery.
# Bools are 0/1.
# axes - C = configured channels, J = monitor sample slots per ring, N = physical rings, O = temperature sensor sites, Y = flat observation slots.
@njit(cache=True)
def packing_released_observation(
    obs: NDArray[np.int64],  # obs = y (channel units) - output values and freshness flags in controller layout order - type int64 ndarray, shape (Y,)
    obs_map: NDArray[np.int64],  # obs_map = M_y (1) - source, value offset and size, flag offset and size, auxiliary index - type int64 ndarray, shape (C,6)
    tick: int,  # tick = k (ticks) - plant tick at which this operation takes effect - type int scalar
    active_ring: int,  # active_ring = k_active (1) - ring index exposed to the controller - type int scalar
    mon_samples: NDArray[np.int64],  # mon_samples = c_mon (codes) - monitor codes released during this interval - type int64 ndarray, shape (N,J)
    mon_ticks: NDArray[np.int64],  # mon_ticks = k_mon (ticks) - sample times paired with the released monitor codes - type int64 ndarray, shape (N,J)
    mon_count: NDArray[np.int64],  # mon_count = n_mon (samples) - number of released samples per ring - type int64 ndarray, shape (N,)
    mon_latest: NDArray[np.int64],  # mon_latest = c_mon (codes) - most recent monitor reading per ring - type int64 ndarray, shape (N,)
    mon_valid: NDArray[np.bool_],  # mon_valid = valid (1) - whether each ring has a usable monitor value - type bool ndarray, shape (N,)
    mon_over: NDArray[np.bool_],  # mon_over = over (1) - monitor overrange flags - type bool ndarray, shape (N,)
    mon_new: NDArray[np.bool_],  # mon_new = new_mon (1) - whether each ring delivered a new code - type bool ndarray, shape (N,)
    temp_latest: NDArray[np.int64],  # temp_latest = c_T (codes) - latest sensor code per temperature site - type int64 ndarray, shape (O,)
    temp_new: NDArray[np.bool_],  # temp_new = new_T (1) - whether each temperature site delivered a conversion - type bool ndarray, shape (O,)
    rb_v: NDArray[np.int64],  # rb_v = c_V (codes) - digitized heater voltage readback - type int64 ndarray, shape (N,)
    rb_i: NDArray[np.int64],  # rb_i = c_I (codes) - digitized heater current readback - type int64 ndarray, shape (N,)
    rb_new: NDArray[np.bool_],  # rb_new = new_rb (1) - whether a new readback pair arrived - type bool ndarray, shape (N,)
    ones: NDArray[np.int64],  # ones = n_1 (bits) - ones transmitted since the preceding release - type int64 ndarray, shape (N,)
    bits: NDArray[np.int64],  # bits = n_bit (bits) - total bits transmitted since the preceding release - type int64 ndarray, shape (N,)
    bs_above: NDArray[np.int64],  # bs_above = n_above (samples) - monitor samples over the programmed threshold - type int64 ndarray, shape (N,)
    bs_new: bool,  # bs_new = new_bs (1) - whether a fresh counting window completed - type bool scalar
    err_latest: NDArray[np.int64],  # err_latest = n_err (errors) - decoded errors delivered for the last measurement window - type int64 ndarray, shape (N,)
    err_valid: NDArray[np.bool_],  # err_valid = valid_err (1) - whether the error counter delivered a measurement - type bool ndarray, shape (N,)
    heater_reg: NDArray[np.int64],  # heater_reg = c_H (codes) - applied heater DAC register - type int64 ndarray, shape (N,)
    bias_reg: NDArray[np.int64],  # bias_reg = c_bias (codes) - applied bias DAC register - type int64 ndarray, shape (N,)
) -> (
    None  # return = None - write delivered values and flags to the observation buffer - type None
):
    obs[OBS_TICK] = tick
    obs[OBS_ACTIVE_RING] = active_ring
    n_rings = mon_count.shape[0]
    samples_per_ring = mon_samples.shape[1]
    # each map row describes one named channel and the slice occupied by its values and flags.
    for i in range(obs_map.shape[0]):
        source = obs_map[i, OM_SRC]
        value_offset = obs_map[i, OM_VAL_OFFSET]
        value_size = obs_map[i, OM_VAL_SIZE]
        new_offset = obs_map[i, OM_NEW_OFFSET]
        new_size = obs_map[i, OM_NEW_SIZE]
        aux = obs_map[i, OM_AUX]
        # event records carry several samples per ring in separate value and timestamp channels.
        if source == SRC_MON_SAMPLES or source == SRC_MON_TICKS:
            # all samples released by one ring share a single freshness flag.
            for n in range(n_rings):
                for j in range(samples_per_ring):
                    # flatten ring first and sample second to match the controller’s declared layout.
                    obs[value_offset + n * samples_per_ring + j] = mon_samples[n,
                        j] if source == SRC_MON_SAMPLES else mon_ticks[n, j]
                # mark the row fresh only when this release supplied a monitor sample.
                obs[new_offset + n] = 1 if mon_new[n] else 0
        elif source == SRC_TEMP:
            # a temperature channel addresses one site through its auxiliary table index.
            obs[value_offset] = temp_latest[aux]
            # a held temperature reading remains usable between conversions.
            obs[new_offset] = 1 if temp_new[aux] else 0
        else:                                   # one value and one delivery flag per element
            for n in range(value_size):
                # interval counters describe the release itself and are always current.
                if source == SRC_MON_COUNT:
                    value, is_new = mon_count[n], 1
                elif source == SRC_MON_LATEST:
                    # the latest code stays in the register even on edges without a new conversion.
                    value, is_new = mon_latest[n], 1 if mon_new[n] else 0
                elif source == SRC_MON_VALID:
                    # validity is a status bit that can be inspected at every edge.
                    value, is_new = 1 if mon_valid[n] else 0, 1
                elif source == SRC_ADC_OVER:
                    # overrange is a current status bit independent of sample delivery.
                    value, is_new = 1 if mon_over[n] else 0, 1
                elif source == SRC_RB_V:
                    # voltage readback carries a new flag only when its conversion arrives.
                    value, is_new = rb_v[n], 1 if rb_new[n] else 0
                elif source == SRC_RB_I:
                    # the paired current measurement shares the voltage readback delivery time.
                    value, is_new = rb_i[n], 1 if rb_new[n] else 0
                elif source == SRC_ONES:
                    # transmitted ones count events since the preceding release.
                    value, is_new = ones[n], 1
                elif source == SRC_BITS:
                    # the total transmitted bit count covers the same release interval.
                    value, is_new = bits[n], 1
                elif source == SRC_BITSTAT:
                    # the threshold count changes only when a bit-statistics window completes.
                    value, is_new = bs_above[n], 1 if bs_new else 0
                elif source == SRC_ERR:
                    # the error counter becomes current when its delayed counting window arrives.
                    value, is_new = err_latest[n], 1 if err_valid[n] else 0
                elif source == SRC_ERR_VALID:
                    # error validity is itself an observable status on every edge.
                    value, is_new = 1 if err_valid[n] else 0, 1
                elif source == SRC_HEATER_APPLIED:
                    # the applied heater register is readable between analog measurements.
                    value, is_new = heater_reg[n], 1
                else:
                    # the remaining mapped channel reads the held bias register on every edge.
                    value, is_new = bias_reg[n], 1
                # layout offsets keep channels with different widths in distinct slices.
                obs[value_offset + n] = value
                if n < new_size:
                    # some channels share one delivery flag across multiple values.
                    obs[new_offset + n] = is_new

pack_obs_row = packing_released_observation


# clip one world's flat action array to each channel's allowed range in place.
# clip before any dtype cast.
# increment sat for each clipped element and return the total count.
# the plant reports these counters as saturation_counts.
# axes - A = flat action slots, C = configured channels.
@njit(cache=True)
def validation_clip_actuator_codes(
    act: NDArray[np.int64],  # act = u (codes) - complete flattened actuator command vector - type int64 ndarray, shape (A,)
    act_map: NDArray[np.int64],  # act_map = M_u (1) - destination, offset, width, lower and upper code limits, per-ring flag - type int64 ndarray, shape (C,6)
    sat: NDArray[np.int64],  # sat = n_sat (events) - per-actuator saturation counters incremented in place - type int64 ndarray, shape (A,)
) -> (
    int  # return = n_sat (events) - number of actuator elements clipped this call - type int scalar
):
    clipped_count = 0
    # each actuator channel supplies its own legal code range.
    for i in range(act_map.shape[0]):
        offset = act_map[i, AM_OFFSET]
        code_min = act_map[i, AM_MIN]
        code_max = act_map[i, AM_MAX]
        # saturate each element separately so per-actuator counters identify the clipped command.
        for j in range(act_map[i, AM_SIZE]):
            # the field offset selects this actuator’s slot in the flat action vector.
            command_code = act[offset + j]
            if command_code < code_min:
                # preserve the lowest legal code before any conversion to an unsigned register.
                act[offset + j] = code_min
                sat[offset + j] += 1
                clipped_count += 1
            elif command_code > code_max:
                # cap the upper rail and count this over-range request once.
                act[offset + j] = code_max
                sat[offset + j] += 1
                clipped_count += 1
    return clipped_count

clip_act_row = validation_clip_actuator_codes


# queue a complete action vector for its latch_tick.
# vals has shape (D, act_size), ticks (D,), and meta (2,) holds [head, count].
# return false when full.
# controller computation latency determines latch_tick.
# the hardware delays are applied after this queue.
# axes - A = flat action slots, D = queue depth.
@njit(cache=True)
def io_enqueue_command_vector(
    vals: NDArray[np.int64],  # vals = u_fifo (codes) - queued command vectors indexed by circular slot - type int64 ndarray, shape (D,A)
    ticks: NDArray[np.int64],  # ticks = k_due (ticks) - time at which each queued vector can latch - type int64 ndarray, shape (D,)
    meta: NDArray[np.int64],  # meta = q (1) - circular queue head and occupied slot count - type int64 ndarray, shape (2,)
    act: NDArray[np.int64],  # act = u (codes) - complete flattened actuator command vector - type int64 ndarray, shape (A,)
    latch_tick: int,  # latch_tick = k (ticks) - earliest tick at which this queued command can be applied - type int scalar
) -> (
    bool  # return = queued (1) - whether space was available for this complete command - type bool scalar
):
    capacity = vals.shape[0]
    # a full queue must preserve all earlier commands until their latch times.
    if meta[1] >= capacity:
        return False
    # head plus occupancy gives the next free slot modulo queue depth.
    tail = (meta[0] + meta[1]) % capacity
    for j in range(act.shape[0]):
        # copy every code because the caller can reuse its action buffer after enqueueing.
        vals[tail, j] = act[j]
    ticks[tail] = latch_tick
    meta[1] += 1
    # the complete vector and its latch tick now occupy one slot.
    return True

pipe_push_row = io_enqueue_command_vector


# copy all commands due by now into out, leaving the newest due vector.
# return true when at least one vector was removed.
# each vector replaces the whole previous command.
# axes - A = flat action slots, D = queue depth.
@njit(cache=True)
def io_release_due_command_vector(
    vals: NDArray[np.int64],  # vals = u_fifo (codes) - queued command vectors indexed by circular slot - type int64 ndarray, shape (D,A)
    ticks: NDArray[np.int64],  # ticks = k_due (ticks) - time at which each queued vector can latch - type int64 ndarray, shape (D,)
    meta: NDArray[np.int64],  # meta = q (1) - circular queue head and occupied slot count - type int64 ndarray, shape (2,)
    now: int,  # now = k (ticks) - plant tick at which this operation takes effect - type int scalar
    out: NDArray[np.int64],  # out = u_due (codes) - destination for the newest due command vector - type int64 ndarray, shape (A,)
) -> (
    bool  # return = ready (1) - whether a due command was removed - type bool scalar
):
    command_ready = False
    capacity = vals.shape[0]
    # drain due events in time order so the final output holds the latest applicable action.
    while meta[1] > 0:
        head = meta[0]
        # the oldest remaining command is for a future tick so later ones must also wait.
        if ticks[head] > now:
            break
        for j in range(out.shape[0]):
            # every due action replaces the entire command vector.
            out[j] = vals[head, j]
        # wrap the read position to reuse queue slots after removal.
        meta[0] = (head + 1) % capacity
        meta[1] -= 1
        command_ready = True
    return command_ready

pipe_pop_row = io_release_due_command_vector


# route one latched action vector to DAC command arrays and held registers.
# mark heater and bias commands valid.
# assignment, bit threshold, PGA selection, and laser tuning remain in their registers until another command replaces them.
# axes - A = flat action slots, C = configured channels, L = laser lines, N = physical rings.
@njit(cache=True)
def io_latch_actuator_registers(
    act: NDArray[np.int64],  # act = u (codes) - complete flattened actuator command vector - type int64 ndarray, shape (A,)
    act_map: NDArray[np.int64],  # act_map = M_u (1) - destination, offset, width, lower and upper code limits, per-ring flag - type int64 ndarray, shape (C,6)
    cmd_heater: NDArray[np.int64],  # cmd_heater = c_H (codes) - new heater DAC command per ring - type int64 ndarray, shape (N,)
    valid_heater: NDArray[np.bool_],  # valid_heater = w_H (1) - write strobes for the heater DACs - type bool ndarray, shape (N,)
    cmd_bias: NDArray[np.int64],  # cmd_bias = c_bias (codes) - new bias DAC command per ring - type int64 ndarray, shape (N,)
    valid_bias: NDArray[np.bool_],  # valid_bias = w_bias (1) - write strobes for the bias DACs - type bool ndarray, shape (N,)
    assign: NDArray[np.int64],  # assign = ell (1) - held ring-to-laser assignment - type int64 ndarray, shape (N,)
    bs_thr: NDArray[np.int64],  # bs_thr = c_thr (codes) - held bit-statistics comparator thresholds - type int64 ndarray, shape (N,)
    pga: NDArray[np.int64],  # pga = g_sel (codes) - held monitor gain selection - type int64 ndarray, shape (N,)
    tune: NDArray[np.int64],  # tune = c_L (codes) - held laser tuning command per line - type int64 ndarray, shape (L,)
) -> (
    None  # return = None - update the addressed registers and DAC write strobes - type None
):
    # the actuator map determines which physical register receives each slice.
    for i in range(act_map.shape[0]):
        destination = act_map[i, AM_DST]
        offset = act_map[i, AM_OFFSET]
        # channels can address one ring or many rings in a single action.
        for j in range(act_map[i, AM_SIZE]):
            # use the channel offset to locate the individual command code.
            command_code = act[offset + j]
            if destination == DST_HEATER:
                # a heater DAC consumes its code only when its write-valid flag is set.
                cmd_heater[j] = command_code
                valid_heater[j] = True
            elif destination == DST_BIAS:
                # bias has a separate DAC and therefore needs its own write strobe.
                cmd_bias[j] = command_code
                valid_bias[j] = True
            elif destination == DST_ASSIGN:
                # wavelength assignment persists until another controller action changes it.
                assign[j] = command_code
            elif destination == DST_BS_THR:
                # hold the threshold for the next monitor bit-statistics window.
                bs_thr[j] = command_code
            elif destination == DST_PGA:
                # hold the gain selection between ADC conversions.
                pga[j] = command_code
            else:
                # the remaining destination is the per-line laser tuning register.
                tune[j] = command_code

apply_act_row = io_latch_actuator_registers


# Python form of the controller pipeline and the non-DAC actuator registers for B worlds (the NumPy reference engine uses it - the compiled kernel uses the same njit helpers on its own arrays).
# `push(edge_tick, act)` queues a validated (B, act_size) command vector to latch at edge + latency_ticks - `pop(tick)` returns (heater_cmd, heater_valid, bias_cmd, bias_valid, popped (B,)) for the plant interval [tick, tick + 1) and updates `assign`, `bs_thr`, `pga`, `tune`.
class ActuatorBank:

    # allocate independent command queues and initialize the held registers for each simulated bank.
    # axes - B = simulated worlds, N = physical rings.
    def assembly_actuator_bank(
        self: ActuatorBank,  # self = bank (mixed units) - per-world command queues and held registers - type ActuatorBank
        maps: ChannelMaps,  # maps = M (mixed units) - flattened sensor and actuator channel maps - type ChannelMaps
        batch: int,  # batch = B (1) - number of simulated devices - type int scalar
        n_rings: int,  # n_rings = N (1) - number of physical rings - type int scalar
        n_lines: int,  # n_lines = L (1) - number of optical lines - type int scalar
        latency_ticks: int,  # latency_ticks = d (ticks) - controller computation delay before latching a command - type int scalar
        period_ticks: int,  # period_ticks = T_edge (ticks) - interval between controller edges - type int scalar
        *,
        assign0: ArrayLike | None = None,  # assign0 = ell_0 (1) - optional initial ring-to-laser assignments - type array-like, broadcast to (B,N)
        init_heater: ArrayLike = 0,  # init_heater = c_H0 (codes) - reset heater DAC value - type array-like, broadcast to (B,N)
        init_bias: ArrayLike = 0,  # init_bias = c_bias0 (codes) - reset bias DAC value - type array-like, broadcast to (B,N)
    ) -> (
        None  # return = None - initialize the independent command queues - type None
    ):
        self.maps = maps
        B, N, L = int(batch), int(n_rings), int(n_lines)
        self.B, self.N, self.L = B, N, L
        self.latency_ticks = int(latency_ticks)
        cap = helper_command_queue_capacity(latency_ticks, period_ticks)
        self.vals = np.zeros((B, cap, max(maps.act_size, 1)), np.int64)
        # queue timestamps and the head and occupancy track delayed whole-vector commands.
        self.ticks = np.zeros((B, cap), np.int64)
        self.meta = np.zeros((B, 2), np.int64)
        # keep a one-slot scratch buffer even for controllers with no action fields.
        self.act = np.tile(maps.act_init, (B, 1)) if maps.act_size else np.zeros((B, 1), np.int64)
        self.sat = np.zeros_like(self.act)
        # use minus one to represent a ring without an assigned laser.
        self.assign = (np.full((B, N), -1, np.int64) if assign0 is None
                       else np.broadcast_to(np.asarray(assign0, np.int64), (B, N)).copy())
        self.bs_thr = np.zeros((B, N), np.int64)
        # the monitor gain and laser tuning registers start at code zero.
        self.pga = np.zeros((B, N), np.int64)
        self.tune = np.zeros((B, L), np.int64)
        for i in range(maps.act_map.shape[0]):           # registers start at the channel init values
            row = maps.act_map[i]
            dst, o, sz = int(row[AM_DST]), int(row[AM_OFFSET]), int(row[AM_SIZE])
            if dst == DST_HEATER:
                # seed heater DAC commands with the actual starting heater setting.
                self.act[:, o:o + sz] = init_heater
            elif dst == DST_BIAS:
                # initialize bias independently because it has a separate voltage range.
                self.act[:, o:o + sz] = init_bias
        self._scratch = np.zeros_like(self.act[0])

    __init__ = assembly_actuator_bank

    # Queue a validated (B, act_size) command vector computed at edge_tick (latches at edge + latency).
    # axes - A = flat action slots, B = simulated worlds.
    def io_enqueue_controller_actions(
        self: ActuatorBank,  # self = bank (mixed units) - per-world command queues and held registers - type ActuatorBank
        edge_tick: int,  # edge_tick = k (ticks) - controller edge that produced the new command - type int scalar
        act: NDArray[np.int64],  # act = u (codes) - complete flattened actuator command vector - type int64 ndarray, shape (B,A)
    ) -> (
        None  # return = None - enqueue each device’s action vector - type None
    ):
        act = np.asarray(act, np.int64).reshape(self.B, -1)
        # each simulated device may queue a different controller decision at the same edge.
        for b in range(self.B):
            # a rejected push would lose a command and violate the requested control latency.
            if not io_enqueue_command_vector(self.vals[b], self.ticks[b], self.meta[b], act[b],
                                 np.int64(edge_tick + self.latency_ticks)):
                raise RuntimeError("controller pipeline overflow (more edges in flight than its capacity)")

    push = io_enqueue_controller_actions

    # return the heater and bias commands due at tick, their valid flags, and a per-world popped flag.
    # also update held non-DAC registers.
    # no due command leaves validity false and keeps those registers.
    # axes - B = simulated worlds, N = physical rings.
    def io_release_controller_actions(
        self: ActuatorBank,  # self = bank (mixed units) - per-world command queues and held registers - type ActuatorBank
        tick: int,  # tick = k (ticks) - plant tick at which this operation takes effect - type int scalar
    ) -> tuple[
        NDArray[np.int64],  # return[0] = c_H (codes) - new heater DAC command per ring - type int64 ndarray, shape (B,N)
        NDArray[np.bool_],  # return[1] = w_H (1) - write strobes for the heater DACs - type bool ndarray, shape (B,N)
        NDArray[np.int64],  # return[2] = c_bias (codes) - new bias DAC command per ring - type int64 ndarray, shape (B,N)
        NDArray[np.bool_],  # return[3] = w_bias (1) - write strobes for the bias DACs - type bool ndarray, shape (B,N)
        NDArray[np.bool_],  # return[4] = ready (1) - at least one new command latched in this world - type bool ndarray, shape (B,)
    ]:
        n_worlds, n_rings = self.B, self.N
        heater_codes = np.zeros((n_worlds, n_rings), np.int64)
        heater_valid = np.zeros((n_worlds, n_rings), np.bool_)
        bias_codes = np.zeros((n_worlds, n_rings), np.int64)
        bias_valid = np.zeros((n_worlds, n_rings), np.bool_)
        popped = np.zeros(n_worlds, np.bool_)
        # release pending commands independently because queues differ between devices.
        for b in range(n_worlds):
            # write DAC validity strobes only for worlds that actually received a new vector.
            if io_release_due_command_vector(self.vals[b], self.ticks[b], self.meta[b], np.int64(tick), self._scratch):
                popped[b] = True
                io_latch_actuator_registers(self._scratch, self.maps.act_map, heater_codes[b], heater_valid[b], bias_codes[b],
                    bias_valid[b], self.assign[b],
                              self.bs_thr[b], self.pga[b], self.tune[b])
        return (
            heater_codes,
            heater_valid,
            bias_codes,
            bias_valid,
            popped,
        )

    pop = io_release_controller_actions


# the sensor side of the plant for the Python reference engine - monitor, temperature sensors, heater readback and the data path, released as the channel dictionaries (with their new-sample flags).
class SensorBank:

    # bind each installed sensor bank to the same controller-edge release.
    def assembly_sensor_bank(
        self: SensorBank,  # self = bank (mixed units) - installed sensor banks and delivery state - type SensorBank
        monitor: MonitorBank,  # monitor = monitor (mixed units) - drop-monitor acquisition bank - type MonitorBank
        temps: TempSensorBank | None = None,  # temps = temps (mixed units) - optional temperature acquisition bank - type TempSensorBank | None
        readback: ReadbackBank | None = None,  # readback = readback (mixed units) - optional voltage and current acquisition bank - type ReadbackBank | None
        datapath: DatapathBank | None = None,  # datapath = datapath (mixed units) - optional bit and error counting bank - type DatapathBank | None
    ) -> (
        None  # return = None - attach the installed measurement banks - type None
    ):
        self.monitor, self.temps, self.readback, self.datapath = monitor, temps, readback, datapath

    __init__ = assembly_sensor_bank

    # release channel values and new flags before the controller runs at tick now.
    # run the optional bitstat callback before releasing data-path counts.
    # applied heater and bias codes are register readbacks, not analog values, and are marked current at every edge.
    # axes - B = simulated worlds, N = physical rings.
    def io_release_sensor_channels(
        self: SensorBank,  # self = bank (mixed units) - installed sensor banks and delivery state - type SensorBank
        now: int,  # now = k (ticks) - plant tick at which this operation takes effect - type int scalar
        *,
        heater_applied: NDArray[np.int64],  # heater_applied = c_H (codes) - applied heater DAC register - type int64 ndarray, shape (B,N)
        bias_applied: NDArray[np.int64],  # bias_applied = c_bias (codes) - applied bias DAC register - type int64 ndarray, shape (B,N)
        bitstat: Callable[[], None] | None = None,  # bitstat = sample (1) - optional callback that closes the threshold-count window - type Callable[[], None] | None
    ) -> tuple[
        dict,  # return[0] = y (channel units) - released sensor arrays keyed by channel name - type dict
        dict,  # return[1] = new (1) - delivery flags keyed by channel name - type dict
    ]:
        sensors, new = self.monitor.channels(self.monitor.release(now))
        # optional banks contribute channels only when the corresponding hardware is present.
        for bank in (self.temps, self.readback):
            # merge a bank’s measurements together with their matching delivery flags.
            if bank is not None:
                bank_sensors, bank_new_flags = bank.release(now)
                sensors.update(bank_sensors)
                new.update(bank_new_flags)
        # data-path counters require an enabled counting bank.
        if self.datapath is not None:
            # finish the optional threshold window before exposing its new count.
            if bitstat is not None:
                bitstat()
            bank_sensors, bank_new_flags = self.datapath.release(now)
            sensors.update(bank_sensors)
            new.update(bank_new_flags)
        n_worlds, n_rings = heater_applied.shape
        sensors["tx.heater.applied"] = np.asarray(heater_applied)
        sensors["tx.bias.applied"] = np.asarray(bias_applied)
        # applied DAC registers are readable at every controller edge.
        new["tx.heater.applied"] = np.ones((n_worlds, n_rings), bool)
        new["tx.bias.applied"] = np.ones((n_worlds, n_rings), bool)
        return (
            sensors,
            new,
        )

    release = io_release_sensor_channels

__all__ += [
    "helper_command_queue_capacity",
    "packing_released_observation",
    "validation_clip_actuator_codes",
    "io_enqueue_command_vector",
    "io_release_due_command_vector",
    "io_latch_actuator_registers",
]
