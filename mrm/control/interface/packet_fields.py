# Locate a sensor, command or parameter in the flat arrays passed to compiled controllers.
from __future__ import annotations

import numba as nb
import numpy as np
from numpy.typing import NDArray

# compiled-controller ABI
# SPEC_I_<name> gives each fact's index in the spec_i64 header.
# compiled controllers and saved golden vectors use these indices - append new entries to preserve the layout.
SPEC_I_ABI_VERSION = 0  # version of the AbiLayout
SPEC_I_N_BATCH = 1  # B
SPEC_I_N_RINGS = 2  # N
SPEC_I_N_LINES = 3  # L
SPEC_I_M = 4  # M, the most monitor samples per step
SPEC_I_PERIOD_TICKS = 5  # controller period, ticks
SPEC_I_LATENCY_TICKS = 6  # the controller's own pipeline depth, ticks
SPEC_I_OBS_SIZE = 7  # length of obs_i64
SPEC_I_ACT_SIZE = 8  # length of act_i64
SPEC_I_N_OBS_IDS = 9  # entries of the obs and new-flag offset tables
SPEC_I_N_ACT_IDS = 10  # entries of the act offset table
SPEC_I_OBS_TABLE = 11  # value = start index of the obs offset table (n_obs_ids entries, -1 = absent)
SPEC_I_NEW_TABLE = 12  # value = start index of the new-flag offset table
SPEC_I_ACT_TABLE = 13  # value = start index of the act offset table (n_act_ids entries)
SPEC_I_USER = 14  # value = start index of the controller's integer parameters
SPEC_I_N_USER = 15  # number of integer parameters
SPEC_I_N_USER_F = 16  # number of float parameters (they start at SPEC_F_HEADER of spec_f64)
SPEC_I_ADC_PERIOD_TICKS = 17  # per-ring monitor ADC period, ticks
SPEC_I_ADC_LATENCY_TICKS = 18  # monitor ADC conversion latency, ticks
SPEC_I_ADC_BITS = 19  # monitor ADC width
SPEC_I_HEATER_BITS = 20  # heater DAC width
SPEC_I_HEATER_MIN = 21  # smallest heater code
SPEC_I_HEATER_MAX = 22  # largest heater code
SPEC_I_BIAS_BITS = 23  # bias DAC width
SPEC_I_N_TEMP = 24  # number of temperature sensors
SPEC_I_SCHEDULE = 25  # 0 simultaneous, 1 round_robin
SPEC_I_PHASE_TICKS = 26  # tick of the first controller edge
SPEC_I_BIAS_MAX = 27  # largest bias DAC code (2**bits - 1)
SPEC_I_HEATER_LATENCY_TICKS = 28  # heater DAC latency, which the plant applies (for model-based controllers)
SPEC_I_BIAS_LATENCY_TICKS = 29  # bias DAC latency, ticks
SPEC_I_ADC_WINDOW_TICKS = 30  # integrate-and-dump window (0 for an rc AFE)
SPEC_I_TICK_JITTER_TICKS = 31  # largest delay of a controller edge, ticks
SPEC_I_HEADER = 32  # header length - the offset tables follow


# spec_f64 header - entries use SI units
SPEC_F_TICK_S = 0  # plant tick, s
SPEC_F_PERIOD_S = 1  # controller period, s
SPEC_F_ADC_RATE_HZ = 2  # per-ring monitor ADC sample rate, Hz
SPEC_F_HEADER = 8  # the controller's float parameters start here


# fast-kernel observation layout - fobs = [tick, N, new[N], code[N], sample_tick[N]]
FO_TICK = 0  # the current plant tick (the tick at which the fast kernel runs)
FO_N = 1  # N
FO_HEADER = 2  # the per-ring entries start here


# find a sensor channel's first position in the compiled observation array - -1 means absent.
# axes - K = number of words in this controller specification array.
@nb.njit(cache=True)
def helper_sensor_channel_offset(
    integer_spec: NDArray[np.int64],  # integer_spec = words (1) - packed header, channel tables and integer settings - type int64 ndarray, shape (K,)
    channel_id: int,  # channel_id = id (1) - permanent numeric identifier of the channel - type int scalar
) -> int:  # return = value (1) - the first sensor value, or -1 when absent - type int scalar
    # The table is indexed by the permanent sensor ID. A channel omitted by this configuration has no slot.
    if channel_id < 0 or channel_id >= integer_spec[SPEC_I_N_OBS_IDS]:
        return np.int64(-1)
    # The header locates the sensor table. Its entry points into the observation array.
    return integer_spec[integer_spec[SPEC_I_OBS_TABLE] + channel_id]


# find a channel's new-sample flag positions in the observation array - -1 means absent.
# axes - K = number of words in this controller specification array.
@nb.njit(cache=True)
def helper_new_sample_flags_offset(
    integer_spec: NDArray[np.int64],  # integer_spec = words (1) - packed header, channel tables and integer settings - type int64 ndarray, shape (K,)
    channel_id: int,  # channel_id = id (1) - permanent numeric identifier of the channel - type int scalar
) -> int:  # return = value (1) - the first freshness flag, or -1 when absent - type int scalar
    # Unknown sensor IDs have no freshness flag. Skipping that channel avoids treating stale data as a new sample.
    if channel_id < 0 or channel_id >= integer_spec[SPEC_I_N_OBS_IDS]:
        return np.int64(-1)
    # The header locates the flag table. Each configured sensor has its own block of freshness flags.
    return integer_spec[integer_spec[SPEC_I_NEW_TABLE] + channel_id]


# find an actuator's first command-array position - -1 means absent or owned by the scenario.
# axes - K = number of words in this controller specification array.
@nb.njit(cache=True)
def helper_actuator_channel_offset(
    integer_spec: NDArray[np.int64],  # integer_spec = words (1) - packed header, channel tables and integer settings - type int64 ndarray, shape (K,)
    channel_id: int,  # channel_id = id (1) - permanent numeric identifier of the channel - type int scalar
) -> int:  # return = value (1) - the first command slot, or -1 when unavailable - type int scalar
    # An unlisted actuator cannot receive a controller command. The table also stores -1 for scenario-owned channels.
    if channel_id < 0 or channel_id >= integer_spec[SPEC_I_N_ACT_IDS]:
        return np.int64(-1)
    # The header locates the actuator table. Its entry points into the command array.
    return integer_spec[integer_spec[SPEC_I_ACT_TABLE] + channel_id]


# read an integer controller setting by its zero-based index.
# axes - K = number of words in this controller specification array.
@nb.njit(cache=True)
def helper_integer_controller_parameter(
    integer_spec: NDArray[np.int64],  # integer_spec = words (1) - packed header, channel tables and integer settings - type int64 ndarray, shape (K,)
    parameter_index: int,  # parameter_index = k (1) - position within the controller settings - type int scalar
) -> int:  # return = value (1) - integer setting at the requested position - type int scalar
    # The variable-length channel tables precede the integer settings. The header stores the first setting index.
    return integer_spec[integer_spec[SPEC_I_USER] + parameter_index]


# read a floating-point controller setting by its zero-based index.
# axes - K = number of words in this controller specification array.
@nb.njit(cache=True)
def helper_float_controller_parameter(
    float_spec: NDArray[np.float64],  # float_spec = values (mixed units) - clock facts and floating-point controller settings - type float64 ndarray, shape (K,)
    parameter_index: int,  # parameter_index = k (1) - position within the controller settings - type int scalar
) -> float:  # return = value (mixed units) - floating-point setting at the requested position - type float scalar
    # The fixed float header stores clock and ADC facts. Controller settings follow that header.
    return float_spec[SPEC_F_HEADER + parameter_index]


# Array length for [tick, N, new flags[N], monitor codes[N], sample ticks[N]].
def helper_fast_observation_size(
    n_rings: int,  # n_rings = N (rings) - number of rings in this bank - type int scalar
) -> int:  # return = value (1) - length of the fast observation array - type int scalar
    # The clock and ring-count header precedes three blocks, each with one entry per ring.
    return FO_HEADER + 3 * int(n_rings)


# Array length for [heater offsets[N], bias offsets[N]], in command codes.
def helper_fast_action_size(
    n_rings: int,  # n_rings = N (rings) - number of rings in this bank - type int scalar
) -> int:  # return = value (1) - length of the fast action array - type int scalar
    # Each ring has two output slots, one for heater offset and one for bias offset.
    return 2 * int(n_rings)


# find one ring's new-sample flag in the fast observation array.
@nb.njit(cache=True)
def helper_fast_new_sample_flag_index(
    ring_index: int,  # ring_index = i (1) - zero-based ring position within the bank - type int scalar
    ring_count: int,  # ring_count = N (rings) - number of rings in this bank - type int scalar
) -> int:  # return = value (1) - slot of the new-sample flag - type int scalar
    # Freshness flags occupy the first ring block immediately after the observation header.
    return FO_HEADER + ring_index


# find one ring's monitor reading in the fast observation array.
@nb.njit(cache=True)
def helper_fast_monitor_code_index(
    ring_index: int,  # ring_index = i (1) - zero-based ring position within the bank - type int scalar
    ring_count: int,  # ring_count = N (rings) - number of rings in this bank - type int scalar
) -> int:  # return = value (1) - slot of the monitor code - type int scalar
    # The block of monitor readings follows one block of freshness flags.
    return FO_HEADER + ring_count + ring_index


# find the array position holding one ring's monitor sample tick.
@nb.njit(cache=True)
def helper_fast_sample_tick_index(
    ring_index: int,  # ring_index = i (1) - zero-based ring position within the bank - type int scalar
    ring_count: int,  # ring_count = N (rings) - number of rings in this bank - type int scalar
) -> int:  # return = value (1) - slot of the sample timestamp - type int scalar
    # Sample ticks follow the freshness flags and monitor codes, one full ring block each.
    return FO_HEADER + 2 * ring_count + ring_index


# find one ring's heater correction in the fast action array.
@nb.njit(cache=True)
def helper_fast_heater_offset_index(
    ring_index: int,  # ring_index = i (1) - zero-based ring position within the bank - type int scalar
    ring_count: int,  # ring_count = N (rings) - number of rings in this bank - type int scalar
) -> int:  # return = value (1) - slot of the heater correction - type int scalar
    # Heater corrections start at slot zero, so the ring number is already the array index.
    return ring_index


# find one ring's bias correction in the fast action array.
@nb.njit(cache=True)
def helper_fast_bias_offset_index(
    ring_index: int,  # ring_index = i (1) - zero-based ring position within the bank - type int scalar
    ring_count: int,  # ring_count = N (rings) - number of rings in this bank - type int scalar
) -> int:  # return = value (1) - slot of the bias correction - type int scalar
    # Bias corrections follow the heater block, which reserves one slot for each ring.
    return ring_count + ring_index
