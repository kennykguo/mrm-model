# Transmitted marks, monitored bit levels and receiver error counts.
# tx.ones_count and tx.bits count transmitted data since the last release.
# datapath.bitstat_above counts samples above a monitor threshold.
# rx.error_count is a delayed Poisson draw from accumulated BER*bits.
# these are three different measurements with different windows and noise models.
# physics_transmit_pattern_for_world uses the chosen ones density with an ideal, binomial, or tabulated PRBS pattern.
# physics_monitor_bit_window_for_world uses the scenario density, not one tick's realized density, to select its PRBS window.
# physics_receiver_bit_error_probability maps received optical modulation amplitude to BER using a Gaussian receiver model.
# plant tick k covers [k, k+1).
# bits in that interval equal floor((k+1)*bitrate*dt) - floor(k*bitrate*dt).
# an error-count period ending at k+1 queues its count for k+1+latency.
# release occurs before the controller.
# PATTERN-stream draws set ones counts and PRBS start phases.
# DATAPATH-stream draws set bit statistics and error counts.
# counter keys include noise seed, lane, event tick, and slot, preserving repeatability.
# units are W for optical power, s for time, and int64 for bit counts.
# B denotes worlds and N lanes.

# Traffic modes, receiver reference values and random-stream slots.
from mrm.plant.traffic.constants import (
    BER_REF_LIGHTMATTER_2026, BITSTAT_WINDOW_BITS_DEFAULT, ERROR_COUNT_PERIOD_S_LIGHTMATTER_2026, LIGHTMATTER_2026_LINK_LOSS_DB,
    LIGHTMATTER_2026_RX_SENS_OMA_DBM, LIGHTMATTER_2026_RX_SENS_OMA_DBM_REREAD, PATTERN_BINOMIAL, PATTERN_NAMES, PATTERN_OFF,
    PATTERN_PRBS, PRBS_TABLE_MAX_K, PRBS_TAPS, SLOT_PRBS_PHASE,
)

# Build repeatable bit sequences and count marks over an interval.
from mrm.plant.traffic.patterns import (
    assembly_prbs_cycle, cache_prbs_count_table, helper_count_prbs_prefix_ones,
    helper_count_prbs_window_ones, helper_count_set_bits, helper_finite_datapath_setting,
    helper_pattern_mode_and_order, packing_prbs_words_and_prefix_counts,
)

# Convert optical modulation and receiver noise into bit-error and threshold probabilities.
from mrm.plant.traffic.receiver import (
    physics_gaussian_margin_from_ber, physics_monitor_threshold_probability,
    physics_receiver_bit_error_probability,
)

# Count the transmitted bits and marks of each active lane.
from mrm.plant.traffic.transmission import (
    helper_bits_transmitted_this_tick, physics_transmit_pattern_for_world, physics_transmit_patterns,
    physics_transmitted_ones_in_window,
)

# Accumulate bit errors and release delayed counts to the controller.
from mrm.plant.traffic.counts import (
    io_queue_completed_error_count, io_release_error_counts, io_release_error_counts_for_world,
    physics_accumulate_errors_from_ber_for_world, physics_accumulate_lane_errors,
    physics_accumulate_lane_errors_for_world,
)

# Count threshold crossings in a sampled monitor window.
from mrm.plant.traffic.monitor import (
    physics_monitor_bit_window_for_world, physics_monitor_bit_windows,
)

# Realize the traffic generator and receiver settings for each world.
from mrm.plant.traffic.hardware import (
    DatapathHw, assembly_world_stream_keys, helper_broadcast_lane_values, helper_broadcast_world_values,
)

# Advance the counters and deliver the completed bit statistics.
from mrm.plant.traffic.bank import (
    DatapathBank,
)

__all__ = [
    'PATTERN_OFF', 'PATTERN_BINOMIAL', 'PATTERN_PRBS', 'PATTERN_NAMES', 'PRBS_TAPS', 'PRBS_TABLE_MAX_K',
    'BER_REF_LIGHTMATTER_2026', 'LIGHTMATTER_2026_RX_SENS_OMA_DBM', 'LIGHTMATTER_2026_RX_SENS_OMA_DBM_REREAD', 'LIGHTMATTER_2026_LINK_LOSS_DB',
    'ERROR_COUNT_PERIOD_S_LIGHTMATTER_2026', 'BITSTAT_WINDOW_BITS_DEFAULT', 'assembly_prbs_cycle',
    'cache_prbs_count_table', 'helper_count_set_bits', 'helper_count_prbs_prefix_ones',
    'helper_count_prbs_window_ones', 'physics_gaussian_margin_from_ber',
    'physics_receiver_bit_error_probability', 'physics_monitor_threshold_probability',
    'physics_transmit_pattern_for_world', 'physics_transmit_patterns',
    'physics_accumulate_lane_errors_for_world', 'physics_accumulate_errors_from_ber_for_world',
    'physics_accumulate_lane_errors', 'io_release_error_counts_for_world', 'io_release_error_counts',
    'physics_monitor_bit_window_for_world', 'physics_monitor_bit_windows', 'DatapathHw', 'DatapathBank',
    'helper_pattern_mode_and_order', 'SLOT_PRBS_PHASE', 'helper_finite_datapath_setting',
    'packing_prbs_words_and_prefix_counts', 'helper_bits_transmitted_this_tick',
    'physics_transmitted_ones_in_window', 'io_queue_completed_error_count',
    'helper_broadcast_world_values', 'helper_broadcast_lane_values', 'assembly_world_stream_keys',
]
