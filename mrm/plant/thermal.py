# Thermal model used by the plant. Each group below points to the file that implements it.
# An input power in watts drives a collection of thermal lags. Summing those lags at a ring,
# heater or detector gives its temperature rise above the base temperature.
# The normal run assembles measured heat paths. The saved FEM responses support offline checks.

# Thermal array axes, source and observer kinds, units and reference data.
from mrm.plant.heat.constants import (
    BoolArray, Complex128Array, DEFAULT_TAU_SPLIT_S, Float64Array, Int64Array, LAG_EXOGENOUS,
    LAG_OPT_CROSS_RING, LAG_OPT_OTHER, LAG_OPT_SELF, LAYER_FAST, LAYER_SLOW, NumericArray, OBSERVER_KINDS,
    OBS_HEATER, OBS_PD, OBS_RING, OBS_TEMP, PAIR_CROSS, PAIR_SELF, PAIR_SITE, ROM_FREQ_DB_MAX, ROM_FREQ_DEG_MAX,
    ROM_STEP_ERR_MAX, ROM_SUPERPOSITION_MAX, ROM_TAU_FAST_MAX_S, ROM_TAU_SLOW_MIN_S, RealValue,
    RomIntegrityError, SCALING_HYPOTHESES, SCHEMA_ROM, SOURCE_KINDS, SRC_AGGRESSOR, SRC_DRIVER, SRC_HEATER,
    SRC_JUNCTION, SRC_WG, XT_TABLE_D_UM, XT_TABLE_TAU_S,
)

# Advance thermal lags over a simulation step and read temperatures at the observer sites.
from mrm.plant.heat.steps import (
    helper_shared_or_world_row_index, physics_advance_thermal_state_and_temperatures_for_world,
    physics_advance_thermal_state_for_world, physics_advance_thermal_state_for_world_with_step_size,
    physics_advance_thermal_states, physics_advance_thermal_states_and_temperatures,
    physics_constant_hold_coefficients, physics_linear_hold_coefficients, physics_linear_hold_lag_weights,
    physics_separate_known_heat_and_source_gain_for_observer, physics_write_observer_temperatures,
    physics_write_observer_temperatures_for_world, validation_thermal_step_array_shapes,
)

# Load and verify saved thermal responses from the finite-element study.
from mrm.plant.heat.rom import (
    ThermalRom, helper_read_rom_validation_metrics, io_build_rom_sidecar_path, io_build_thermal_rom_path,
    io_find_rom_sidecar_path, io_load_rom, io_save_rom, io_sha256_file, validation_warn_about_rom_quality,
)

# Describe the ring and monitor positions, heater response and uncertain thermal properties.
from mrm.plant.heat.layout import (
    InterimRom, LayoutSites, ThermalScales, physics_crosstalk_time_constant_s, physics_site_coupling_fraction,
    validation_site_coordinates_um,
)

# Inspect the assembled source-to-observer paths, their gains and their time constants.
from mrm.plant.heat.system import (
    ThermalSystem, helper_find_thermal_element_index,
)

# Scale thermal gains and time constants for a sampled device.
from mrm.plant.heat.scaling import (
    helper_encode_thermal_scaling_hypotheses, helper_infer_world_count, helper_normalize_thermal_scale_arrays,
    helper_normalize_world_parameter_vector, physics_lag_dc_factors, physics_lag_time_factors,
    physics_pair_dc_scale, physics_replace_package_tail_preserving_dc_gain, physics_shared_pair_time_scales,
)

# Assign each heater, optical absorber and temperature observer its position and array index.
from mrm.plant.heat.sites import (
    assembly_resolve_layout_sites, assembly_thermal_sources_and_observers, physics_neighbor_ranks_and_distances,
)

# Build the three-pole heat paths used in experiments from measured heater and crosstalk gains.
from mrm.plant.heat.measured_paths import (
    assembly_append_interim_heat_path_lags, assembly_interim_heat_paths,
    validation_check_and_broadcast_interim_parameters,
)

# Build heat paths from a saved finite-element response for an offline check.
from mrm.plant.heat.extracted_paths import (
    assembly_append_extracted_heat_path_lags, assembly_extracted_heat_paths,
)

# Assemble thermal lags and source indices for the selected layout and device properties.
from mrm.plant.heat.assembly import (
    assembly_interim_thermal_system, assembly_thermal_system, helper_classify_optical_lags,
    helper_count_observer_lag_boundaries, helper_order_kept_lags_by_observer,
)

# Calculate response curves, steady gains and thermal reciprocity for independent checks.
from mrm.plant.heat.responses import (
    helper_select_thermal_response_lags, physics_conductivity_residue_scale, physics_cross_optical_lag_gain,
    physics_reciprocity_error, physics_self_heating_dc_gain_k_per_w, physics_simulate_temperature_history,
    physics_sum_selected_thermal_responses, physics_thermal_dc_gain, physics_thermal_frequency_response,
    physics_thermal_ramp_response, physics_thermal_state_space, physics_thermal_step_response,
    validation_assert_cross_lag_gain,
)

__all__ = [
    'SCHEMA_ROM', 'SOURCE_KINDS', 'OBSERVER_KINDS', 'SCALING_HYPOTHESES', 'SRC_HEATER', 'SRC_WG',
    'SRC_JUNCTION', 'SRC_DRIVER', 'SRC_AGGRESSOR', 'OBS_RING', 'OBS_HEATER', 'OBS_PD', 'OBS_TEMP',
    'LAG_EXOGENOUS', 'LAG_OPT_SELF', 'LAG_OPT_CROSS_RING', 'LAG_OPT_OTHER', 'PAIR_SELF', 'PAIR_CROSS',
    'PAIR_SITE', 'LAYER_FAST', 'LAYER_SLOW', 'XT_TABLE_D_UM', 'XT_TABLE_TAU_S', 'DEFAULT_TAU_SPLIT_S',
    'RomIntegrityError', 'ThermalRom', 'InterimRom', 'LayoutSites', 'ThermalScales', 'ThermalSystem',
    'io_load_rom', 'io_save_rom', 'io_build_thermal_rom_path', 'io_sha256_file',
    'helper_read_rom_validation_metrics', 'assembly_thermal_system', 'assembly_interim_thermal_system',
    'physics_crosstalk_time_constant_s', 'physics_site_coupling_fraction', 'physics_linear_hold_lag_weights',
    'physics_linear_hold_coefficients', 'physics_constant_hold_coefficients',
    'physics_advance_thermal_state_for_world', 'physics_advance_thermal_states',
    'physics_advance_thermal_state_for_world_with_step_size', 'physics_write_observer_temperatures_for_world',
    'physics_write_observer_temperatures', 'physics_advance_thermal_state_and_temperatures_for_world',
    'physics_advance_thermal_states_and_temperatures',
    'physics_separate_known_heat_and_source_gain_for_observer', 'physics_simulate_temperature_history',
    'physics_thermal_frequency_response', 'physics_thermal_step_response', 'physics_thermal_ramp_response',
    'physics_thermal_dc_gain', 'physics_thermal_state_space', 'physics_reciprocity_error',
    'physics_cross_optical_lag_gain', 'validation_assert_cross_lag_gain',
    'physics_self_heating_dc_gain_k_per_w', 'physics_conductivity_residue_scale',
    'helper_shared_or_world_row_index', 'validation_thermal_step_array_shapes', 'io_build_rom_sidecar_path',
    'io_find_rom_sidecar_path', 'validation_warn_about_rom_quality', 'validation_site_coordinates_um',
    'helper_find_thermal_element_index', 'helper_normalize_world_parameter_vector', 'helper_infer_world_count',
    'helper_encode_thermal_scaling_hypotheses', 'assembly_thermal_sources_and_observers',
    'physics_neighbor_ranks_and_distances', 'assembly_append_interim_heat_path_lags',
    'assembly_append_extracted_heat_path_lags', 'physics_replace_package_tail_preserving_dc_gain',
    'physics_pair_dc_scale', 'physics_shared_pair_time_scales',
    'validation_check_and_broadcast_interim_parameters', 'helper_select_thermal_response_lags',
    'physics_sum_selected_thermal_responses', 'ROM_STEP_ERR_MAX', 'ROM_FREQ_DB_MAX', 'ROM_FREQ_DEG_MAX',
    'ROM_SUPERPOSITION_MAX', 'ROM_TAU_FAST_MAX_S', 'ROM_TAU_SLOW_MIN_S', 'Float64Array', 'Complex128Array',
    'Int64Array', 'BoolArray', 'NumericArray', 'RealValue', 'assembly_resolve_layout_sites',
    'helper_normalize_thermal_scale_arrays', 'assembly_interim_heat_paths', 'assembly_extracted_heat_paths',
    'physics_lag_dc_factors', 'physics_lag_time_factors', 'helper_order_kept_lags_by_observer',
    'helper_count_observer_lag_boundaries', 'helper_classify_optical_lags',
]
