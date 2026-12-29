# Electrical model of the heater drive, junction bias and switching heat.
# Follow a command through its register and converter to its heat or bias at a ring.
# Each import group points to the physical calculation or hardware record that owns it.

# Source laws, bias conventions, physical bounds and status flags.
from mrm.plant.drive.constants import (
    DRIVER_LAWS, FLAG_COMPLIANCE, FLAG_FORWARD_CLIP, FLAG_GRID_CLIP, FLAG_RUNAWAY, FLAG_SUPPLY, LIGHTMATTER_2026_BIAS_V_MAX,
    LIGHTMATTER_2026_BIAS_V_MIN, JUNCTION_GRID_V_MAX, JUNCTION_GRID_V_MIN, LAW_CURRENT, LAW_POWER, LAW_VOLTAGE,
    LEVELS_CENTERED, LEVELS_ONE_SIDED, LEVEL_MODES,
)

# Convert actuator commands to register values and integrate slew and settling through a tick.
from mrm.plant.drive.registers import (
    helper_shared_axis_index, helper_stable_ramp_integral_factor, packing_junction_table_column,
    packing_operating_point_row, packing_optional_driver_limit, physics_bias_drive_target,
    physics_bias_drive_target_row, physics_delay_register_row, physics_heater_drive_target_row,
    physics_latch_command_row, physics_normalized_dac_drive, physics_settling_over_idle_ticks,
    physics_slew_and_settle_row, validation_actuator_at_rest, validation_shared_junction_parameter,
)

# Solve heater current, power and temperature-dependent resistance subject to the shared supply.
from mrm.plant.drive.heater_step import (
    physics_apply_supply_limits, physics_heater_bank_tick, physics_heater_tick_row,
    solver_heater_power_at_voltage, solver_heater_power_row,
)

# Advance the bias converter from its delayed command to the mean and final voltage.
from mrm.plant.drive.bias_step import (
    physics_bias_bank_tick, physics_bias_tick_row,
)

# Evaluate both data levels, the junction capacitance and the heat caused by switching.
from mrm.plant.drive.junction_response import (
    helper_interpolate_bracketed_value, helper_interpolate_voltage_column, helper_voltage_interpolation_weights,
    helper_voltage_interval_index, physics_binary_voltage_levels, physics_binary_voltage_levels_row,
    physics_effective_swing_capacitance, physics_effective_swing_capacitance_row,
    physics_integrated_voltage_column, physics_junction_properties, physics_junction_properties_row,
    physics_switching_heat, physics_switching_heat_row,
)

# Prepare per-world and per-ring converter parameters and their hardware timing.
from mrm.plant.drive.packing import (
    helper_update_period_ticks, helper_whole_delay_ticks, packing_dac_bit_errors, packing_ring_parameters,
    packing_world_parameters, validation_driver_full_scales,
)

# Construct and run a heater-driver bank.
from mrm.plant.drive.heater import (
    HeaterBank, HeaterDriverParams, HeaterTickOut,
)

# Construct and run a junction-bias converter bank.
from mrm.plant.drive.bias import (
    BiasBank, BiasDacParams, BiasTickOut,
)

# Build the analytic voltage table from the realized junction and read its tuning slope.
from mrm.plant.drive.junction_table import (
    JunctionTable, assembly_analytic_junction_table, assembly_junction_table_from_plant,
    assembly_junction_table_from_ring, physics_depletion_wavelength_shift,
    physics_fractional_quality_factor_slope, physics_junction_tuning_efficiency,
)

# Study steady heater feedback, converter transfer curves and data heating at specified operating points.
from mrm.plant.drive.operating_point import (
    physics_compliance_voltage_margin, physics_dac_bit_weight_errors, physics_dac_transfer_curve,
    physics_data_heat_at_operating_points, physics_electrothermal_loop_gain, physics_incremental_heater_gain,
    physics_static_feedback_gain_factor, solver_static_heater_balance,
)

__all__ = [
    'LAW_VOLTAGE', 'LAW_CURRENT', 'LAW_POWER', 'DRIVER_LAWS', 'LEVELS_CENTERED', 'LEVELS_ONE_SIDED',
    'LEVEL_MODES', 'FLAG_COMPLIANCE', 'FLAG_SUPPLY', 'FLAG_RUNAWAY', 'FLAG_FORWARD_CLIP', 'FLAG_GRID_CLIP',
    'LIGHTMATTER_2026_BIAS_V_MIN', 'LIGHTMATTER_2026_BIAS_V_MAX', 'JUNCTION_GRID_V_MIN', 'JUNCTION_GRID_V_MAX',
    'physics_latch_command_row', 'physics_delay_register_row', 'physics_normalized_dac_drive',
    'physics_heater_drive_target_row', 'physics_bias_drive_target_row', 'physics_bias_drive_target',
    'physics_slew_and_settle_row', 'validation_actuator_at_rest', 'physics_settling_over_idle_ticks',
    'solver_heater_power_row', 'physics_apply_supply_limits', 'physics_heater_tick_row',
    'physics_bias_tick_row', 'physics_binary_voltage_levels_row', 'physics_junction_properties_row',
    'physics_effective_swing_capacitance_row', 'physics_switching_heat_row', 'physics_heater_bank_tick',
    'physics_bias_bank_tick', 'physics_binary_voltage_levels', 'physics_junction_properties',
    'physics_effective_swing_capacitance', 'physics_switching_heat', 'HeaterDriverParams', 'HeaterBank',
    'HeaterTickOut', 'BiasDacParams', 'BiasBank', 'BiasTickOut', 'JunctionTable',
    'assembly_analytic_junction_table', 'assembly_junction_table_from_ring',
    'physics_depletion_wavelength_shift', 'physics_junction_tuning_efficiency',
    'physics_fractional_quality_factor_slope', 'solver_static_heater_balance',
    'physics_incremental_heater_gain', 'physics_electrothermal_loop_gain',
    'physics_static_feedback_gain_factor', 'physics_compliance_voltage_margin', 'physics_dac_bit_weight_errors',
    'physics_dac_transfer_curve', 'physics_data_heat_at_operating_points', 'helper_voltage_interval_index',
    'assembly_junction_table_from_plant', 'packing_operating_point_row', 'validation_shared_junction_parameter',
    'packing_junction_table_column', 'packing_optional_driver_limit', 'helper_shared_axis_index',
    'helper_stable_ramp_integral_factor', 'solver_heater_power_at_voltage', 'helper_interpolate_voltage_column',
    'helper_voltage_interpolation_weights', 'helper_interpolate_bracketed_value',
    'physics_integrated_voltage_column', 'packing_ring_parameters', 'packing_world_parameters',
    'helper_whole_delay_ticks', 'helper_update_period_ticks', 'validation_driver_full_scales',
    'packing_dac_bit_errors',
]
