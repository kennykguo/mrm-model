# Optical monitor, temperature and heater readback samples.
# drop-port power and stray bus light create photocurrent.
# dark current adds a temperature-dependent background, even with no light.
# the front end filters or averages this current.
# noise, baseline subtraction, PGA gain, ADC errors, clipping, faults, and conversion latency change the released codes.
# a higher code therefore does not uniquely identify a resonance shift.
# each monitor uses either an integrate-and-dump window or a first-order RC filter.
# physics_monitor_tick_row defines the exact white-noise update.
# physics_front_end_flicker_coefficients builds the slower correlated noise.
# laser RIN is applied upstream in mrm.plant.laser, so its effects reach the rings through their shared optical input.
# tick k integrates interval [k, k+1).
# an integrate-and-dump sample at tick s covers (s-W, s], where W is the window in ticks.
# it is formed at the end of interval s-1 and released when now >= s + ADC latency.
# the front-end window and ADC delay belong here.
# no extra controller delay is applied here.
# noise draws use the counter RNG with world seed, stream, channel, sample tick, and slot.
# TIA and flicker use adc_monitor.
# shot noise uses shot_noise independently.
# quantizer INL and DNL use device-seed streams and converter indices.
# shared converters share those errors.
# resetting a noise seed does not redraw hardware.
# reference taps use a separate stream and slot offset.
# temperature sensors use adc_temp, and readback adc_readback.
# units are W, A, K, s, Hz, and one-sided noise PSD in A^2/Hz.
# kernels hold int64 codes.
# Python banks cast released arrays to channel dtypes.
# B denotes worlds, N rings, S temperature sensors, and J flicker poles.
# row kernels process one world.
# parallel kernels produce the same draws for any thread count.
# sources - docs/research/02_materials.md and docs/research/03_mrm_compact_models.md.
# front-end timing examples come from patent US11409045, documented in docs/research/01_lightmatter_public.md.

# ADC layouts, sensor conventions, noise slots, and published hardware examples.
from mrm.plant.sensors.constants import (
    ADC_REF_MONITOR_PD, ADC_REF_PACKAGE_BASE, ADC_REF_SITES, ADC_REF_T_K_DEFAULT, AFE_INTEGRATE_DUMP,
    AFE_RC, AFE_TYPES, FAULT_ADC_DROP, FAULT_ADC_SATURATE, FAULT_ADC_STUCK, FAULT_DAC_GLITCH, NPR, NPW,
    NSF, NSI, N_FLICKER_COEF, PAT2_C_INT_F, PAT2_T_INT_S, PAT2_V_REF_V, PR_ADC_UNIT, PR_BG, PR_GAIN_ERR,
    PR_IBASE, PR_INL_BOW, PR_OFFSET, PR_RESP, PW_A_TICK, PW_DARK_EA, PW_DARK_I0, PW_DARK_T0, PW_DNL,
    PW_DT, PW_GAIN_SCALE, PW_LSB, PW_MU, PW_S_TIA, PW_TEMPCO, PW_T_REF, REF_TAP_SLOT_BASE,
    SAMPLE_CODE_MASK, SAMPLE_DROPPED, SAMPLE_FLAG_SHIFT, SAMPLE_INVALID, SAMPLE_OVERRANGE,
    TEMP_SENSOR_TYPES,
)

# Convert detector current into ADC codes, including dark current and converter error.
from mrm.plant.sensors.conversion import (
    helper_per_world_readback_setting, helper_round_to_unsigned_code, helper_scalar_readback_setting,
    physics_adc_transition_threshold, physics_integrated_noise_decay, physics_photodiode_dark_current,
    physics_quantize_adc_input,
)

# Advance each correlated noise pole and initialize its stationary state.
from mrm.plant.sensors.flicker_state import (
    assembly_stationary_flicker_state, physics_update_flicker_poles,
)

# Integrate photocurrent and form ADC samples in each world.
from mrm.plant.sensors.monitor_step import (
    physics_monitor_bank_tick, physics_monitor_tick_row, physics_parallel_monitor_bank_tick,
)

# Deliver completed monitor samples and predict level statistics for the bit sampler.
from mrm.plant.sensors.monitor_samples import (
    io_release_monitor_row, io_release_monitor_samples, physics_monitor_level_statistics_row,
)

# Sample, quantize and deliver temperature sensor readings.
from mrm.plant.sensors.temperature_step import (
    NTP, io_release_temperature_row, io_release_temperature_samples, physics_temperature_sensor_tick,
    physics_temperature_sensor_tick_row,
)

# Sample and deliver voltage and current readbacks from the heater driver.
from mrm.plant.sensors.readback_step import (
    io_release_heater_readback_row, io_release_heater_readbacks, physics_heater_readback_tick,
    physics_heater_readback_tick_row,
)

# Translate scenario faults into ADC flags and heater register disturbances.
from mrm.plant.sensors.faults import (
    packing_device_fault_flags, packing_ring_fault_flags, physics_dac_glitch_codes,
    physics_dac_glitch_row,
)

# Realize a flicker noise spectrum through the installed front-end filter.
from mrm.plant.sensors.flicker_spectrum import (
    helper_integrated_ou_variance_factor, helper_two_state_noise_factor,
    packing_flicker_coefficient_tables, physics_flicker_pole_spectrum, physics_flicker_spectral_density,
    physics_front_end_flicker_coefficients, physics_integrating_flicker_coefficients,
    physics_rc_flicker_coefficients,
)

# Shape per-device sensor settings and convert analog limits into converter settings.
from mrm.plant.sensors.settings import (
    assembly_sensor_stream_keys, helper_adc_storage_type, packing_ring_parameter_array,
    packing_world_parameter_array, physics_device_converter_bow, physics_integrator_full_scale_current,
)

# Resolve optical monitor hardware, gains and noise from the realized device.
from mrm.plant.sensors.monitor_hardware import (
    MonitorHw,
)

# Maintain and deliver sampled optical monitor readings.
from mrm.plant.sensors.monitor import (
    MonitorBank, MonitorRelease,
)

# Construct temperature sensors with their own bias, gain and sampling clock.
from mrm.plant.sensors.temperature import (
    TempSensorBank, TempSensorsHw, helper_sensor_adc_width, helper_sensor_zero_temperature,
)

# Construct the heater voltage and current readback hardware and buffers.
from mrm.plant.sensors.readback import (
    ReadbackBank, ReadbackHw,
)

# Combine installed sensors into the readings released at the controller edge.
from mrm.plant.sensors.bank import (
    SensingBank,
)

__all__ = [
    'AFE_RC', 'AFE_INTEGRATE_DUMP', 'AFE_TYPES', 'FAULT_ADC_DROP', 'FAULT_ADC_STUCK',
    'FAULT_ADC_SATURATE', 'FAULT_DAC_GLITCH', 'SAMPLE_OVERRANGE', 'SAMPLE_INVALID', 'SAMPLE_DROPPED',
    'SAMPLE_FLAG_SHIFT', 'SAMPLE_CODE_MASK', 'TEMP_SENSOR_TYPES', 'N_FLICKER_COEF', 'PR_RESP', 'PR_BG',
    'PR_IBASE', 'PR_GAIN_ERR', 'PR_OFFSET', 'PR_INL_BOW', 'PR_ADC_UNIT', 'NPR', 'PW_GAIN_SCALE',
    'PW_DARK_I0', 'PW_DARK_T0', 'PW_DARK_EA', 'PW_S_TIA', 'PW_LSB', 'PW_TEMPCO', 'PW_T_REF', 'PW_DNL',
    'PW_A_TICK', 'PW_MU', 'PW_DT', 'NPW', 'ADC_REF_SITES', 'ADC_REF_PACKAGE_BASE', 'ADC_REF_MONITOR_PD',
    'REF_TAP_SLOT_BASE', 'PAT2_T_INT_S', 'PAT2_C_INT_F', 'PAT2_V_REF_V', 'ADC_REF_T_K_DEFAULT',
    'physics_photodiode_dark_current', 'physics_quantize_adc_input', 'physics_update_flicker_poles',
    'physics_monitor_tick_row', 'physics_monitor_bank_tick', 'physics_parallel_monitor_bank_tick',
    'io_release_monitor_row', 'io_release_monitor_samples', 'physics_monitor_level_statistics_row',
    'physics_temperature_sensor_tick_row', 'physics_temperature_sensor_tick',
    'io_release_temperature_row', 'io_release_temperature_samples', 'physics_heater_readback_tick_row',
    'physics_heater_readback_tick', 'io_release_heater_readback_row', 'io_release_heater_readbacks',
    'physics_dac_glitch_row', 'physics_dac_glitch_codes', 'packing_ring_fault_flags',
    'packing_device_fault_flags', 'physics_flicker_pole_spectrum', 'physics_flicker_spectral_density',
    'physics_integrating_flicker_coefficients', 'physics_rc_flicker_coefficients',
    'physics_front_end_flicker_coefficients', 'physics_device_converter_bow', 'helper_adc_storage_type',
    'physics_integrator_full_scale_current', 'assembly_sensor_stream_keys', 'MonitorHw', 'MonitorBank',
    'MonitorRelease', 'TempSensorsHw', 'TempSensorBank', 'ReadbackHw', 'ReadbackBank', 'SensingBank',
    'NSF', 'NSI', 'helper_per_world_readback_setting', 'helper_scalar_readback_setting',
    'physics_integrated_noise_decay', 'helper_round_to_unsigned_code',
    'physics_adc_transition_threshold', 'assembly_stationary_flicker_state', 'NTP',
    'helper_integrated_ou_variance_factor', 'helper_two_state_noise_factor',
    'packing_flicker_coefficient_tables', 'packing_ring_parameter_array',
    'packing_world_parameter_array', 'helper_sensor_adc_width', 'helper_sensor_zero_temperature',
]
