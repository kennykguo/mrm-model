# Construct and run a compiled controller using the same observation and action layout.
from __future__ import annotations

from collections.abc import Callable, Sequence

import numba as nb
import numpy as np
from numba.core.dispatcher import Dispatcher

from mrm.control.interface.facts import (
    SCHEDULES,
)
from mrm.control.interface.observations import (
    Observation,
)
from mrm.control.interface.packet_fields import (
    SPEC_F_ADC_RATE_HZ,
    SPEC_F_HEADER,
    SPEC_F_PERIOD_S,
    SPEC_F_TICK_S,
    SPEC_I_ABI_VERSION,
    SPEC_I_ACT_SIZE,
    SPEC_I_ACT_TABLE,
    SPEC_I_ADC_BITS,
    SPEC_I_ADC_LATENCY_TICKS,
    SPEC_I_ADC_PERIOD_TICKS,
    SPEC_I_ADC_WINDOW_TICKS,
    SPEC_I_BIAS_BITS,
    SPEC_I_BIAS_LATENCY_TICKS,
    SPEC_I_BIAS_MAX,
    SPEC_I_HEADER,
    SPEC_I_HEATER_BITS,
    SPEC_I_HEATER_LATENCY_TICKS,
    SPEC_I_HEATER_MAX,
    SPEC_I_HEATER_MIN,
    SPEC_I_LATENCY_TICKS,
    SPEC_I_M,
    SPEC_I_N_ACT_IDS,
    SPEC_I_N_BATCH,
    SPEC_I_N_LINES,
    SPEC_I_N_OBS_IDS,
    SPEC_I_N_RINGS,
    SPEC_I_N_TEMP,
    SPEC_I_N_USER,
    SPEC_I_N_USER_F,
    SPEC_I_NEW_TABLE,
    SPEC_I_OBS_SIZE,
    SPEC_I_OBS_TABLE,
    SPEC_I_PERIOD_TICKS,
    SPEC_I_PHASE_TICKS,
    SPEC_I_SCHEDULE,
    SPEC_I_TICK_JITTER_TICKS,
    SPEC_I_USER,
)
from mrm.control.interface.specification import (
    ControllerSpec,
)


# pack hardware facts, channel positions, and settings for compiled init().
# return integer and float arrays.
# the integer array holds the SPEC_I_* header, sensor positions, new-sample flag positions, actuator positions, and integer settings.
# the float array holds the SPEC_F_* header followed by float settings.
# a position is an array index.
def packing_controller_spec_arrays(
    spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    params_i64: Sequence[int] = (),
    params_f64: Sequence[float] = (),
    latency_ticks: int = 0,
) -> tuple[
    np.ndarray,
    np.ndarray,
]:
    layout = spec.layout
    sensor_offsets, new_sample_offsets, actuator_offsets = (
        layout.packing_sensor_offsets(),
        layout.packing_arrival_offsets(),
        layout.packing_actuator_offsets(),
    )
    integer_parameters = np.asarray(params_i64, dtype=np.int64).ravel()
    float_parameters = np.asarray(params_f64, dtype=np.float64).ravel()
    sensor_table_start = SPEC_I_HEADER
    new_sample_table_start = sensor_table_start + sensor_offsets.size
    actuator_table_start = new_sample_table_start + new_sample_offsets.size
    user_parameters_start = actuator_table_start + actuator_offsets.size
    integer_spec = np.zeros(user_parameters_start + integer_parameters.size, dtype=np.int64)
    integer_spec[SPEC_I_ABI_VERSION] = layout.version
    integer_spec[SPEC_I_N_BATCH] = spec.n_batch
    integer_spec[SPEC_I_N_RINGS] = spec.n_rings
    integer_spec[SPEC_I_N_LINES] = spec.n_lines
    integer_spec[SPEC_I_M] = spec.samples_per_step
    integer_spec[SPEC_I_PERIOD_TICKS] = spec.period_ticks
    integer_spec[SPEC_I_LATENCY_TICKS] = int(latency_ticks)
    integer_spec[SPEC_I_OBS_SIZE] = layout.obs_size
    integer_spec[SPEC_I_ACT_SIZE] = layout.act_size
    integer_spec[SPEC_I_N_OBS_IDS] = layout.n_obs_ids
    integer_spec[SPEC_I_N_ACT_IDS] = layout.n_act_ids
    integer_spec[SPEC_I_OBS_TABLE] = sensor_table_start
    integer_spec[SPEC_I_NEW_TABLE] = new_sample_table_start
    integer_spec[SPEC_I_ACT_TABLE] = actuator_table_start
    integer_spec[SPEC_I_USER] = user_parameters_start
    integer_spec[SPEC_I_N_USER] = integer_parameters.size
    integer_spec[SPEC_I_N_USER_F] = float_parameters.size
    integer_spec[SPEC_I_ADC_PERIOD_TICKS] = spec.adc.period_ticks
    integer_spec[SPEC_I_ADC_LATENCY_TICKS] = spec.adc.latency_ticks
    integer_spec[SPEC_I_ADC_BITS] = spec.adc.bits
    integer_spec[SPEC_I_HEATER_BITS] = spec.heater_dac.bits
    integer_spec[SPEC_I_HEATER_MIN] = spec.heater_dac.code_min
    integer_spec[SPEC_I_HEATER_MAX] = spec.heater_dac.code_max
    integer_spec[SPEC_I_BIAS_BITS] = spec.bias_dac.bits
    integer_spec[SPEC_I_N_TEMP] = len(spec.temp_sensors)
    integer_spec[SPEC_I_SCHEDULE] = SCHEDULES.index(spec.schedule)
    integer_spec[SPEC_I_PHASE_TICKS] = spec.phase_ticks
    integer_spec[SPEC_I_BIAS_MAX] = spec.bias_dac.code_max
    integer_spec[SPEC_I_HEATER_LATENCY_TICKS] = spec.heater_dac.latency_ticks
    integer_spec[SPEC_I_BIAS_LATENCY_TICKS] = spec.bias_dac.latency_ticks
    integer_spec[SPEC_I_ADC_WINDOW_TICKS] = spec.adc.integration_window_ticks
    integer_spec[SPEC_I_TICK_JITTER_TICKS] = spec.tick_jitter_ticks
    integer_spec[sensor_table_start:new_sample_table_start] = sensor_offsets
    integer_spec[new_sample_table_start:actuator_table_start] = new_sample_offsets
    integer_spec[actuator_table_start:user_parameters_start] = actuator_offsets
    integer_spec[user_parameters_start:] = integer_parameters
    float_spec = np.zeros(SPEC_F_HEADER + float_parameters.size, dtype=np.float64)
    float_spec[SPEC_F_TICK_S] = spec.tick_s
    float_spec[SPEC_F_PERIOD_S] = spec.helper_period_s
    float_spec[SPEC_F_ADC_RATE_HZ] = spec.adc.rate_hz
    float_spec[SPEC_F_HEADER:] = float_parameters
    return (
        integer_spec,
        float_spec,
    )


# run step_fn for each world's parameter, state, observation, and command arrays.
@nb.njit
def helper_run_compiled_step_for_each_world(
    step_fn,
    p_i64,
    p_f64,
    s_i64,
    s_f64,
    obs_i64,
    act_i64,
) -> None:  # return = None - run step_fn for each world's parameter, state, observation, and command arrays - type None
    for world_index in range(obs_i64.shape[0]):
        step_fn(
            p_i64[world_index],
            p_f64[world_index],
            s_i64[world_index],
            s_f64[world_index],
            obs_i64[world_index],
            act_i64[world_index],
        )


# Require a one-dimensional array with the exact requested data type - do not silently cast.
def _validation_flat_array(
    values,
    dtype,
    array_name: str,
) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1 or array.dtype != dtype:
        raise TypeError(
            f"compiled init must return 1-D {np.dtype(dtype).name} arrays; {array_name} is "
            f"{array.dtype} with shape {array.shape}"
        )
    return array


# run a controller through the compiled array interface or the normal Python interface.
# init_fn(spec_i64, spec_f64) returns four one-dimensional arrays - integer parameters, float parameters, integer state, and float state.
# step_fn(p_i64, p_f64, s_i64, s_f64, obs_i64, act_i64) updates state and writes command codes.
# Here p means parameters, s means state, i64 means int64, and f64 means float64.
# Parameters are read-only by contract - each world has its own state.
# reset(spec) packs the interface, calls init_fn(), and copies its arrays to every world.
# step(obs) packs measurements, calls step_fn() for each world, and unpacks the commands.
# the simulator can call the same compiled functions directly inside its tick loop.
# use exposed .applied readbacks when available, otherwise each channel's initial setting.
# Omitted commands keep their previous values.
# Commands remain signed int64 until validation, so an invalid negative command can be clipped instead of wrapping into a large unsigned code.
# params_i64 and params_f64 supply controller settings.
# Optional fast_fn processes monitor sample blocks with the fast-kernel layout described below the specification header.
class CompiledController:

    def __init__(
        self: CompiledController,  # self = controller (mixed units) - kernel callbacks and the arrays carrying each world’s controller state - type CompiledController
        name: str,
        init_fn: Callable,
        step_fn: Callable,
        *,
        params_i64: Sequence[int] = (),
        params_f64: Sequence[float] = (),
        latency_ticks: int = 0,
        fast_fn: Callable | None = None,
    ) -> None:
        self.name = name
        self.init_fn = init_fn
        self.step_fn = step_fn
        self.fast_kernel = fast_fn
        self.params_i64 = np.asarray(params_i64, dtype=np.int64).ravel()
        self.params_f64 = np.asarray(params_f64, dtype=np.float64).ravel()
        self.latency_ticks = int(latency_ticks)
        self.spec: ControllerSpec | None = None
        self.spec_i64 = self.spec_f64 = None
        self.state: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self.act: np.ndarray | None = None
        self._act_synced = False

    # (B, act_size) int64 filled with each controller-bound actuator's init value.
    def packing_initial_actions(
        self: CompiledController,  # self = controller (mixed units) - kernel callbacks and the arrays carrying each world’s controller state - type CompiledController
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> np.ndarray:
        initial_commands = np.zeros((spec.n_batch, spec.layout.act_size), dtype=np.int64)
        for actuator_field in spec.layout.act:
            initial_commands[:, actuator_field.offset : actuator_field.offset + actuator_field.size] = (
                spec.channels[actuator_field.name].init
            )
        return initial_commands

    # pack the interface, initialize controller arrays, and give every world its own copy.
    def reset(
        self: CompiledController,  # self = controller (mixed units) - kernel callbacks and the arrays carrying each world’s controller state - type CompiledController
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> None:  # return = None - pack the interface, initialize controller arrays, and give every world its own copy - type None
        self.spec = spec
        self.spec_i64, self.spec_f64 = packing_controller_spec_arrays(
            spec, self.params_i64, self.params_f64, self.latency_ticks
        )
        initial_arrays = self.init_fn(self.spec_i64, self.spec_f64)
        if not isinstance(initial_arrays, tuple) or len(initial_arrays) != 4:
            raise TypeError(f"{self.name}: init must return (p_i64, p_f64, s_i64, s_f64)")
        integer_parameters, float_parameters, integer_state, float_state = (
            _validation_flat_array(initial_arrays[0], np.int64, "p_i64"),
            _validation_flat_array(initial_arrays[1], np.float64, "p_f64"),
            _validation_flat_array(initial_arrays[2], np.int64, "s_i64"),
            _validation_flat_array(initial_arrays[3], np.float64, "s_f64"),
        )
        world_count = spec.n_batch
        self.state = (
            np.tile(integer_parameters, (world_count, 1)),
            np.tile(float_parameters, (world_count, 1)),
            np.tile(integer_state, (world_count, 1)),
            np.tile(float_state, (world_count, 1)),
        )
        self.act = self.packing_initial_actions(spec)
        self._act_synced = False

    # pack measurements, update each world's compiled controller, and return actuator arrays.
    def step(
        self: CompiledController,  # self = controller (mixed units) - kernel callbacks and the arrays carrying each world’s controller state - type CompiledController
        obs: Observation,
    ) -> dict[str, np.ndarray]:
        spec = self.spec
        if spec is None or self.state is None:
            raise RuntimeError(f"{self.name}: call reset(spec) first")
        if not self._act_synced:  # start from the latched DAC registers when they are observable
            for actuator_field in spec.layout.act:
                readback_channel = actuator_field.name + ".applied"
                if readback_channel in obs.sensors:
                    self.act[:, actuator_field.offset : actuator_field.offset + actuator_field.size] = (
                        np.asarray(obs.sensors[readback_channel]).reshape(spec.n_batch, -1)
                    )
            self._act_synced = True
        obs_i64 = spec.layout.packing_observations(obs.tick, obs.sensors, obs.new, obs.helper_active_ring)
        integer_parameters, float_parameters, integer_state, float_state = self.state
        if isinstance(self.step_fn, Dispatcher):
            helper_run_compiled_step_for_each_world(
                self.step_fn,
                integer_parameters,
                float_parameters,
                integer_state,
                float_state,
                obs_i64,
                self.act,
            )
        else:  # a plain Python step function (or NUMBA_DISABLE_JIT=1)
            for world_index in range(spec.n_batch):
                self.step_fn(
                    integer_parameters[world_index],
                    float_parameters[world_index],
                    integer_state[world_index],
                    float_state[world_index],
                    obs_i64[world_index],
                    self.act[world_index],
                )
        # keep signed int64 until ActionValidator can clip and count commands outside the channel limits casting now could wrap -5 to 65531 for a uint16 heater
        return spec.layout.packing_action_views(self.act, cast=False)
