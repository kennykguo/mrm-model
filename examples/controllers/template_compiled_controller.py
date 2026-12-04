"""Template: a compiled controller (flat int64 array interface) with an optional fast_kernel.

``init(spec_i64, spec_f64) -> (p_i64, p_f64, s_i64, s_f64)`` and ``step(p_i64, p_f64, s_i64, s_f64, obs_i64,
act_i64)`` are numba functions; ``CompiledController`` packages them and also runs them on the Python path, so the
same controller works in the engine's compiled loop and in a Python harness. Channels are found by id, never by a
hard-coded offset: ``api.helper_sensor_channel_offset(spec_i64, int(ObsId.X))``,
``api.helper_actuator_channel_offset(spec_i64, int(ActId.X))``. Your own parameters come after the spec header
(``api.helper_integer_controller_parameter(spec_i64, k)`` / ``api.helper_float_controller_parameter(spec_f64, k)``).
Everything must also run under NUMBA_DISABLE_JIT=1.

The example is the same integral lock as template_python_controller.py. The full compiled baselines are
``mrm/control/baselines/proportional_integral/compiled.py`` (packing_pi_lock_initial_arrays /
helper_pi_lock_compiled_step), ``dither_lockin_compiled.py`` (packing_dither_lockin_initial_arrays /
helper_dither_lockin_compiled_step) and, with a fast kernel, ``bias_dither.py``
(packing_bias_dither_initial_arrays / helper_bias_dither_compiled_step / helper_bias_dither_fast_kernel).

fast_kernel signature (optional): ``fast(p_i64, p_f64, s_i64, s_f64, fobs, fact)`` with
``fobs = [tick, N, new[N], code[N], sample_tick[N]]`` (one released monitor sample per ring) and
``fact = [heater_offset[N], bias_offset[N]]`` (codes added to the latched commands before the DAC FIFO). It shares the
state arrays with ``step``. Pass it to ``CompiledController(..., fast_fn=fast)``.
"""
from __future__ import annotations

import numba as nb
import numpy as np

from mrm.control import api
from mrm.control.api import CompiledController
from mrm.core.channels import ActId, ObsId

_LATEST, _APPLIED, _HEATER = int(ObsId.TX_MONITOR_LATEST), int(ObsId.TX_HEATER_APPLIED), int(ActId.TX_HEATER)

# slots of the packed integer parameters p_i64.
_IP_N_RINGS = 0         # ring count
_IP_MONITOR = 1         # offset of the held monitor code, one per ring
_IP_APPLIED = 2         # offset of the latched heater register (warm start), negative when hidden
_IP_HEATER = 3          # offset of the heater command, one per ring
_IP_CODE_MIN = 4        # lowest heater code
_IP_CODE_MAX = 5        # highest heater code

# slots of the packed float parameters p_f64.
_FP_PEAK = 0            # peak monitor code
_FP_FRACTION = 1        # tunable target-fraction hyperparameter
_FP_K_I = 2             # k_i (codes per step per unit normalized error)


# compiled init - look up the channel offsets and lock settings, then allocate the first-step flag and heater state.
# axes - N = rings.
@nb.njit(cache=True)
def packing_my_lock_initial_arrays(
    spec_i64: np.ndarray,  # spec_i64 = spec_i (mixed units) - packed integer interface header, channel offsets and user integers - type int64 ndarray, length of the packed integer spec
    spec_f64: np.ndarray,  # spec_f64 = spec_f (mixed units) - packed float interface header followed by the user floats - type float64 ndarray, length of the packed float spec
) -> tuple[
    np.ndarray,  # return[0] = p_i64 (mixed units) - ring count, three channel offsets, then the lowest and highest heater code - type int64 ndarray, length 6
    np.ndarray,  # return[1] = p_f64 (mixed units) - peak monitor code, target fraction and integral gain - type float64 ndarray, length 3
    np.ndarray,  # return[2] = s_i64 (1) - first-step flag, 1 until the first step has run - type int64 ndarray, length 1
    np.ndarray,  # return[3] = s_f64 (heater codes) - unrounded heater command of each ring - type float64 ndarray, length N
]:
    # channels are found by id, so the same code runs whatever the channel order of the experiment.
    n_rings = spec_i64[api.SPEC_I_N_RINGS]
    p_i64 = np.zeros(6, dtype=np.int64)
    p_i64[_IP_N_RINGS] = n_rings
    p_i64[_IP_MONITOR] = api.helper_sensor_channel_offset(spec_i64, _LATEST)
    p_i64[_IP_APPLIED] = api.helper_sensor_channel_offset(spec_i64, _APPLIED)
    p_i64[_IP_HEATER] = api.helper_actuator_channel_offset(spec_i64, _HEATER)
    # the heater DAC limits come from the spec header.
    p_i64[_IP_CODE_MIN] = spec_i64[api.SPEC_I_HEATER_MIN]
    p_i64[_IP_CODE_MAX] = spec_i64[api.SPEC_I_HEATER_MAX]
    # the user floats keep the order of params_f64 given to CompiledController.
    p_f64 = np.zeros(3)
    p_f64[_FP_PEAK] = api.helper_float_controller_parameter(spec_f64, 0)
    p_f64[_FP_FRACTION] = api.helper_float_controller_parameter(spec_f64, 1)
    p_f64[_FP_K_I] = api.helper_float_controller_parameter(spec_f64, 2)
    # the flag starts at 1 so the first step loads the heater state from the latched register.
    s_i64 = np.ones(1, dtype=np.int64)
    s_f64 = np.zeros(n_rings)
    return (
        p_i64,
        p_f64,
        s_i64,
        s_f64,
    )


# compiled step - move each ring's heater code in proportion to its normalized monitor error and write the commands.
# axes - N = rings.
@nb.njit(cache=True)
def helper_my_lock_compiled_step(
    p_i64: np.ndarray,  # p_i64 = p_i (mixed units) - ring count, three channel offsets, then the lowest and highest heater code - type int64 ndarray, length 6
    p_f64: np.ndarray,  # p_f64 = p_f (mixed units) - peak monitor code, target fraction and integral gain - type float64 ndarray, length 3
    s_i64: np.ndarray,  # s_i64 = s_i (1) - first-step flag, cleared by this call - type int64 ndarray, length 1
    s_f64: np.ndarray,  # s_f64 = s_f (heater codes) - unrounded heater command of each ring, updated in place - type float64 ndarray, length N
    obs_i64: np.ndarray,  # obs_i64 = obs (codes) - packed observation of one world, read at the channel offsets - type int64 ndarray, length of the packed observation
    act_i64: np.ndarray,  # act_i64 = act (codes) - packed commands of one world, written at the heater offset - type int64 ndarray, length of the packed action
) -> None:  # return = None - updates s_i64 and s_f64 and writes one heater code per ring into act_i64 - type None
    # every ring runs the same integral lock on its own monitor code.
    for ring in range(p_i64[_IP_N_RINGS]):
        # the first step starts from the heater code already applied to the device.
        if s_i64[0] == 1:
            # a negative offset means the applied-code channel is hidden, so start from the lowest heater code.
            s_f64[ring] = float(obs_i64[p_i64[_IP_APPLIED] + ring]) if p_i64[_IP_APPLIED] >= 0 else float(p_i64[_IP_CODE_MIN])
        # normalized error = (monitor code - fraction * peak code) / peak code.
        error = (float(obs_i64[p_i64[_IP_MONITOR] + ring]) - p_f64[_FP_FRACTION] * p_f64[_FP_PEAK]) / p_f64[_FP_PEAK]
        # red of the laser, a monitor above the target means the resonance is too close to the line - more heat moves it further red.
        proposed_code = s_f64[ring] + p_f64[_FP_K_I] * error
        # keep the stored command inside the heater DAC range so it cannot wind up past a rail.
        s_f64[ring] = min(max(proposed_code, float(p_i64[_IP_CODE_MIN])), float(p_i64[_IP_CODE_MAX]))
        act_i64[p_i64[_IP_HEATER] + ring] = np.int64(np.rint(s_f64[ring]))
    s_i64[0] = 0


# a CompiledController ready for mrm.sim.runner.physics_run_scenario(..., controller=...).
def assembly_my_compiled_lock(
    peak_codes: float = 58000.0,  # peak_codes = peak (ADC codes) - peak monitor reading measured earlier and supplied to this controller - type float
    fraction: float = 0.7,  # fraction = fraction (1) - tunable target as a fraction of the peak, default 70%, not a physical constant - type float
    k_i_codes: float = 400.0,  # k_i_codes = k_i (heater codes per step) - heater correction per unit normalized error - type float
) -> CompiledController:  # return = controller (mixed units) - the compiled integral lock named my_compiled_lock - type CompiledController
    # params_f64 fixes the order in which packing_my_lock_initial_arrays reads the three settings.
    return CompiledController(
        "my_compiled_lock",
        packing_my_lock_initial_arrays,
        helper_my_lock_compiled_step,
        params_f64=[peak_codes, fraction, k_i_codes],
    )
