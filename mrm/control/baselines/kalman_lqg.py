# estimate thermal state and disturbances, then regulate heater code with nominal-model LQG.
# assembly_lqg_design builds steady-state Kalman and LQR gains from control.models.assembly_linear_bank_models.
# KalmanLQG measures, corrects its estimate, selects a command, and predicts the next state.
# CompiledLqg implements warm-start lock only.
# MPC reuses the estimator with a constrained control law.
# model_nominal knowledge is required.
# use unsampled design with nominal uncertainty and no variation.
# never read Truth or sampled device parameters.
# thermal states, commands waiting in the fractional delay line, disturbance d in pm, and optionally its rate in pm/ms.
# commands in flight are known states, so prediction accounts for loop delay.
# the disturbance/rate pair lets the nominal regulator reject steps and ramps without steady error.
# a bad/missing/clipped sample skips measurement correction.
# prediction and lock commands continue.
# 'warm' assumes a ring near target on its stable branch and initializes from the first valid sample.
# probe_peak optionally measures the peak for signal-scale normalization before lock.
# 'cold' ramps toward nominal heater code plus margin, then probes and returns to the stable flank.
# this one-time acquisition does not arbitrate foreign lines.
# it does not run again after a later loss.
# see Acquisition/_helper_acquisition_step for transition details and KalmanLQG for setpoint limitations.
# only simultaneous controller scheduling is supported.
# tests are in test_ctrl_c_kalman_lqg.py.
from __future__ import annotations

from mrm.control.baselines.lqg.acquisition import (
    Acquisition,
)
from mrm.control.baselines.lqg.compiled import (
    _APPLIED,
    _COUNT,
    _H_CODE_MAX,
    _H_CODE_MIN,
    _H_LATEST,
    _H_NZ,
    _HEATER,
    _IP_M,
    _IP_MODE,
    _IP_N_RINGS,
    _IP_NZ,
    _IP_OFF_APPLIED,
    _IP_OFF_COUNT,
    _IP_OFF_HEATER,
    _IP_OFF_OVER,
    _IP_OFF_SAMPLES,
    _IP_OFF_VALID,
    _N_IP,
    _N_OP,
    _OP_U0,
    _OP_Y0,
    _OVER,
    _S_INNOV,
    _S_U,
    _SAMPLES,
    _VALID,
    CompiledLqg,
    assembly_compiled_kalman_lqg,
    packing_lqg_initial_arrays,
    helper_lqg_compiled_step,
)
from mrm.control.baselines.lqg.design import (
    _PM,
    ST_FAIL,
    ST_INIT,
    ST_LOCK,
    ST_PROBE,
    ST_RAMP,
    ST_RELOCK,
    LqgDesign,
    physics_closed_loop_spectral_radius,
    assembly_lqg_design,
)
from mrm.control.baselines.lqg.observer import (
    KalmanLQG,
)
from mrm.control.registry import assembly_register_controller

__all__ = [
    'Acquisition',
    'CompiledLqg',
    'KalmanLQG',
    'LqgDesign',
    'ST_FAIL',
    'ST_INIT',
    'ST_LOCK',
    'ST_PROBE',
    'ST_RAMP',
    'ST_RELOCK',
    '_APPLIED',
    '_COUNT',
    '_HEATER',
    '_H_CODE_MAX',
    '_H_CODE_MIN',
    '_H_LATEST',
    '_H_NZ',
    '_IP_M',
    '_IP_MODE',
    '_IP_NZ',
    '_IP_N_RINGS',
    '_IP_OFF_APPLIED',
    '_IP_OFF_COUNT',
    '_IP_OFF_HEATER',
    '_IP_OFF_OVER',
    '_IP_OFF_SAMPLES',
    '_IP_OFF_VALID',
    '_N_IP',
    '_N_OP',
    '_OP_U0',
    '_OP_Y0',
    '_OVER',
    '_PM',
    '_SAMPLES',
    '_S_INNOV',
    '_S_U',
    '_VALID',
    'physics_closed_loop_spectral_radius',
    'assembly_compiled_kalman_lqg',
    'assembly_lqg_design',
    'packing_lqg_initial_arrays',
    'helper_lqg_compiled_step',
]


assembly_register_controller("kalman_lqg_c", CompiledLqg)
