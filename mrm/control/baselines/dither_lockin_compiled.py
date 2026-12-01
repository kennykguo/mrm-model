# compiled port of the heater-dither lock - the packed parameter and state layout, the init and step kernels and the compiled controller.
# helper_dither_lockin_compiled_step mirrors _helper_dither_ring_step in dither_lockin with identical arithmetic.
# units are codes and s.
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numba as nb
import numpy as np

from mrm.control import api
from mrm.control.api import CompiledController, ControllerSpec
from mrm.control.baselines.dither_lockin import (
    D_FAULT,
    D_LOCK,
    D_RECAPTURE,
    INFLECTION_SLOPE,
    INFLECTION_WIDTH,
    DitherLockin,
    _DitherParams,
    _helper_dither_telemetry,
    _validation_dither_params,
)
from mrm.control.baselines.pi_lock import _helper_broadcast_ring_table
from mrm.control.registry import assembly_register_controller
from mrm.core.channels import OBS_ACTIVE_RING, ActId, ObsId

__all__ = ["DitherLockinCompiled", "packing_dither_lockin_initial_arrays", "helper_dither_lockin_compiled_step"]


# compiled port - array layout

# p_i64, int parameters - the fixed slots, then the per-ring hand-off codes (N)
_IP_N_RINGS = 0          # N
_IP_M = 1                # most monitor samples per step
_IP_OFF_SAMPLES = 2      # offset of tx.monitor.samples in obs_i64
_IP_OFF_COUNT = 3        # offset of tx.monitor.count
_IP_OFF_VALID = 4        # offset of monitor_valid (-1 - not exposed)
_IP_OFF_APPLIED = 5      # offset of tx.heater.applied (-1 - not exposed)
_IP_OFF_HEATER = 6       # offset of the tx.heater command in act_i64
_IP_MODE = 7             # MODES value - the first of the user int parameters
_IP_PHASE_STEPS = 8      # h - steps per dither phase
_IP_BLANK = 9            # blocks discarded at the start of each phase
_IP_STAGGER = 10         # 1 - ring n starts at phase n mod 4
_IP_J = 11               # J - length of the fall-off history
_IP_HAS_INIT = 12        # 1 - the hand-off codes are given (init_codes) - 0 - read tx.heater.applied
_IP_INIT_CODES = 13      # the per-ring hand-off codes start here
_N_USER_I = 6            # user int parameters before the hand-off codes (mode .. has_init)

# p_f64, float parameters - the user floats, the code range, span
_FP_A = 0                # dither amplitude, codes
_FP_GAIN = 1
_FP_MAX_STEP = 2
_FP_FALL_FRAC = 3
_FP_REC_LEVEL = 4
_FP_GUARD = 5            # guard_codes
_FP_RECAP_STEP = 6
_FP_EPS_TOL = 7
_FP_REC_DROP = 8
_FP_CODE_LO = 9          # heater code range, from the spec
_FP_CODE_HI = 10
_FP_SPAN = 11            # recapture_span_codes (the last user float)
_N_USER_F = 9            # user float parameters before the code range (A .. rec_drop)

# s_i64, int state - [0 first] + one block of _IS_PER_RING slots per ring n at 1 + _IS_PER_RING n
_IS_STATE = 0            # st (D_*)
_IS_PHASE = 1            # dither phase 0..3
_IS_KPH = 2              # step within the phase
_IS_NACC = 3             # blocks accumulated in this phase
_IS_NPH = 4              # phases completed since the (re)start
_IS_CYCLES = 5           # complete cycles
_IS_LOCK_CNT = 6         # cycles within eps_tol
_IS_N_FALL = 7           # fall-offs seen
_IS_HIST_N = 8           # filled entries of the fall-off history
_IS_PER_RING = 9

# s_f64, float state - one block of R = _FS_HIST + J slots per ring n at n R
_FS_UC = 0               # centre code
_FS_Y = 1                # block mean of this step
_FS_ACC = 2              # sum of this phase's blocks
_FS_YPH0 = 3             # y_0 .. y_3 - phase means of the current cycle
_FS_YPH1 = 4
_FS_YPH2 = 5
_FS_YPH3 = 6
_FS_Y0 = 7               # DC level
_FS_S1 = 8               # slope, codes/code
_FS_S2 = 9               # curvature, codes/code^2
_FS_EPS = 10             # normalized error
_FS_W = 11               # half width in heater codes (inflection mode)
_FS_U_GUARD = 12         # guard code of RECAPTURE
_FS_Y_REF = 13           # DC level the fall-off and recapture tests refer to
_FS_Y_SEEN = 14          # largest monitor level in RECAPTURE past the guard
_FS_P2 = 15              # y'_2, y'_3 of the previous cycle
_FS_P3 = 16
_FS_HIST = 17            # then the fall-off history (J)

_SAMPLES, _COUNT = int(ObsId.TX_MONITOR_SAMPLES), int(ObsId.TX_MONITOR_COUNT)
_VALID, _APPLIED, _HEATER = int(ObsId.MONITOR_VALID), int(ObsId.TX_HEATER_APPLIED), int(ActId.TX_HEATER)


# compiled port - functions

# compiled init - the parameter arrays from the spec arrays and the user parameters, and the state.
@nb.njit(cache=True)
def packing_dither_lockin_initial_arrays(
    spec_i64: np.ndarray,  # spec_i64 = spec_i (mixed units) - packed integer interface header, channel offsets and user integers - type int64 ndarray, length of the packed integer spec
    spec_f64: np.ndarray,  # spec_f64 = spec_f (mixed units) - packed float interface header followed by the user floats - type float64 ndarray, length of the packed float spec
) -> tuple[
    np.ndarray,  # return[0] = p_i64 (mixed units) - fixed slots, user integers and per-ring hand-off codes - type int64 ndarray, length _IP_INIT_CODES + N
    np.ndarray,  # return[1] = p_f64 (mixed units) - user floats, heater code range and recapture span - type float64 ndarray, length _N_USER_F + 3
    np.ndarray,  # return[2] = s_i64 (1) - first flag followed by _IS_PER_RING integer slots per ring - type int64 ndarray, length 1 + _IS_PER_RING*N
    np.ndarray,  # return[3] = s_f64 (mixed units) - R float slots per ring, R = _FS_HIST + J - type float64 ndarray, length R*N
]:
    # fixed integer slots - ring count and samples per step.
    n = spec_i64[api.SPEC_I_N_RINGS]
    p = np.zeros(_IP_INIT_CODES + n, dtype=np.int64)
    p[_IP_N_RINGS] = n
    p[_IP_M] = spec_i64[api.SPEC_I_M]
    # channel offsets in the observation and command arrays, -1 for an optional channel not exposed.
    p[_IP_OFF_SAMPLES] = api.helper_sensor_channel_offset(spec_i64, _SAMPLES)
    p[_IP_OFF_COUNT] = api.helper_sensor_channel_offset(spec_i64, _COUNT)
    p[_IP_OFF_VALID] = api.helper_sensor_channel_offset(spec_i64, _VALID)
    p[_IP_OFF_APPLIED] = api.helper_sensor_channel_offset(spec_i64, _APPLIED)
    p[_IP_OFF_HEATER] = api.helper_actuator_channel_offset(spec_i64, _HEATER)
    # copy the user integers in their packed order.
    for k in range(_N_USER_I):
        p[_IP_MODE + k] = api.helper_integer_controller_parameter(spec_i64, k)          # mode, h, blank, stagger, J, has_init
    # the per-ring hand-off codes follow the user integers.
    for i in range(n):
        # ring i's hand-off code is user integer _N_USER_I + i and lands in slot _IP_INIT_CODES + i.
        p[_IP_INIT_CODES + i] = api.helper_integer_controller_parameter(spec_i64, _N_USER_I + i)
    # float parameters - user floats, then the code range and span.
    pf = np.zeros(_N_USER_F + 3)
    # copy the user floats in the order of DitherLockinCompiled.reset.
    for k in range(_N_USER_F):
        pf[k] = api.helper_float_controller_parameter(spec_f64, k)
    # heater code range from the spec, and the recapture span after the user floats.
    pf[_FP_CODE_LO] = spec_i64[api.SPEC_I_HEATER_MIN]
    pf[_FP_CODE_HI] = spec_i64[api.SPEC_I_HEATER_MAX]
    pf[_FP_SPAN] = api.helper_float_controller_parameter(spec_f64, _N_USER_F)
    # state starts with the first flag set and R = _FS_HIST + J float slots per ring.
    J = p[_IP_J]
    s_i = np.zeros(1 + _IS_PER_RING * n, dtype=np.int64)
    s_i[0] = 1
    s_f = np.zeros((_FS_HIST + J) * n)
    # every ring starts in LOCK.
    for i in range(n):
        # ring i's state slot lies in its integer block, after the first flag and the blocks of earlier rings.
        s_i[1 + _IS_PER_RING * i + _IS_STATE] = D_LOCK
    return (
        p,
        pf,
        s_i,
        s_f,
    )


# run the compiled twin of _helper_dither_ring_step without changing operation order.
# ring_ints and ring_floats view each ring's packed state.
# history views its fall history.
# phase selects one of four monitor means.
# the first complete cycle primes previous-cycle data.
@nb.njit(cache=True)
def helper_dither_lockin_compiled_step(
    p: np.ndarray,  # p = p_i64 (mixed units) - fixed slots, user integers and hand-off codes of one world - type int64 ndarray, length _IP_INIT_CODES + N
    pf: np.ndarray,  # pf = p_f64 (mixed units) - user floats, code range and span of one world - type float64 ndarray, length _N_USER_F + 3
    s: np.ndarray,  # s = s_i64 (1) - first flag and per-ring integer state, updated in place - type int64 ndarray, length 1 + _IS_PER_RING*N
    sf: np.ndarray,  # sf = s_f64 (mixed units) - per-ring float state and history, updated in place - type float64 ndarray, length R*N
    obs: np.ndarray,  # obs = obs_i64 (channel units) - packed observation of one world - type int64 ndarray, length of the observation layout
    act: np.ndarray,  # act = act_i64 (codes) - packed commands of one world, heater codes written in place - type int64 ndarray, length of the command layout
) -> None:  # return = None - updates the state and writes every ring's heater code - type None
    # unpack the integer settings - ring count, samples per step, mode and phase timing.
    n_r = p[_IP_N_RINGS]
    m_max = p[_IP_M]
    mode = p[_IP_MODE]
    phase_steps = p[_IP_PHASE_STEPS]
    blank = p[_IP_BLANK]
    # unpack the stagger flag, the fall-off history length J and the per-ring hand-off codes.
    stagger = p[_IP_STAGGER]
    J = p[_IP_J]
    init_codes = p[_IP_INIT_CODES:]
    # unpack the dither amplitude, gain, step limit and fall fraction.
    amplitude_codes = pf[_FP_A]
    gain = pf[_FP_GAIN]
    max_step = pf[_FP_MAX_STEP]
    fall_frac = pf[_FP_FALL_FRAC]
    # unpack the recapture settings and the lock tolerance.
    rec_level = pf[_FP_REC_LEVEL]
    guard = pf[_FP_GUARD]
    recap = pf[_FP_RECAP_STEP]
    eps_tol = pf[_FP_EPS_TOL]
    rec_drop = pf[_FP_REC_DROP]
    # heater code range, R = _FS_HIST + J float slots per ring, the first flag and the ring a round-robin step updates (-1 = every ring).
    lo = pf[_FP_CODE_LO]
    hi = pf[_FP_CODE_HI]
    R = _FS_HIST + J
    first = s[0] == 1
    active_ring = obs[OBS_ACTIVE_RING]
    # each ring runs its own state machine.
    for i in range(n_r):
        # integer_base and float_base locate this ring's packed state.
        integer_base = 1 + _IS_PER_RING * i
        float_base = i * R
        # ring_ints and ring_floats view this ring's integer and float slots, phase_means its four phase means and history its recent block means.
        ring_ints = s[integer_base:]
        ring_floats = sf[float_base:]
        phase_means = ring_floats[_FS_YPH0:]
        history = ring_floats[_FS_HIST:]
        # on the first step the centre starts from the hand-off code in LOCK.
        if first:
            # configured init_codes take precedence.
            if p[_IP_HAS_INIT] == 1:
                ring_floats[_FS_UC] = float(init_codes[i])
            # otherwise read tx.heater.applied when it is exposed.
            elif p[_IP_OFF_APPLIED] >= 0:
                # ring i's applied heater code lies i entries past the tx.heater.applied offset.
                ring_floats[_FS_UC] = float(obs[p[_IP_OFF_APPLIED] + i])
            else:
                # without either the centre starts at code zero.
                ring_floats[_FS_UC] = 0.0
            # every ring restarts in LOCK at its start phase.
            ring_ints[_IS_STATE] = D_LOCK
            # stagger starts each ring at phase ring%4.
            ring_ints[_IS_PHASE] = i % 4 if stagger == 1 else 0
            ring_ints[_IS_KPH] = 0
            ring_ints[_IS_NPH] = 0
        # a block is usable when it holds samples and is not flagged invalid.
        sample_count = obs[p[_IP_OFF_COUNT] + i]
        ok = sample_count > 0
        # an exposed monitor_valid of zero marks the block invalid.
        if p[_IP_OFF_VALID] >= 0 and obs[p[_IP_OFF_VALID] + i] == 0:
            ok = False
        # a round-robin step updates only its active ring, so the other rings hold state.
        if active_ring >= 0 and active_ring != i:
            ok = False
        # invalid/inactive samples hold state.
        if ok:
            acc_y = 0.0
            # sum this ring's samples, stored m_max apart per ring.
            for m in range(sample_count):
                # sample m of ring i lies i*m_max + m entries past the tx.monitor.samples offset.
                acc_y += float(obs[p[_IP_OFF_SAMPLES] + i * m_max + m])
            # block mean y in monitor codes.
            y = acc_y / sample_count
            ring_floats[_FS_Y] = y
            # history_count recent block means of this ring are stored.
            history_count = ring_ints[_IS_HIST_N]
            hmax = y
            hmin = y
            # hmax and hmin span the recent block means, or y with no history.
            if history_count > 0:
                hmax = history[0]
                hmin = history[0]
                # scan the filled history entries.
                for j in range(1, history_count):
                    # keep the larger block mean.
                    if history[j] > hmax:
                        hmax = history[j]
                    # keep the smaller block mean.
                    if history[j] < hmin:
                        hmin = history[j]
            state = ring_ints[_IS_STATE]
            # LOCK tests for a fall, otherwise accumulates the current phase.
            if state == D_LOCK:
                # the fall-off test refers to the stored DC level, or to hmax before one is stored.
                reference_level = ring_floats[_FS_Y_REF] if ring_floats[_FS_Y_REF] > 0.0 else hmax
                # a monitor drop exceeding fall_frac of the reference DC within jump_steps enters RECAPTURE.
                if history_count >= 1 and (hmax - y) > fall_frac * reference_level:
                    ring_ints[_IS_STATE] = D_RECAPTURE
                    ring_ints[_IS_N_FALL] += 1
                    ring_ints[_IS_LOCK_CNT] = 0
                    # the guard lies guard_codes above the code at the fall.
                    ring_floats[_FS_U_GUARD] = ring_floats[_FS_UC] + guard
                    ring_floats[_FS_Y_SEEN] = 0.0
                    ring_floats[_FS_Y_REF] = reference_level
                else:
                    # integrate-and-dump of this phase, discarding the first blank blocks.
                    if ring_ints[_IS_KPH] >= blank:
                        # add the block to this phase's sum and count it.
                        ring_floats[_FS_ACC] += y
                        ring_ints[_IS_NACC] += 1
                    # every block, blanked or not, counts toward the phase length.
                    ring_ints[_IS_KPH] += 1
                    # the last block of a phase closes its mean.
                    if ring_ints[_IS_KPH] == phase_steps:
                        phase = ring_ints[_IS_PHASE]
                        # phase mean of the accumulated blocks, or this block when all were blanked.
                        phase_means[phase] = ring_floats[_FS_ACC] / ring_ints[_IS_NACC] if ring_ints[_IS_NACC] > 0 else y
                        # clear the accumulators and count the completed phase.
                        ring_floats[_FS_ACC] = 0.0
                        ring_ints[_IS_NACC] = 0
                        ring_ints[_IS_KPH] = 0
                        ring_ints[_IS_NPH] += 1
                        # the first complete cycle primes previous-cycle data.
                        if phase == 3 and ring_ints[_IS_NPH] >= 4 and ring_ints[_IS_NPH] < 8:
                            ring_floats[_FS_P2] = ring_floats[_FS_YPH2]
                            ring_floats[_FS_P3] = ring_floats[_FS_YPH3]
                        # later cycles estimate S1, DC and S2 and move the centre.
                        elif phase == 3 and ring_ints[_IS_NPH] >= 8:
                            # a complete cycle - S1, y0, S2 (module comments), then the centre move
                            ring_ints[_IS_CYCLES] += 1
                            # S1 = (y0-y1-y2+y3)/(2*A) and DC = (y1+y3)/2.
                            s1 = (ring_floats[_FS_YPH0] - ring_floats[_FS_YPH1] - ring_floats[_FS_YPH2] + ring_floats[_FS_YPH3]) / (
                                2.0 * amplitude_codes)
                            y0 = 0.5 * (ring_floats[_FS_YPH1] + ring_floats[_FS_YPH3])
                            # S2 = (p2-2*p3+2*y0-2*y1+y2)/(2*A^2).
                            s2 = (ring_floats[_FS_P2] - 2.0 * ring_floats[_FS_P3] + 2.0 * ring_floats[_FS_YPH0]
                                  - 2.0 * ring_floats[_FS_YPH1] + ring_floats[_FS_YPH2]) / (2.0 * amplitude_codes * amplitude_codes)
                            # keep this cycle's last two phase means, the estimates and the DC reference.
                            ring_floats[_FS_P2] = ring_floats[_FS_YPH2]
                            ring_floats[_FS_P3] = ring_floats[_FS_YPH3]
                            ring_floats[_FS_S1] = s1
                            ring_floats[_FS_Y0] = y0
                            ring_floats[_FS_S2] = s2
                            ring_floats[_FS_Y_REF] = y0
                            # inflection mode seeks stable-side S2=0.
                            if mode == 1:
                                # eps and W need a negative slope.
                                if s1 < 0.0:
                                    # inflection mode uses eps=S2*DC/S1^2 and W=0.866*DC/abs(S1), du = -gain*eps*W/5.2.
                                    eps = s2 * y0 / (s1 * s1)
                                    w = INFLECTION_WIDTH * y0 / (-s1)
                                    ring_floats[_FS_W] = w
                                    du = -gain * eps * w / INFLECTION_SLOPE
                                else:
                                    # if S1>=0, increase heater to leave the blue flank.
                                    eps = math.nan
                                    du = max_step
                                ring_floats[_FS_EPS] = eps
                                # count consecutive cycles with abs(eps) below eps_tol for the locked telemetry.
                                if abs(eps) < eps_tol:
                                    ring_ints[_IS_LOCK_CNT] += 1
                                else:
                                    # a cycle outside eps_tol restarts the count.
                                    ring_ints[_IS_LOCK_CNT] = 0
                            else:
                                # peak mode uses damped Newton du=gain*S1/(-S2) for S2<0, otherwise a bounded slope-sign step.
                                if s2 < 0.0:
                                    # damped Newton step toward S1 = 0 on a negative curvature.
                                    du = gain * s1 / (-s2)
                                # a positive slope steps up by max_step.
                                elif s1 > 0.0:
                                    du = max_step
                                # a negative slope steps down by max_step.
                                elif s1 < 0.0:
                                    du = -max_step
                                else:
                                    # a zero slope without negative curvature holds the centre.
                                    du = 0.0
                                # peak-mode eps = S1*A/DC, NaN without a positive DC level.
                                eps = s1 * amplitude_codes / y0 if y0 > 0.0 else math.nan
                                ring_floats[_FS_EPS] = eps
                                # count consecutive cycles with abs(eps) below eps_tol for the locked telemetry.
                                if abs(eps) < eps_tol:
                                    ring_ints[_IS_LOCK_CNT] += 1
                                else:
                                    # a cycle outside eps_tol restarts the count.
                                    ring_ints[_IS_LOCK_CNT] = 0
                            # limit the centre move to max_step from above.
                            if du > max_step:
                                du = max_step
                            # limit the centre move to -max_step from below.
                            if du < -max_step:
                                du = -max_step
                            # move the centre by du.
                            next_centre = ring_floats[_FS_UC] + du
                            # clip the moved centre to the code range.
                            next_centre = lo if next_centre < lo else (hi if next_centre > hi else next_centre)
                            # after a centre move du, shift stored p2/p3 by S1*du so the move is not mistaken for curvature.
                            ring_floats[_FS_P2] += s1 * (next_centre - ring_floats[_FS_UC])
                            ring_floats[_FS_P3] += s1 * (next_centre - ring_floats[_FS_UC])
                            ring_floats[_FS_UC] = next_centre
                        # advance to the next of the four phases.
                        ring_ints[_IS_PHASE] = (phase + 1) % 4
            # RECAPTURE ramps up past the guard to reject foreign lines/orders.
            elif state == D_RECAPTURE:
                # only readings above the guard count toward the new maximum.
                if ring_floats[_FS_UC] >= ring_floats[_FS_U_GUARD] and y > ring_floats[_FS_Y_SEEN]:
                    ring_floats[_FS_Y_SEEN] = y
                # wait for a rise above rec_level of old DC, then a rec_drop decline.
                if ring_floats[_FS_Y_SEEN] > rec_level * ring_floats[_FS_Y_REF] and y < (1.0 - rec_drop) * ring_floats[_FS_Y_SEEN]:
                    # restart dither after that stable-side passage.
                    ring_ints[_IS_STATE] = D_LOCK
                    ring_ints[_IS_KPH] = 0
                    ring_ints[_IS_NPH] = 0
                    ring_floats[_FS_ACC] = 0.0
                    ring_ints[_IS_NACC] = 0
                    ring_floats[_FS_Y_REF] = 0.0
                # at a range/span limit, enter FAULT and return to the fall code.
                elif ring_floats[_FS_UC] >= hi or ring_floats[_FS_UC] >= ring_floats[_FS_U_GUARD] + pf[_FP_SPAN]:
                    ring_ints[_IS_STATE] = D_FAULT                    # give up - back to the code at the fall (see pi_lock)
                    ring_floats[_FS_UC] = ring_floats[_FS_U_GUARD] - guard
                else:
                    # otherwise ramp up by recapture_step_codes, at most to the highest code.
                    ring_floats[_FS_UC] = ring_floats[_FS_UC] + recap if ring_floats[_FS_UC] + recap < hi else hi
            # shift the history by one, newest first.
            for j in range(J - 1, 0, -1):
                # entry j keeps the block mean that entry j - 1 held one step ago.
                history[j] = history[j - 1]
            history[0] = y
            # count filled entries up to J.
            if history_count < J:
                # the newest block mean fills one more entry.
                ring_ints[_IS_HIST_N] = history_count + 1
        # the command - centre code plus the dither offset of the current phase (LOCK only), clipped
        phase = ring_ints[_IS_PHASE]
        dither_offset = 0.0
        # outside LOCK the dither offset stays zero.
        if ring_ints[_IS_STATE] == D_LOCK:
            # phase 0 applies +A.
            if phase == 0:
                dither_offset = amplitude_codes
            # phase 2 applies -A.
            elif phase == 2:
                dither_offset = -amplitude_codes
        # the command is the centre code plus the dither offset.
        command_code = ring_floats[_FS_UC] + dither_offset
        # clip the command to the code range and write it rounded at ring i's slot of the tx.heater command.
        command_code = lo if command_code < lo else (hi if command_code > hi else command_code)
        act[p[_IP_OFF_HEATER] + i] = np.int64(np.rint(command_code))
    # later steps are no longer the hand-off step.
    s[0] = 0


# compiled controller

# compiled `DitherLockin`.
# init_codes - scalar or (N,), shared by every world.
class DitherLockinCompiled(CompiledController):
    name = "dither_lockin_c"

    # resolve and check the DitherLockin settings, then register the compiled init and step kernels with the declared latency.
    def __init__(
        self: DitherLockinCompiled,  # self = controller (mixed units) - compiled heater-dither settings and per-world state - type DitherLockinCompiled
        params: Mapping[str, Any] | _DitherParams | None = None,  # params = params (mixed units) - setting values or a Params instance, or None for defaults - type mapping, _DitherParams or None
        **overrides: Any,  # overrides = overrides (mixed units) - individual Params fields that replace those in params - type dict of keyword values
    ) -> None:  # return = None - stores the checked settings and compiled entry points on self - type None
        self.params = DitherLockin._assembly_controller_params(params, overrides)
        _validation_dither_params(self.params, self.name)
        super().__init__(self.name, packing_dither_lockin_initial_arrays, helper_dither_lockin_compiled_step, latency_ticks=int(self.params.latency_ticks))

    # build the compiled dither lock from the controller.params mapping.
    @classmethod
    def from_params(
        cls: type[DitherLockinCompiled],  # cls = factory (1) - class constructed by this factory - type type[DitherLockinCompiled]
        params: Mapping[str, Any] | None,  # params = params (mixed units) - controller.params setting values, or None for defaults - type mapping or None
    ) -> "DitherLockinCompiled":  # return = controller (mixed units) - compiled dither lock built from params - type DitherLockinCompiled
        # the constructor resolves and checks the settings.
        return cls(params)

    # pack the DitherLockin ring-step settings and hand-off codes for the compiled kernel, then reset the base.
    def reset(
        self: DitherLockinCompiled,  # self = controller (mixed units) - compiled heater-dither settings and per-world state - type DitherLockinCompiled
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> None:  # return = None - stores the packed settings and compiled state on self - type None
        p = self.params
        (mode, a, h, blank, gain, max_step, stagger, fall_frac, rec_level, guard, recap, eps_tol, rec_drop, _lo, _hi,
         span) = DitherLockin._packing_ring_step_settings(self, spec)
        init = _helper_broadcast_ring_table(p.init_codes, spec.n_rings, "init_codes", 0.0, self.name)
        # user ints in p_i64 order from _IP_MODE, then the hand-off codes - user floats in p_f64 order, span last
        self.params_i64 = np.concatenate([[mode, h, blank, int(stagger), int(p.jump_steps),
                                           0 if p.init_codes is None else 1], np.rint(init)]).astype(np.int64)
        self.params_f64 = np.array([a, gain, max_step, fall_frac, rec_level, guard, recap, eps_tol, rec_drop,
                                    span], dtype=float)
        super().reset(spec)

    # (B, N) values of per-ring state slot k (a _FS_* slot, or an _IS_* slot with ints=True).
    # axes - B = worlds, N = rings.
    def helper_ring_values(
        self: DitherLockinCompiled,  # self = controller (mixed units) - compiled heater-dither settings and per-world state - type DitherLockinCompiled
        k: int,  # k = slot (1) - per-ring state slot index, an _FS_* or _IS_* constant - type int
        ints: bool = False,  # ints = ints (1) - read the integer state block instead of the float block - type bool
    ) -> np.ndarray:  # return = values (slot units) - the slot of every world and ring as floats - type float64 ndarray, shape (B, N)
        p_i, _, s_i, s_f = self.state
        n = self.spec.n_rings
        # integer slots come from the integer state block, converted to float.
        if ints:
            # ring i's integer slots follow one leading entry, _IS_PER_RING slots per ring.
            return np.stack([s_i[:, 1 + _IS_PER_RING * i + k] for i in range(n)], axis=1).astype(float)
        # R is the per-ring float stride - _FS_HIST leading slots and J history samples.
        R = _FS_HIST + int(p_i[0, _IP_J])
        return np.stack([s_f[:, i * R + k] for i in range(n)], axis=1)

    # report the same dither telemetry as DitherLockin from the packed compiled state.
    # axes - B = worlds, N = rings.
    def telemetry(
        self: DitherLockinCompiled,  # self = controller (mixed units) - compiled heater-dither settings and per-world state - type DitherLockinCompiled
    ) -> dict[str, np.ndarray]:  # return = telemetry (mixed units) - dither arrays keyed by name - type dict[str, np.ndarray], each shape (B, N)
        # the shared helper forms the same telemetry for the Python and compiled forms.
        return _helper_dither_telemetry(self.params, self.code_lo, self.code_hi, self.helper_ring_values(_IS_STATE, True),
                                 self.helper_ring_values(_FS_UC), self.helper_ring_values(_FS_S1), self.helper_ring_values(_FS_S2),
                                 self.helper_ring_values(_FS_EPS), self.helper_ring_values(_FS_Y0),
                                 self.helper_ring_values(_IS_LOCK_CNT, True), self.helper_ring_values(_IS_N_FALL, True))


assembly_register_controller("dither_lockin_c", DitherLockinCompiled)
