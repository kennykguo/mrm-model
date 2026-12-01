# sense resonance with fast bias dither and correct it with the heater.
# junction bias moves resonance electro-optically without heater thermal lag.
# the nominal scale is about 50 pm/V, or 0.14 nm across the printed 1.0–3.75 V axis.
# helper_bias_dither_fast_kernel dithers and demodulates once per released monitor sample.
# helper_bias_dither_compiled_step adjusts heater code at controller updates.
# this controller uses bias for sensing - midranging instead uses it as a fast correcting actuator.
# default ratio mode holds r=S1*A/DC, measured during handoff or supplied as r_set.
# a common laser-power or monitor-gain factor cancels in this ratio.
# changed self-heating relief or bias efficiency can still move the lock point.
# a laser-power step changes relief.
# ratio mode needs a stable-side handoff within one HWHM.
# an ideal Lorentzian has equal ratios at normalized detunings x and 1/x, and its ratio slope changes sign at x=1.
# inflection mode seeks a 2f curvature zero.
# its signal is weak — bias tuning is about 0.03 pm/code — so the measured lock is noisy.
# see helper_bias_dither_compiled_step for identification and update equations.
# default four samples per phase at 250 kHz gives a 64 us cycle, about 15.6 kHz.
# the four bias offsets are +A, zero, -A, zero.
# blank initial samples whose integration windows straddle the bias change.
# PAT-3 gives a 1 kHz–1 MHz dither band.
# heater dither is slower because of 3.2/13 us poles.
# default bias is 1.8 V with about +/-0.4 V dither, leaving room above the printed 1.0 V floor.
# this costs OMA compared with the 1.05 V relOMA optimum.
# bind tx.bias to controller.
# read helper_bias_dither_fast_kernel, helper_bias_dither_compiled_step, then helper_reference_demodulation.
# units are codes and s.
# source notes are thermal/control C5, PAT-3, and the named-I/O section of the design critique.
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numba as nb
import numpy as np

from mrm.control import api
from mrm.control.api import CompiledController, ControllerSpec
from mrm.control.baselines.pi_lock import NominalModel, _helper_broadcast_ring_table, assembly_controller_params
from mrm.control.baselines.dither_lockin import INFLECTION_SLOPE, INFLECTION_WIDTH
from mrm.control.registry import assembly_register_controller
from mrm.core.channels import ActId, ObsId

__all__ = ["BiasDither", "packing_bias_dither_initial_arrays", "helper_bias_dither_compiled_step", "helper_bias_dither_fast_kernel", "helper_reference_demodulation", "B_HOLD", "B_IDP", "B_IDM",
           "B_LOCK", "B_RECAP", "B_FAULT"]

# ring states

B_HOLD = 0           # hand-off - measure r_set with the heater still
B_IDP = 1            # identification, heater + id_codes
B_IDM = 2            # identification, heater - id_codes
B_LOCK = 3           # heater integrator on the lock-in error
B_RECAP = 4          # a fall-off - dither stopped, heater ramps up until red of the peak again
B_FAULT = 5          # gave up (or no usable identification) - hold the code

# compiled port - array layout

# p_i64, int parameters - the fixed slots, then the per-ring hand-off codes (N)
_IP_N_RINGS = 0          # N
_IP_OFF_BIAS = 1         # offset of the tx.bias command in act_i64
_IP_OFF_HEATER = 2       # offset of the tx.heater command in act_i64
_IP_OFF_SAMPLES = 3      # offset of tx.monitor.samples in obs_i64
_IP_OFF_COUNT = 4        # offset of tx.monitor.count
_IP_OFF_VALID = 5        # offset of monitor_valid (-1 - not exposed)
_IP_OFF_APPLIED = 6      # offset of tx.heater.applied (-1 - not exposed)
_IP_M = 7                # most monitor samples per step
_IP_PHASE_SAMPLES = 8    # samples per dither phase - the first of the user int parameters
_IP_BLANK = 9            # samples discarded at each phase change
_IP_J = 10               # J - length of the fall-off history
_IP_HAS_INIT = 11        # 1 - the hand-off codes are given (init_codes) - 0 - read tx.heater.applied
_IP_BIAS_DC = 12         # DC bias code
_IP_HOLD_CYCLES = 13
_IP_ID_CYCLES = 14
_IP_MODE = 15            # 0 ratio, 1 inflection
_IP_STAGGER = 16         # 1 - ring n starts at phase n mod 4
_IP_INIT_CODES = 17      # the per-ring hand-off codes start here
_N_USER_I = 9            # user int parameters before the hand-off codes (phase samples .. stagger)

# p_f64, float parameters - the user floats, the code range, span
_FP_A = 0                # dither amplitude, bias codes
_FP_GAIN = 1
_FP_MAX_STEP = 2
_FP_ID_CODES = 3         # identification step, heater codes
_FP_FALL_FRAC = 4
_FP_FALL_LEVEL = 5
_FP_REC_LEVEL = 6
_FP_REC_DROP = 7
_FP_GUARD = 8            # guard_codes
_FP_RECAP_STEP = 9
_FP_R_SET = 10           # fixed r_set (NaN - measured in HOLD)
_FP_CODE_LO = 11         # heater code range, from the spec
_FP_CODE_HI = 12
_FP_SPAN = 13            # recapture_span_codes (the last user float)
_N_USER_F = 11           # user float parameters before the code range (A .. r_set)

# s_i64, int state - [0 first] + one block of _IS_PER_RING slots per ring n at 1 + _IS_PER_RING n
_IS_STATE = 0            # st (B_*)
_IS_PHASE = 1            # dither phase 0..3 (fast kernel)
_IS_KPH = 2              # sample within the phase
_IS_NACC = 3             # samples accumulated in this phase
_IS_NPH = 4              # phases completed since the (re)start
_IS_CYCLES = 5           # complete cycles (counted by the fast kernel)
_IS_SEEN = 6             # cycles already handled by step
_IS_ST_COUNT = 7         # cycles spent in the current HOLD / identification state
_IS_N_FALL = 8           # fall-offs seen
_IS_HIST_N = 9           # filled entries of the fall-off history
_IS_IDENTIFIED = 10      # 1 - the identification has run once
_IS_SKIP = 11            # cycles still to skip after a heater move
_IS_RSET_OK = 12         # 1 - r_set has been measured
_IS_PER_RING = 13

# s_f64, float state - one block of R = _FS_HIST + J slots per ring n at n R
_FS_UC = 0               # heater code
_FS_ACC = 1              # sum of this phase's samples (fast kernel)
_FS_YQ0 = 2              # y_0 .. y_3 - phase means of the current cycle
_FS_YQ1 = 3
_FS_YQ2 = 4
_FS_YQ3 = 5
_FS_S1 = 6               # slope, monitor codes per bias code
_FS_S2 = 7               # curvature, monitor codes per bias code^2
_FS_Y0 = 8               # DC level
_FS_RATIO = 9            # r = S1 A / y0
_FS_EPS = 10             # S2 y0 / S1^2 (NaN unless S1 < 0)
_FS_R_SET = 11           # set-point of r
_FS_G_R = 12             # g_r = dr/du per heater code
_FS_G_Y = 13             # g_y = dy0/du per heater code
_FS_ACC_R = 14           # running sums of r and y0 (HOLD, identification)
_FS_ACC_Y = 15
_FS_R_PLUS = 16          # means of r and y0 at +id_codes
_FS_Y_PLUS = 17
_FS_Y_BLK = 18           # block mean of this step
_FS_Y_REF = 19           # DC level the fall-off and recapture tests refer to
_FS_U_GUARD = 20         # guard code of the recapture
_FS_Y_SEEN = 21          # largest monitor level in the recapture past the guard
_FS_U_C0 = 22            # heater code at the start of the identification
_FS_W = 23               # half width in heater codes (inflection mode)
_FS_P2 = 24              # y'_2, y'_3 of the previous cycle
_FS_P3 = 25
_FS_HIST = 26            # then the fall-off history (J)

_SAMPLES, _COUNT = int(ObsId.TX_MONITOR_SAMPLES), int(ObsId.TX_MONITOR_COUNT)
_VALID, _HAPPLIED = int(ObsId.MONITOR_VALID), int(ObsId.TX_HEATER_APPLIED)
_HEATER, _BIAS = int(ActId.TX_HEATER), int(ActId.TX_BIAS)


# compiled port - functions

# compiled init - the parameter arrays from the spec arrays and the user parameters, and the state.
@nb.njit(cache=True)
def packing_bias_dither_initial_arrays(
    spec_i64: np.ndarray,  # spec_i64 = spec_i (mixed units) - packed integer interface header, channel offsets and user integers - type int64 ndarray, length of the packed integer spec
    spec_f64: np.ndarray,  # spec_f64 = spec_f (mixed units) - packed float interface header followed by the user floats - type float64 ndarray, length of the packed float spec
) -> tuple[
    np.ndarray,  # return[0] = p_i64 (mixed units) - fixed slots, user integers and per-ring hand-off codes - type int64 ndarray, length _IP_INIT_CODES + N
    np.ndarray,  # return[1] = p_f64 (mixed units) - user floats, heater code range and recapture span - type float64 ndarray, length _N_USER_F + 3
    np.ndarray,  # return[2] = s_i64 (1) - first flag followed by _IS_PER_RING integer slots per ring - type int64 ndarray, length 1 + _IS_PER_RING*N
    np.ndarray,  # return[3] = s_f64 (mixed units) - R float slots per ring, R = _FS_HIST + J - type float64 ndarray, length R*N
]:
    # fixed integer slots - ring count, channel offsets and samples per step.
    n = spec_i64[api.SPEC_I_N_RINGS]
    p = np.zeros(_IP_INIT_CODES + n, dtype=np.int64)
    p[_IP_N_RINGS] = n
    # channel offsets in the observation and command arrays, -1 for an optional channel not exposed.
    p[_IP_OFF_BIAS] = api.helper_actuator_channel_offset(spec_i64, _BIAS)
    p[_IP_OFF_HEATER] = api.helper_actuator_channel_offset(spec_i64, _HEATER)
    p[_IP_OFF_SAMPLES] = api.helper_sensor_channel_offset(spec_i64, _SAMPLES)
    p[_IP_OFF_COUNT] = api.helper_sensor_channel_offset(spec_i64, _COUNT)
    p[_IP_OFF_VALID] = api.helper_sensor_channel_offset(spec_i64, _VALID)
    p[_IP_OFF_APPLIED] = api.helper_sensor_channel_offset(spec_i64, _HAPPLIED)
    # most monitor samples per step, from the spec header.
    p[_IP_M] = spec_i64[api.SPEC_I_M]
    # copy the user integers in their packed order.
    for k in range(_N_USER_I):
        p[_IP_PHASE_SAMPLES + k] = api.helper_integer_controller_parameter(spec_i64, k)   # phase samples .. stagger (see the layout)
    # the per-ring hand-off codes follow the user integers.
    for i in range(n):
        # hand-off code of ring i, after the _N_USER_I user integers.
        p[_IP_INIT_CODES + i] = api.helper_integer_controller_parameter(spec_i64, _N_USER_I + i)
    # float parameters - user floats, then the code range and span.
    pf = np.zeros(_N_USER_F + 3)
    # copy the user floats in the order of BiasDither.reset.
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
    # every ring starts in HOLD at its dither start phase.
    for i in range(n):
        # ring i's integer block starts at 1 + _IS_PER_RING*i, after the first flag.
        s_i[1 + _IS_PER_RING * i + _IS_STATE] = B_HOLD
        # with stagger, ring n starts at phase n mod 4.
        s_i[1 + _IS_PER_RING * i + _IS_PHASE] = i % 4 if p[_IP_STAGGER] == 1 else 0
    return (
        p,
        pf,
        s_i,
        s_f,
    )


# write slope, curvature, DC, ratio, and normalized curvature for a completed cycle.
# current phase means y0..y3 are in sf.
# p2/p3 retain the previous cycle's final two means.
# S1=(y0-y1-y2+y3)/(2*A), S2=(p2-2*p3+2*y0-2*y1+y2)/(2*A^2).
# DC=(y1+y3)/2, ratio=S1*A/DC, eps=S2*DC/S1^2 when S1<0.
# these are the drift-cancelling, settling-symmetric estimators also used by dither_lockin.
# for an ideal Lorentzian, ratio=-(A_delta/HWHM)*2*x/(1+x^2).
# A_delta includes dynamic relief.
@nb.njit(cache=True)
def _helper_update_cycle_estimates(
    sf: np.ndarray,  # sf = s_f64 (mixed units) - per-ring float state of one world, updated in place - type float64 ndarray, length R*N
    fb: int,  # fb = float_base (1) - offset of this ring's float block in sf - type int
    a: float,  # a = A (bias codes) - dither amplitude - type float
) -> None:  # return = None - write slope, curvature, DC, ratio, and normalized curvature for a completed cycle - type None
    # S1 = (y0 - y1 - y2 + y3)/(2*A) in monitor codes per bias code, DC = (y1 + y3)/2.
    s1 = (sf[fb + _FS_YQ0] - sf[fb + _FS_YQ1] - sf[fb + _FS_YQ2] + sf[fb + _FS_YQ3]) / (2.0 * a)
    y0 = 0.5 * (sf[fb + _FS_YQ1] + sf[fb + _FS_YQ3])
    # S2 = (p2 - 2*p3 + 2*y0 - 2*y1 + y2)/(2*A^2) in monitor codes per bias code^2.
    s2 = (sf[fb + _FS_P2] - 2.0 * sf[fb + _FS_P3] + 2.0 * sf[fb + _FS_YQ0] - 2.0 * sf[fb + _FS_YQ1]
          + sf[fb + _FS_YQ2]) / (2.0 * a * a)
    # keep this cycle's last two phase means as p2, p3 for the next curvature.
    sf[fb + _FS_P2] = sf[fb + _FS_YQ2]
    sf[fb + _FS_P3] = sf[fb + _FS_YQ3]
    sf[fb + _FS_S1] = s1
    sf[fb + _FS_S2] = s2
    sf[fb + _FS_Y0] = y0
    # ratio = S1*A/DC, left at zero without a positive DC level.
    sf[fb + _FS_RATIO] = s1 * a / y0 if y0 > 0.0 else 0.0
    # eps = S2*DC/S1^2, defined only when S1 < 0 and NaN otherwise.
    sf[fb + _FS_EPS] = s2 * y0 / (s1 * s1) if s1 < 0.0 else math.nan


# dither junction bias and accumulate phase means once per released monitor sample.
# discard blank samples after phase changes.
# prime previous-cycle means before the first estimate.
# write bias offset to fact[N+ring].
# keep heater offset fact[ring] at zero.
# integer_base and float_base select each ring's packed state.
# disable dither during recapture/fault.
# the offset written at release tick r acts after bias DAC latency, so integration windows can straddle that change.
# blank_samples is a timing design choice.
@nb.njit(cache=True)
def helper_bias_dither_fast_kernel(
    p: np.ndarray,  # p = p_i64 (mixed units) - fixed slots, user integers and hand-off codes of one world - type int64 ndarray, length _IP_INIT_CODES + N
    pf: np.ndarray,  # pf = p_f64 (mixed units) - user floats, code range and span of one world - type float64 ndarray, length _N_USER_F + 3
    s: np.ndarray,  # s = s_i64 (1) - first flag and per-ring integer state, updated in place - type int64 ndarray, length 1 + _IS_PER_RING*N
    sf: np.ndarray,  # sf = s_f64 (mixed units) - per-ring float state and history, updated in place - type float64 ndarray, length R*N
    fobs: np.ndarray,  # fobs = fobs (mixed units) - fast observation [tick, N, new[N], code[N], sample_tick[N]] of the samples released now - type int64 ndarray, length FO_HEADER + 3*N
    fact: np.ndarray,  # fact = fact (codes) - fast offsets [heater offsets[N], bias offsets[N]], written in place - type int64 ndarray, length 2*N
) -> None:  # return = None - dither junction bias and accumulate phase means once per released monitor sample - type None
    # read the phase timing, history length and dither amplitude, and R = _FS_HIST + J float slots per ring.
    n_r = fobs[api.FO_N]
    phase_samples = p[_IP_PHASE_SAMPLES]
    blank = p[_IP_BLANK]
    J = p[_IP_J]
    amplitude_codes = pf[_FP_A]
    R = _FS_HIST + J
    # each ring has its own dither phase and accumulators.
    for i in range(n_r):
        # integer_base and float_base select this ring's packed state.
        integer_base = 1 + _IS_PER_RING * i
        float_base = i * R
        state = s[integer_base + _IS_STATE]
        # the dither runs in HOLD, identification and LOCK, and stops in recapture and fault.
        active = state == B_HOLD or state == B_IDP or state == B_IDM or state == B_LOCK
        # a released sample of a dithering ring is accumulated into its phase.
        if fobs[api.FO_HEADER + i] == 1 and active:             # a new sample of ring i
            code = float(fobs[api.FO_HEADER + n_r + i])
            # blank samples after a phase change are discarded.
            if s[integer_base + _IS_KPH] >= blank:
                # add the sample to this phase's sum and count it.
                sf[float_base + _FS_ACC] += code
                s[integer_base + _IS_NACC] += 1
            # every sample, blanked or not, counts toward the phase length.
            s[integer_base + _IS_KPH] += 1
            # the last sample of a phase closes its mean.
            if s[integer_base + _IS_KPH] == phase_samples:
                # dither phase 0..3 that this sample closes.
                phase = s[integer_base + _IS_PHASE]
                # phase mean of the accumulated samples, or this sample when all were blanked.
                sf[float_base + _FS_YQ0 + phase] = sf[float_base + _FS_ACC] / s[integer_base + _IS_NACC] if s[integer_base + _IS_NACC] > 0 else code
                # clear the accumulators and count the completed phase.
                sf[float_base + _FS_ACC] = 0.0
                s[integer_base + _IS_NACC] = 0
                s[integer_base + _IS_KPH] = 0
                s[integer_base + _IS_NPH] += 1
                # the first complete cycle only primes the previous-cycle means before the first estimate.
                if phase == 3 and s[integer_base + _IS_NPH] >= 4 and s[integer_base + _IS_NPH] < 8:
                    sf[float_base + _FS_P2] = sf[float_base + _FS_YQ2]          # prime the previous cycle
                    sf[float_base + _FS_P3] = sf[float_base + _FS_YQ3]
                # later cycles write their estimates and count a completed cycle.
                elif phase == 3 and s[integer_base + _IS_NPH] >= 8:
                    _helper_update_cycle_estimates(sf, float_base, amplitude_codes)
                    # helper_bias_dither_compiled_step makes one state update per newly counted cycle.
                    s[integer_base + _IS_CYCLES] += 1
                # advance to the next of the four phases.
                s[integer_base + _IS_PHASE] = (phase + 1) % 4
        # the four bias offsets are +A, zero, -A, zero.
        phase = s[integer_base + _IS_PHASE]
        bias_offset = 0
        # an inactive ring keeps a zero bias offset.
        if active:
            # phase 0 applies +A.
            if phase == 0:
                bias_offset = np.int64(np.rint(amplitude_codes))
            # phase 2 applies -A.
            elif phase == 2:
                bias_offset = -np.int64(np.rint(amplitude_codes))
        # write the bias offset to fact[N + ring] and keep the heater offset at zero.
        fact[n_r + i] = bias_offset
        fact[i] = 0


# advance handoff, sensitivity identification, heater lock, and guarded recovery.
# HOLD averages ratio for hold_cycles, unless a fixed r_set is supplied.
# preserve the first measured target across recapture.
# identification applies +id_codes then -id_codes, each for id_cycles.
# average each step's second half to estimate g_r=dr/du and g_y=dDC/du in heater-code units.
# these measured gains include self-heating and driver law.
# once per new dither cycle, ratio mode uses du=-gain*(r-r_set)/g_r.
# inflection mode uses eps=S2*DC/S1^2, W=0.866*DC/abs(g_y), and du=-gain*eps*W/5.2.
# if S1>=0, increase heater by max_step.
# limit every move to max_step and the hardware code range.
# skip one cycle after a heater move, or two in inflection mode, so thermal transients do not appear as dither response or cross-cycle curvature.
# a sharp block-mean drop below fall_level enters RECAP, including during handoff/identification.
# stop dither, ramp beyond the guard, and require a peak followed by a decline before resuming.
# identified rings return to LOCK.
# others restart HOLD.
# a span/range limit enters FAULT at the fall code.
# integer_base and float_base select state blocks.
# history_base selects recent block means.
@nb.njit(cache=True)
def helper_bias_dither_compiled_step(
    p: np.ndarray,  # p = p_i64 (mixed units) - fixed slots, user integers and hand-off codes of one world - type int64 ndarray, length _IP_INIT_CODES + N
    pf: np.ndarray,  # pf = p_f64 (mixed units) - user floats, code range and span of one world - type float64 ndarray, length _N_USER_F + 3
    s: np.ndarray,  # s = s_i64 (1) - first flag and per-ring integer state, updated in place - type int64 ndarray, length 1 + _IS_PER_RING*N
    sf: np.ndarray,  # sf = s_f64 (mixed units) - per-ring float state and history, updated in place - type float64 ndarray, length R*N
    obs: np.ndarray,  # obs = obs_i64 (channel units) - packed observation of one world - type int64 ndarray, length of the observation layout
    act: np.ndarray,  # act = act_i64 (codes) - packed commands of one world, heater and DC bias codes written in place - type int64 ndarray, length of the command layout
) -> None:  # return = None - advance handoff, sensitivity identification, heater lock, and guarded recovery - type None
    # unpack the integer settings - ring count, samples per step, history length, HOLD and identification cycles and mode.
    n_r = p[_IP_N_RINGS]
    m_max = p[_IP_M]
    J = p[_IP_J]
    hold_cycles = p[_IP_HOLD_CYCLES]
    id_cycles = p[_IP_ID_CYCLES]
    mode = p[_IP_MODE]
    # unpack the lock gain, step limit and identification step.
    gain = pf[_FP_GAIN]
    max_step = pf[_FP_MAX_STEP]
    id_codes = pf[_FP_ID_CODES]
    # unpack the fall-off and recapture thresholds and steps.
    fall_frac = pf[_FP_FALL_FRAC]
    fall_level = pf[_FP_FALL_LEVEL]
    rec_level = pf[_FP_REC_LEVEL]
    rec_drop = pf[_FP_REC_DROP]
    guard = pf[_FP_GUARD]
    recap = pf[_FP_RECAP_STEP]
    # unpack the fixed r_set (NaN when measured in HOLD) and the heater code range.
    configured_ratio = pf[_FP_R_SET]
    lo = pf[_FP_CODE_LO]
    hi = pf[_FP_CODE_HI]
    # R = _FS_HIST + J float slots per ring, and the first flag marks the hand-off step.
    R = _FS_HIST + J
    first = s[0] == 1
    # each ring runs its own state machine.
    for i in range(n_r):
        # integer_base and float_base select this ring's packed state.
        integer_base = 1 + _IS_PER_RING * i
        float_base = i * R
        # on the first step the heater starts from the hand-off code.
        if first:
            # configured init_codes take precedence.
            if p[_IP_HAS_INIT] == 1:
                # heater code of ring i from its configured hand-off code.
                sf[float_base + _FS_UC] = float(p[_IP_INIT_CODES + i])
            # otherwise read tx.heater.applied when it is exposed.
            elif p[_IP_OFF_APPLIED] >= 0:
                # heater code of ring i from its tx.heater.applied reading.
                sf[float_base + _FS_UC] = float(obs[p[_IP_OFF_APPLIED] + i])
        # a block is usable when it holds samples and is not flagged invalid.
        sample_count = obs[p[_IP_OFF_COUNT] + i]
        ok = sample_count > 0
        # an exposed monitor_valid of zero marks the block invalid.
        if p[_IP_OFF_VALID] >= 0 and obs[p[_IP_OFF_VALID] + i] == 0:
            ok = False
        # missing or invalid blocks skip the fall-off test, recapture and history.
        if ok:
            # the block mean, the fall-off test and the recapture
            acc = 0.0
            # sum this ring's samples, stored m_max apart per ring.
            for m in range(sample_count):
                # add sample m of ring i from tx.monitor.samples.
                acc += float(obs[p[_IP_OFF_SAMPLES] + i * m_max + m])
            # block mean y in monitor codes.
            y = acc / sample_count
            sf[float_base + _FS_Y_BLK] = y
            # history_base selects the recent block means of this ring.
            history_base = float_base + _FS_HIST
            history_count = s[integer_base + _IS_HIST_N]
            hmax = y
            # hmax is the largest recent block mean, or y with no history.
            if history_count > 0:
                hmax = sf[history_base]
                # scan the filled history entries.
                for j in range(1, history_count):
                    # keep the larger block mean.
                    if sf[history_base + j] > hmax:
                        # history entry j becomes the largest block mean.
                        hmax = sf[history_base + j]
            # current state (B_*) of ring i.
            state = s[integer_base + _IS_STATE]
            # the fall-off and recapture tests refer to the stored DC level, or to hmax before one is stored.
            reference_level = sf[float_base + _FS_Y_REF] if sf[float_base + _FS_Y_REF] > 0.0 else hmax
            # a sharp block-mean drop below fall_level enters RECAP, including during handoff/identification.
            if (state == B_LOCK or state == B_HOLD or state == B_IDP or state == B_IDM) and history_count >= 1 and\
                    (hmax - y) > fall_frac * reference_level and y < fall_level * reference_level:
                # a fall during the identification too (the +-id_codes heater step can push a ring off the fold) - it then restarts from HOLD after the recapture
                s[integer_base + _IS_STATE] = B_RECAP
                s[integer_base + _IS_N_FALL] += 1
                # the guard lies guard_codes above the code at the fall.
                sf[float_base + _FS_U_GUARD] = sf[float_base + _FS_UC] + guard
                sf[float_base + _FS_Y_SEEN] = 0.0
                sf[float_base + _FS_Y_REF] = reference_level        # recapture level against the pre-fall level (never 0 in RECAP)
            # RECAP ramps beyond the guard and requires a peak followed by a decline before resuming.
            elif state == B_RECAP:
                # only readings above the guard count toward the new maximum.
                if sf[float_base + _FS_UC] >= sf[float_base + _FS_U_GUARD] and y > sf[float_base + _FS_Y_SEEN]:
                    # store the largest monitor level in the recapture past the guard.
                    sf[float_base + _FS_Y_SEEN] = y
                # a rise above rec_level*DC followed by a rec_drop decline ends the recapture.
                if sf[float_base + _FS_Y_SEEN] > rec_level * reference_level and y < (1.0 - rec_drop) * sf[float_base + _FS_Y_SEEN]:
                    # identified rings return to LOCK, others restart HOLD.
                    s[integer_base + _IS_STATE] = B_LOCK if s[integer_base + _IS_IDENTIFIED] > 0 else B_HOLD
                    # restart the dither phase accumulation from an empty phase.
                    s[integer_base + _IS_KPH] = 0
                    s[integer_base + _IS_NACC] = 0
                    s[integer_base + _IS_NPH] = 0
                    sf[float_base + _FS_ACC] = 0.0
                    # mark the cycles so far as handled and clear the state counters.
                    s[integer_base + _IS_SEEN] = s[integer_base + _IS_CYCLES]
                    s[integer_base + _IS_ST_COUNT] = 0
                    sf[float_base + _FS_ACC_R] = 0.0              # drop a partial HOLD / identification average
                    sf[float_base + _FS_ACC_Y] = 0.0
                # a span/range limit enters FAULT at the fall code.
                elif sf[float_base + _FS_UC] >= hi or sf[float_base + _FS_UC] >= sf[float_base + _FS_U_GUARD] + pf[_FP_SPAN]:
                    s[integer_base + _IS_STATE] = B_FAULT                   # give up - back to the code at the fall (see pi_lock)
                    sf[float_base + _FS_UC] = sf[float_base + _FS_U_GUARD] - guard
                else:
                    # otherwise ramp up by recapture_step_codes, at most to the highest code.
                    sf[float_base + _FS_UC] = sf[float_base + _FS_UC] + recap if sf[float_base + _FS_UC] + recap < hi else hi
            # shift the history by one, newest first.
            for j in range(J - 1, 0, -1):
                # entry j takes the newer block mean from entry j - 1.
                sf[history_base + j] = sf[history_base + j - 1]
            sf[history_base] = y
            # count filled entries up to J.
            if history_count < J:
                # the newest block mean fills one more entry.
                s[integer_base + _IS_HIST_N] = history_count + 1
        # one FSM update per newly completed dither cycle (the fast kernel counts them)
        state = s[integer_base + _IS_STATE]
        # only dithering states use the cycle estimates.
        if s[integer_base + _IS_CYCLES] != s[integer_base + _IS_SEEN] and (state == B_HOLD or state == B_IDP or state == B_IDM or state == B_LOCK):
            # mark the newest counted cycle as handled.
            s[integer_base + _IS_SEEN] = s[integer_base + _IS_CYCLES]
            if s[integer_base + _IS_SKIP] > 0:           # the cycle after a heater move carries its step response - skip it
                s[integer_base + _IS_SKIP] -= 1
                # hold the heater code and the DC bias for the skipped cycle.
                act[p[_IP_OFF_HEATER] + i] = np.int64(np.rint(sf[float_base + _FS_UC]))
                act[p[_IP_OFF_BIAS] + i] = p[_IP_BIAS_DC]
                # both commands are written, so skip this cycle's ring update.
                continue
            # ratio r and DC level y0 of the completed cycle.
            r = sf[float_base + _FS_RATIO]
            y0 = sf[float_base + _FS_Y0]
            # HOLD averages ratio for hold_cycles, unless a fixed r_set is supplied.
            if state == B_HOLD:
                # add this cycle's ratio to the HOLD sum and count the cycle.
                sf[float_base + _FS_ACC_R] += r
                s[integer_base + _IS_ST_COUNT] += 1
                # after hold_cycles, fix r_set and start the identification.
                if s[integer_base + _IS_ST_COUNT] >= hold_cycles:
                    # r_set - the fixed parameter, else the hand-off mean.
                    # a HOLD after a recapture keeps the first one (the recapture ends just red of the peak, near the fold)
                    if not math.isnan(configured_ratio):
                        # the fixed r_set parameter becomes the target.
                        sf[float_base + _FS_R_SET] = configured_ratio
                    # the first measured target is the mean ratio over the HOLD.
                    elif s[integer_base + _IS_RSET_OK] == 0:
                        # r_set = sum of r over the HOLD cycles divided by their count.
                        sf[float_base + _FS_R_SET] = sf[float_base + _FS_ACC_R] / s[integer_base + _IS_ST_COUNT]
                        s[integer_base + _IS_RSET_OK] = 1
                    # store the DC reference and the centre code, then apply +id_codes.
                    sf[float_base + _FS_Y_REF] = y0
                    sf[float_base + _FS_U_C0] = sf[float_base + _FS_UC]
                    sf[float_base + _FS_UC] = sf[float_base + _FS_U_C0] + id_codes
                    s[integer_base + _IS_STATE] = B_IDP
                    # clear the counters and running sums for the identification.
                    s[integer_base + _IS_ST_COUNT] = 0
                    sf[float_base + _FS_ACC_R] = 0.0
                    sf[float_base + _FS_ACC_Y] = 0.0
            # identification applies +id_codes then -id_codes, each for id_cycles.
            elif state == B_IDP or state == B_IDM:
                # identification - the second half of each step is averaged - g_r, g_y from the +- difference
                s[integer_base + _IS_ST_COUNT] += 1
                # sum r and y0 over the second half of the step.
                if s[integer_base + _IS_ST_COUNT] > id_cycles // 2:
                    # add this cycle's r and y0 to the identification sums.
                    sf[float_base + _FS_ACC_R] += r
                    sf[float_base + _FS_ACC_Y] += y0
                # the step ends after id_cycles.
                if s[integer_base + _IS_ST_COUNT] >= id_cycles:
                    # number of cycles in the averaged second half.
                    averaged_cycles = id_cycles - id_cycles // 2
                    # after +id_codes, store the means and apply -id_codes.
                    if state == B_IDP:
                        # means of r and y0 at +id_codes, then the heater moves to the centre minus id_codes.
                        sf[float_base + _FS_R_PLUS] = sf[float_base + _FS_ACC_R] / averaged_cycles
                        sf[float_base + _FS_Y_PLUS] = sf[float_base + _FS_ACC_Y] / averaged_cycles
                        sf[float_base + _FS_UC] = sf[float_base + _FS_U_C0] - id_codes
                        s[integer_base + _IS_STATE] = B_IDM
                    else:
                        # after -id_codes, g_r = dr/du and g_y = dDC/du are central differences over 2*id_codes.
                        negative_ratio = sf[float_base + _FS_ACC_R] / averaged_cycles
                        negative_dc = sf[float_base + _FS_ACC_Y] / averaged_cycles
                        sf[float_base + _FS_G_R] = (sf[float_base + _FS_R_PLUS] - negative_ratio) / (2.0 * id_codes)
                        sf[float_base + _FS_G_Y] = (sf[float_base + _FS_Y_PLUS] - negative_dc) / (2.0 * id_codes)
                        # return to the centre code.
                        sf[float_base + _FS_UC] = sf[float_base + _FS_U_C0]
                        # LOCK needs a nonzero g_r and a negative g_y, otherwise there is no usable identification.
                        s[integer_base + _IS_STATE] = B_LOCK if sf[float_base + _FS_G_R] != 0.0 and sf[float_base + _FS_G_Y] < 0.0 else B_FAULT
                        s[integer_base + _IS_IDENTIFIED] = 1
                    # clear the counters and running sums for the next step.
                    s[integer_base + _IS_ST_COUNT] = 0
                    sf[float_base + _FS_ACC_R] = 0.0
                    sf[float_base + _FS_ACC_Y] = 0.0
            else:
                # LOCK - one heater move per cycle
                sf[float_base + _FS_Y_REF] = y0
                # ratio mode uses du = -gain*(r - r_set)/g_r.
                if mode == 0:
                    # Newton step on the measured sensitivity g_r toward r_set.
                    du = -gain * (r - sf[float_base + _FS_R_SET]) / sf[float_base + _FS_G_R]
                else:
                    # inflection mode needs S1 < 0 for eps.
                    if sf[float_base + _FS_S1] < 0.0:
                        # W = 0.866*DC/abs(g_y) and du = -gain*eps*W/5.2.
                        w = INFLECTION_WIDTH * y0 / (-sf[float_base + _FS_G_Y])
                        sf[float_base + _FS_W] = w
                        du = -gain * sf[float_base + _FS_EPS] * w / INFLECTION_SLOPE
                    else:
                        # if S1>=0, increase heater by max_step.
                        du = max_step
                # limit every move to max_step from above.
                if du > max_step:
                    du = max_step
                # limit every move to -max_step from below.
                if du < -max_step:
                    du = -max_step
                # clip the moved code to the hardware code range.
                candidate_code = sf[float_base + _FS_UC] + du
                # the new heater code is candidate_code clipped to [lo, hi].
                sf[float_base + _FS_UC] = lo if candidate_code < lo else (hi if candidate_code > hi else candidate_code)
                # a move that changes the rounded heater code skips the following cycles.
                if np.rint(candidate_code) != np.rint(candidate_code - du):
                    # skip the cycle carrying the heater step (two in inflection mode - the cross-cycle S2 also uses the previous cycle's last phases)
                    s[integer_base + _IS_SKIP] = 2 if mode == 1 else 1
        # write the rounded heater code and the DC bias code - the fast kernel adds the dither.
        act[p[_IP_OFF_HEATER] + i] = np.int64(np.rint(sf[float_base + _FS_UC]))
        act[p[_IP_OFF_BIAS] + i] = p[_IP_BIAS_DC]
    # later steps are no longer the hand-off step.
    s[0] = 0


# Python reference of the fast-kernel demodulator - the per-cycle (S1, S2, y0, r) of one ring's sample sequence.
# same operations in the same order as `helper_bias_dither_fast_kernel`, so a test can ask for bit-identical accumulators.
# axes - T = released samples of the ring, C = completed dither cycles after the priming cycle.
def helper_reference_demodulation(
    codes: np.ndarray,  # codes = y (ADC codes) - one ring's monitor samples in release order - type integer ndarray, shape (T,)
    samples_per_phase: int,  # samples_per_phase = samples (samples) - monitor samples per dither phase - type int
    blank: int,  # blank = blank (samples) - samples discarded at each phase change - type int
    a: float,  # a = A (bias codes) - dither amplitude - type float
    start_phase: int = 0,  # start_phase = phase_0 (1) - dither phase 0..3 of the first sample - type int
) -> list[tuple[float, float, float, float]]:  # return = estimates (mixed units) - per-cycle (S1, S2, y0, r) in monitor codes per bias code, per bias code^2, monitor codes and (1) - type list of float tuples, length C
    # accumulators, phase position, phase means and previous-cycle means start empty.
    sample_sum, sample_count, phase_sample, completed_phases, phase = 0.0, 0, 0, 0, start_phase
    phase_means = [0.0, 0.0, 0.0, 0.0]
    p2 = p3 = 0.0
    out = []
    # feed the samples one at a time, as the fast kernel receives them.
    for c in codes:
        c = float(c)
        # blank samples after a phase change are discarded.
        if phase_sample >= blank:
            sample_sum += c
            sample_count += 1
        # every sample, blanked or not, counts toward the phase length.
        phase_sample += 1
        # the last sample of a phase closes its mean.
        if phase_sample == samples_per_phase:
            # phase mean of the accumulated samples, or this sample when all were blanked.
            phase_means[phase] = sample_sum / sample_count if sample_count > 0 else c
            sample_sum, sample_count, phase_sample = 0.0, 0, 0
            completed_phases += 1
            # the first complete cycle only primes the previous-cycle means before the first estimate.
            if phase == 3 and 4 <= completed_phases < 8:
                p2, p3 = phase_means[2], phase_means[3]
            # later cycles use the same estimators as _helper_update_cycle_estimates.
            elif phase == 3 and completed_phases >= 8:
                # S1 = (y0-y1-y2+y3)/(2*A), DC = (y1+y3)/2 and S2 = (p2-2*p3+2*y0-2*y1+y2)/(2*A^2).
                s1 = (phase_means[0] - phase_means[1] - phase_means[2] + phase_means[3]) / (2.0 * a)
                y0 = 0.5 * (phase_means[1] + phase_means[3])
                s2 = (p2 - 2.0 * p3 + 2.0 * phase_means[0] - 2.0 * phase_means[1] + phase_means[2]) / (2.0 * a * a)
                p2, p3 = phase_means[2], phase_means[3]
                # ratio = S1*A/DC, left at zero without a positive DC level.
                out.append((s1, s2, y0, s1 * a / y0 if y0 > 0.0 else 0.0))
            # advance to the next of the four phases.
            phase = (phase + 1) % 4
    return out


# compiled controller

# configure bias dither, sensitivity measurement, heater updates, and recovery.
# amplitude, timing, gains, ratio target, guards, and detection thresholds are controller choices.
# latency_ticks is the digital pipeline delay.
# tx.bias must be owned by the controller.
@dataclass
class _BiasDitherParams:
    mode: str = "ratio"              # ratio (hold r_set) | inflection (2f zero)
    bias_v: float = 1.8              # DC bias (V) on the printed 1.0-3.75 V axis - room for the dither above 1.0 V
    dither_codes: float = 600.0      # a, bias codes (0.4 V at 12 bits over 2.75 V)
    samples_per_phase: int = 4       # 4 phases per cycle - 16 samples = 64 us at 250 kHz (15.6 kHz)
    blank_samples: int = 1           # samples discarded at each phase change (window straddles the offset change)
    stagger: bool = True             # ring n starts at phase n mod 4
    hold_cycles: int = 16            # hand-off - cycles averaged into r_set
    id_cycles: int = 12              # heater identification - cycles per +/- step (second half averaged)
    id_codes: float = 64.0           # heater identification step
    gain: float = 0.3                # per cycle (Newton step on the measured sensitivity)
    max_step_codes: float = 64.0     # largest heater move per cycle
    r_set: float | None = None       # fixed 1f/DC set-point (None - the hand-off value)
    init_codes: object = None        # hand-off heater code(s), scalar or (N,) - None = tx.heater.applied
    fall_frac: float = 0.35          # fall-off - drop > fall_frac * DC within jump_steps steps ...
    fall_level: float = 0.4          # ... to below fall_level * DC
    recapture_level: float = 0.3     # recapture ends once the monitor peaked above level * DC ...
    recapture_drop: float = 0.02     # ... and fell back by this fraction
    guard_codes: float = 500.0       # the recapture ignores captures below u_fall + guard_codes
    recapture_step_codes: float = 32.0
    recapture_span_codes: float = 8000.0   # the recapture gives up this far above the guard (-> FAULT)
    jump_steps: int = 3              # J - length of the fall-off history, steps
    latency_ticks: int = 0


# run compiled bias-dither sensing with heater correction.
# write tx.heater and the DC tx.bias code.
# helper_bias_dither_fast_kernel adds the dither offset.
# telemetry uses (B, N) arrays for state, heater code, ratio/target, measured gains, DC, falls, and cycles.
# detuning_est_pm is NaN because these measurements do not establish absolute detuning.
class BiasDither(CompiledController):
    name = "bias_dither"
    Params = _BiasDitherParams

    # resolve and check the settings, then register the compiled init, step and fast kernels with the declared latency.
    def __init__(
        self: BiasDither,  # self = controller (mixed units) - bias probes and heater correction state - type BiasDither
        params: Mapping[str, Any] | _BiasDitherParams | None = None,  # params = params (mixed units) - setting values or a Params instance, or None for defaults - type mapping, _BiasDitherParams or None
        **overrides: Any,  # overrides = overrides (mixed units) - individual Params fields that replace those in params - type dict of keyword values
    ) -> None:  # return = None - stores the checked settings and compiled entry points on self - type None
        self.params = assembly_controller_params(_BiasDitherParams, params, overrides, self.name)
        p = self.params
        # only the ratio and inflection modes are implemented.
        if p.mode not in ("ratio", "inflection"):
            raise ValueError(f"{self.name}: mode must be ratio | inflection, got {p.mode!r}")
        # each phase needs at least one sample left after blanking.
        if p.samples_per_phase < 1 or not 0 <= p.blank_samples < p.samples_per_phase:
            raise ValueError(f"{self.name}: need 0 <= blank_samples < samples_per_phase")
        # refuse id_cycles below 2, hold_cycles below 1 and a non-positive dither or identification step.
        if p.id_cycles < 2 or p.hold_cycles < 1 or p.dither_codes <= 0 or p.id_codes <= 0:
            raise ValueError(f"{self.name}: id_cycles >= 2, hold_cycles >= 1, dither_codes and id_codes > 0")
        super().__init__(self.name, packing_bias_dither_initial_arrays, helper_bias_dither_compiled_step, latency_ticks=int(p.latency_ticks), fast_fn=helper_bias_dither_fast_kernel)

    # build the bias-dither controller from the controller.params mapping.
    @classmethod
    def from_params(
        cls: type[BiasDither],  # cls = factory (1) - class constructed by this factory - type type[BiasDither]
        params: Mapping[str, Any] | None,  # params = params (mixed units) - controller.params setting values, or None for defaults - type mapping or None
    ) -> "BiasDither":  # return = controller (mixed units) - bias-dither controller built from params - type BiasDither
        # the constructor resolves and checks the settings.
        return cls(params)

    # check the bias binding and range, convert bias_v to the DC bias code, and pack the settings for the compiled kernels.
    def reset(
        self: BiasDither,  # self = controller (mixed units) - bias probes and heater correction state - type BiasDither
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> None:  # return = None - stores the DC bias code, packed settings and compiled state on self - type None
        p = self.params
        # tx.bias must be owned by the controller.
        if spec.bindings.get("tx.bias") != "controller":
            raise ValueError(f"{self.name}: needs controller_interface.bind.tx.bias: controller (the scenario owns "
                             f"the bias in this config)")
        self.nominal = NominalModel.assembly_from_spec(spec)
        bias_dac = spec.bias_dac
        # bias voltage range of the DAC, defaulting to the printed 1.0-3.75 V axis.
        v_lo, v_hi = (bias_dac.phys_min or 1.0), (bias_dac.phys_max or 3.75)
        # DC bias code = (bias_v - v_lo)/(v_hi - v_lo)*code_max.
        code = int(round((p.bias_v - v_lo) / (v_hi - v_lo) * bias_dac.code_max))
        amplitude_codes = float(p.dither_codes)
        # the dither must stay within the bias DAC range on both sides.
        if code - amplitude_codes < 0 or code + amplitude_codes > bias_dac.code_max:
            raise ValueError(f"{self.name}: bias_v {p.bias_v} V +- {amplitude_codes} codes leaves the bias DAC range")
        self.bias_dc_code = code
        self.code_lo, self.code_hi = float(spec.heater_dac.code_min), float(spec.heater_dac.code_max)
        init = _helper_broadcast_ring_table(p.init_codes, spec.n_rings, "init_codes", 0.0, self.name)
        modes = {"ratio": 0, "inflection": 1}
        # user ints in p_i64 order from _IP_PHASE_SAMPLES, then the hand-off codes - user floats in p_f64 order
        self.params_i64 = np.concatenate([[p.samples_per_phase, p.blank_samples, p.jump_steps,
                                           0 if p.init_codes is None else 1, code, p.hold_cycles, p.id_cycles,
                                           modes[p.mode], 1 if p.stagger else 0], np.rint(init)]).astype(np.int64)
        # a missing r_set is packed as NaN, which makes HOLD measure it.
        self.params_f64 = np.array([amplitude_codes, p.gain, p.max_step_codes, p.id_codes, p.fall_frac, p.fall_level,
                                    p.recapture_level, p.recapture_drop, p.guard_codes, p.recapture_step_codes,
                                    math.nan if p.r_set is None else p.r_set, p.recapture_span_codes], dtype=float)
        super().reset(spec)

    # (B, N) values of per-ring state slot k (a _FS_* slot, or an _IS_* slot with ints=True).
    # axes - B = worlds, N = rings.
    def helper_ring_values(
        self: BiasDither,  # self = controller (mixed units) - bias probes and heater correction state - type BiasDither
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

    # report state, heater code, ratio and target, measured gains, DC level, falls and cycles of every ring.
    # axes - B = worlds, N = rings.
    def telemetry(
        self: BiasDither,  # self = controller (mixed units) - bias probes and heater correction state - type BiasDither
    ) -> dict[str, np.ndarray]:  # return = telemetry (mixed units) - bias-dither arrays keyed by name - type dict[str, np.ndarray], each shape (B, N)
        st = self.helper_ring_values(_IS_STATE, True)
        u = self.helper_ring_values(_FS_UC)
        lock = st == B_LOCK
        r, rs = self.helper_ring_values(_FS_RATIO), self.helper_ring_values(_FS_R_SET)
        # locked means LOCK with the ratio within 10% of its target, and detuning_est_pm is NaN.
        return {"state": st, "locked": lock & (np.abs(r - rs) < 0.1 * np.abs(rs) + 1e-12), "detuning_est_pm":
                np.full(st.shape, np.nan), "integrator": u,
                "integrator_saturated": lock & ((u <= self.code_lo) | (u >= self.code_hi)), "ratio": r,
                "ratio_set": rs, "eps": self.helper_ring_values(_FS_EPS), "g_ratio_per_code": self.helper_ring_values(_FS_G_R),
                "g_dc_per_code": self.helper_ring_values(_FS_G_Y), "dc_codes": self.helper_ring_values(_FS_Y0),
                "fall_count": self.helper_ring_values(_IS_N_FALL, True), "cycles": self.helper_ring_values(_IS_CYCLES, True)}


assembly_register_controller("bias_dither", BiasDither)
