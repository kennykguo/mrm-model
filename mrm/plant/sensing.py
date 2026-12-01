# convert optical power and device temperatures to delayed sensor readings.
# MonitorHw holds realized monitor settings.
# MonitorBank advances its state and releases ADC sample blocks.
# monitor_tick_row is the per-world monitor kernel.
# monitor_release_row delivers ready samples before the controller runs.
# TempSensorBank and ReadbackBank handle temperature and heater V/I measurements.
# SensingBank combines these banks for the Python execution path.
# drop-port power and stray bus light create photocurrent.
# dark current adds a temperature-dependent background, even with no light.
# the front end filters or averages this current.
# noise, baseline subtraction, PGA gain, ADC errors, clipping, faults, and conversion latency change the released codes.
# a higher code therefore does not uniquely identify a resonance shift.
# each monitor uses either an integrate-and-dump window or a first-order RC filter.
# monitor_tick_row defines the exact white-noise update.
# flicker_coefficients builds the slower correlated noise.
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
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import NamedTuple

from mrm.params.realize import PlantParams, TempSensorParams

import numba as nb
from numpy.typing import ArrayLike, DTypeLike, NDArray
import numpy as np
from numba import njit

from mrm.core import rng
from mrm.core.timing import (fifo_capacity, fifo_pop_ready, fifo_push, next_edge, rate_to_period_ticks,
                             seconds_to_ticks)
from mrm.units import K_B, Q_E

__all__ = [
    # enums, flags, constants
    "AFE_RC", "AFE_INTEGRATE_DUMP", "AFE_TYPES", "FAULT_ADC_DROP", "FAULT_ADC_STUCK", "FAULT_ADC_SATURATE",
    "FAULT_DAC_GLITCH", "SAMPLE_OVERRANGE", "SAMPLE_INVALID", "SAMPLE_DROPPED", "SAMPLE_FLAG_SHIFT", "SAMPLE_CODE_MASK",
    "TEMP_SENSOR_TYPES", "N_FLICKER_COEF",
    "PR_RESP", "PR_BG", "PR_IBASE", "PR_GAIN_ERR", "PR_OFFSET", "PR_INL_BOW", "PR_ADC_UNIT", "NPR",
    "PW_GAIN_SCALE", "PW_DARK_I0", "PW_DARK_T0", "PW_DARK_EA", "PW_S_TIA", "PW_LSB", "PW_TEMPCO", "PW_T_REF",
    "PW_DNL", "PW_A_TICK", "PW_MU", "PW_DT", "NPW",
    "ADC_REF_SITES", "ADC_REF_PACKAGE_BASE", "ADC_REF_MONITOR_PD",
    "REF_TAP_SLOT_BASE", "PAT2_T_INT_S", "PAT2_C_INT_F", "PAT2_V_REF_V", "ADC_REF_T_K_DEFAULT",
    # numba kernels
    "dark_current_a", "adc_quantize", "flicker_step", "monitor_tick_row", "monitor_tick", "monitor_tick_par",
    "monitor_release_row", "monitor_release", "monitor_level_codes_row",
    "temp_tick_row", "temp_tick", "temp_release_row", "temp_release",
    "readback_tick_row", "readback_tick", "readback_release_row", "readback_release",
    "dac_glitch_row", "dac_glitch", "fault_mask_row", "fault_mask",
    # Python helpers
    "flicker_pole_set", "flicker_psd", "ou_window_coefficients", "ou_rc_coefficients", "flicker_coefficients",
    "draw_inl_bow_lsb", "adc_channel_dtype", "integrator_full_scale_a", "stream_keys",
    # Python API
    "MonitorHw", "MonitorBank", "MonitorRelease", "TempSensorsHw", "TempSensorBank", "ReadbackHw", "ReadbackBank",
    "SensingBank",
]

# enums and flags
AFE_RC = 0                 # same codes as mrm.params.realize.MonitorParams.afe_type (0 rc, 1 integrate_dump)
AFE_INTEGRATE_DUMP = 1
AFE_TYPES = {"rc": AFE_RC, "integrate_dump": AFE_INTEGRATE_DUMP}

# fault mask bits - one int8 per (B, N) per tick, from the scenario signals fault.* (see fault_mask_row)
FAULT_ADC_DROP = 1         # the sample is lost - not delivered - monitor_valid goes False
FAULT_ADC_STUCK = 2        # the converter repeats its last good code - monitor_valid goes False if flagged
FAULT_ADC_SATURATE = 4     # the converter output is forced to full scale - adc_overrange goes True
FAULT_DAC_GLITCH = 8       # a DAC output code glitch for that tick (see dac_glitch_row)

# flags carried with each sample through the latency FIFO.
# a FIFO entry is one int64 -
# entry = code | (flags << SAMPLE_FLAG_SHIFT),   code = entry & SAMPLE_CODE_MASK
SAMPLE_OVERRANGE = 1       # the conversion clipped, or the converter was forced to full scale
SAMPLE_INVALID = 2         # the sample must not be trusted - a dropped sample, or a stuck converter when stuck_flagged
SAMPLE_DROPPED = 4         # the sample was lost - no code reaches the controller
SAMPLE_FLAG_SHIFT = 40     # bit position of the flags in a FIFO entry (codes have at most 32 bits)
SAMPLE_CODE_MASK = (1 << 40) - 1   # the code bits of a FIFO entry

TEMP_SENSOR_TYPES = {"diode": 0, "rtd": 1, "thermistor": 2}

# where the monitor ADC's voltage reference sits (ring.monitor.adc_ref_site) - the temperature its tempco sees
ADC_REF_PACKAGE_BASE = 0   # thermal.t_base_k + thermal.xpu_rise_k (converter on its own die beside the PIC)
ADC_REF_MONITOR_PD = 1     # the ring's monitor_pd observer (converter next to the PD - one converter per ring)
ADC_REF_SITES = {"package_base": ADC_REF_PACKAGE_BASE, "monitor_pd": ADC_REF_MONITOR_PD}

# packed per-ring float parameters of a monitor bank, pr (B, N, NPR)
PR_RESP = 0       # responsivity, A/W
PR_BG = 1         # background (stray light) fraction of the bus power, 1
PR_IBASE = 2      # analog baseline current subtracted before the PGA, A
PR_GAIN_ERR = 3   # ADC gain error, fraction
PR_OFFSET = 4     # ADC offset, codes
PR_INL_BOW = 5    # INL bow amplitude, LSB (per device - equal for the rings of one converter)
PR_ADC_UNIT = 6   # index of the converter that serves the ring (adc_mux - n // channels_per_adc), an exact small
# integer stored as a float - it keys the DNL thresholds
NPR = 7   # number of PR_* columns of the per-ring monitor parameters pr (B, N, NPR)
# packed per-world float parameters, pw (B, NPW)
PW_GAIN_SCALE = 0  # lumped monitor-gain nuisance factor, 1
PW_DARK_I0 = 1     # dark current at T0, A
PW_DARK_T0 = 2     # reference temperature of the dark current, K
PW_DARK_EA = 3     # activation energy, J
PW_S_TIA = 4       # input-referred white current noise, one-sided A^2/Hz
PW_LSB = 5         # ADC LSB at PGA gain 1, A per code
PW_TEMPCO = 6      # ADC reference tempco, 1/K
PW_T_REF = 7       # temperature at which the ADC reference is exact, K
PW_DNL = 8         # DNL threshold spread, LSB (peak |DNL| < this value)
PW_A_TICK = 9      # rc AFE - exp(-dt/tau) (unused for integrate_dump)
PW_MU = 10         # rc AFE - 1/tau, 1/s (0 for integrate_dump)
PW_DT = 11         # plant tick, s
NPW = 12           # number of PW_* columns of the per-world monitor parameters pw (B, NPW)

# per-monitor-ring float state sf (B, N, NSF) and int state si (B, N, NSI)
_SF_ACC_I = 0         # integrate_dump - sum of i_k over the window ticks, A
_SF_ACC_VAR_SHOT = 1  # shot noise - int-dump sum of S_k/2 (A^2/Hz) - rc - decayed variance since the last sample (A^2)
_SF_ACC_VAR_TIA = 2   # TIA white noise - same as above
_SF_ACC_TICKS = 3     # integrate_dump - ticks accumulated in the window
_SF_Y_SIGNAL = 4      # rc - noiseless (deterministic) output, A
_SF_Y_SHOT = 5        # rc - shot-noise part of the output at the last sample, A
_SF_Y_TIA = 6         # rc - TIA-noise part of the output at the last sample, A
_SF_DECAY = 7         # rc - exp(-mu (t - t_last_sample)), the decay since the last sample
NSF = 8               # number of _SF_* columns of the per-ring float state sf (B, N, NSF)
_SI_PRIMED = 0        # 1 once the channel state is initialized (first tick after a reset)
_SI_LAST_CODE = 1     # last good code (what a stuck converter repeats)
NSI = 2               # number of _SI_* columns of the per-ring int state si (B, N, NSI)

# columns of one flicker pole's coefficient row, coef[j, :] (shape (J, N_FLICKER_COEF)) - see flicker_step
# new (x, c) = P (x, c) + L z,  P = [[P00, P01], [P10, P11]],  L lower-triangular, z two standard normals
# stationary start (x, c) = S z, S lower-triangular
_FL_P00 = 0
_FL_P01 = 1
_FL_P10 = 2
_FL_P11 = 3
_FL_L00 = 4
_FL_L10 = 5
_FL_L11 = 6
_FL_S00 = 7
_FL_S10 = 8
_FL_S11 = 9
N_FLICKER_COEF = 10   # number of _FL_* columns of one flicker pole's coefficient row

# counter-RNG slots - offsets inside one bank - a bank adds its slot_base
_SLOT_WHITE = 0
_SLOT_FLICKER = 16          # + pole index j (j < 1024)
_SLOT_FL_INIT = 2048        # + pole index j
_SLOT_INL = 0
REF_TAP_SLOT_BASE = 1 << 16  # slot offset of a reference-tap bank (design choice - < rng.SLOT_MAX)

# heater readback - the V and I codes share one int64 FIFO entry, entry = v_code | (i_code << _RB_I_SHIFT)
_RB_I_SHIFT = 32

# hardware constants (provenance stated)
PAT2_T_INT_S = 2e-6          # printed example, PAT-2 (US11409045) - T_int = 2 us = 400 x 5 ns (range 1-10 us)
PAT2_C_INT_F = 16e-12        # printed example, PAT-2 - integration capacitor 16 pF (range 10-20 pF)
PAT2_V_REF_V = 0.5           # printed, PAT-2 - Vref about 500 mV
ADC_REF_T_K_DEFAULT = 298.15  # assumed - the ADC reference is trimmed at 25 C (the G25 wafer maps of CAL-3, the heater P_FSR / V_FSR calibration target, are at 25 C)
_DEFAULT_DARK_EA_EV = 0.37   # inferred, docs/research/02_materials.md section 10 / mrm.materials.ge_pd_dark_ea_ev()
# (range 0.35-0.38 eV)
_DEFAULT_T0_K = 298.15       # printed, GF - dark current specified at 25 C
_FLICKER_F_MIN_HZ = 1e-3     # assumed - lowest flicker pole (~17 min) - below it 1/f noise acts as a static offset
_FLICKER_PER_DECADE = 2      # design choice - 2 per decade - < 0.05 dB ripple in band, -0.27 dB a decade from an edge
# (tested)
_TEMP_GAIN_REF_K = 298.15    # assumed - a temperature sensor's gain error pivots about its 25 C trim point
_RC_NUDGE = 1e-4             # design choice - an OU corner within 1e-4 of the RC corner is moved by 1e-4 (closed forms are singular at lambda = mu - the model error is ~1e-4 of one pole's variance)


# obtain one readback setting per device, or use the supplied shared fallback.
# axes - B = simulated worlds.
def helper_per_world_readback_setting(
    vals: dict,  # vals = settings (field units) - realized configuration values keyed by parameter name - type dict
    key: str,  # key = name (1) - configuration key for the requested setting - type str scalar
    default: float,  # default = x_default (field units) - fallback when the hardware setting is absent - type float scalar
) -> (
    float | NDArray[np.float64]  # return = x (field units) - hardware setting per world or the shared scalar default - type float scalar or float64 ndarray, shape (B,)
):
    v = vals.get(key)
    # preserve per-device variation by retaining the full flattened configuration vector.
    return default if v is None else np.asarray(v, dtype=float).reshape(-1)


# obtain the shared scalar readback setting from flattened configuration data.
def helper_scalar_readback_setting(
    vals: dict,  # vals = settings (field units) - realized configuration values keyed by parameter name - type dict
    key: str,  # key = name (1) - configuration key for the requested setting - type str scalar
    default: float,  # default = x_default (field units) - fallback when the hardware setting is absent - type float scalar
) -> (
    float  # return = x (field units) - shared hardware setting or default - type float scalar
):
    v = vals.get(key)
    # use the supplied fallback when the configuration has no value for this field.
    return default if v is None else float(np.asarray(v, dtype=float).reshape(-1)[0])


# integrate one exponential decay over the interval between samples.
def physics_integrated_noise_decay(
    period_s: float,  # period_s = T (s) - time between consecutive samples - type float scalar
    alpha: float,  # alpha = alpha (1/s) - decay rate of the integrated exponential - type float scalar
) -> (
    float  # return = E (s) - area under the exponential decay over one period - type float scalar
):
    # expm1 preserves the integral when the decay rate times the period is small.
    return -math.expm1(-alpha * period_s) / alpha


# small kernels
# compute photodiode current that flows without incident light.
# I_dark = I_0*exp[-(E_a/k_B)*(1/T-1/T_0)], with k_B in J/K.
# higher temperature raises this background current for positive E_a.
# inferred Ge activation energies span 0.35-0.38 eV - see docs/research/02_materials.md.
@njit(cache=True, _nrt=False)
def physics_photodiode_dark_current(
    i0_a: float,  # i0_a = I_0 (A) - dark current at the reference temperature - type float scalar
    t_k: float,  # t_k = T_PD (K) - photodiode temperature - type float scalar
    t0_k: float,  # t0_k = T_0 (K) - dark-current reference temperature - type float scalar
    ea_j: float,  # ea_j = E_a (J) - activation energy for dark current - type float scalar
) -> (
    float  # return = I_dark (A) - thermally generated diode current at the actual temperature - type float scalar
):
    # zero reference current gives zero by the diode law. for invalid current or temperature, zero is the fallback.
    if not (i0_a > 0.0) or not (t_k > 0.0) or not (t0_k > 0.0):
        return 0.0
    # subtract reciprocal temperatures to scale the measured reference current to the actual junction temperature.
    return i0_a * math.exp(-(ea_j / K_B) * (1.0 / t_k - 1.0 / t0_k))

dark_current_a = physics_photodiode_dark_current


# round to the nearest non-negative code and clip before converting to int64.
# half codes round upward.
# NaN or a negative input returns zero.
# x is in codes, and cmax is the upper rail.
@njit(cache=True)
def helper_round_to_unsigned_code(
    x: float,  # x = x (codes) - unquantized input code - type float scalar
    cmax: int,  # cmax = c_max (codes) - largest representable ADC or DAC code - type int scalar
) -> (
    int  # return = c (codes) - nearest integer code within the hardware rails - type int scalar
):
    # a negative or undefined unsigned code maps to the low rail.
    if not (x == x) or x < 0.0:
        return np.int64(0)
    # values beyond full scale saturate at the upper rail.
    if x > cmax:
        return np.int64(cmax)
    # adding half a code before flooring places transitions at half-integer thresholds.
    return np.int64(math.floor(x + 0.5))

_round_clip = helper_round_to_unsigned_code


# return code c's lower decision threshold in code units.
# the device-seeded uniform draw fixes this threshold across samples.
# shared converters use the same key.
@njit(cache=True)
def physics_adc_transition_threshold(
    c: int,  # c = c (codes) - index of the code above this transition - type int scalar
    dnl: float,  # dnl = delta_DNL (LSB) - converter threshold spread - type float scalar
    key: np.uint64,  # key = key (1) - counter-based random stream key - type np.uint64
    ring: int,  # ring = n (1) - channel or physical converter index in the random stream - type int scalar
    slot: int,  # slot = j_rng (1) - counter offset separating random draws - type int scalar
) -> (
    float  # return = c_edge (codes) - displaced analog threshold for entering this code - type float scalar
):
    # a converter-specific draw displaces each ideal half-code boundary by a fixed fraction of one LSB.
    return c - 0.5 + dnl * (rng.uniform(key, ring, c, slot) - 0.5)

_dnl_threshold = physics_adc_transition_threshold


# quantize an ideal (real-valued) code v into an integer code with INL and DNL.
# returns (code, overrange).
# INL - a smooth bow v += bow * 4 u (1 - u), u = v/code_max (ring.monitor.adc_inl_lsb - per device).
# DNL - the decision
# threshold of code c is T_c = c - 0.5 + d (u_c - 0.5), u_c uniform from the device stream, so code widths are 1 + d (u_{c+1} - u_c) and |DNL| < d - d <= 1 keeps the thresholds monotone (d = 1 allows missing codes).
# Saturation - v below -0.5 or at/above code_max + 0.5 (or NaN) clips to 0 / code_max with overrange = 1.
@njit(cache=True, _nrt=False)
def physics_quantize_adc_input(
    v: float,  # v = c_ideal (codes) - analog input expressed in ideal code intervals - type float scalar
    inl_bow_lsb: float,  # inl_bow_lsb = b_INL (LSB) - maximum smooth transfer error at midscale - type float scalar
    dnl_lsb: float,  # dnl_lsb = delta_DNL (LSB) - converter threshold spread - type float scalar
    code_max: int,  # code_max = c_max (codes) - largest representable ADC or DAC code - type int scalar
    key: np.uint64,  # key = key (1) - counter-based random stream key - type np.uint64
    ring: int,  # ring = n (1) - channel or physical converter index in the random stream - type int scalar
    slot: int,  # slot = j_rng (1) - counter offset separating random draws - type int scalar
) -> tuple[
    int,  # return[0] = c (codes) - integer converter output - type int scalar
    int,  # return[1] = over (1) - overrange flag for this conversion - type int scalar
]:
    # a missing analog input cannot identify a code and sets the overrange flag.
    if not (v == v):
        return (
            np.int64(0),
            1,
        )
    over = 0
    # test the input against the half-code boundaries before adding converter distortion.
    if v < -0.5 or v >= code_max + 0.5:
        over = 1
    # a nonzero INL bow bends the transfer most strongly near midscale.
    if inl_bow_lsb != 0.0:
        # express the input as a fraction of full scale for the parabolic error law.
        u = v / code_max
        # hold the normalized bow argument at zero below the lower rail.
        if u < 0.0:
            u = 0.0
        # hold the normalized bow argument at one above the upper rail.
        elif u > 1.0:
            u = 1.0
        # the parabolic error vanishes at both endpoints and equals the specified bow at midscale.
        v = v + inl_bow_lsb * 4.0 * u * (1.0 - u)
    # after the bow, an input below the first threshold saturates low.
    if v < -0.5:
        return (
            np.int64(0),
            1,
        )
    # after the bow, an input beyond the last threshold saturates high.
    if v >= code_max + 0.5:
        return (
            np.int64(code_max),
            1,
        )
    # start the threshold search at the nearest ideal code.
    c = np.int64(math.floor(v + 0.5))
    # bound the candidate below so every tested threshold belongs to a real code.
    if c < 0:
        c = np.int64(0)
    # the highest valid candidate is the last representable code.
    elif c > code_max:
        c = np.int64(code_max)
    # a converter with differential nonlinearity has displaced code boundaries.
    if dnl_lsb > 0.0:
        # move down while the input falls below this code's lower threshold.
        while c > 0 and v < physics_adc_transition_threshold(c, dnl_lsb, key, ring, slot):
            # step down while the input lies below this code's lower transition.
            c -= 1
        # move up while the input reaches the next code's lower threshold.
        while c < code_max and v >= physics_adc_transition_threshold(c + 1, dnl_lsb, key, ring, slot):
            # step up while the input reaches the next code's transition.
            c += 1
    return (
        c,
        over,
    )

adc_quantize = physics_quantize_adc_input


# advance one channel's J correlated flicker states and return their total sample contribution.
# fx stores each OU value at the last sample instant.
# fc stores its contribution to the previous sample — the window mean for integrate-and-dump, or the RC output.
# each coefficient row contains transition P, noise Cholesky factor L, and stationary-start factor S.
# the update is (x, c) <- P*(x, c) + L*z.
# two standard-normal draws per pole use the same channel, sample tick, and assigned slot.
# axes - C = ten transition and noise coefficients, F = flicker poles.
@njit(cache=True, _nrt=False)
def physics_update_flicker_poles(
    key: np.uint64,  # key = key (1) - counter-based random stream key - type np.uint64
    ring: int,  # ring = n (1) - channel or physical converter index in the random stream - type int scalar
    tick: int,  # tick = k (ticks) - start of the plant interval or noise update edge - type int scalar
    slot0: int,  # slot0 = j_rng (1) - counter offset separating random draws - type int scalar
    coef: NDArray[np.float64],  # coef = F_j (mixed units) - transition, noise and stationary-start coefficients for each flicker pole - type float64 ndarray, shape (F,C)
    fx: NDArray[np.float64],  # fx = x_j (channel units) - instantaneous noise state per pole - type float64 ndarray, shape (F,)
    fc: NDArray[np.float64],  # fc = y_j (channel units) - filtered noise contribution per pole - type float64 ndarray, shape (F,)
) -> (
    float  # return = y (channel units) - sum of the filtered pole contributions - type float scalar
):
    sample_contribution = 0.0
    # each independent pole contributes one component of the detector's low-frequency noise.
    for j in range(coef.shape[0]):
        # two independent normal draws generate the correlated increments of pole and filtered output.
        z1, z2 = rng.normal2(key, ring, tick, slot0 + j)
        previous_ou_value = fx[j]
        previous_contribution = fc[j]
        # the first transition-matrix row advances the pole state and adds its correlated noise increment.
        next_ou_value = (
            coef[j, _FL_P00] * previous_ou_value + coef[j, _FL_P01] * previous_contribution + coef[j, _FL_L00] * z1
        )
        # the second transition-matrix row advances the measured contribution with the same first draw and an independent second draw.
        next_contribution = (
            coef[j, _FL_P10] * previous_ou_value + coef[j, _FL_P11] * previous_contribution
            + coef[j, _FL_L10] * z1 + coef[j, _FL_L11] * z2
        )
        fx[j] = next_ou_value
        # retain this filtered contribution as the starting value for the next sample.
        fc[j] = next_contribution
        # sum this pole's measured current contribution with those of the other noise poles.
        sample_contribution += next_contribution
    return sample_contribution

flicker_step = physics_update_flicker_poles


# draw the channel's flicker states from their stationary joint distribution.
# _FL_S* columns store the Cholesky factor.
# initialization uses distinct counter-RNG slots.
# axes - C = ten transition and noise coefficients, F = flicker poles.
@njit(cache=True, _nrt=False)
def assembly_stationary_flicker_state(
    key: np.uint64,  # key = key (1) - counter-based random stream key - type np.uint64
    ring: int,  # ring = n (1) - channel or physical converter index in the random stream - type int scalar
    tick: int,  # tick = k (ticks) - start of the plant interval or noise update edge - type int scalar
    slot0: int,  # slot0 = j_rng (1) - counter offset separating random draws - type int scalar
    coef: NDArray[np.float64],  # coef = F_j (mixed units) - transition, noise and stationary-start coefficients for each flicker pole - type float64 ndarray, shape (F,C)
    fx: NDArray[np.float64],  # fx = x_j (channel units) - instantaneous noise state per pole - type float64 ndarray, shape (F,)
    fc: NDArray[np.float64],  # fc = y_j (channel units) - filtered noise contribution per pole - type float64 ndarray, shape (F,)
) -> (
    None  # return = None - initialize pole and filtered states at their joint stationary distribution - type None
):
    # draw the initial pole state and filtered contribution from their joint stationary distribution.
    for j in range(coef.shape[0]):
        # a separate counter slot gives each pole a reproducible independent draw.
        z1, z2 = rng.normal2(key, ring, tick, slot0 + j)
        fx[j] = coef[j, _FL_S00] * z1
        fc[j] = coef[j, _FL_S10] * z1 + coef[j, _FL_S11] * z2

_flicker_init = assembly_stationary_flicker_state


# monitor kernels
# Integrate plant interval [k, k+1) for the N monitor channels of one world, then take, convert and queue the samples whose sample tick is k + 1.
# i_dark_in (N,), optional - the PD dark currents dark_current_a(pw[PW_DARK_I0], t_pd_k, pw[PW_DARK_T0], pw[PW_DARK_EA]) already computed by the caller (the engine shares them with Truth).
# inputs have shape (N,).
# p_pd_w (W) sums drop-port power over all lines and orders.
# p_bg_w (W) is the bus power used for background pickup.
# t_pd_k (K) is the monitor_pd observer temperature.
# t_adc_k (K) is the selected ADC reference-site temperature.
# MonitorHw.adc_temperature selects the PD observer or package base.
# pga_sel is a clipped int64 PGA index, and fault is an int8 FAULT_* mask.
# Parameters - pr (N, NPR), pw (NPW,), lat (ADC latency, ticks), phase (N,) sample phases (ticks, adc_mux), pga_gains (G,) (empty = gain 1), fl_coef (J, N_FLICKER_COEF) flicker coefficients (J = 0 - no flicker).
# Switches - afe_type (AFE_*), window_ticks W, period_ticks P (W <= P), code_max = 2^bits - 1, shot_on, stuck_flagged (a stuck converter marks its samples invalid), slot_base (counter-RNG slot offset of this bank).
# Keys (uint64) - key_adc (TIA + flicker, noise seed), key_shot (shot noise, noise seed), key_dnl (DNL, device seed - the thresholds are keyed by the ring's converter pr[n, PR_ADC_UNIT], so rings that share a converter share them).
# State - sf (N, NSF), si (N, NSI), fx/fc (N, J), FIFO fv/fr/fm (N, C) (mrm.core.timing).
# out_sampled (N,) int8 - 0 no sample, 1 sample queued, 2 sample lost because the FIFO was full.
# for an integrate-and-dump mean, accumulate S_k/2 and draw once at the sample.
# variance equals
# sum(S_k/2)*dt/(n*dt)^2.
# constant S gives S/(2*window_s).
# for an RC filter with mu = 1/tau, a = exp(-mu*dt), each tick adds variance (S*mu/4)*(1-a^2).
# carry the noise state across samples
# and decay its accumulated variance exactly.
# stationary variance is S/(4*tau).
# these updates use the filter's discrete covariance, rather than a guessed noise bandwidth.
# axes - A = gain settings, C = ten transition and noise coefficients, D = queue slots, F = flicker poles, N = rings or lanes.
@njit(cache=True, _nrt=False)
def physics_monitor_tick_row(
    k: int,  # k = k (ticks) - start of the plant interval or noise update edge - type int scalar
    p_pd_w: NDArray[np.float64],  # p_pd_w = P_PD (W) - optical power reaching the monitor diode - type float64 ndarray, shape (N,)
    p_bg_w: NDArray[np.float64],  # p_bg_w = P_bg (W) - background optical power before stray-light coupling - type float64 ndarray, shape (N,)
    t_pd_k: NDArray[np.float64],  # t_pd_k = T_PD (K) - photodiode temperature used for dark current - type float64 ndarray, shape (N,)
    t_adc_k: NDArray[np.float64],  # t_adc_k = T_ADC (K) - converter reference temperature used for gain drift - type float64 ndarray, shape (N,)
    pga_sel: NDArray[np.int64],  # pga_sel = i_g (1) - programmable amplifier gain index - type int64 ndarray, shape (N,)
    fault: NDArray[np.int8],  # fault = fault (1) - hardware fault bit mask - type int8 ndarray, shape (N,)
    pr: NDArray[np.float64],  # pr = p_ring (mixed units) - ring parameters for responsivity, background, baseline, gain, offset, bow and converter index - type float64 ndarray, shape (N,7)
    pw: NDArray[np.float64],  # pw = p_world (mixed units) - shared detector, noise, transfer and timing parameters - type float64 ndarray, shape (12,)
    lat: int,  # lat = d_ADC (ticks) - conversion-to-release delay - type int scalar
    phase: NDArray[np.int64],  # phase = k_phase (ticks) - per-ring sample phase within the converter period - type int64 ndarray, shape (N,)
    pga_gains: NDArray[np.float64],  # pga_gains = G (1) - available programmable analog gains - type float64 ndarray, shape (A,)
    fl_coef: NDArray[np.float64],  # fl_coef = F_j (mixed units) - transition, noise and stationary-start coefficients for each flicker pole - type float64 ndarray, shape (F,C)
    afe_type: int,  # afe_type = front_end (1) - analog converter front-end mode - type int scalar
    window_ticks: int,  # window_ticks = n_int (ticks) - duration of an integrating front-end window - type int scalar
    period_ticks: int,  # period_ticks = n_period (ticks) - interval between conversions - type int scalar
    code_max: int,  # code_max = c_max (codes) - largest representable ADC or DAC code - type int scalar
    shot_on: int,  # shot_on = enable_shot (1) - include detector shot noise - type int scalar
    stuck_flagged: int,  # stuck_flagged = flag_stuck (1) - mark repeated stuck-converter samples as invalid - type int scalar
    slot_base: int,  # slot_base = j_rng (1) - counter offset separating random draws - type int scalar
    key_adc: np.uint64,  # key_adc = key (1) - counter-based random stream key - type np.uint64
    key_shot: np.uint64,  # key_shot = key (1) - counter-based random stream key - type np.uint64
    key_dnl: np.uint64,  # key_dnl = key (1) - counter-based random stream key - type np.uint64
    sf: NDArray[np.float64],  # sf = s_float (mixed units) - current, noise variance and RC history by ring - type float64 ndarray, shape (N,8)
    si: NDArray[np.int64],  # si = s_int (mixed units) - initialization flag and most recent good code - type int64 ndarray, shape (N,2)
    fx: NDArray[np.float64],  # fx = x_j (channel units) - instantaneous noise state per pole - type float64 ndarray, shape (N,F)
    fc: NDArray[np.float64],  # fc = y_j (channel units) - filtered noise contribution per pole - type float64 ndarray, shape (N,F)
    fv: NDArray[np.int64],  # fv = c_fifo (codes) - pending packed conversions by channel and queue slot - type int64 ndarray, shape (N,D)
    fr: NDArray[np.int64],  # fr = k_due (ticks) - release edge for each queued conversion - type int64 ndarray, shape (N,D)
    fm: NDArray[np.int64],  # fm = q (1) - queue head and count for each channel - type int64 ndarray, shape (N,2)
    out_sampled: NDArray[np.int8],  # out_sampled = sampled (1) - zero between edges, one when queued and two on overflow - type int8 ndarray, shape (N,)
    i_dark_in: NDArray[np.float64] | None = None,  # i_dark_in = I_dark (A) - precomputed dark current at the monitor temperature - type float64 ndarray, shape (N,) or None
) -> (
    None  # return = None - advance analog state and enqueue each completed converter sample - type None
):
    n_rings = p_pd_w.shape[0]
    n_pga = pga_gains.shape[0]
    gain_scale = pw[PW_GAIN_SCALE]
    dark_reference_a = pw[PW_DARK_I0]
    dark_reference_k = pw[PW_DARK_T0]
    dark_activation_j = pw[PW_DARK_EA]
    tia_noise_psd_a2_per_hz = pw[PW_S_TIA]  # TIA white noise PSD, one-sided A^2/Hz
    rc_state_retention = pw[PW_A_TICK]  # rc - exp(-dt/tau)
    rc_decay_rate_per_s = pw[PW_MU]  # rc - 1/tau, 1/s
    tick_duration_s = pw[PW_DT]
    # squared amplitude retention gives retained variance, so its complement supplies the new noise variance fraction.
    rc_variance_injection_fraction = 1.0 - rc_state_retention * rc_state_retention
    # each ring integrates its own photocurrent over the interval ending at the next sample edge.
    for n in range(n_rings):
        out_sampled[n] = 0
        # responsivity converts collected light to current, including the configured fraction of background light.
        signal_current_a = gain_scale * pr[n, PR_RESP] * (p_pd_w[n] + pr[n, PR_BG] * p_bg_w[n])
        # evaluate dark current at this ring's temperature when no precomputed current was supplied.
        if i_dark_in is None:
            photodiode_dark_current_a = physics_photodiode_dark_current(
                dark_reference_a, t_pd_k[n], dark_reference_k, dark_activation_j
            )
        else:
            # reuse the supplied dark current to keep the optical and sensor calculations consistent.
            photodiode_dark_current_a = i_dark_in[n]
        # signal and dark carriers both reach the front end before baseline subtraction.
        total_current_a = signal_current_a + photodiode_dark_current_a
        # one-sided shot-noise PSD in A^2/Hz
        shot_noise_psd_a2_per_hz = (
            2.0 * Q_E * (abs(signal_current_a) + photodiode_dark_current_a) if shot_on else 0.0
        )
        sample_tick = next_edge(k + 1, period_ticks, phase[n])  # next sample tick (>= k + 1)
        # initialize once so the RC channel starts at the present DC current.
        if si[n, _SI_PRIMED] == 0:
            sf[n, _SF_ACC_I] = 0.0
            sf[n, _SF_ACC_TICKS] = 0.0
            sf[n, _SF_Y_SIGNAL] = total_current_a  # rc - start in steady state
            sf[n, _SF_Y_SHOT] = 0.0
            sf[n, _SF_Y_TIA] = 0.0
            sf[n, _SF_DECAY] = 1.0
            if afe_type == AFE_RC:  # stationary start - accumulated variance = S/(4 tau)
                # initialize shot variance to its one-sided spectral density times the RC noise bandwidth, one quarter of the decay rate.
                sf[n, _SF_ACC_VAR_SHOT] = 0.25 * shot_noise_psd_a2_per_hz * rc_decay_rate_per_s
                # initialize amplifier variance using the same noise bandwidth and its own spectral density.
                sf[n, _SF_ACC_VAR_TIA] = 0.25 * tia_noise_psd_a2_per_hz * rc_decay_rate_per_s
            else:
                # an empty integration window has accumulated zero noise variance.
                sf[n, _SF_ACC_VAR_SHOT] = 0.0
                sf[n, _SF_ACC_VAR_TIA] = 0.0
            # initialize only the flicker poles included in this hardware configuration.
            if fl_coef.shape[0] > 0:
                # start flicker in steady state so reset does not create a quiet startup transient.
                assembly_stationary_flicker_state(key_adc, n, k, slot_base + _SLOT_FL_INIT, fl_coef, fx[n], fc[n])
            si[n, _SI_PRIMED] = 1
        # the integrating front end accumulates only intervals inside its acquisition window.
        if afe_type == AFE_INTEGRATE_DUMP:
            if k >= sample_tick - window_ticks:  # this interval is inside the window of the sample
                # sum current samples inside the measurement window for the eventual mean.
                sf[n, _SF_ACC_I] += total_current_a
                # accumulate half the one-sided shot spectrum before normalizing by the integration interval.
                sf[n, _SF_ACC_VAR_SHOT] += 0.5 * shot_noise_psd_a2_per_hz
                # accumulate the amplifier spectrum with the same one-sided normalization.
                sf[n, _SF_ACC_VAR_TIA] += 0.5 * tia_noise_psd_a2_per_hz
                # count the ticks that contribute to this window average.
                sf[n, _SF_ACC_TICKS] += 1.0
        else:
            # retain the old filtered current and add the complementary fraction of the held input current.
            sf[n, _SF_Y_SIGNAL] = (
                rc_state_retention * sf[n, _SF_Y_SIGNAL] + (1.0 - rc_state_retention) * total_current_a
            )  # exact for a ZOH input
            # multiply the previous sample's noise memory by one more tick of RC decay.
            sf[n, _SF_DECAY] *= rc_state_retention
            # decayed variance since the last sample - the discrete Gramian of the RC filter
            sf[n, _SF_ACC_VAR_SHOT] = (
                rc_state_retention * rc_state_retention * sf[n, _SF_ACC_VAR_SHOT]
                + 0.25 * shot_noise_psd_a2_per_hz * rc_decay_rate_per_s * rc_variance_injection_fraction
            )
            # attenuate the old amplifier variance by squared retention and add this tick's fresh noise variance.
            sf[n, _SF_ACC_VAR_TIA] = (
                rc_state_retention * rc_state_retention * sf[n, _SF_ACC_VAR_TIA]
                + 0.25 * tia_noise_psd_a2_per_hz * rc_decay_rate_per_s * rc_variance_injection_fraction
            )
        # between sample edges the analog state evolves but the ADC produces no code.
        if k + 1 != sample_tick:
            continue
        # take the sample - filtered_current_a is the front-end output current in A
        tia_noise_draw = rng.normal(key_adc, n, sample_tick, slot_base + _SLOT_WHITE)
        # shot noise draws use an independent stream so disabling them preserves the amplifier noise sequence.
        shot_noise_draw = rng.normal(key_shot, n, sample_tick, slot_base) if shot_on else 0.0
        # the integrating converter reports the mean of the completed window.
        if afe_type == AFE_INTEGRATE_DUMP:
            window_count = sf[n, _SF_ACC_TICKS]
            # guard the divisor when no ticks contributed to this window.
            if window_count < 1.0:
                window_count = 1.0
            # normalize by the number of contributing ticks so a constant input gives the same measured current.
            filtered_current_a = sf[n, _SF_ACC_I] / window_count
            # window-mean noise - Var = sum_k (S_k/2) dt / (m dt)^2 = acc / (m^2 dt)
            filtered_current_a += (
                math.sqrt(sf[n, _SF_ACC_VAR_SHOT] / (window_count * window_count * tick_duration_s))
                * shot_noise_draw
                + math.sqrt(sf[n, _SF_ACC_VAR_TIA] / (window_count * window_count * tick_duration_s))
                * tia_noise_draw
            )
            sf[n, _SF_ACC_I] = 0.0
            sf[n, _SF_ACC_VAR_SHOT] = 0.0
            sf[n, _SF_ACC_VAR_TIA] = 0.0
            sf[n, _SF_ACC_TICKS] = 0.0
        else:
            # the RC output retains the old noise sample and adds the independent noise accumulated since then.
            shot_current_a = (
                sf[n, _SF_DECAY] * sf[n, _SF_Y_SHOT] + math.sqrt(sf[n, _SF_ACC_VAR_SHOT]) * shot_noise_draw
            )
            # combine the decayed previous amplifier current with a Gaussian increment scaled by its accumulated RMS.
            tia_current_a = (
                sf[n, _SF_DECAY] * sf[n, _SF_Y_TIA] + math.sqrt(sf[n, _SF_ACC_VAR_TIA]) * tia_noise_draw
            )
            sf[n, _SF_Y_SHOT] = shot_current_a
            sf[n, _SF_Y_TIA] = tia_current_a
            sf[n, _SF_ACC_VAR_SHOT] = 0.0
            sf[n, _SF_ACC_VAR_TIA] = 0.0
            # reset the decay factor to one at the new sample origin.
            sf[n, _SF_DECAY] = 1.0
            # add the signal and both noise currents at the filter output.
            filtered_current_a = sf[n, _SF_Y_SIGNAL] + shot_current_a + tia_current_a
        # include low-frequency noise only when the hardware specifies flicker poles.
        if fl_coef.shape[0] > 0:
            # sum the filtered pole contributions at this conversion edge.
            filtered_current_a += physics_update_flicker_poles(
                key_adc, n, sample_tick, slot_base + _SLOT_FLICKER, fl_coef, fx[n], fc[n]
            )
        # subtract the analog baseline, select PGA gain, and convert to ADC codes
        filtered_current_a -= pr[n, PR_IBASE]
        pga_gain = 1.0
        # an empty gain table represents unity gain.
        if n_pga > 0:
            sel = pga_sel[n]
            # select the first physical gain setting for negative requests.
            if sel < 0:
                sel = 0
            # use the highest available gain when the requested setting exceeds the table.
            elif sel > n_pga - 1:
                # the largest valid selector is one below the number of gains.
                sel = n_pga - 1
            pga_gain = pga_gains[sel]
        reference_gain_factor = 1.0 + pw[PW_TEMPCO] * (
            t_adc_k[n] - pw[PW_T_REF]
        )  # reference drift with its temperature
        # convert filtered current to codes with the gain and reference correction, then add the code offset.
        ideal_code = (
            filtered_current_a * pga_gain / pw[PW_LSB] * (1.0 + pr[n, PR_GAIN_ERR]) / reference_gain_factor
            + pr[n, PR_OFFSET]
        )
        code, over = physics_quantize_adc_input(
            ideal_code,
            pr[n, PR_INL_BOW],
            pw[PW_DNL],
            code_max,
            key_dnl,
            np.int64(pr[n, PR_ADC_UNIT]),
            slot_base,
        )
        # preserve overrange independently of any subsequently injected converter fault.
        flags = SAMPLE_OVERRANGE if over else 0
        fault_n = fault[n]
        # a saturation fault forces the upper rail even if the signal is in range.
        if fault_n & FAULT_ADC_SATURATE:
            code = np.int64(code_max)
            # mark the forced upper rail as an overrange reading.
            flags |= SAMPLE_OVERRANGE
        # a set stuck-fault bit selects the previous good conversion.
        if fault_n & FAULT_ADC_STUCK:
            # the frozen converter reports its last good code - the clip state of the hidden conversion is not seen
            code = si[n, _SI_LAST_CODE]
            # stuck samples can be held silently or marked invalid according to the hardware configuration.
            flags = SAMPLE_INVALID if stuck_flagged else 0
        # a dropout records an invalid conversion for this sample edge.
        if fault_n & FAULT_ADC_DROP:
            # mark both invalidity and its cause so downstream logic can distinguish a dropped sample.
            flags |= SAMPLE_INVALID | SAMPLE_DROPPED
        # retain a new last-good code only if the converter produced a fresh reading.
        if not (fault_n & (FAULT_ADC_STUCK | FAULT_ADC_DROP)):
            si[n, _SI_LAST_CODE] = code
        # queue the sample for release at sample tick + ADC latency
        sample_queued = fifo_push(
            fv, fr, fm, n, code | (np.int64(flags) << SAMPLE_FLAG_SHIFT), sample_tick + lat
        )
        # distinguish a queued sample from a full FIFO so the caller can report overflow.
        out_sampled[n] = 1 if sample_queued else 2

monitor_tick_row = physics_monitor_tick_row


# Batched `monitor_tick_row` - (B, N) inputs, pr (B, N, NPR), pw (B, NPW), lat (B,), fl_coef (B, J, N_FLICKER_COEF), keys (B,) uint64, state (B, ...).
# Sequential loop over b.
# axes - A = gain settings, B = simulated worlds, C = ten transition and noise coefficients, D = queue slots, F = flicker poles, N = rings or lanes.
@njit(cache=True)
def physics_monitor_bank_tick(
    k: int,  # k = k (ticks) - start of the plant interval or noise update edge - type int scalar
    p_pd_w: NDArray[np.float64],  # p_pd_w = P_PD (W) - optical power reaching the monitor diode - type float64 ndarray, shape (B,N)
    p_bg_w: NDArray[np.float64],  # p_bg_w = P_bg (W) - background optical power before stray-light coupling - type float64 ndarray, shape (B,N)
    t_pd_k: NDArray[np.float64],  # t_pd_k = T_PD (K) - photodiode temperature used for dark current - type float64 ndarray, shape (B,N)
    t_adc_k: NDArray[np.float64],  # t_adc_k = T_ADC (K) - converter reference temperature used for gain drift - type float64 ndarray, shape (B,N)
    pga_sel: NDArray[np.int64],  # pga_sel = i_g (1) - programmable amplifier gain index - type int64 ndarray, shape (B,N)
    fault: NDArray[np.int8],  # fault = fault (1) - hardware fault bit mask - type int8 ndarray, shape (B,N)
    pr: NDArray[np.float64],  # pr = p_ring (mixed units) - ring parameters for responsivity, background, baseline, gain, offset, bow and converter index - type float64 ndarray, shape (B,N,7)
    pw: NDArray[np.float64],  # pw = p_world (mixed units) - shared detector, noise, transfer and timing parameters - type float64 ndarray, shape (B,12)
    lat: NDArray[np.int64],  # lat = d_ADC (ticks) - conversion-to-release delay - type int64 ndarray, shape (B,)
    phase: NDArray[np.int64],  # phase = k_phase (ticks) - per-ring sample phase within the converter period - type int64 ndarray, shape (N,)
    pga_gains: NDArray[np.float64],  # pga_gains = G (1) - available programmable analog gains - type float64 ndarray, shape (A,)
    fl_coef: NDArray[np.float64],  # fl_coef = F_j (mixed units) - transition, noise and stationary-start coefficients for each flicker pole - type float64 ndarray, shape (B,F,C)
    afe_type: int,  # afe_type = front_end (1) - analog converter front-end mode - type int scalar
    window_ticks: int,  # window_ticks = n_int (ticks) - duration of an integrating front-end window - type int scalar
    period_ticks: int,  # period_ticks = n_period (ticks) - interval between conversions - type int scalar
    code_max: int,  # code_max = c_max (codes) - largest representable ADC or DAC code - type int scalar
    shot_on: int,  # shot_on = enable_shot (1) - include detector shot noise - type int scalar
    stuck_flagged: int,  # stuck_flagged = flag_stuck (1) - mark repeated stuck-converter samples as invalid - type int scalar
    slot_base: int,  # slot_base = j_rng (1) - counter offset separating random draws - type int scalar
    key_adc: NDArray[np.uint64],  # key_adc = key (1) - counter-based random stream key - type uint64 ndarray, shape (B,)
    key_shot: NDArray[np.uint64],  # key_shot = key (1) - counter-based random stream key - type uint64 ndarray, shape (B,)
    key_dnl: NDArray[np.uint64],  # key_dnl = key (1) - counter-based random stream key - type uint64 ndarray, shape (B,)
    sf: NDArray[np.float64],  # sf = s_float (mixed units) - current, noise variance and RC history by ring - type float64 ndarray, shape (B,N,8)
    si: NDArray[np.int64],  # si = s_int (mixed units) - initialization flag and most recent good code - type int64 ndarray, shape (B,N,2)
    fx: NDArray[np.float64],  # fx = x_j (channel units) - instantaneous noise state per pole - type float64 ndarray, shape (B,N,F)
    fc: NDArray[np.float64],  # fc = y_j (channel units) - filtered noise contribution per pole - type float64 ndarray, shape (B,N,F)
    fv: NDArray[np.int64],  # fv = c_fifo (codes) - pending packed conversions by channel and queue slot - type int64 ndarray, shape (B,N,D)
    fr: NDArray[np.int64],  # fr = k_due (ticks) - release edge for each queued conversion - type int64 ndarray, shape (B,N,D)
    fm: NDArray[np.int64],  # fm = q (1) - queue head and count for each channel - type int64 ndarray, shape (B,N,2)
    out_sampled: NDArray[np.int8],  # out_sampled = sampled (1) - zero between edges, one when queued and two on overflow - type int8 ndarray, shape (B,N)
) -> (
    None  # return = None - advance analog state and enqueue each completed converter sample - type None
):
    # independent worlds share the sample schedule and keep separate analog and queue state.
    for b in range(p_pd_w.shape[0]):
        physics_monitor_tick_row(k, p_pd_w[b], p_bg_w[b], t_pd_k[b], t_adc_k[b], pga_sel[b], fault[b], pr[b], pw[b],
                         lat[b], phase, pga_gains, fl_coef[b], afe_type, window_ticks, period_ticks, code_max,
                         shot_on, stuck_flagged, slot_base, key_adc[b], key_shot[b], key_dnl[b], sf[b], si[b],
                         fx[b], fc[b], fv[b], fr[b], fm[b], out_sampled[b])

monitor_tick = physics_monitor_bank_tick


# run monitor_tick with independent worlds in parallel.
# each draw depends only on its seed, stream, channel, sample tick, and slot.
# thread count does not alter results.
# axes - A = gain settings, B = simulated worlds, C = ten transition and noise coefficients, D = queue slots, F = flicker poles, N = rings or lanes.
@njit(cache=True, parallel=True)
def physics_parallel_monitor_bank_tick(
    k: int,  # k = k (ticks) - start of the plant interval or noise update edge - type int scalar
    p_pd_w: NDArray[np.float64],  # p_pd_w = P_PD (W) - optical power reaching the monitor diode - type float64 ndarray, shape (B,N)
    p_bg_w: NDArray[np.float64],  # p_bg_w = P_bg (W) - background optical power before stray-light coupling - type float64 ndarray, shape (B,N)
    t_pd_k: NDArray[np.float64],  # t_pd_k = T_PD (K) - photodiode temperature used for dark current - type float64 ndarray, shape (B,N)
    t_adc_k: NDArray[np.float64],  # t_adc_k = T_ADC (K) - converter reference temperature used for gain drift - type float64 ndarray, shape (B,N)
    pga_sel: NDArray[np.int64],  # pga_sel = i_g (1) - programmable amplifier gain index - type int64 ndarray, shape (B,N)
    fault: NDArray[np.int8],  # fault = fault (1) - hardware fault bit mask - type int8 ndarray, shape (B,N)
    pr: NDArray[np.float64],  # pr = p_ring (mixed units) - ring parameters for responsivity, background, baseline, gain, offset, bow and converter index - type float64 ndarray, shape (B,N,7)
    pw: NDArray[np.float64],  # pw = p_world (mixed units) - shared detector, noise, transfer and timing parameters - type float64 ndarray, shape (B,12)
    lat: NDArray[np.int64],  # lat = d_ADC (ticks) - conversion-to-release delay - type int64 ndarray, shape (B,)
    phase: NDArray[np.int64],  # phase = k_phase (ticks) - per-ring sample phase within the converter period - type int64 ndarray, shape (N,)
    pga_gains: NDArray[np.float64],  # pga_gains = G (1) - available programmable analog gains - type float64 ndarray, shape (A,)
    fl_coef: NDArray[np.float64],  # fl_coef = F_j (mixed units) - transition, noise and stationary-start coefficients for each flicker pole - type float64 ndarray, shape (B,F,C)
    afe_type: int,  # afe_type = front_end (1) - analog converter front-end mode - type int scalar
    window_ticks: int,  # window_ticks = n_int (ticks) - duration of an integrating front-end window - type int scalar
    period_ticks: int,  # period_ticks = n_period (ticks) - interval between conversions - type int scalar
    code_max: int,  # code_max = c_max (codes) - largest representable ADC or DAC code - type int scalar
    shot_on: int,  # shot_on = enable_shot (1) - include detector shot noise - type int scalar
    stuck_flagged: int,  # stuck_flagged = flag_stuck (1) - mark repeated stuck-converter samples as invalid - type int scalar
    slot_base: int,  # slot_base = j_rng (1) - counter offset separating random draws - type int scalar
    key_adc: NDArray[np.uint64],  # key_adc = key (1) - counter-based random stream key - type uint64 ndarray, shape (B,)
    key_shot: NDArray[np.uint64],  # key_shot = key (1) - counter-based random stream key - type uint64 ndarray, shape (B,)
    key_dnl: NDArray[np.uint64],  # key_dnl = key (1) - counter-based random stream key - type uint64 ndarray, shape (B,)
    sf: NDArray[np.float64],  # sf = s_float (mixed units) - current, noise variance and RC history by ring - type float64 ndarray, shape (B,N,8)
    si: NDArray[np.int64],  # si = s_int (mixed units) - initialization flag and most recent good code - type int64 ndarray, shape (B,N,2)
    fx: NDArray[np.float64],  # fx = x_j (channel units) - instantaneous noise state per pole - type float64 ndarray, shape (B,N,F)
    fc: NDArray[np.float64],  # fc = y_j (channel units) - filtered noise contribution per pole - type float64 ndarray, shape (B,N,F)
    fv: NDArray[np.int64],  # fv = c_fifo (codes) - pending packed conversions by channel and queue slot - type int64 ndarray, shape (B,N,D)
    fr: NDArray[np.int64],  # fr = k_due (ticks) - release edge for each queued conversion - type int64 ndarray, shape (B,N,D)
    fm: NDArray[np.int64],  # fm = q (1) - queue head and count for each channel - type int64 ndarray, shape (B,N,2)
    out_sampled: NDArray[np.int8],  # out_sampled = sampled (1) - zero between edges, one when queued and two on overflow - type int8 ndarray, shape (B,N)
) -> (
    None  # return = None - advance analog state and enqueue each completed converter sample - type None
):
    # each parallel iteration writes only its own world's measurement and noise history.
    for b in nb.prange(p_pd_w.shape[0]):
        physics_monitor_tick_row(k, p_pd_w[b], p_bg_w[b], t_pd_k[b], t_adc_k[b], pga_sel[b], fault[b], pr[b], pw[b],
                         lat[b], phase, pga_gains, fl_coef[b], afe_type, window_ticks, period_ticks, code_max,
                         shot_on, stuck_flagged, slot_base, key_adc[b], key_shot[b], key_dnl[b], sf[b], si[b],
                         fx[b], fc[b], fv[b], fr[b], fm[b], out_sampled[b])

monitor_tick_par = physics_parallel_monitor_bank_tick


# release one world's ready monitor samples before a controller update.
# release tick equals sample tick plus lat.
# out_samples and out_ticks have shape (N, M).
# each ring's first out_count entries are valid and ordered by sample tick.
# later entries are zero.
# latest holds the previous code until at least one non-dropped sample arrives.
# out_valid is false if any released sample was invalid, including a dropped or flagged stuck sample.
# out_over marks clipping or forced saturation among non-dropped samples.
# out_new marks at least one delivered code.
# these flags describe this release, not the held latest value's full history.
# if more than M codes arrive, keep the newest M and return the number discarded.
# this can occur when the caller releases less often than its declared period.
# a dropped conversion does not supply a code.
# axes - D = queue slots, M = released sample slots, N = rings or lanes.
@njit(cache=True, _nrt=False)
def io_release_monitor_row(
    now: int,  # now = k_now (ticks) - controller edge at which samples become visible - type int scalar
    lat: int,  # lat = d_ADC (ticks) - conversion-to-release delay - type int scalar
    fv: NDArray[np.int64],  # fv = c_fifo (codes) - pending packed conversions by channel and queue slot - type int64 ndarray, shape (N,D)
    fr: NDArray[np.int64],  # fr = k_due (ticks) - release edge for each queued conversion - type int64 ndarray, shape (N,D)
    fm: NDArray[np.int64],  # fm = q (1) - queue head and count for each channel - type int64 ndarray, shape (N,2)
    out_samples: NDArray[np.int64],  # out_samples = c (codes) - newly released conversion values - type int64 ndarray, shape (N,M)
    out_ticks: NDArray[np.int64],  # out_ticks = k_sample (ticks) - acquisition timestamps of released codes - type int64 ndarray, shape (N,M)
    out_count: NDArray[np.int64],  # out_count = n_sample (samples) - occupied slots in each released window - type int64 ndarray, shape (N,)
    latest: NDArray[np.int64],  # latest = c_latest (codes) - most recently released converter code - type int64 ndarray, shape (N,)
    out_valid: NDArray[np.bool_],  # out_valid = valid (1) - no invalid sample was released on this edge - type bool ndarray, shape (N,)
    out_over: NDArray[np.bool_],  # out_over = over (1) - overrange occurred on a released conversion - type bool ndarray, shape (N,)
    out_new: NDArray[np.bool_],  # out_new = new (1) - a new code is available this edge - type bool ndarray, shape (N,)
) -> (
    int  # return = n_lost (samples) - released codes discarded because the output sample window was full - type int scalar
):
    n_rings = fm.shape[0]
    sample_capacity = out_samples.shape[1]
    discarded_samples = 0
    # release conversions independently so each ring retains its own valid and overrange history.
    for n in range(n_rings):
        sample_count = 0
        valid = True
        over = False
        # drain ready entries in order until the next conversion is still in flight.
        while True:
            sample_ready, packed_sample, release_tick = fifo_pop_ready(fv, fr, fm, n, now)
            # a future or empty FIFO head means no further sample can be released at this edge.
            if not sample_ready:
                break
            # the high bits store conversion flags and the low bits store the ADC code.
            flags = packed_sample >> SAMPLE_FLAG_SHIFT
            code = packed_sample & SAMPLE_CODE_MASK
            # an invalid conversion clears the release validity flag even if its held code is retained.
            if flags & SAMPLE_INVALID:
                valid = False
            if flags & SAMPLE_DROPPED:      # a lost sample - no code and no clip flag reach the controller
                continue
            # remember whether any retained sample reached a rail.
            if flags & SAMPLE_OVERRANGE:
                over = True
            # a full output window retains the newest conversions.
            if sample_count == sample_capacity:
                # discard the oldest code and timestamp together to keep the two arrays aligned.
                for m in range(sample_capacity - 1):
                    # move the surviving entries one place toward the head.
                    out_samples[n, m] = out_samples[n, m + 1]
                    out_ticks[n, m] = out_ticks[n, m + 1]
                # reserve the final slot for the newly released sample.
                sample_count = sample_capacity - 1
                discarded_samples += 1
            out_samples[n, sample_count] = code
            # subtract converter latency to recover the physical sample edge from the release edge.
            out_ticks[n, sample_count] = release_tick - lat
            sample_count += 1
        # clear unused slots so old samples cannot be mistaken for new conversions.
        for m in range(sample_count, sample_capacity):
            out_samples[n, m] = 0
            out_ticks[n, m] = 0
        out_count[n] = sample_count
        # preserve the held code when no conversion survived the drop filter.
        if sample_count > 0:
            # the final occupied slot holds the newest retained code at this edge.
            latest[n] = out_samples[n, sample_count - 1]
        out_valid[n] = valid
        out_over[n] = over
        out_new[n] = sample_count > 0
    return discarded_samples

monitor_release_row = io_release_monitor_row


# Batched `monitor_release_row` (lat (B,)).
# returns the total number of samples lost to the M limit.
# axes - B = simulated worlds, D = queue slots, M = released sample slots, N = rings or lanes.
@njit(cache=True)
def io_release_monitor_samples(
    now: int,  # now = k_now (ticks) - controller edge at which samples become visible - type int scalar
    lat: NDArray[np.int64],  # lat = d_ADC (ticks) - conversion-to-release delay - type int64 ndarray, shape (B,)
    fv: NDArray[np.int64],  # fv = c_fifo (codes) - pending packed conversions by channel and queue slot - type int64 ndarray, shape (B,N,D)
    fr: NDArray[np.int64],  # fr = k_due (ticks) - release edge for each queued conversion - type int64 ndarray, shape (B,N,D)
    fm: NDArray[np.int64],  # fm = q (1) - queue head and count for each channel - type int64 ndarray, shape (B,N,2)
    out_samples: NDArray[np.int64],  # out_samples = c (codes) - newly released conversion values - type int64 ndarray, shape (B,N,M)
    out_ticks: NDArray[np.int64],  # out_ticks = k_sample (ticks) - acquisition timestamps of released codes - type int64 ndarray, shape (B,N,M)
    out_count: NDArray[np.int64],  # out_count = n_sample (samples) - occupied slots in each released window - type int64 ndarray, shape (B,N)
    latest: NDArray[np.int64],  # latest = c_latest (codes) - most recently released converter code - type int64 ndarray, shape (B,N)
    out_valid: NDArray[np.bool_],  # out_valid = valid (1) - no invalid sample was released on this edge - type bool ndarray, shape (B,N)
    out_over: NDArray[np.bool_],  # out_over = over (1) - overrange occurred on a released conversion - type bool ndarray, shape (B,N)
    out_new: NDArray[np.bool_],  # out_new = new (1) - a new code is available this edge - type bool ndarray, shape (B,N)
) -> (
    int  # return = n_lost (samples) - released codes discarded because the output sample window was full - type int scalar
):
    lost = 0
    # sum window overflows across independent worlds.
    for b in range(fm.shape[0]):
        lost += io_release_monitor_row(now, lat[b], fv[b], fr[b], fm[b], out_samples[b], out_ticks[b], out_count[b],
                                    latest[b], out_valid[b], out_over[b], out_new[b])
    return lost

monitor_release = io_release_monitor_samples


# Ideal monitor codes of the two NRZ levels and their noise, for a bit-rate sampler (the bit statistics).
# mu_x = the ADC transfer of i_x = gain_scale R (P_x + f_bg P_bus) + i_d (without quantization, INL or DNL) -
# sigma_x^2 = (2 q (i_sig,x + i_d) [shot_on] + S_tia) / (4 tau_s) in A^2 - the exact variance of an instantaneous
# sample of white noise through a single-pole sampler front end of time constant tau_s (= 1/(2 pi f_3dB) - 1/(4 tau) is the noise bandwidth of one pole), converted to codes with the same gain as mu.
# tau_s is a property of the sampler hardware (datapath.bitstat_bw_hz), not of the plant step.
# Flicker is not included (it is far slower than one bit-statistics window).
# S_tia is the monitor's input noise density pw[PW_S_TIA] unless s_tia_a2_per_hz >= 0 is given - a bit-rate front end is a different, wider-band amplifier (its noise density is assumed, no data).
# rin_per_hz (1/Hz) is one-sided laser relative-intensity noise and defaults to zero.
# it adds (gain_scale*R*P_x)^2*RIN/(4*tau_s) at the sampler bandwidth.
# per-tick laser RIN changes levels only at the tick rate.
# the bit-rate sampler sees the RIN band up to its own bandwidth.
# exclude background light from this term.
# axes - A = gain settings, N = rings or lanes.
@njit(cache=True, _nrt=False)
def physics_monitor_level_statistics_row(
    p1_w: NDArray[np.float64],  # p1_w = P_1 (W) - drop power at data level one - type float64 ndarray, shape (N,)
    p0_w: NDArray[np.float64],  # p0_w = P_0 (W) - drop power at data level zero - type float64 ndarray, shape (N,)
    p_bg_w: NDArray[np.float64],  # p_bg_w = P_bg (W) - background optical power before stray-light coupling - type float64 ndarray, shape (N,)
    t_pd_k: NDArray[np.float64],  # t_pd_k = T_PD (K) - photodiode temperature used for dark current - type float64 ndarray, shape (N,)
    t_adc_k: NDArray[np.float64],  # t_adc_k = T_ADC (K) - converter reference temperature used for gain drift - type float64 ndarray, shape (N,)
    pga_sel: NDArray[np.int64],  # pga_sel = i_g (1) - programmable amplifier gain index - type int64 ndarray, shape (N,)
    pr: NDArray[np.float64],  # pr = p_ring (mixed units) - ring parameters for responsivity, background, baseline, gain, offset, bow and converter index - type float64 ndarray, shape (N,7)
    pw: NDArray[np.float64],  # pw = p_world (mixed units) - shared detector, noise, transfer and timing parameters - type float64 ndarray, shape (12,)
    pga_gains: NDArray[np.float64],  # pga_gains = G (1) - available programmable analog gains - type float64 ndarray, shape (A,)
    shot_on: int,  # shot_on = enable_shot (1) - include detector shot noise - type int scalar
    tau_s: float,  # tau_s = tau (s) - first-order analog front-end time constant - type float scalar
    out_mu1: NDArray[np.float64],  # out_mu1 = mu_1 (codes) - mean sampled code at level one - type float64 ndarray, shape (N,)
    out_mu0: NDArray[np.float64],  # out_mu0 = mu_0 (codes) - mean sampled code at level zero - type float64 ndarray, shape (N,)
    out_sig1: NDArray[np.float64],  # out_sig1 = sigma_1 (codes) - RMS sample noise at level one - type float64 ndarray, shape (N,)
    out_sig0: NDArray[np.float64],  # out_sig0 = sigma_0 (codes) - RMS sample noise at level zero - type float64 ndarray, shape (N,)
    s_tia_a2_per_hz: float = -1.0,  # s_tia_a2_per_hz = S_TIA (A^2/Hz) - one-sided amplifier noise density or negative hardware-default selector - type float scalar
    rin_per_hz: float = 0.0,  # rin_per_hz = S_RIN (1/Hz) - relative laser intensity noise density - type float scalar
) -> (
    None  # return = None - write the mean and RMS code spread for both data levels - type None
):
    n_rings = p1_w.shape[0]
    n_pga = pga_gains.shape[0]
    # a negative noise override selects the calibrated amplifier floor.
    tia_noise_psd_a2_per_hz = pw[PW_S_TIA] if s_tia_a2_per_hz < 0.0 else s_tia_a2_per_hz
    # each ring has its own gain, background, reference temperature and optical powers.
    for n in range(n_rings):
        pga_gain = 1.0
        # leave gain at unity when there is no programmable amplifier.
        if n_pga > 0:
            sel = pga_sel[n]
            # use the lowest gain for negative selector codes.
            if sel < 0:
                sel = 0
            # cap the selector at the last available gain.
            elif sel > n_pga - 1:
                # gain indices start at zero.
                sel = n_pga - 1
            pga_gain = pga_gains[sel]
        # reference drift changes how many codes correspond to a given current.
        reference_gain_factor = 1.0 + pw[PW_TEMPCO] * (t_adc_k[n] - pw[PW_T_REF])
        # convert amperes to codes using the programmed gain and LSB, including gain error and reference drift.
        codes_per_ampere = pga_gain / pw[PW_LSB] * (1.0 + pr[n, PR_GAIN_ERR]) / reference_gain_factor
        photodiode_dark_current_a = physics_photodiode_dark_current(pw[PW_DARK_I0], t_pd_k[n], pw[PW_DARK_T0], pw[PW_DARK_EA])
        # evaluate each level separately because its current determines both mean and shot noise.
        for data_level in range(2):
            # select the optical power associated with the current binary data level.
            drop_power_w = p1_w[n] if data_level == 0 else p0_w[n]
            # background light contributes to detector current at both levels.
            signal_current_a = pw[PW_GAIN_SCALE] * pr[n, PR_RESP] * (drop_power_w + pr[n, PR_BG] * p_bg_w[n])
            # subtract baseline current from signal plus dark current before applying conversion gain and code offset.
            mean_code = (
                signal_current_a + photodiode_dark_current_a - pr[n, PR_IBASE]
            ) * codes_per_ampere + pr[n, PR_OFFSET]
            # independent amplifier and shot noise add in power spectral density.
            total_noise_psd_a2_per_hz = tia_noise_psd_a2_per_hz + (
                2.0 * Q_E * (abs(signal_current_a) + photodiode_dark_current_a) if shot_on else 0.0
            )
            # add laser intensity noise only when a positive relative noise density is configured.
            if rin_per_hz > 0.0:
                # relative intensity fluctuations multiply the current from the modulated optical line.
                line_photocurrent_a = pw[PW_GAIN_SCALE] * pr[n, PR_RESP] * drop_power_w
                # fractional intensity-noise density becomes current-noise density when multiplied by squared line photocurrent.
                total_noise_psd_a2_per_hz += line_photocurrent_a * line_photocurrent_a * rin_per_hz
            # convert equivalent current variance over the observation bandwidth to RMS ADC codes.
            code_noise_sigma = (
                math.sqrt(total_noise_psd_a2_per_hz / (4.0 * tau_s)) * abs(codes_per_ampere)
                if tau_s > 0.0
                else 0.0
            )
            # store the mean and spread under the matching binary data level.
            if data_level == 0:
                out_mu1[n] = mean_code
                out_sig1[n] = code_noise_sigma
            else:
                # retain the low-level moments separately for eye and bit-statistics estimates.
                out_mu0[n] = mean_code
                out_sig0[n] = code_noise_sigma

monitor_level_codes_row = physics_monitor_level_statistics_row


# temperature sensor kernels
# packed per-sensor float parameters, tp (B, S, NTP)
_TP_NOISE = 0        # white noise per sample, K rms (temp_sensors[].noise_rms_k)
_TP_RESOLUTION = 1   # quantization step, K (resolution_k)
_TP_OFFSET = 2       # offset, K (drawn per device)
_TP_GAIN_ERR = 3     # gain error, fraction (drawn per device)
_TP_SELF_HEAT = 4    # self-heating of the sensor, K
_TP_ZERO_K = 5       # temperature read by code 0, K
_TP_GAIN_REF_K = 6   # pivot of the gain error, K
NTP = 7              # number of _TP_* columns of the temperature-sensor parameters


# Integrate interval [k, k+1) for the S temperature sensors of one world, then take, convert and queue the samples whose sample tick (a multiple of the sensor's period) is k + 1.
# t_site_k (S,) - true temperature at the sensor site (K - ROM temp_sensor observer).
# a conversion averages the temperature over its whole sample period (boxcar - assumed for an integrating / sigma-delta sensor converter), then T_meas = T_gref + (1 + gain_err)(T_avg - T_gref) + offset + self_heating + noise + flicker, code = round((T_meas - T_zero) / resolution), clipped to the unsigned code range.
# noise - white, temp_sensors[].noise_rms_k per sample (one normal per sample - exact, dt-invariant) - flicker - OU set (fl_coef (S, J, N_FLICKER_COEF)).
# tp (S, NTP) - period (S,) and lat (S,) in ticks - code_max (S,).
# State st (S, 2) [sum of T over the window (K), ticks], fx/fc (S, J), primed (S,), FIFO (S, C).
# axes - C = ten transition and noise coefficients, D = queue slots, F = flicker poles, S = temperature sensors.
@njit(cache=True, _nrt=False, inline="always")
def physics_temperature_sensor_tick_row(
    k: int,  # k = k (ticks) - start of the plant interval or noise update edge - type int scalar
    t_site_k: NDArray[np.float64],  # t_site_k = T_site (K) - physical temperature at each installed sensor site - type float64 ndarray, shape (S,)
    tp: NDArray[np.float64],  # tp = p_T (mixed units) - sensor calibration, thermal offsets and noise parameters - type float64 ndarray, shape (S,7)
    period: NDArray[np.int64],  # period = n_period (ticks) - interval between conversions - type int64 ndarray, shape (S,)
    lat: NDArray[np.int64],  # lat = d_ADC (ticks) - conversion-to-release delay - type int64 ndarray, shape (S,)
    code_max: NDArray[np.int64],  # code_max = c_max (codes) - largest representable ADC or DAC code - type int64 ndarray, shape (S,)
    fl_coef: NDArray[np.float64],  # fl_coef = F_j (mixed units) - transition, noise and stationary-start coefficients for each flicker pole - type float64 ndarray, shape (S,F,C)
    key: np.uint64,  # key = key (1) - counter-based random stream key - type np.uint64
    st: NDArray[np.float64],  # st = state (mixed units) - accumulated physical samples and count in the conversion window - type float64 ndarray, shape (S,2)
    fx: NDArray[np.float64],  # fx = x_j (channel units) - instantaneous noise state per pole - type float64 ndarray, shape (S,F)
    fc: NDArray[np.float64],  # fc = y_j (channel units) - filtered noise contribution per pole - type float64 ndarray, shape (S,F)
    primed: NDArray[np.int64],  # primed = ready (1) - per-sensor analog initialization flag - type int64 ndarray, shape (S,)
    fv: NDArray[np.int64],  # fv = c_fifo (codes) - pending packed conversions by channel and queue slot - type int64 ndarray, shape (S,D)
    fr: NDArray[np.int64],  # fr = k_due (ticks) - release edge for each queued conversion - type int64 ndarray, shape (S,D)
    fm: NDArray[np.int64],  # fm = q (1) - queue head and count for each channel - type int64 ndarray, shape (S,2)
    out_sampled: NDArray[np.int8],  # out_sampled = sampled (1) - zero between edges, one when queued and two on overflow - type int8 ndarray, shape (S,)
) -> (
    None  # return = None - advance site averaging and queue temperature conversions - type None
):
    n_s = t_site_k.shape[0]
    # integrate each site's temperature on its own converter clock.
    for i in range(n_s):
        out_sampled[i] = 0
        # start the averaging window and initialize flicker only on its first tick.
        if primed[i] == 0:
            st[i, 0] = 0.0
            st[i, 1] = 0.0
            # a sensor without flicker poles needs no stochastic initial state.
            if fl_coef.shape[1] > 0:
                assembly_stationary_flicker_state(key, i, k, _SLOT_FL_INIT, fl_coef[i], fx[i], fc[i])
            primed[i] = 1
        # sum site temperatures over the current sensor window.
        st[i, 0] += t_site_k[i]
        # count contributing ticks for the temperature mean.
        st[i, 1] += 1.0
        # accumulate temperature until this sensor reaches its conversion edge.
        if (k + 1) % period[i] != 0:
            continue
        # stamp the conversion at the boundary after the integrated tick.
        s_tick = k + 1
        # divide the temperature sum by its sample count before resetting the window.
        t_avg = st[i, 0] / st[i, 1]
        st[i, 0] = 0.0
        st[i, 1] = 0.0
        # scale a standard normal draw by the sensor's RMS temperature noise.
        noise = tp[i, _TP_NOISE] * rng.normal(key, i, s_tick, _SLOT_WHITE)
        # add correlated low-frequency noise only for a configured pole bank.
        if fl_coef.shape[1] > 0:
            # add the summed low-frequency pole noise to the white temperature noise.
            noise += physics_update_flicker_poles(key, i, s_tick, _SLOT_FLICKER, fl_coef[i], fx[i], fc[i])
        gref = tp[i, _TP_GAIN_REF_K]
        # gain error pivots about the trim temperature before offset, self-heating and noise are added.
        t_meas = gref + (1.0 + tp[i, _TP_GAIN_ERR]) * (t_avg - gref) + tp[i, _TP_OFFSET] + tp[i, _TP_SELF_HEAT] + noise
        # measure the temperature above code zero in resolution steps, then round and clip to an unsigned code.
        # c is the unsigned temperature code after rounding and clipping.
        c = helper_round_to_unsigned_code((t_meas - tp[i, _TP_ZERO_K]) / tp[i, _TP_RESOLUTION], code_max[i])
        # queue the sample for its sampling tick plus the configured latency.
        ok = fifo_push(fv, fr, fm, i, c, s_tick + lat[i])
        # distinguish successful conversion storage from a full FIFO.
        out_sampled[i] = 1 if ok else 2

temp_tick_row = physics_temperature_sensor_tick_row


# Batched `temp_tick_row` - t_site_k (B, S), tp (B, S, NTP), lat (B, S), fl_coef (B, S, J, N_FLICKER_COEF), key (B,).
# axes - B = simulated worlds, C = ten transition and noise coefficients, D = queue slots, F = flicker poles, S = temperature sensors.
@njit(cache=True)
def physics_temperature_sensor_tick(
    k: int,  # k = k (ticks) - start of the plant interval or noise update edge - type int scalar
    t_site_k: NDArray[np.float64],  # t_site_k = T_site (K) - physical temperature at each installed sensor site - type float64 ndarray, shape (B,S)
    tp: NDArray[np.float64],  # tp = p_T (mixed units) - sensor calibration, thermal offsets and noise parameters - type float64 ndarray, shape (B,S,7)
    period: NDArray[np.int64],  # period = n_period (ticks) - interval between conversions - type int64 ndarray, shape (S,)
    lat: NDArray[np.int64],  # lat = d_ADC (ticks) - conversion-to-release delay - type int64 ndarray, shape (B,S)
    code_max: NDArray[np.int64],  # code_max = c_max (codes) - largest representable ADC or DAC code - type int64 ndarray, shape (S,)
    fl_coef: NDArray[np.float64],  # fl_coef = F_j (mixed units) - transition, noise and stationary-start coefficients for each flicker pole - type float64 ndarray, shape (B,S,F,C)
    key: NDArray[np.uint64],  # key = key (1) - counter-based random stream key - type uint64 ndarray, shape (B,)
    st: NDArray[np.float64],  # st = state (mixed units) - accumulated physical samples and count in the conversion window - type float64 ndarray, shape (B,S,2)
    fx: NDArray[np.float64],  # fx = x_j (channel units) - instantaneous noise state per pole - type float64 ndarray, shape (B,S,F)
    fc: NDArray[np.float64],  # fc = y_j (channel units) - filtered noise contribution per pole - type float64 ndarray, shape (B,S,F)
    primed: NDArray[np.int64],  # primed = ready (1) - per-sensor analog initialization flag - type int64 ndarray, shape (B,S)
    fv: NDArray[np.int64],  # fv = c_fifo (codes) - pending packed conversions by channel and queue slot - type int64 ndarray, shape (B,S,D)
    fr: NDArray[np.int64],  # fr = k_due (ticks) - release edge for each queued conversion - type int64 ndarray, shape (B,S,D)
    fm: NDArray[np.int64],  # fm = q (1) - queue head and count for each channel - type int64 ndarray, shape (B,S,2)
    out_sampled: NDArray[np.int8],  # out_sampled = sampled (1) - zero between edges, one when queued and two on overflow - type int8 ndarray, shape (B,S)
) -> (
    None  # return = None - advance site averaging and queue temperature conversions - type None
):
    # each simulated device owns its temperature accumulators and pending samples.
    for b in range(t_site_k.shape[0]):
        physics_temperature_sensor_tick_row(k, t_site_k[b], tp[b], period, lat[b], code_max, fl_coef[b], key[b], st[b], fx[b], fc[b],
                      primed[b], fv[b], fr[b], fm[b], out_sampled[b])

temp_tick = physics_temperature_sensor_tick


# Release the temperature samples whose release tick is <= now.
# these are 'latest' channels - latest (S,) holds the last code, and out_new (S,) marks a delivery since the last call.
# axes - D = queue slots, S = temperature sensors.
@njit(cache=True, _nrt=False)
def io_release_temperature_row(
    now: int,  # now = k_now (ticks) - controller edge at which samples become visible - type int scalar
    fv: NDArray[np.int64],  # fv = c_fifo (codes) - pending packed conversions by channel and queue slot - type int64 ndarray, shape (S,D)
    fr: NDArray[np.int64],  # fr = k_due (ticks) - release edge for each queued conversion - type int64 ndarray, shape (S,D)
    fm: NDArray[np.int64],  # fm = q (1) - queue head and count for each channel - type int64 ndarray, shape (S,2)
    latest: NDArray[np.int64],  # latest = c_latest (codes) - most recently released converter code - type int64 ndarray, shape (S,)
    out_new: NDArray[np.bool_],  # out_new = new (1) - a new code is available this edge - type bool ndarray, shape (S,)
) -> (
    None  # return = None - release ready temperature codes and update freshness - type None
):
    # each sensor keeps its latest released code until another conversion is ready.
    for i in range(fm.shape[0]):
        out_new[i] = False
        # a single controller edge may release several queued conversions.
        while True:
            ok, val, rel = fifo_pop_ready(fv, fr, fm, i, now)
            # stop when no more samples are due at this edge.
            if not ok:
                break
            latest[i] = val
            out_new[i] = True

temp_release_row = io_release_temperature_row


# Batched `temp_release_row`.
# axes - B = simulated worlds, D = queue slots, S = temperature sensors.
@njit(cache=True)
def io_release_temperature_samples(
    now: int,  # now = k_now (ticks) - controller edge at which samples become visible - type int scalar
    fv: NDArray[np.int64],  # fv = c_fifo (codes) - pending packed conversions by channel and queue slot - type int64 ndarray, shape (B,S,D)
    fr: NDArray[np.int64],  # fr = k_due (ticks) - release edge for each queued conversion - type int64 ndarray, shape (B,S,D)
    fm: NDArray[np.int64],  # fm = q (1) - queue head and count for each channel - type int64 ndarray, shape (B,S,2)
    latest: NDArray[np.int64],  # latest = c_latest (codes) - most recently released converter code - type int64 ndarray, shape (B,S)
    out_new: NDArray[np.bool_],  # out_new = new (1) - a new code is available this edge - type bool ndarray, shape (B,S)
) -> (
    None  # return = None - release ready temperature codes and update freshness - type None
):
    # release each device's temperature readbacks independently.
    for b in range(fm.shape[0]):
        io_release_temperature_row(now, fv[b], fr[b], fm[b], latest[b], out_new[b])

temp_release = io_release_temperature_samples


# heater readback kernels
# Heater V/I readback of one world (ring.heater.readback) - interval [k, k+1), and the samples at tick k + 1 when it is a multiple of `period`.
# v_v, i_a (N,) - heater voltage and current of the interval (V, A - HeaterTickOut.v_v / i_a).
# average = 0 - track-and-hold of the last interval (assumed default) - 1 - boxcar mean over the readback period.
# code = round(x / lsb + noise_codes z), clipped to 0 ..
# code_max - lsb = full scale / code_max.
# the two codes are packed into one FIFO value (v | i << _RB_I_SHIFT).
# State st (N, 3) [sum v (V), sum i (A), ticks].
# axes - D = queue slots, N = rings or lanes.
@njit(cache=True, _nrt=False)
def physics_heater_readback_tick_row(
    k: int,  # k = k (ticks) - start of the plant interval or noise update edge - type int scalar
    v_v: NDArray[np.float64],  # v_v = V_H (V) - measured heater voltage - type float64 ndarray, shape (N,)
    i_a: NDArray[np.float64],  # i_a = I_H (A) - measured heater current - type float64 ndarray, shape (N,)
    lsb_v: float,  # lsb_v = delta_V (V/code) - voltage per readback code - type float scalar
    lsb_i: float,  # lsb_i = delta_I (A/code) - current per readback code - type float scalar
    noise_codes: float,  # noise_codes = sigma_c (codes) - RMS readback noise per conversion - type float scalar
    period: int,  # period = n_period (ticks) - interval between conversions - type int scalar
    lat: int,  # lat = d_ADC (ticks) - conversion-to-release delay - type int scalar
    code_max: int,  # code_max = c_max (codes) - largest representable ADC or DAC code - type int scalar
    average: int,  # average = mean_enabled (1) - average electrical values across the sample interval - type int scalar
    key: np.uint64,  # key = key (1) - counter-based random stream key - type np.uint64
    st: NDArray[np.float64],  # st = state (mixed units) - accumulated physical samples and count in the conversion window - type float64 ndarray, shape (N,3)
    fv: NDArray[np.int64],  # fv = c_fifo (codes) - pending packed conversions by channel and queue slot - type int64 ndarray, shape (N,D)
    fr: NDArray[np.int64],  # fr = k_due (ticks) - release edge for each queued conversion - type int64 ndarray, shape (N,D)
    fm: NDArray[np.int64],  # fm = q (1) - queue head and count for each channel - type int64 ndarray, shape (N,2)
    out_sampled: NDArray[np.int8],  # out_sampled = sampled (1) - zero between edges, one when queued and two on overflow - type int8 ndarray, shape (N,)
) -> (
    None  # return = None - sample voltage and current and queue paired heater readback codes - type None
):
    n_rings = v_v.shape[0]
    # voltage and current from the same ring share one conversion edge.
    for n in range(n_rings):
        out_sampled[n] = 0
        # averaging mode accumulates both signals between successive conversion edges.
        if average:
            # sum sensed voltages over the readback window.
            st[n, 0] += v_v[n]
            # sum sensed currents over the same window.
            st[n, 1] += i_a[n]
            # count the ticks used by both readback means.
            st[n, 2] += 1.0
        # leave the accumulated analog values in place until the readback edge.
        if (k + 1) % period != 0:
            continue
        # use the interval's right boundary as the sample timestamp.
        s_tick = k + 1
        # an averaged sample needs a nonempty accumulation window.
        if average and st[n, 2] > 0.0:
            # divide both sums by the number of contributing ticks.
            v_read = st[n, 0] / st[n, 2]
            # divide the accumulated current by the number of included ticks.
            i_read = st[n, 1] / st[n, 2]
        else:
            # instantaneous mode samples the two current input values at the edge.
            v_read = v_v[n]
            i_read = i_a[n]
        st[n, 0] = 0.0
        # clear both sums and the count after conversion so windows do not overlap.
        st[n, 1] = 0.0
        st[n, 2] = 0.0
        zv = 0.0
        zi = 0.0
        # independent voltage and current noise draws are needed only for a noisy converter.
        if noise_codes > 0.0:
            zv, zi = rng.normal2(key, n, s_tick, _SLOT_WHITE)
        # divide voltage by volts per code before adding noise in code units.
        cv = helper_round_to_unsigned_code(v_read / lsb_v + noise_codes * zv, code_max)
        # apply the current converter's own ampere-per-code scale.
        ci = helper_round_to_unsigned_code(i_read / lsb_i + noise_codes * zi, code_max)
        # pack current and voltage codes into separate bits and schedule delivery after the readback latency.
        ok = fifo_push(fv, fr, fm, n, cv | (ci << _RB_I_SHIFT), s_tick + lat)
        # record FIFO overflow separately from a valid conversion.
        out_sampled[n] = 1 if ok else 2

readback_tick_row = physics_heater_readback_tick_row


# Batched `readback_tick_row` - (B, N) inputs - lsb_v, lsb_i, noise_codes, lat, key (B,).
# axes - B = simulated worlds, D = queue slots, N = rings or lanes.
@njit(cache=True)
def physics_heater_readback_tick(
    k: int,  # k = k (ticks) - start of the plant interval or noise update edge - type int scalar
    v_v: NDArray[np.float64],  # v_v = V_H (V) - measured heater voltage - type float64 ndarray, shape (B,N)
    i_a: NDArray[np.float64],  # i_a = I_H (A) - measured heater current - type float64 ndarray, shape (B,N)
    lsb_v: NDArray[np.float64],  # lsb_v = delta_V (V/code) - voltage per readback code - type float64 ndarray, shape (B,)
    lsb_i: NDArray[np.float64],  # lsb_i = delta_I (A/code) - current per readback code - type float64 ndarray, shape (B,)
    noise_codes: NDArray[np.float64],  # noise_codes = sigma_c (codes) - RMS readback noise per conversion - type float64 ndarray, shape (B,)
    period: int,  # period = n_period (ticks) - interval between conversions - type int scalar
    lat: NDArray[np.int64],  # lat = d_ADC (ticks) - conversion-to-release delay - type int64 ndarray, shape (B,)
    code_max: int,  # code_max = c_max (codes) - largest representable ADC or DAC code - type int scalar
    average: int,  # average = mean_enabled (1) - average electrical values across the sample interval - type int scalar
    key: NDArray[np.uint64],  # key = key (1) - counter-based random stream key - type uint64 ndarray, shape (B,)
    st: NDArray[np.float64],  # st = state (mixed units) - accumulated physical samples and count in the conversion window - type float64 ndarray, shape (B,N,3)
    fv: NDArray[np.int64],  # fv = c_fifo (codes) - pending packed conversions by channel and queue slot - type int64 ndarray, shape (B,N,D)
    fr: NDArray[np.int64],  # fr = k_due (ticks) - release edge for each queued conversion - type int64 ndarray, shape (B,N,D)
    fm: NDArray[np.int64],  # fm = q (1) - queue head and count for each channel - type int64 ndarray, shape (B,N,2)
    out_sampled: NDArray[np.int8],  # out_sampled = sampled (1) - zero between edges, one when queued and two on overflow - type int8 ndarray, shape (B,N)
) -> (
    None  # return = None - sample voltage and current and queue paired heater readback codes - type None
):
    # act on each world with its own readback calibration, noise and latency.
    for b in range(v_v.shape[0]):
        physics_heater_readback_tick_row(k, v_v[b], i_a[b], lsb_v[b], lsb_i[b], noise_codes[b], period, lat[b], code_max, average,
                          key[b], st[b], fv[b], fr[b], fm[b], out_sampled[b])

readback_tick = physics_heater_readback_tick


# Release ready readback samples - latest_v / latest_i (N,) are held, out_new (N,) marks a delivery.
# axes - D = queue slots, N = rings or lanes.
@njit(cache=True, _nrt=False)
def io_release_heater_readback_row(
    now: int,  # now = k_now (ticks) - controller edge at which samples become visible - type int scalar
    fv: NDArray[np.int64],  # fv = c_fifo (codes) - pending packed conversions by channel and queue slot - type int64 ndarray, shape (N,D)
    fr: NDArray[np.int64],  # fr = k_due (ticks) - release edge for each queued conversion - type int64 ndarray, shape (N,D)
    fm: NDArray[np.int64],  # fm = q (1) - queue head and count for each channel - type int64 ndarray, shape (N,2)
    latest_v: NDArray[np.int64],  # latest_v = c_V (codes) - most recent released voltage code - type int64 ndarray, shape (N,)
    latest_i: NDArray[np.int64],  # latest_i = c_I (codes) - most recent released current code - type int64 ndarray, shape (N,)
    out_new: NDArray[np.bool_],  # out_new = new (1) - a new code is available this edge - type bool ndarray, shape (N,)
) -> (
    None  # return = None - update the held voltage and current codes and their freshness - type None
):
    mask = (np.int64(1) << _RB_I_SHIFT) - 1         # the V-code bits of a FIFO entry
    # unpack each ring's readback when its hardware latency has elapsed.
    for n in range(fm.shape[0]):
        out_new[n] = False
        # drain all ready pairs so the final pair is the latest measurement.
        while True:
            ok, val, rel = fifo_pop_ready(fv, fr, fm, n, now)
            # stop when the next pair is absent or its release time is in the future.
            if not ok:
                break
            # the low word holds voltage and the high word holds current from the same edge.
            latest_v[n] = val & mask
            latest_i[n] = val >> _RB_I_SHIFT
            out_new[n] = True

readback_release_row = io_release_heater_readback_row


# Batched `readback_release_row`.
# axes - B = simulated worlds, D = queue slots, N = rings or lanes.
@njit(cache=True)
def io_release_heater_readbacks(
    now: int,  # now = k_now (ticks) - controller edge at which samples become visible - type int scalar
    fv: NDArray[np.int64],  # fv = c_fifo (codes) - pending packed conversions by channel and queue slot - type int64 ndarray, shape (B,N,D)
    fr: NDArray[np.int64],  # fr = k_due (ticks) - release edge for each queued conversion - type int64 ndarray, shape (B,N,D)
    fm: NDArray[np.int64],  # fm = q (1) - queue head and count for each channel - type int64 ndarray, shape (B,N,2)
    latest_v: NDArray[np.int64],  # latest_v = c_V (codes) - most recent released voltage code - type int64 ndarray, shape (B,N)
    latest_i: NDArray[np.int64],  # latest_i = c_I (codes) - most recent released current code - type int64 ndarray, shape (B,N)
    out_new: NDArray[np.bool_],  # out_new = new (1) - a new code is available this edge - type bool ndarray, shape (B,N)
) -> (
    None  # return = None - update the held voltage and current codes and their freshness - type None
):
    # update each world's latest voltage and current pair independently.
    for b in range(fm.shape[0]):
        io_release_heater_readback_row(now, fv[b], fr[b], fm[b], latest_v[b], latest_i[b], out_new[b])

readback_release = io_release_heater_readbacks


# DAC glitch fault
# the `dac_glitch` fault - where fault & FAULT_DAC_GLITCH, out = clip(code + glitch_codes, lo, hi) for that tick.
# Elsewhere out = code.
# apply it to the code that LEAVES the DAC latency FIFO (an output glitch), never to the latched register (the register readback must not show it).
# codes, fault, glitch_codes (N,) (glitch may be (1,)) - lo, hi the DAC code range.
# axes - N = rings or lanes.
@njit(cache=True)
def physics_dac_glitch_row(
    codes: NDArray[np.int64],  # codes = c_cmd (codes) - unperturbed DAC commands - type int64 ndarray, shape (N,)
    fault: NDArray[np.int8],  # fault = fault (1) - hardware fault bit mask - type int8 ndarray, shape (N,)
    glitch_codes: NDArray[np.int64],  # glitch_codes = delta_c (codes) - signed fault-induced DAC code offset - type int64 ndarray, shape (N,)
    lo: int,  # lo = c_min (codes) - smallest allowed DAC code - type int scalar
    hi: int,  # hi = c_max (codes) - largest representable ADC or DAC code - type int scalar
    out: NDArray[np.int64],  # out = c_fault (codes) - resulting per-ring command codes - type int64 ndarray, shape (N,)
) -> (
    None  # return = None - write clamped DAC codes after any enabled offset fault - type None
):
    glitch_channels = glitch_codes.shape[0]
    # a code glitch affects only channels whose fault mask enables it.
    for n in range(codes.shape[0]):
        glitched_code = codes[n]
        # apply the signed code offset only while the glitch fault is active.
        if fault[n] & FAULT_DAC_GLITCH:
            # a single configured offset can be shared across all channels.
            glitched_code = glitched_code + glitch_codes[n if glitch_channels > 1 else 0]
            # a downward glitch cannot cross the lower hardware code limit.
            if glitched_code < lo:
                glitched_code = lo
            # an upward glitch cannot cross the upper hardware code limit.
            elif glitched_code > hi:
                glitched_code = hi
        out[n] = glitched_code

dac_glitch_row = physics_dac_glitch_row


# Batched `dac_glitch_row` ((B, N) codes and fault - glitch_codes (B|1, N|1)).
# axes - B = simulated worlds, N = rings or lanes.
@njit(cache=True)
def physics_dac_glitch_codes(
    codes: NDArray[np.int64],  # codes = c_cmd (codes) - unperturbed DAC commands - type int64 ndarray, shape (B,N)
    fault: NDArray[np.int8],  # fault = fault (1) - hardware fault bit mask - type int8 ndarray, shape (B,N)
    glitch_codes: NDArray[np.int64],  # glitch_codes = delta_c (codes) - signed fault-induced DAC code offset - type int64 ndarray, shape (B,N)
    lo: int,  # lo = c_min (codes) - smallest allowed DAC code - type int scalar
    hi: int,  # hi = c_max (codes) - largest representable ADC or DAC code - type int scalar
    out: NDArray[np.int64],  # out = c_fault (codes) - resulting per-ring command codes - type int64 ndarray, shape (B,N)
) -> (
    None  # return = None - write clamped DAC codes after any enabled offset fault - type None
):
    n_b = glitch_codes.shape[0]
    # apply each world's fault pattern to its own command row.
    for b in range(codes.shape[0]):
        # a singleton world axis shares the same glitch offsets across devices.
        physics_dac_glitch_row(codes[b], fault[b], glitch_codes[b if n_b > 1 else 0], lo, hi, out[b])

dac_glitch = physics_dac_glitch_codes


# FAULT_* mask (N,) int8 from the scenario fault signals of one world (mrm.scenarios.generators).
# fault.adc_drop, fault.adc_stuck and fault.adc_saturate are flags, on at >= 0.5 - fault.dac_glitch_codes is an additive code, on when non-zero.
# inputs (N,) float64.
# axes - N = rings or lanes.
@njit(cache=True, _nrt=False)
def packing_ring_fault_flags(
    adc_drop: NDArray[np.float64],  # adc_drop = drop (1) - dropout fault control - type float64 ndarray, shape (N,)
    adc_stuck: NDArray[np.float64],  # adc_stuck = stuck (1) - stuck conversion fault control - type float64 ndarray, shape (N,)
    adc_saturate: NDArray[np.float64],  # adc_saturate = saturate (1) - saturation fault control - type float64 ndarray, shape (N,)
    dac_glitch_codes: NDArray[np.float64],  # dac_glitch_codes = delta_c (codes) - signed fault-induced DAC code offset - type float64 ndarray, shape (N,)
    out: NDArray[np.int8],  # out = mask (1) - packed flags for dropped, stuck, saturated and glitched channels - type int8 ndarray, shape (N,)
) -> (
    None  # return = None - pack the enabled ring fault flags into the supplied output - type None
):
    # pack independent per-ring fault controls into one bit mask.
    for n in range(out.shape[0]):
        fault_bits = 0
        # a drop control at or above one half suppresses the sample.
        if adc_drop[n] >= 0.5:
            fault_bits |= FAULT_ADC_DROP
        # a stuck control at or above one half repeats the previous code.
        if adc_stuck[n] >= 0.5:
            fault_bits |= FAULT_ADC_STUCK
        # a saturation control at or above one half forces the converter rail.
        if adc_saturate[n] >= 0.5:
            fault_bits |= FAULT_ADC_SATURATE
        # either sign of a nonzero code offset activates the DAC glitch.
        if dac_glitch_codes[n] != 0.0:
            fault_bits |= FAULT_DAC_GLITCH
        out[n] = fault_bits

fault_mask_row = packing_ring_fault_flags


# (B, N) int8 FAULT_* mask from scenario fault signals (scalars, (N,), (B,) or (B, N) - see `fault_mask_row`).
# use it to turn the float scenario channels into the `fault` argument of `MonitorBank.tick` and `dac_glitch_row`.
# axes - B = simulated worlds, N = rings or lanes.
def packing_device_fault_flags(
    B: int,  # B = B (1) - number of independent simulated devices - type int scalar
    N: int,  # N = N (1) - rings per device - type int scalar
    *,
    adc_drop: ArrayLike = 0.0,  # adc_drop = drop (1) - dropout fault control - type array-like, broadcast to (B,N)
    adc_stuck: ArrayLike = 0.0,  # adc_stuck = stuck (1) - stuck conversion fault control - type array-like, broadcast to (B,N)
    adc_saturate: ArrayLike = 0.0,  # adc_saturate = saturate (1) - saturation fault control - type array-like, broadcast to (B,N)
    dac_glitch_codes: ArrayLike = 0.0,  # dac_glitch_codes = delta_c (codes) - signed fault-induced DAC code offset - type array-like, broadcast to (B,N)
) -> (
    NDArray[np.int8]  # return = mask (1) - combined hardware fault bits by world and ring - type int8 ndarray, shape (B,N)
):
    a = [packing_ring_parameter_array(x, B, N, nm) for x, nm in ((adc_drop, "adc_drop"), (adc_stuck, "adc_stuck"),
                                            (adc_saturate, "adc_saturate"), (dac_glitch_codes, "dac_glitch_codes"))]
    out = np.zeros((B, N), np.int8)
    # build the packed hardware fault mask for each world separately.
    for b in range(B):
        packing_ring_fault_flags(a[0][b], a[1][b], a[2][b], a[3][b], out[b])
    return out

fault_mask = packing_device_fault_flags


# flicker (Python, build time)
# Rates (rad/s) and variances of J OU processes whose summed PSD approximates S_f(f) = s_white f_c / f.
# one OU process with rate lambda and variance sigma^2 has the one-sided PSD 4 sigma^2 lambda/(lambda^2 + w^2).
# Corners f_j = f_min r^(j + 1/2), r = 10^(1/per_decade), j = 0..J-1, J = ceil(per_decade log10(f_max/f_min)), and equal variances sigma^2 = s_white f_c ln(r) give sum_j ~ sigma^2/(f ln r) = s_white f_c / f (a log-uniform mixture of Lorentzians).
# the PSD flattens below f_min and falls as 1/f^2 above f_max (band limits).
# s_white - one-sided white PSD in the channel's unit^2/Hz - f_corner_hz - frequency where flicker equals white.
# returns empty arrays when s_white or f_corner is not positive.
# axes - F = flicker poles.
def physics_flicker_pole_spectrum(
    s_white: float,  # s_white = S_white (channel units^2/Hz) - one-sided white noise density at the flicker corner - type float scalar
    f_corner_hz: float,  # f_corner_hz = f_c (Hz) - frequency at which flicker and white noise densities agree - type float scalar
    f_min_hz: float = _FLICKER_F_MIN_HZ,  # f_min_hz = f_min (Hz) - lower flicker band limit - type float scalar
    f_max_hz: float | None = None,  # f_max_hz = f_max (Hz) - upper flicker band limit - type float scalar or None
    per_decade: int = _FLICKER_PER_DECADE,  # per_decade = n_dec (1) - number of flicker poles per decade - type int scalar
) -> tuple[
    NDArray[np.float64],  # return[0] = lambda_j (1/s) - pole rates covering the flicker band - type float64 ndarray, shape (F,)
    NDArray[np.float64],  # return[1] = sigma_j^2 (channel units^2) - stationary variance per pole - type float64 ndarray, shape (F,)
]:
    # zero white floor or corner disables the flicker contribution and needs no poles.
    if not (s_white > 0.0 and f_corner_hz > 0.0):
        return (
            np.zeros(0),
            np.zeros(0),
        )
    # choose a default upper frequency when only the flicker corner is specified.
    if f_max_hz is None:
        # one decade above the corner covers the transition to the white noise floor.
        f_max_hz = 10.0 * f_corner_hz
    # logarithmic spacing requires positive, ordered frequency bounds.
    if not (0.0 < f_min_hz < f_max_hz):
        raise ValueError(f"flicker band needs 0 < f_min ({f_min_hz}) < f_max ({f_max_hz})")
    # at least one pole per decade is needed to represent this frequency range.
    if int(per_decade) < 1:
        raise ValueError("per_decade must be >= 1")
    # equally spaced poles on a logarithmic scale have a constant frequency ratio.
    r = 10.0 ** (1.0 / per_decade)
    # multiply the logarithmic frequency span in decades by poles per decade and round up to a whole pole count.
    n_poles = max(1, int(math.ceil(per_decade * math.log10(f_max_hz / f_min_hz) - 1e-9)))
    # center each pole in its logarithmic frequency bin.
    # f is the vector of pole corner frequencies at logarithmic bin centres in hertz.
    f = f_min_hz * r ** (np.arange(n_poles) + 0.5)
    # lambda is the pole decay rate in inverse seconds, equal to two pi times its corner frequency in hertz.
    lam = 2.0 * math.pi * f
    # equal logarithmic frequency intervals contribute equal variance proportional to the natural log of the spacing ratio.
    var = np.full(n_poles, s_white * f_corner_hz * math.log(r))
    return (
        lam,
        var,
    )

flicker_pole_set = physics_flicker_pole_spectrum


# one-sided PSD of the OU sum at f_hz - sum_j 4 var_j lam_j / (lam_j^2 + (2 pi f)^2).
# axes - F = flicker poles, H = spectral sample frequencies.
def physics_flicker_spectral_density(
    f_hz: ArrayLike,  # f_hz = f (Hz) - frequencies at which the spectrum is evaluated - type array-like, broadcast to (H,)
    lam: ArrayLike,  # lam = lambda_j (1/s) - flicker pole decay rates - type array-like, broadcast to (F,)
    var: ArrayLike,  # var = sigma_j^2 (channel units^2) - stationary variance of each flicker pole - type array-like, broadcast to (F,)
) -> (
    NDArray[np.float64]  # return = S_f (channel units^2/Hz) - one-sided flicker spectrum at the requested frequencies - type float64 ndarray, shape (H,)
):
    # convert observation frequencies to angular rates before summing the Lorentzian pole spectra.
    # w is omega, the angular frequency in radians per second.
    w = 2.0 * math.pi * np.atleast_1d(np.asarray(f_hz, dtype=float))[:, None]
    lam = np.asarray(lam, dtype=float)[None, :]
    var = np.asarray(var, dtype=float)[None, :]
    # sum each pole's one-sided spectrum using its variance, decay rate lambda and angular frequency omega.
    return np.sum(4.0 * var * lam / (lam * lam + w * w), axis=1)

flicker_psd = physics_flicker_spectral_density


# g(u) = u - 2(1 - e^-u) + (1 - e^-2u)/2 (variance kernel of the integral of an OU process) - series below 1e-2.
def helper_integrated_ou_variance_factor(
    u: float,  # u = lambda_W (1) - pole decay rate times window duration - type float scalar
) -> (
    float  # return = g (1) - integrated OU noise variance factor for a rectangular window - type float scalar
):
    # for short windows the leading terms cancel in the exponential form.
    if u < 1e-2:
        # the series retains the cubic leading term when subtracting exponentials would lose precision.
        return u ** 3 / 3.0 - u ** 4 / 4.0 + 7.0 * u ** 5 / 60.0 - u ** 6 / 24.0
    # use expm1 to evaluate the integrated covariance for longer windows.
    return u + 2.0 * math.expm1(-u) - 0.5 * math.expm1(-2.0 * u)

_g_window = helper_integrated_ou_variance_factor


# Cholesky factor (l00, l10, l11) of the 2 x 2 covariance [[vx, cxc], [cxc, vc]] (negative pivots -> 0).
def helper_two_state_noise_factor(
    vx: float,  # vx = var_x (channel units^2) - variance of the unfiltered noise increment - type float scalar
    cxc: float,  # cxc = cov_xy (channel units^2) - covariance of the unfiltered and filtered increments - type float scalar
    vc: float,  # vc = var_y (channel units^2) - variance of the filtered noise increment - type float scalar
) -> tuple[
    float,  # return[0] = L00 (channel units) - standard deviation of the first component - type float scalar
    float,  # return[1] = L10 (channel units) - second component coupled to the first draw - type float scalar
    float,  # return[2] = L11 (channel units) - independent part of the second component - type float scalar
]:
    # the first Cholesky pivot gives the RMS amplitude of the first random increment.
    l00 = math.sqrt(max(vx, 0.0))
    # scale the shared increment by covariance, with zero contribution for a zero pivot.
    l10 = cxc / l00 if l00 > 0.0 else 0.0
    l11 = math.sqrt(max(vc - l10 * l10, 0.0))
    return (
        l00,
        l10,
        l11,
    )

_chol2 = helper_two_state_noise_factor


# exact sample-to-sample coefficients (J, N_FLICKER_COEF) of OU processes seen through an integrate-and-dump window.
# Between samples (period P) the process runs freely for D = P - W, then the window (W) averages it.
# Given x at the previous sample instant x0 (dx = -lam x dt + sqrt(2 lam) sigma dW) -
# x(s - W) = a_D x0 + eta,  Var eta = sigma^2 (1 - a_D^2),  a_D = e^{-lam D}
# x(s)     = a_W x(s-W) + e1,  Var e1 = sigma^2 (1 - a_W^2)
# Y        = integral over W = x(s-W)(1 - a_W)/lam + e2,  Var e2 = 2 sigma^2 g(lam W)/lam^2, Cov(e1, e2) = sigma^2 (1 - a_W)^2 / lam, and the contribution to the sample is the window mean Y/W.
# Rows - [P00, P01, P10, P11, L00, L10, L11, S00, S10, S11] (see `flicker_step`) - the window mean is not carried (P01 = P11 = 0) - S = stationary start (x only).
# axes - C = ten transition and noise coefficients, F = flicker poles.
def physics_integrating_flicker_coefficients(
    lam: ArrayLike,  # lam = lambda_j (1/s) - flicker pole decay rates - type array-like, broadcast to (F,)
    var: ArrayLike,  # var = sigma_j^2 (channel units^2) - stationary variance of each flicker pole - type array-like, broadcast to (F,)
    period_s: float,  # period_s = T (s) - time between consecutive samples - type float scalar
    window_s: float,  # window_s = T_int (s) - integration window duration - type float scalar
) -> (
    NDArray[np.float64]  # return = F_j (mixed units) - transition, increment and stationary-start coefficients for each noise pole - type float64 ndarray, shape (F,C)
):
    lam = np.atleast_1d(np.asarray(lam, dtype=float))
    var = np.atleast_1d(np.asarray(var, dtype=float))
    # a boxcar window needs positive duration and must fit within one sample period.
    if window_s <= 0.0 or period_s < window_s:
        raise ValueError(f"need 0 < window ({window_s}) <= period ({period_s})")
    out = np.zeros((lam.size, N_FLICKER_COEF))
    # outside the window the noise evolves freely without contributing to the measured mean.
    # d is the duration in seconds between the end of one acquisition window and the next window's start.
    d = period_s - window_s
    # build the joint update of instantaneous pole state and window-averaged noise for each pole.
    for j, (lj, vj) in enumerate(zip(lam, var)):
        # propagate the old pole through the gap, then accumulate noise over the acquisition window.
        a_d = math.exp(-lj * d)
        # the gap injects stationary variance times one minus the squared amplitude retention.
        v_eta = vj * (-math.expm1(-2.0 * lj * d))
        # u is the dimensionless window length in units of this pole's decay time.
        u = lj * window_s
        # the pole retains exp(-u) of its initial amplitude across the window.
        a_w = math.exp(-u)
        # oma is one minus the retained fraction, evaluated accurately for short windows.
        oma = -math.expm1(-u)
        # v1 is the end-state noise variance generated within the acquisition window.
        v1 = vj * (-math.expm1(-2.0 * u))
        # the end state and measured mean share noise because they integrate the same random drive.
        c12a = vj * oma * oma / lj / window_s
        # v2a is the variance of the window mean from noise generated inside the window.
        v2a = 2.0 * vj * helper_integrated_ou_variance_factor(u) / (u * u)
        # integrating the decaying starting state gives mean retention (1 - exp(-u))/u.
        m_a = oma / u
        # endpoint variance adds squared retention times the incoming gap variance to new window variance.
        vx = a_w * a_w * v_eta + v1
        # mean variance adds squared mean retention times the incoming gap variance to new mean noise variance.
        va = m_a * m_a * v_eta + v2a
        # the shared gap variance contributes the product of the two retentions to endpoint-mean covariance.
        cxa = a_w * m_a * v_eta + c12a
        # factor their covariance to turn independent normal draws into those correlated increments.
        l00, l10, l11 = helper_two_state_noise_factor(vx, cxa, va)
        # store both retentions, the correlated noise weights and the pole's stationary RMS for initialization.
        out[j] = [a_w * a_d, 0.0, m_a * a_d, 0.0, l00, l10, l11, math.sqrt(vj), 0.0, 0.0]
    # the rows contain deterministic propagation, correlated increments and stationary startup weights.
    return out

ou_window_coefficients = physics_integrating_flicker_coefficients


# exact sample-to-sample coefficients (J, N_FLICKER_COEF) of OU processes seen through a first-order RC front end.
# State (x, y) - dx = -lam x dt + sqrt(2 lam) sigma dW, dy = mu (x - y) dt, mu = 1/tau.
# Over the sample period P -
# Phi = [[a, 0], [kappa (a - b), b]],  a = e^{-lam P}, b = e^{-mu P}, kappa = mu/(mu - lam) -
# Q_xx = sigma^2 (1 - a^2),  Q_xy = 2 lam sigma^2 kappa [E(2 lam) - E(lam + mu)], Q_yy = 2 lam sigma^2 kappa^2 [E(2 lam) - 2 E(lam + mu) + E(2 mu)],  E(alpha) = (1 - e^{-alpha P})/alpha.
# Stationary covariance - Var x = sigma^2, Cov = Var y = sigma^2 mu/(lam + mu).
# a pole within _RC_NUDGE of mu is moved by that fraction (the closed form is singular there).
# Rows as in `ou_window_coefficients`.
# axes - C = ten transition and noise coefficients, F = flicker poles.
def physics_rc_flicker_coefficients(
    lam: ArrayLike,  # lam = lambda_j (1/s) - flicker pole decay rates - type array-like, broadcast to (F,)
    var: ArrayLike,  # var = sigma_j^2 (channel units^2) - stationary variance of each flicker pole - type array-like, broadcast to (F,)
    period_s: float,  # period_s = T (s) - time between consecutive samples - type float scalar
    tau_s: float,  # tau_s = tau (s) - first-order analog front-end time constant - type float scalar
) -> (
    NDArray[np.float64]  # return = F_j (mixed units) - transition, increment and stationary-start coefficients for each noise pole - type float64 ndarray, shape (F,C)
):
    lam = np.atleast_1d(np.asarray(lam, dtype=float))
    var = np.atleast_1d(np.asarray(var, dtype=float))
    # positive time constants and periods are required for the decaying RC response.
    if not (tau_s > 0.0 and period_s > 0.0):
        raise ValueError("need tau_s > 0 and period_s > 0")
    # the inverse RC time constant gives the analog filter's decay rate.
    mu = 1.0 / tau_s
    out = np.zeros((lam.size, N_FLICKER_COEF))


    # each noise pole drives a separate copy of the RC filter.
    for j, (lj, vj) in enumerate(zip(lam, var)):
        # the closed form divides by the difference between filter and pole rates.
        if abs(mu - lj) < _RC_NUDGE * mu:
            # separate nearly equal rates by the configured small fraction to avoid a singular quotient.
            lj = mu * (1.0 - _RC_NUDGE)
        # compute both decays over the same sample interval before combining their responses.
        a = math.exp(-lj * period_s)
        # b is the RC state retention over one sample period at decay rate mu.
        b = math.exp(-mu * period_s)
        # kappa weights the difference of pole and filter exponentials in the driven RC response.
        kap = mu / (mu - lj)
        # twice the pole decay rate times stationary variance gives its white driving intensity.
        b2 = 2.0 * lj * vj
        # endpoint innovation variance equals stationary variance times one minus squared pole retention.
        qxx = vj * (-math.expm1(-2.0 * lj * period_s))
        # the same stochastic drive enters both states, giving their nonzero cross covariance.
        qxy = b2 * kap * (physics_integrated_noise_decay(period_s, 2.0 * lj) - physics_integrated_noise_decay(period_s, lj + mu))
        # integrate the squared difference of the two exponentials to obtain the filter's innovation variance.
        qyy = b2 * kap * kap * (physics_integrated_noise_decay(period_s, 2.0 * lj) - 2.0 * physics_integrated_noise_decay(period_s, lj + mu) + physics_integrated_noise_decay(period_s, 2.0 * mu))
        l00, l10, l11 = helper_two_state_noise_factor(qxx, qxy, qyy)
        # stationary pole-filter covariance equals pole variance times the filter rate divided by the sum of rates.
        sxy = vj * mu / (lj + mu)
        s00, s10, s11 = helper_two_state_noise_factor(vj, sxy, sxy)
        # store the pole-filter transition matrix and noise factors for updates and stationary initialization.
        out[j] = [a, 0.0, kap * (a - b), b, l00, l10, l11, s00, s10, s11]
    return out

ou_rc_coefficients = physics_rc_flicker_coefficients


# (J, N_FLICKER_COEF) flicker coefficients of one channel (zero rows when flicker is off).
# default f_max = 10 min(f_corner, f_afe), f_afe = 1/(2 W) (integrate_dump) or 1/(2 pi tau) (rc) - above f_corner
# the white floor dominates, and above f_afe the front end removes the flicker anyway.
# axes - C = ten transition and noise coefficients, F = flicker poles.
def physics_front_end_flicker_coefficients(
    s_white: float,  # s_white = S_white (channel units^2/Hz) - one-sided white noise density at the flicker corner - type float scalar
    f_corner_hz: float,  # f_corner_hz = f_c (Hz) - frequency at which flicker and white noise densities agree - type float scalar
    *,
    afe_type: int,  # afe_type = front_end (1) - analog converter front-end mode - type int scalar
    period_s: float,  # period_s = T (s) - time between consecutive samples - type float scalar
    window_s: float = 0.0,  # window_s = T_int (s) - integration window duration - type float scalar
    tau_s: float = 0.0,  # tau_s = tau (s) - first-order analog front-end time constant - type float scalar
    f_min_hz: float = _FLICKER_F_MIN_HZ,  # f_min_hz = f_min (Hz) - lower flicker band limit - type float scalar
    f_max_hz: float | None = None,  # f_max_hz = f_max (Hz) - upper flicker band limit - type float scalar or None
    per_decade: int = _FLICKER_PER_DECADE,  # per_decade = n_dec (1) - number of flicker poles per decade - type int scalar
) -> (
    NDArray[np.float64]  # return = F_j (mixed units) - transition, increment and stationary-start coefficients for each noise pole - type float64 ndarray, shape (F,C)
):
    # disable the flicker bank when its spectrum has zero level or corner.
    if not (s_white > 0.0 and f_corner_hz > 0.0):
        return np.zeros((0, N_FLICKER_COEF))
    # the window or RC time constant sets the front-end bandwidth.
    f_afe = 1.0 / (2.0 * window_s) if afe_type == AFE_INTEGRATE_DUMP else 1.0 / (2.0 * math.pi * tau_s)
    # choose the high-frequency cutoff from the circuit bandwidth if none is specified.
    if f_max_hz is None:
        # the lower of the noise corner and front-end bandwidth sets the default range of modeled flicker.
        f_max_hz = 10.0 * min(f_corner_hz, f_afe)
        if f_max_hz <= f_min_hz:
            # a corner this low puts the whole 1/f band below the lowest pole, where it acts as a static offset
            return np.zeros((0, N_FLICKER_COEF))
    lam, var = physics_flicker_pole_spectrum(s_white, f_corner_hz, f_min_hz, f_max_hz, per_decade)
    # pole draws must stay inside their allocated random-counter slots.
    if lam.size >= _SLOT_FL_INIT - _SLOT_FLICKER:
        raise ValueError(f"{lam.size} flicker poles exceed the counter-RNG slot range "
                         f"({_SLOT_FL_INIT - _SLOT_FLICKER})")
    # an integrating converter observes the average over its acquisition window.
    if afe_type == AFE_INTEGRATE_DUMP:
        return physics_integrating_flicker_coefficients(lam, var, period_s, window_s)
    # an RC front end retains filtered noise state between conversions.
    return physics_rc_flicker_coefficients(lam, var, period_s, tau_s)

flicker_coefficients = physics_front_end_flicker_coefficients


# pad and stack per-world flicker coefficients into (B, J_max, N_FLICKER_COEF).
# zero rows represent unused poles and contribute no noise.
# axes - B = simulated worlds, C = ten transition and noise coefficients, F = flicker poles.
def packing_flicker_coefficient_tables(
    coefs: list[NDArray[np.float64]],  # coefs = tables (mixed units) - coefficient arrays for the flicker poles of each device - type list of float64 ndarray, each with shape (F,C)
) -> (
    NDArray[np.float64]  # return = F (mixed units) - per-world coefficient banks with unused pole rows zero-filled - type float64 ndarray, shape (B,F,C)
):
    jmax = max((c.shape[0] for c in coefs), default=0)
    out = np.zeros((len(coefs), jmax, N_FLICKER_COEF))
    # place each world's active poles in a common array and leave unused rows at zero.
    for b, c in enumerate(coefs):
        out[b, :c.shape[0]] = c
    return out

_stack_coefs = packing_flicker_coefficient_tables


# Python API
# copy an input into a contiguous (B, N) array.
# a 1-D input with N entries is per ring.
# otherwise a valid 1-D input must have B entries and is per world.
# when B == N, use (B, 1) explicitly for per-world values.
# name identifies shape errors.
# axes - B = simulated worlds, N = rings or lanes.
def packing_ring_parameter_array(
    x: ArrayLike,  # x = x (parameter units) - shared, per-world or per-ring hardware setting - type array-like, broadcast to (B,N)
    B: int,  # B = B (1) - number of independent simulated devices - type int scalar
    N: int,  # N = N (1) - rings per device - type int scalar
    name: str,  # name = name (1) - field name used for diagnostics - type str scalar
    dtype: DTypeLike = np.float64,  # dtype = dtype (1) - requested storage type - type DTypeLike
) -> (
    np.ndarray  # return = x (parameter units) - writable per-ring values in the requested storage type - type numeric ndarray, shape (B,N)
):
    array = np.asarray(x, dtype=dtype)
    # a one-dimensional input supplies per-ring or per-world values.
    if array.ndim == 1:
        # a length equal to the ring count selects the ring axis in an ambiguous square bank.
        array = array.reshape(1, -1) if array.shape[0] == N else array.reshape(-1, 1)
    # reject incompatible parameter layouts before the tick kernel uses them.
    try:
        # make a writable contiguous copy after expanding shared values to the full bank.
        return np.ascontiguousarray(np.broadcast_to(array, (B, N))).copy()
    except ValueError:
        # include both axis sizes so the caller can distinguish per-ring values from per-world values.
        raise ValueError(f"{name}: shape {np.shape(x)} does not broadcast to (B={B}, N={N})") from None

_arr_bn = packing_ring_parameter_array


# copy a scalar or per-world input into a (B,) array.
# axes - B = simulated worlds.
def packing_world_parameter_array(
    x: ArrayLike,  # x = x (parameter units) - shared or per-device hardware setting - type array-like, broadcast to (B,)
    B: int,  # B = B (1) - number of independent simulated devices - type int scalar
    name: str,  # name = name (1) - field name used for diagnostics - type str scalar
    dtype: DTypeLike = np.float64,  # dtype = dtype (1) - requested storage type - type DTypeLike
) -> (
    np.ndarray  # return = x (parameter units) - per-world parameter in the requested storage type - type numeric ndarray, shape (B,)
):
    array = np.asarray(x, dtype=dtype).reshape(-1)
    # a singleton parameter supplies one common value to every world.
    if array.size == 1:
        return np.full(B, array[0], dtype=dtype)
    # otherwise every world must have its own explicit parameter.
    if array.size != B:
        raise ValueError(f"{name}: shape {np.shape(x)} is not scalar or (B={B},)")
    return array.copy()

_arr_b = packing_world_parameter_array


# return one uint64 counter-RNG key per world for a named stream.
# use these keys in Python banks and compiled kernels so both execution paths draw the same samples.
# axes - B = simulated worlds.
def assembly_sensor_stream_keys(
    seeds: ArrayLike,  # seeds = s (1) - per-world seed for the requested random process - type array-like, broadcast to (B,)
    B: int,  # B = B (1) - number of independent simulated devices - type int scalar
    stream_name: str,  # stream_name = stream (1) - named random stream - type str scalar
) -> (
    NDArray[np.uint64]  # return = key_b (1) - deterministic counter-based stream key per device - type uint64 ndarray, shape (B,)
):
    seeds = packing_world_parameter_array(seeds, B, "seeds", np.int64)
    sid = rng.stream_id(stream_name)
    return np.array([rng.stream_key(int(s), sid) for s in seeds], dtype=np.uint64)

stream_keys = assembly_sensor_stream_keys


# dtype of an unsigned ADC-code sensor channel of `bits` (int32 up to 31 bits, else int64 - mrm/core/channels).
def helper_adc_storage_type(
    bits: int,  # bits = b (bits) - converter code width - type int scalar
) -> (
    np.dtype  # return = dtype (1) - signed integer storage wide enough to preserve the unsigned codes - type np.dtype
):
    # signed channels need a spare sign bit beyond the largest unsigned ADC code.
    return np.dtype(np.int32) if int(bits) <= 31 else np.dtype(np.int64)

adc_channel_dtype = helper_adc_storage_type


# find the largest DC input current before the integrator saturates.
# 16 pF, 0.5 V, and 2 us give 4 uA, below the read-off G26 monitor current of 15.5 uA.
# a 2 us preset therefore needs current division, a larger capacitor, or a shorter window.
def physics_integrator_full_scale_current(
    t_int_s: float = PAT2_T_INT_S,  # t_int_s = T_int (s) - integration window duration - type float scalar
    c_int_f: float = PAT2_C_INT_F,  # c_int_f = C_int (F) - charge integration capacitance - type float scalar
    v_swing_v: float = PAT2_V_REF_V,  # v_swing_v = delta_V (V) - available integrator voltage excursion - type float scalar
) -> (
    float  # return = I_FS (A) - steady current that uses the full integration voltage swing - type float scalar
):
    # full-scale charge equals capacitance times voltage swing, and current equals charge over the integration window.
    return c_int_f * v_swing_v / t_int_s

integrator_full_scale_a = physics_integrator_full_scale_current


# Per-device INL bow amplitudes (B, N), uniform in [-inl, +inl] LSB, drawn from the DEVICE seed.
# the bow peaks at mid-scale with |INL| = |bow| (adc_quantize).
# inl_lsb - scalar or (B,) spec value.
# the bow is a property of the quantizer - it is drawn per converter (key n // channels_per_adc), so the rings that share one converter (adc_mux) get the same bow - channels_per_adc = 1 gives one draw per ring (key n).
# axes - B = simulated worlds, N = rings or lanes.
def physics_device_converter_bow(
    device_seeds: ArrayLike,  # device_seeds = s (1) - per-world seed for the requested random process - type array-like, broadcast to (B,)
    N: int,  # N = N (1) - rings per device - type int scalar
    inl_lsb: ArrayLike,  # inl_lsb = b_INL (LSB) - maximum static converter bow - type array-like, broadcast to (B,)
    stream_name: str = "adc_monitor_inl",  # stream_name = stream (1) - named random stream - type str scalar
    channels_per_adc: int = 1,  # channels_per_adc = n_mux (channels) - number of rings sharing one converter - type int scalar
) -> (
    NDArray[np.float64]  # return = b_INL (LSB) - static converter bow shared by its multiplexed rings - type float64 ndarray, shape (B,N)
):
    seeds = np.atleast_1d(np.asarray(device_seeds, dtype=np.int64))
    B = seeds.size
    inl = packing_world_parameter_array(inl_lsb, B, "inl_lsb")
    keys = assembly_sensor_stream_keys(seeds, B, stream_name)
    cpa = int(channels_per_adc)
    # a converter group must serve at least one ring to define the common error draw.
    if cpa < 1:
        raise ValueError("channels_per_adc must be >= 1")
    # reserve a separate bow per ring even when adjacent channels share hardware.
    out = np.zeros((B, N))
    # draw independent converter mismatch for each simulated device.
    for b in range(B):
        # rings served by the same ADC receive the same static nonlinearity.
        for n in range(N):
            # integer division maps a ring to its converter before scaling the centered uniform draw.
            out[b, n] = inl[b] * (2.0 * rng.uniform(keys[b], n // cpa, 0, _SLOT_INL) - 1.0)
    return out

draw_inl_bow_lsb = physics_device_converter_bow


# Realized monitor-channel hardware for B worlds and N rings, SI.
# build with `build` or `from_plant_params`.
# nothing is sampled here - realize owns the uncertainty draws.
# the exceptions are the INL bow and the DNL thresholds, which are functions of the device seed.
@dataclass
class MonitorHw:

    B: int
    N: int
    dt_s: float                  # plant tick, s
    afe_type: int                # AFE_RC or AFE_INTEGRATE_DUMP
    window_ticks: int            # integrate_dump window W, ticks (0 for rc)
    period_ticks: int            # ADC sample period P per ring, ticks
    adc_bits: int                # ADC resolution, bits
    code_max: int                # 2^adc_bits - 1
    shot_on: int                 # 1 - shot noise on (fidelity.shot_noise)
    stuck_flagged: int           # 1 - a stuck converter marks its samples invalid
    phase: np.ndarray            # (N,) int64 sample phases in ticks (adc_mux)
    latency_ticks: np.ndarray    # (B,) int64 ADC latency, ticks
    pga_gains: np.ndarray        # (G,) float64 (empty = gain 1)
    pr: np.ndarray               # (B, N, NPR) packed per-ring parameters (PR_*)
    pw: np.ndarray               # (B, NPW) packed per-world parameters (PW_*)
    fl_coef: np.ndarray          # (B, J, N_FLICKER_COEF) flicker coefficients (columns _FL_*)
    slot_base: int = 0           # counter-RNG slot offset of this bank
    stream: str = "adc_monitor"  # noise stream of the TIA/flicker draws - DNL/INL use stream + '_dnl' / '_inl'
    afe_tau_s: float = 0.0       # rc AFE time constant, s (0 for integrate_dump)
    device_seeds: np.ndarray | None = None  # (B,) int64 device seeds (DNL thresholds) - set by from_plant_params
    adc_ref_site: int = ADC_REF_PACKAGE_BASE  # ADC_REF_* - where the ADC reference sits (ring.monitor.adc_ref_site)
    channels_per_adc: int = 1    # adc_mux - rings per converter (ring n on converter n // C)

    # ADC LSB at PGA gain 1, A per code, (B,).
    # axes - B = simulated worlds.
    @property
    def physics_current_per_code(
        self: MonitorHw,  # self = bank (mixed units) - monitor hardware calibration and timing - type MonitorHw
    ) -> (
        NDArray[np.float64]  # return = delta_I (A/code) - input current per code at unity gain - type float64 ndarray, shape (B,)
    ):
        return self.pw[:, PW_LSB].copy()

    lsb_a = physics_current_per_code

    # return the ADC reference temperature in K, shaped (B, N).
    # monitor_pd uses t_pd_k and defaults to the dark-current reference temperature.
    # package_base uses t_base_k and defaults to the ADC trim temperature, which gives no reference-drift error.
    # a 1-D base temperature is always per world.
    # the engine uses this same site rule each tick.
    # package temperature includes thermal.t_base_k + thermal.xpu_rise_k.
    # converter self-heating is not modeled.
    # axes - B = simulated worlds, N = rings or lanes.
    def physics_converter_reference_temperature(
        self: MonitorHw,  # self = bank (mixed units) - monitor hardware calibration and timing - type MonitorHw
        t_pd_k: ArrayLike | None = None,  # t_pd_k = T_PD (K) - photodiode temperature used for dark current - type array-like, broadcast to (B,N) or None
        t_base_k: ArrayLike | None = None,  # t_base_k = T_base (K) - shared package reference temperature - type array-like, broadcast to (B,) or None
    ) -> (
        NDArray[np.float64]  # return = T_ADC (K) - physical reference temperature used by each converter - type float64 ndarray, shape (B,N)
    ):
        B, N = self.B, self.N
        # select the physical site whose temperature moves the voltage reference.
        if self.adc_ref_site == ADC_REF_MONITOR_PD:
            # a local converter needs the monitor diode temperature to calculate its reference drift.
            if t_pd_k is None:
                return np.ascontiguousarray(np.broadcast_to(self.pw[:, PW_DARK_T0][:, None], (B, N))).copy()
            # expose one local reference temperature per ring and world.
            return packing_ring_parameter_array(t_pd_k, B, N, "t_pd_k")
        # a package-referenced converter needs the shared base temperature.
        if t_base_k is None:
            return np.ascontiguousarray(np.broadcast_to(self.pw[:, PW_T_REF][:, None], (B, N))).copy()
        # t is the supplied base temperature in kelvin.
        t = np.asarray(t_base_k, dtype=np.float64)
        if t.ndim == 1:                                  # a 1-D base temperature is per world, never per ring
            t = t.reshape(-1, 1)
        return packing_ring_parameter_array(t, B, N, "t_base_k")

    adc_temperature = physics_converter_reference_temperature

    # build from SI values.
    # Arrays broadcast - per ring (B, N) for responsivity, background_fraction, baseline_a, adc_offset_codes, adc_gain_error_frac, adc_inl_bow_lsb - per world (B,) for the rest.
    # a 1-D array of length N is per ring (pass a per-world array as (B, 1)).
    # defaults are fallbacks for tests - presets own the real values.
    # the 2 us integration window is a printed PAT-2 example.
    # the 250 kHz ADC rate is inferred from integration plus up to 2 us de-integration.
    # the 2 us ADC latency assumes one de-integration interval.
    # the 16-bit ADC width is inferred from RX monitor codes and remains disputed.
    # see docs/research/01_lightmatter_public.md and archive/docs/handoff/core_control_api.md.
    # dark current defaults to zero, with inferred E_a=0.37 eV and reference temperature 25 C.
    # converter errors default to zero, and the default has no PGA.
    # afe_type - 'integrate_dump' (the default - window integration_window_s, whole ticks, <= the ADC period) or 'rc' (afe_tau_s).
    # adc_rate_hz is the sample rate PER RING - the ADC period must be whole ticks.
    # adc_mux - with channels_per_adc = C, ring n is served by converter n // C.
    # 'round_robin' staggers ring n by floor((n mod C) P / C) ticks.
    # one integrating converter (the PAT-2 dual-slope ADC, whose integrator is the converter) serves its C rings in turn, so their integrate-and-dump windows must not overlap - C W <= P (checked).
    # the conversion (de-integration) time is not modelled - it is carried by adc_latency_s.
    # a shared dual-slope converter also needs C (W + T_deint) <= P, which the preset's adc_rate_hz must respect.
    # 'bank' samples every ring at phase 0 (simultaneous sample-and-hold - a front end per ring ahead of the shared quantizer - assumed meaning).
    # Under both orders the C rings share the quantizer's DNL thresholds and INL bow (adc_inl_bow_lsb must be equal for them - checked).
    # the per-ring adc_offset_codes and adc_gain_error_frac belong to the front end and stay per ring.
    # adc_ref_site ('package_base' default, or 'monitor_pd' - ADC_REF_SITES) - where the reference whose tempco adc_ref_tempco_per_k acts sits (`adc_temperature`) - monitor_pd needs channels_per_adc = 1 (one converter per ring, at its PD).
    # adc_full_scale_a - input current at code 2^bits - 1 (PGA 1).
    # dark_activation_ev - E_a in eV (0.35-0.38 eV, materials notes section 10).
    # adc_dnl_lsb - peak |DNL| (clipped to 1).
    # input_noise_a_per_rt_hz - one-sided input-referred white current noise density - flicker_corner_hz its 1/f corner.
    # shot_noise = fidelity.shot_noise.
    # stuck_flagged - a stuck converter marks its samples invalid (monitor_valid False, as the channel doc says) - False models a silent stuck fault.
    # axes - A = gain settings, B = simulated worlds, N = rings or lanes.
    @classmethod
    def assembly_monitor_hardware(
        cls: type[MonitorHw],  # cls = record (1) - sensor hardware record type - type type[MonitorHw]
        B: int,  # B = B (1) - number of independent simulated devices - type int scalar
        N: int,  # N = N (1) - rings per device - type int scalar
        dt_s: float,  # dt_s = dt (s) - plant tick duration - type float scalar
        *,
        responsivity_a_per_w: ArrayLike,  # responsivity_a_per_w = R_PD (A/W) - signal current per incident optical watt - type array-like, broadcast to (B,N)
        adc_full_scale_a: ArrayLike,  # adc_full_scale_a = I_FS (A) - full-scale input current at unity gain - type array-like, broadcast to (B,)
        gain_scale: ArrayLike = 1.0,  # gain_scale = g (1) - device-wide monitor gain factor - type array-like, broadcast to (B,)
        dark_i0_a: ArrayLike = 0.0,  # dark_i0_a = I_0 (A) - dark current at the reference temperature - type array-like, broadcast to (B,)
        dark_t0_k: ArrayLike = _DEFAULT_T0_K,  # dark_t0_k = T_0 (K) - dark-current reference temperature - type array-like, broadcast to (B,)
        dark_activation_ev: ArrayLike = _DEFAULT_DARK_EA_EV,  # dark_activation_ev = E_a (eV) - photodiode dark-current activation energy - type array-like, broadcast to (B,)
        background_fraction: ArrayLike = 0.0,  # background_fraction = eta_bg (1) - fraction of background light collected - type array-like, broadcast to (B,N)
        baseline_a: ArrayLike = 0.0,  # baseline_a = I_base (A) - analog current subtracted before the gain stage - type array-like, broadcast to (B,N)
        afe_type: str | int = "integrate_dump",  # afe_type = front_end (1) - analog converter front-end mode - type str | int
        integration_window_s: float = PAT2_T_INT_S,  # integration_window_s = T_int (s) - integration window duration - type float scalar
        afe_tau_s: float | None = None,  # afe_tau_s = tau (s) - first-order analog front-end time constant - type float scalar or None
        adc_rate_hz: float = 250e3,  # adc_rate_hz = f_s (Hz) - conversion sample rate - type float scalar
        adc_latency_s: ArrayLike = 2e-6,  # adc_latency_s = d (s) - delay from sampling to digital release - type array-like, broadcast to (B,)
        adc_bits: int = 16,  # adc_bits = b (bits) - converter code width - type int scalar
        adc_offset_codes: ArrayLike = 0.0,  # adc_offset_codes = c_off (codes) - additive ADC offset - type array-like, broadcast to (B,N)
        adc_gain_error_frac: ArrayLike = 0.0,  # adc_gain_error_frac = epsilon_g (1) - fractional converter gain error - type array-like, broadcast to (B,N)
        adc_inl_bow_lsb: ArrayLike = 0.0,  # adc_inl_bow_lsb = b_INL (LSB) - converter integral nonlinearity at midscale - type array-like, broadcast to (B,N)
        adc_dnl_lsb: ArrayLike = 0.0,  # adc_dnl_lsb = delta_DNL (LSB) - converter threshold spread - type array-like, broadcast to (B,)
        input_noise_a_per_rt_hz: ArrayLike = 0.0,  # input_noise_a_per_rt_hz = i_n (A/sqrt(Hz)) - input-referred white current noise amplitude density - type array-like, broadcast to (B,)
        flicker_corner_hz: ArrayLike = 0.0,  # flicker_corner_hz = f_c (Hz) - frequency at which flicker and white noise densities agree - type array-like, broadcast to (B,)
        flicker_f_min_hz: float = _FLICKER_F_MIN_HZ,  # flicker_f_min_hz = f_min (Hz) - lower flicker band limit - type float scalar
        flicker_f_max_hz: float | None = None,  # flicker_f_max_hz = f_max (Hz) - upper flicker band limit - type float scalar or None
        flicker_per_decade: int = _FLICKER_PER_DECADE,  # flicker_per_decade = n_dec (1) - number of flicker poles per decade - type int scalar
        adc_ref_tempco_per_k: ArrayLike = 0.0,  # adc_ref_tempco_per_k = alpha_ref (1/K) - converter reference temperature coefficient - type array-like, broadcast to (B,)
        adc_ref_t_k: ArrayLike = ADC_REF_T_K_DEFAULT,  # adc_ref_t_k = T_ref (K) - reference trim temperature - type array-like, broadcast to (B,)
        pga_gains: ArrayLike = (),  # pga_gains = G (1) - available programmable analog gains - type array-like, broadcast to (A,)
        channels_per_adc: int = 1,  # channels_per_adc = n_mux (channels) - number of rings sharing one converter - type int scalar
        mux_order: str = "round_robin",  # mux_order = order (1) - parallel bank or round-robin conversion order - type str scalar
        shot_noise: bool = True,  # shot_noise = enable_shot (1) - include detector shot noise - type bool scalar
        stuck_flagged: bool = True,  # stuck_flagged = flag_stuck (1) - mark repeated stuck-converter samples as invalid - type bool scalar
        slot_base: int = 0,  # slot_base = j_rng (1) - counter offset separating random draws - type int scalar
        stream: str = "adc_monitor",  # stream = stream (1) - named random stream - type str scalar
        adc_ref_site: str | int = "package_base",  # adc_ref_site = site (1) - physical site of the converter voltage reference - type str | int
    ) -> (
        MonitorHw  # return = hardware (mixed units) - configured sensor transfer, timing and noise model - type MonitorHw
    ):
        dt = float(dt_s)
        # map the hardware selection to the compiled front-end transfer.
        afe = AFE_TYPES[afe_type] if isinstance(afe_type, str) else int(afe_type)
        # the filter coefficients depend on a known analog front end.
        if afe not in (AFE_RC, AFE_INTEGRATE_DUMP):
            raise ValueError(f"afe_type must be one of {tuple(AFE_TYPES)}")
        period = rate_to_period_ticks(adc_rate_hz, dt, "ring.monitor.adc_rate_hz")
        # the integrating converter collects a finite window before each conversion edge.
        if afe == AFE_INTEGRATE_DUMP:
            # the integrating path needs its physical acquisition duration.
            if integration_window_s is None:
                raise ValueError("afe_type integrate_dump needs ring.monitor.integration_window_s")
            window = seconds_to_ticks(integration_window_s, dt, "ring.monitor.integration_window_s",
                                      allow_zero=False)
            # overlapping successive acquisition windows would count a tick twice.
            if window > period:
                raise ValueError(f"integration window ({window} ticks) exceeds the ADC period ({period} ticks): one "
                                 "integrate-and-dump channel cannot overlap its windows")
            tau = 0.0
            a_tick, mu = 1.0, 0.0
        else:
            # a decaying RC front end needs a positive response time.
            if afe_tau_s is None or not afe_tau_s > 0.0:
                raise ValueError("afe_type rc needs ring.monitor.afe_tau_s > 0")
            tau = float(afe_tau_s)
            window = 0
            # the exponential is the fraction of the analog state retained after one tick.
            a_tick, mu = math.exp(-dt / tau), 1.0 / tau
        lat = packing_world_parameter_array(adc_latency_s, B, "adc_latency_s")
        # schedule delivery after a whole number of simulation ticks in each world.
        lat_ticks = np.array([seconds_to_ticks(float(x), dt, "ring.monitor.adc_latency_s") for x in lat],
                             dtype=np.int64)
        bits = int(adc_bits)
        # the converter code and queue packing support at most 32 unsigned data bits.
        if not 1 <= bits <= 32:
            raise ValueError("adc_bits must be in 1..32")
        # the largest unsigned code is one below the number of quantization levels.
        code_max = (1 << bits) - 1
        fs = packing_world_parameter_array(adc_full_scale_a, B, "adc_full_scale_a")
        # converting current into codes requires a positive finite full scale.
        if not np.all(np.isfinite(fs) & (fs > 0)):
            raise ValueError("adc_full_scale_a must be finite and > 0")
        # expand differential nonlinearity to one setting per device.
        dnl = packing_world_parameter_array(adc_dnl_lsb, B, "adc_dnl_lsb")
        # threshold spread is a magnitude and must be nonnegative.
        if np.any(dnl < 0):
            raise ValueError("adc_dnl_lsb must be >= 0")
        # larger threshold shifts can change the order of neighboring codes.
        if np.any(dnl > 1.0):
            warnings.warn("adc_dnl_lsb > 1 LSB clipped to 1 (thresholds must stay monotone)", stacklevel=2)
            # cap the spread at one LSB to keep converter thresholds ordered.
            dnl = np.minimum(dnl, 1.0)
        cpa = int(channels_per_adc)
        # each multiplexer group must serve at least one channel.
        if cpa < 1:
            raise ValueError("channels_per_adc must be >= 1")
        # round-robin shares the sample period across channels of one ADC.
        if mux_order == "round_robin":
            # stagger the conversion phase by the position within the multiplexer group.
            phase = np.array([((n % cpa) * period) // cpa for n in range(N)], dtype=np.int64)
            # warn when one converter cannot fit its channels' integration windows within the period.
            if afe == AFE_INTEGRATE_DUMP and cpa > 1 and cpa * window > period:
                raise ValueError(
                    f"adc_mux round_robin: {cpa} rings share one integrating converter, so their {window}-tick "
                    f"integration windows need {cpa} x {window} = {cpa * window} ticks per ADC period, which is only "
                    f"{period} ticks (overlapping windows of one integrator; shorten "
                    "ring.monitor.integration_window_s, lower ring.monitor.adc_rate_hz or use adc_mux.order bank)")
        # bank mode samples all rings on the same phase.
        elif mux_order == "bank":
            phase = np.zeros(N, dtype=np.int64)
        else:
            # an unknown schedule does not define a sampling phase for the converter.
            raise ValueError("mux_order must be 'round_robin' or 'bank'")
        # locate the physical temperature used to scale the converter reference.
        site = ADC_REF_SITES.get(adc_ref_site, -1) if isinstance(adc_ref_site, str) else int(adc_ref_site)
        # the selected reference site must supply a modeled temperature.
        if site not in ADC_REF_SITES.values():
            raise ValueError(f"adc_ref_site must be one of {tuple(ADC_REF_SITES)}")
        # a per-ring diode temperature cannot represent one shared converter beside several rings.
        if site == ADC_REF_MONITOR_PD and cpa > 1:
            raise ValueError("adc_ref_site monitor_pd puts each ring's converter at its own PD, but "
                             f"channels_per_adc = {cpa} rings share one converter")
        # integer division assigns rings to their physical converter.
        unit = np.arange(N) // cpa
        pr = np.zeros((B, N, NPR))
        pr[:, :, PR_RESP] = packing_ring_parameter_array(responsivity_a_per_w, B, N, "responsivity_a_per_w")
        # store per-ring optical collection and analog calibration in the ring parameter columns.
        pr[:, :, PR_BG] = packing_ring_parameter_array(background_fraction, B, N, "background_fraction")
        pr[:, :, PR_IBASE] = packing_ring_parameter_array(baseline_a, B, N, "baseline_a")
        pr[:, :, PR_GAIN_ERR] = packing_ring_parameter_array(adc_gain_error_frac, B, N, "adc_gain_error_frac")
        pr[:, :, PR_OFFSET] = packing_ring_parameter_array(adc_offset_codes, B, N, "adc_offset_codes")
        pr[:, :, PR_INL_BOW] = packing_ring_parameter_array(adc_inl_bow_lsb, B, N, "adc_inl_bow_lsb")
        pr[:, :, PR_ADC_UNIT] = unit[None, :]
        # rings on a shared converter must use its common static transfer error.
        if cpa > 1:
            bow = pr[:, :, PR_INL_BOW]
            # different bow values inside a group conflict with the single converter model.
            if np.any(bow != bow[:, (unit * cpa)]):
                raise ValueError("adc_inl_bow_lsb: the rings that share one converter (adc_mux, ring n on converter "
                                 "n // channels_per_adc) share its INL bow (draw_inl_bow_lsb(..., channels_per_adc))")
        noise = packing_world_parameter_array(input_noise_a_per_rt_hz, B, "input_noise_a_per_rt_hz")
        pw = np.zeros((B, NPW))
        pw[:, PW_GAIN_SCALE] = packing_world_parameter_array(gain_scale, B, "gain_scale")
        pw[:, PW_DARK_I0] = packing_world_parameter_array(dark_i0_a, B, "dark_i0_a")
        pw[:, PW_DARK_T0] = packing_world_parameter_array(dark_t0_k, B, "dark_t0_k")
        # multiply the activation energy in electronvolts by elementary charge to store joules.
        pw[:, PW_DARK_EA] = packing_world_parameter_array(dark_activation_ev, B, "dark_activation_ev") * Q_E
        pw[:, PW_S_TIA] = noise ** 2
        pw[:, PW_LSB] = fs / code_max
        pw[:, PW_TEMPCO] = packing_world_parameter_array(adc_ref_tempco_per_k, B, "adc_ref_tempco_per_k")
        pw[:, PW_T_REF] = packing_world_parameter_array(adc_ref_t_k, B, "adc_ref_t_k")
        pw[:, PW_DNL] = dnl
        # retain the one-tick RC decay and continuous rate used to propagate signal and noise.
        pw[:, PW_A_TICK] = a_tick
        pw[:, PW_MU] = mu
        pw[:, PW_DT] = dt
        fc_hz = packing_world_parameter_array(flicker_corner_hz, B, "flicker_corner_hz")
        coefs = [physics_front_end_flicker_coefficients(float(noise[b] ** 2), float(fc_hz[b]), afe_type=afe,
                                      period_s=period * dt, window_s=window * dt, tau_s=tau,
                                      f_min_hz=flicker_f_min_hz, f_max_hz=flicker_f_max_hz,
                                      per_decade=flicker_per_decade) for b in range(B)]
        gains = np.asarray(pga_gains, dtype=np.float64).reshape(-1)
        # a selected gain must scale the current by a finite positive factor.
        if gains.size and not np.all(np.isfinite(gains) & (gains > 0)):
            raise ValueError("pga_gains must be finite and > 0")
        return cls(B=int(B), N=int(N), dt_s=dt, afe_type=afe, window_ticks=int(window), period_ticks=int(period),
                   adc_bits=bits, code_max=code_max, shot_on=int(bool(shot_noise)),
                   stuck_flagged=int(bool(stuck_flagged)), phase=phase, latency_ticks=lat_ticks, pga_gains=gains,
                   pr=pr, pw=pw, fl_coef=packing_flicker_coefficient_tables(coefs), slot_base=int(slot_base), stream=str(stream),
                   afe_tau_s=tau, adc_ref_site=int(site), channels_per_adc=cpa)

    build = assembly_monitor_hardware

    # build from `mrm.params.realize` output (`PlantParams` - fields of docs/PARAMETERS_FORMAT.md section 10).
    # Uses pp.monitor, pp.timing (dt, ADC period, window, monitor latency ticks after the latency scale), pp.flags.shot_noise and pp.seeds['device'] (INL bow draw from ring.monitor.adc_inl_lsb - DNL thresholds via hw.device_seeds).
    # an absent ring.monitor.dark_activation_ev takes 0.37 eV (inferred, materials notes docs/research/02_materials.md section 10 - realize defaults it the same way).
    # baseline_a, mux_order, stuck_flagged and flicker_f_min_hz default to the MonitorParams fields (ring.monitor.baseline_ua, adc_mux.order, stuck_flagged, flicker_band_min_hz) - a keyword argument overrides them.
    # the ADC reference site is ring.monitor.adc_ref_site (MonitorParams.adc_ref_site).
    # reject ring.monitor.reference_tap.present with NotImplementedError.
    # PlantParams does not build the reference tap or tx.monitor_ref.* channels.
    # the optics also does not remove the tap's coupling_frac share from bus power.
    # the Python building blocks (`reference_tap`, SensingBank(ref_tap=...)) remain for hand-built studies.
    # axes - B = simulated worlds, N = rings or lanes.
    @classmethod
    def assembly_monitor_from_plant(
        cls: type[MonitorHw],  # cls = record (1) - sensor hardware record type - type type[MonitorHw]
        pp: PlantParams,  # pp = device (mixed units) - realized plant hardware and timing - type PlantParams
        *,
        baseline_a: ArrayLike | None = None,  # baseline_a = I_base (A) - analog current subtracted before the gain stage - type array-like, broadcast to (B,N) or None
        mux_order: str | None = None,  # mux_order = order (1) - parallel bank or round-robin conversion order - type str scalar or None
        stuck_flagged: bool | None = None,  # stuck_flagged = flag_stuck (1) - mark repeated stuck-converter samples as invalid - type bool scalar or None
        flicker_f_min_hz: float | None = None,  # flicker_f_min_hz = f_min (Hz) - lower flicker band limit - type float scalar or None
        flicker_f_max_hz: float | None = None,  # flicker_f_max_hz = f_max (Hz) - upper flicker band limit - type float scalar or None
        flicker_per_decade: int = _FLICKER_PER_DECADE,  # flicker_per_decade = n_dec (1) - number of flicker poles per decade - type int scalar
        adc_ref_t_k: ArrayLike = ADC_REF_T_K_DEFAULT,  # adc_ref_t_k = T_ref (K) - reference trim temperature - type array-like, broadcast to (B,)
    ) -> (
        MonitorHw  # return = hardware (mixed units) - configured sensor transfer, timing and noise model - type MonitorHw
    ):
        m, t = pp.monitor, pp.timing
        # the engine has no reference-tap channels or bus-power split, so automatic construction would misrepresent the hardware.
        if bool(getattr(m, "ref_tap_present", False)):
            raise NotImplementedError(
                "ring.monitor.reference_tap.present is true, but the reference tap is not built from PlantParams: the "
                "engine has no tx.monitor_ref.* channels and the optics do not take its coupling_frac share of the "
                "bus power (docs/ENGINE.md section 10). Remove the key; for a hand-built study use "
                "MonitorHw.build(...).reference_tap() with SensingBank(ref_tap=...)")
        B, N = int(pp.batch), int(pp.n_rings)
        dt = float(t.dt_s)
        # use the realized analog baseline when no override was supplied.
        if baseline_a is None:
            bl = getattr(m, "baseline_a", None)
            # (B, 1) - one baseline per world.
            # a flat (B,) array would read as per ring when B == N (build's 1-D rule)
            baseline_a = 0.0 if bl is None else np.asarray(bl, dtype=float).reshape(-1, 1)
        # preserve the configured channel multiplexing order when no override was supplied.
        if mux_order is None:
            mux_order = str(getattr(m, "mux_order", "round_robin"))
        # use the device fault reporting policy when the caller leaves it unspecified.
        if stuck_flagged is None:
            stuck_flagged = bool(getattr(m, "stuck_flagged", True))
        # use the model's low-frequency cutoff when no explicit flicker band was requested.
        if flicker_f_min_hz is None:
            flicker_f_min_hz = float(getattr(m, "flicker_band_min_hz", _FLICKER_F_MIN_HZ))
        inl = np.asarray(m.adc_inl_lsb, dtype=float).reshape(-1)
        cpa = int(m.channels_per_adc)
        # share static INL error among rings on the same physical converter.
        bow = physics_device_converter_bow(pp.seeds["device"], N, inl, channels_per_adc=cpa) if np.any(inl > 0) else 0.0
        afe = int(m.afe_type)
        # convert stored joules to the builder's electronvolt convention.
        ea_ev = m.dark_activation_j.reshape(-1) / Q_E
        if "ring.monitor.dark_activation_ev" not in (getattr(pp, "values", None) or {}):
            # an E_a of 0 would make the dark current temperature-independent, but the law is Arrhenius - an absent key takes the inferred default (materials notes section 10), the same value realize uses
            ea_ev = np.full(B, _DEFAULT_DARK_EA_EV)
        # combine the optical, analog and digital settings on the common plant clock.
        hw = cls.build(
            B, N, dt, responsivity_a_per_w=m.responsivity_a_per_w, adc_full_scale_a=m.adc_full_scale_a.reshape(-1),
            gain_scale=m.gain_scale.reshape(-1), dark_i0_a=m.dark_i0_a.reshape(-1),
            dark_t0_k=np.nan_to_num(m.dark_t0_k.reshape(-1), nan=_DEFAULT_T0_K),
            dark_activation_ev=ea_ev, background_fraction=m.background_fraction,
            baseline_a=baseline_a, afe_type=afe,
            integration_window_s=(t.integration_window_ticks * dt if afe == AFE_INTEGRATE_DUMP else None),
            afe_tau_s=(m.afe_tau_s if afe == AFE_RC else None), adc_rate_hz=1.0 / (m.adc_period_ticks * dt),
            adc_latency_s=np.asarray(t.monitor_latency_ticks).reshape(-1) * dt, adc_bits=m.adc_bits,
            adc_offset_codes=m.adc_offset_codes, adc_gain_error_frac=m.adc_gain_error_frac, adc_inl_bow_lsb=bow,
            adc_dnl_lsb=m.adc_dnl_lsb.reshape(-1), input_noise_a_per_rt_hz=m.input_noise_a_per_rt_hz.reshape(-1),
            flicker_corner_hz=m.flicker_corner_hz.reshape(-1), flicker_f_min_hz=flicker_f_min_hz,
            flicker_f_max_hz=flicker_f_max_hz, flicker_per_decade=flicker_per_decade,
            adc_ref_tempco_per_k=m.adc_ref_tempco_per_k.reshape(-1), adc_ref_t_k=adc_ref_t_k,
            pga_gains=m.pga_gains, channels_per_adc=cpa, mux_order=mux_order,
            shot_noise=bool(pp.flags.shot_noise), stuck_flagged=stuck_flagged,
            adc_ref_site=str(getattr(m, "adc_ref_site", "package_base")))
        hw.device_seeds = packing_world_parameter_array(pp.seeds["device"], B, "pp.seeds['device']", np.int64)
        return hw

    from_plant_params = assembly_monitor_from_plant

    # a reference-tap channel built from this monitor channel.
    # it keeps this channel's AFE and ADC, but has its own responsivity, dark current, full scale and analog baseline (default none - the drop channel's baseline is set for the drop current, not for the tap), its own noise stream and the slot offset REF_TAP_SLOT_BASE.
    # Its optical input is the tap coupling times the bus power (the caller computes it - no background term).
    # axes - B = simulated worlds, N = rings or lanes.
    def assembly_reference_tap(
        self: MonitorHw,  # self = bank (mixed units) - monitor hardware calibration and timing - type MonitorHw
        *,
        responsivity_a_per_w: ArrayLike | None = None,  # responsivity_a_per_w = R_PD (A/W) - signal current per incident optical watt - type array-like, broadcast to (B,N) or None
        dark_i0_a: ArrayLike | None = None,  # dark_i0_a = I_0 (A) - dark current at the reference temperature - type array-like, broadcast to (B,) or None
        adc_full_scale_a: ArrayLike | None = None,  # adc_full_scale_a = I_FS (A) - full-scale input current at unity gain - type array-like, broadcast to (B,) or None
        baseline_a: ArrayLike = 0.0,  # baseline_a = I_base (A) - analog current subtracted before the gain stage - type array-like, broadcast to (B,N)
        stream: str = "adc_monitor_ref",  # stream = stream (1) - named random stream - type str scalar
    ) -> (
        MonitorHw  # return = reference (mixed units) - separate reference monitor using the configured sample timing - type MonitorHw
    ):
        pr = self.pr.copy()
        pw = self.pw.copy()
        # the reference tap can use a different photodiode responsivity from the ring monitor.
        if responsivity_a_per_w is not None:
            pr[:, :, PR_RESP] = packing_ring_parameter_array(responsivity_a_per_w, self.B, self.N, "responsivity_a_per_w")
        pr[:, :, PR_BG] = 0.0
        pr[:, :, PR_IBASE] = packing_ring_parameter_array(baseline_a, self.B, self.N, "baseline_a")
        # replace the dark-current calibration when a separate reference diode is specified.
        if dark_i0_a is not None:
            pw[:, PW_DARK_I0] = packing_world_parameter_array(dark_i0_a, self.B, "dark_i0_a")
        # changing full scale changes the current represented by one converter code.
        if adc_full_scale_a is not None:
            # divide full-scale current by the largest code to obtain amperes per code.
            pw[:, PW_LSB] = packing_world_parameter_array(adc_full_scale_a, self.B, "adc_full_scale_a") / self.code_max
        # reuse the sample timing and distinguish the reference tap's random stream.
        return MonitorHw(B=self.B, N=self.N, dt_s=self.dt_s, afe_type=self.afe_type, window_ticks=self.window_ticks,
                         period_ticks=self.period_ticks, adc_bits=self.adc_bits, code_max=self.code_max,
                         shot_on=self.shot_on, stuck_flagged=self.stuck_flagged, phase=self.phase.copy(),
                         latency_ticks=self.latency_ticks.copy(), pga_gains=self.pga_gains.copy(), pr=pr, pw=pw,
                         fl_coef=self.fl_coef.copy(), slot_base=self.slot_base + REF_TAP_SLOT_BASE, stream=stream,
                         afe_tau_s=self.afe_tau_s,
                         device_seeds=None if self.device_seeds is None else self.device_seeds.copy(),
                         adc_ref_site=self.adc_ref_site, channels_per_adc=self.channels_per_adc)

    reference_tap = assembly_reference_tap

    # return unquantized ADC codes for input photodiode current i_a in A.
    # broadcast to (B, N).
    # include baseline subtraction, PGA gain, reference drift, gain error, and offset.
    # exclude noise, INL, DNL, and clipping.
    # t_adc_k defaults to the ADC trim temperature.
    # calibration replicas and tests use this static transfer.
    # axes - B = simulated worlds, N = rings or lanes.
    def physics_ideal_monitor_code(
        self: MonitorHw,  # self = bank (mixed units) - monitor hardware calibration and timing - type MonitorHw
        i_a: ArrayLike,  # i_a = I (A) - current at the analog monitor input - type array-like, broadcast to (B,N)
        pga_select: ArrayLike = 0,  # pga_select = i_g (1) - programmable amplifier gain index - type array-like, broadcast to (B,N)
        t_adc_k: ArrayLike | None = None,  # t_adc_k = T_ADC (K) - converter reference temperature used for gain drift - type array-like, broadcast to (B,N) or None
    ) -> (
        NDArray[np.float64]  # return = c_ideal (codes) - continuous converter output before quantization - type float64 ndarray, shape (B,N)
    ):
        current_a = packing_ring_parameter_array(i_a, self.B, self.N, "i_a")
        pga_gain = 1.0
        # apply the selected programmable gain when the front end has gain settings.
        if self.pga_gains.size:
            # clip requested gain indices to the supported settings.
            pga_gain = self.pga_gains[np.clip(np.asarray(pga_select), 0, self.pga_gains.size - 1)]
        # use the trim temperature when no reference temperature was supplied.
        reference_temp_k = (
            self.pw[:, PW_T_REF][:, None] if t_adc_k is None else packing_ring_parameter_array(t_adc_k, self.B, self.N, "t_adc_k")
        )
        # reference drift rescales the analogue voltage represented by each code.
        reference_gain_factor = (
            1.0 + self.pw[:, PW_TEMPCO][:, None] * (reference_temp_k - self.pw[:, PW_T_REF][:, None])
        )
        # convert current above baseline to ideal codes with gain, reference correction and channel offset.
        return ((current_a - self.pr[:, :, PR_IBASE]) * pga_gain / self.pw[:, PW_LSB][:, None]
                * (1.0 + self.pr[:, :, PR_GAIN_ERR])
                / reference_gain_factor + self.pr[:, :, PR_OFFSET])

    ideal_code = physics_ideal_monitor_code

    # Small-signal monitor gain, ADC codes per W of optical power at the PD, (B, N) - gain_scale R g (1 + gain_err) / (LSB (1 + tc (T_adc - T_ref))).
    # Times 1e-6 it is `monitor_codes_per_uw_at_drop`, the lumped monitor gain that calibration can identify (before the drop-port transfer, which the optics owns).
    # axes - B = simulated worlds, N = rings or lanes.
    def physics_optical_to_code_gain(
        self: MonitorHw,  # self = bank (mixed units) - monitor hardware calibration and timing - type MonitorHw
        pga_select: ArrayLike = 0,  # pga_select = i_g (1) - programmable amplifier gain index - type array-like, broadcast to (B,N)
        t_adc_k: ArrayLike | None = None,  # t_adc_k = T_ADC (K) - converter reference temperature used for gain drift - type array-like, broadcast to (B,N) or None
    ) -> (
        NDArray[np.float64]  # return = dc/dP (codes/W) - local signal gain from input optical power to ADC output - type float64 ndarray, shape (B,N)
    ):
        one = self.ideal_code(1.0, pga_select, t_adc_k) - self.ideal_code(0.0, pga_select, t_adc_k)   # codes per A
        # multiply codes per ampere by responsivity and optical gain scale to obtain codes per watt.
        return one * self.pw[:, PW_GAIN_SCALE][:, None] * self.pr[:, :, PR_RESP]

    codes_per_w = physics_optical_to_code_gain

    # return (signal_current_a, dark_current_a), each shaped (B, N).
    # signal current includes responsivity, monitor gain, and stray bus light.
    # dark current depends on PD temperature.
    # optical powers use W, and t_pd_k uses K.
    # its default is the dark-current reference temperature.
    # axes - B = simulated worlds, N = rings or lanes.
    def physics_signal_and_dark_currents(
        self: MonitorHw,  # self = bank (mixed units) - monitor hardware calibration and timing - type MonitorHw
        p_pd_w: ArrayLike,  # p_pd_w = P_PD (W) - optical power reaching the monitor diode - type array-like, broadcast to (B,N)
        p_bg_w: ArrayLike = 0.0,  # p_bg_w = P_bg (W) - background optical power before stray-light coupling - type array-like, broadcast to (B,N)
        t_pd_k: ArrayLike | None = None,  # t_pd_k = T_PD (K) - photodiode temperature used for dark current - type array-like, broadcast to (B,N) or None
    ) -> tuple[
        NDArray[np.float64],  # return[0] = I_signal (A) - photo-generated current including collected background - type float64 ndarray, shape (B,N)
        NDArray[np.float64],  # return[1] = I_dark (A) - thermally generated background current - type float64 ndarray, shape (B,N)
    ]:
        drop_power_w = packing_ring_parameter_array(p_pd_w, self.B, self.N, "p_pd_w")
        background_power_w = packing_ring_parameter_array(p_bg_w, self.B, self.N, "p_bg_w")
        # use the dark-current reference temperature when no diode temperature was supplied.
        pd_temp_k = (
            np.broadcast_to(self.pw[:, PW_DARK_T0][:, None], (self.B, self.N))
            if t_pd_k is None
            else packing_ring_parameter_array(t_pd_k, self.B, self.N, "t_pd_k")
        )
        # responsivity converts incident optical power and collected background to signal current.
        signal_current_a = (
            self.pw[:, PW_GAIN_SCALE][:, None]
            * self.pr[:, :, PR_RESP]
            * (drop_power_w + self.pr[:, :, PR_BG] * background_power_w)
        )
        reference_current_a = self.pw[:, PW_DARK_I0][:, None]
        reference_temp_k = self.pw[:, PW_DARK_T0][:, None]
        # the Arrhenius exponent compares the actual and reference inverse temperatures.
        activation_j = self.pw[:, PW_DARK_EA][:, None]
        # handle invalid array entries independently of valid temperature entries.
        with np.errstate(divide="ignore", invalid="ignore"):
            # apply the dark-current law only where reference current and absolute temperatures are positive.
            photodiode_dark_current_a = np.where(
                reference_current_a > 0,
                reference_current_a * np.exp(-(activation_j / K_B) * (1.0 / pd_temp_k - 1.0 / reference_temp_k)),
                0.0,
            )
        return (
            signal_current_a,
            photodiode_dark_current_a,
        )

    photocurrent_a = physics_signal_and_dark_currents

    # return one sample's white-noise RMS current in A, shaped (B, N).
    # include TIA noise and optional shot noise.
    # variance is S/(2*window_s) for integrate-and-dump and S/(4*tau_s) for RC.
    # S is the one-sided current-noise PSD in A^2/Hz.
    # this reference is independent of tick size.
    # axes - B = simulated worlds, N = rings or lanes.
    def physics_white_current_noise(
        self: MonitorHw,  # self = bank (mixed units) - monitor hardware calibration and timing - type MonitorHw
        i_sig_a: ArrayLike,  # i_sig_a = I_sig (A) - signal photocurrent - type array-like, broadcast to (B,N)
        i_dark_a: ArrayLike = 0.0,  # i_dark_a = I_dark (A) - diode background current in the dark - type array-like, broadcast to (B,N)
    ) -> (
        NDArray[np.float64]  # return = sigma_I (A) - RMS white noise over the analog front-end bandwidth - type float64 ndarray, shape (B,N)
    ):
        # charge carriers from both signal and dark current contribute shot noise.
        total_current_a = packing_ring_parameter_array(i_sig_a, self.B, self.N, "i_sig_a") + packing_ring_parameter_array(i_dark_a, self.B, self.N, "i_dark_a")
        # independent current noise sources add as spectral densities before bandwidth weighting.
        white_psd_a2_per_hz = (
            self.pw[:, PW_S_TIA][:, None] + (2.0 * Q_E * np.abs(total_current_a) if self.shot_on else 0.0)
        )
        # a boxcar of duration T has one-sided equivalent noise bandwidth 1/(2T).
        if self.afe_type == AFE_INTEGRATE_DUMP:
            # take the square root after multiplying the density by the acquisition bandwidth.
            return np.sqrt(white_psd_a2_per_hz / (2.0 * self.window_ticks * self.dt_s))
        # a first-order RC filter has one-sided equivalent noise bandwidth 1/(4 tau).
        return np.sqrt(white_psd_a2_per_hz / (4.0 * self.afe_tau_s))

    white_sigma_a = physics_white_current_noise


# hold monitor samples released at one controller update.
# arrays are copies and can be retained.
# latest is held between deliveries.
# new, valid, and overrange describe the current release.
# use count to identify the valid portion of each ring's sample block.
class MonitorRelease(NamedTuple):
    samples: np.ndarray       # (B, N, M) codes, valid in [:count]
    sample_ticks: np.ndarray  # (B, N, M) int64
    count: np.ndarray         # (B, N) int32
    latest: np.ndarray        # (B, N) held code
    valid: np.ndarray         # (B, N) bool (monitor_valid)
    overrange: np.ndarray     # (B, N) bool (adc_overrange)
    new: np.ndarray           # (B, N) bool - at least one sample since the last release
    lost: int                 # samples dropped because more than M arrived


# State and stepping of N monitor channels in B worlds.
# Usage - -
# hw = MonitorHw.build(B, N, 1e-6, responsivity_a_per_w=0.95, adc_full_scale_a=40e-6, ...)
# bank = MonitorBank(hw, noise_seeds=rng.batch_seeds(7, B), device_seeds=pp.seeds['device'], m_max=M, pop_period_ticks=controller_period)
# bank.tick(k, p_pd_w, p_bg_w, t_pd_k)   # once per plant interval [k, k+1), in order
# rel = bank.release(edge_tick)          # at each controller edge (step (2) of the event order, timing.py)
# sensors, new = bank.channels(rel)      # tx.monitor.* / monitor_valid / adc_overrange dicts
# m_max defaults to ceil(pop_period_ticks / ADC period), the most samples one release can see.
# device_seeds defaults to hw.device_seeds (set by MonitorHw.from_plant_params), else 0 for every world.
class MonitorBank:

    # allocate analog state, noise streams and released sample storage for the monitor bank.
    # axes - B = simulated worlds.
    def assembly_monitor_bank(
        self: MonitorBank,  # self = bank (mixed units) - detector, converter and sample history - type MonitorBank
        hw: MonitorHw,  # hw = hardware (mixed units) - sensor calibration, channel layout and timings - type MonitorHw
        noise_seeds: ArrayLike,  # noise_seeds = s (1) - per-world seed for the requested random process - type array-like, broadcast to (B,)
        device_seeds: ArrayLike | None = None,  # device_seeds = s (1) - per-world seed for the requested random process - type array-like, broadcast to (B,) or None
        m_max: int | None = None,  # m_max = M (samples) - maximum samples retained per release window - type int scalar or None
        pop_period_ticks: int = 1,  # pop_period_ticks = d_pop (ticks) - interval between controller reads - type int scalar
        prefix: str = "tx.monitor",  # prefix = name (1) - controller channel identifier - type str scalar
        valid_name: str = "monitor_valid",  # valid_name = name (1) - controller channel identifier - type str scalar
        overrange_name: str = "adc_overrange",  # overrange_name = name (1) - controller channel identifier - type str scalar
    ) -> (
        None  # return = None - initialize the installed hardware and its sampling state - type None
    ):
        self.hw = hw
        B, N = hw.B, hw.N
        self.prefix, self.valid_name, self.overrange_name = prefix, valid_name, overrange_name
        pop = max(int(pop_period_ticks), 1)
        # default M - the most samples one release can see (ceil of the release period over the ADC period)
        self.m_max = int(m_max) if m_max is not None else max(1, -(-pop // hw.period_ticks))
        # at least one release slot is needed to hold a valid sample.
        if self.m_max < 1:
            raise ValueError("m_max must be >= 1")
        # use the available device seed to keep converter mismatch fixed across noise resets.
        if device_seeds is None:
            device_seeds = hw.device_seeds        # from_plant_params carries pp.seeds['device']
        # derive device mismatch separately from the per-run measurement noise.
        dev = np.zeros(B, np.int64) if device_seeds is None else packing_world_parameter_array(device_seeds, B, "device_seeds", np.int64)
        # stable device keys keep conversion thresholds fixed across trajectories.
        self.key_dnl = assembly_sensor_stream_keys(dev, B, hw.stream + "_dnl")
        cap = fifo_capacity(int(hw.latency_ticks.max()), hw.period_ticks, pop)
        # allocate separate pending values, release ticks and queue bookkeeping for each ring.
        self.fv = np.zeros((B, N, cap), np.int64)
        self.fr = np.zeros((B, N, cap), np.int64)
        self.fm = np.zeros((B, N, 2), np.int64)
        J = hw.fl_coef.shape[1]
        self.sf = np.zeros((B, N, NSF))
        self.si = np.zeros((B, N, NSI), np.int64)
        # retain the pole state and filtered contribution between conversions.
        self.fx = np.zeros((B, N, J))
        self.fc = np.zeros((B, N, J))
        self.out_sampled = np.zeros((B, N), np.int8)
        dtype = helper_adc_storage_type(hw.adc_bits)
        self._samples = np.zeros((B, N, self.m_max), np.int64)
        self._ticks = np.zeros((B, N, self.m_max), np.int64)
        # reserve counts and latest-sample status for release at controller edges.
        self._count = np.zeros((B, N), np.int64)
        self._latest = np.zeros((B, N), np.int64)
        self._valid = np.ones((B, N), np.bool_)
        self._over = np.zeros((B, N), np.bool_)
        self._new = np.zeros((B, N), np.bool_)
        self._dtype = dtype
        # reuse zero selector and fault rows for the common fault-free path.
        self._zeros_i8 = np.zeros((B, N), np.int8)
        self._zeros_i64 = np.zeros((B, N), np.int64)
        self.fifo_lost = 0               # samples lost because release() was called less often than pop_period_ticks
        self.reset(noise_seeds)

    __init__ = assembly_monitor_bank

    # clear sensor state and queued samples, and optionally reset the noise keys.
    # device offsets and quantizer errors keep their device seed.
    # a noise reset does not resample hardware.
    # axes - B = simulated worlds.
    def assembly_reset_monitor_state(
        self: MonitorBank,  # self = bank (mixed units) - detector, converter and sample history - type MonitorBank
        noise_seeds: ArrayLike | None = None,  # noise_seeds = s (1) - per-world seed for the requested random process - type array-like, broadcast to (B,) or None
    ) -> (
        None  # return = None - clear sampled history and optionally replace noise streams - type None
    ):
        B = self.hw.B
        # replace stochastic streams only when the caller requests new noise seeds.
        if noise_seeds is not None:
            self.key_adc = assembly_sensor_stream_keys(noise_seeds, B, self.hw.stream)
            self.key_shot = assembly_sensor_stream_keys(noise_seeds, B, "shot_noise")
        self.sf[:] = 0.0
        self.si[:] = 0
        self.fx[:] = 0.0
        self.fc[:] = 0.0
        # an empty FIFO prevents samples from the previous run leaking into this one.
        self.fm[:] = 0
        self._samples[:] = 0
        self._ticks[:] = 0
        self._latest[:] = 0
        self._count[:] = 0
        self._valid[:] = True
        # clear held overrange and freshness flags before the first new conversion.
        self._over[:] = False
        self._new[:] = False
        self.out_sampled[:] = 0
        self.fifo_lost = 0

    reset = assembly_reset_monitor_state

    # Integrate interval [k, k+1).
    # p_pd_w and p_bg_w use W, and t_pd_k uses K.
    # by default, t_pd_k equals the dark-current reference temperature.
    # t_adc_k uses K and defaults to hw.adc_temperature(t_pd_k, t_base_k).
    # adc_ref_site selects monitor_pd or package_base.
    # t_base_k defaults to T_ref, or the package base plus XPU rise at edge k+1.
    # pga_select is an integer index, and fault holds int8 FAULT_* masks.
    # all broadcast to (B, N).
    # returns out_sampled (B, N) int8 (a view).
    # axes - B = simulated worlds, N = rings or lanes.
    def physics_sample_monitor_tick(
        self: MonitorBank,  # self = bank (mixed units) - detector, converter and sample history - type MonitorBank
        k: int,  # k = k (ticks) - start of the plant interval or noise update edge - type int scalar
        p_pd_w: ArrayLike,  # p_pd_w = P_PD (W) - optical power reaching the monitor diode - type array-like, broadcast to (B,N)
        p_bg_w: ArrayLike = 0.0,  # p_bg_w = P_bg (W) - background optical power before stray-light coupling - type array-like, broadcast to (B,N)
        t_pd_k: ArrayLike | None = None,  # t_pd_k = T_PD (K) - photodiode temperature used for dark current - type array-like, broadcast to (B,N) or None
        t_adc_k: ArrayLike | None = None,  # t_adc_k = T_ADC (K) - converter reference temperature used for gain drift - type array-like, broadcast to (B,N) or None
        pga_select: ArrayLike | None = None,  # pga_select = i_g (1) - programmable amplifier gain index - type array-like, broadcast to (B,N) or None
        fault: ArrayLike | None = None,  # fault = fault (1) - hardware fault bit mask - type array-like, broadcast to (B,N) or None
        parallel: bool = False,  # parallel = parallel (1) - use an independent execution lane for each world - type bool scalar
        t_base_k: ArrayLike | None = None,  # t_base_k = T_base (K) - shared package reference temperature - type array-like, broadcast to (B,) or None
    ) -> (
        NDArray[np.int8]  # return = sampled (1) - conversion status by channel for this tick - type int8 ndarray, shape (B,N)
    ):
        hw = self.hw
        B, N = hw.B, hw.N
        drop_power_w = packing_ring_parameter_array(p_pd_w, B, N, "p_pd_w")
        background_power_w = packing_ring_parameter_array(p_bg_w, B, N, "p_bg_w")
        # use the calibrated dark-current temperature when no diode temperature is supplied.
        pd_temp_k = (np.ascontiguousarray(np.broadcast_to(hw.pw[:, PW_DARK_T0][:, None], (B, N))) if t_pd_k is None
                else packing_ring_parameter_array(t_pd_k, B, N, "t_pd_k"))
        # choose the hardware reference site unless a converter temperature is supplied directly.
        adc_temp_k = hw.adc_temperature(pd_temp_k, t_base_k) if t_adc_k is None else packing_ring_parameter_array(t_adc_k, B, N, "t_adc_k")
        # default to the first gain setting for every ring.
        pga_selection = self._zeros_i64 if pga_select is None else packing_ring_parameter_array(pga_select, B, N, "pga_select", np.int64)
        # an absent fault mask enables normal conversion for every ring.
        fault_bits = self._zeros_i8 if fault is None else packing_ring_parameter_array(fault, B, N, "fault", np.int8)
        # both kernels evolve the same device states, with independent worlds eligible for parallel execution.
        tick_kernel = monitor_tick_par if parallel else monitor_tick
        tick_kernel(np.int64(k), drop_power_w, background_power_w, pd_temp_k, adc_temp_k, pga_selection, fault_bits,
            hw.pr, hw.pw, hw.latency_ticks, hw.phase, hw.pga_gains,
           hw.fl_coef, hw.afe_type, hw.window_ticks, hw.period_ticks, hw.code_max, hw.shot_on, hw.stuck_flagged,
           hw.slot_base, self.key_adc, self.key_shot, self.key_dnl, self.sf, self.si, self.fx, self.fc, self.fv,
           self.fr, self.fm, self.out_sampled)
        # a status above one indicates that a conversion could not enter its release queue.
        if self.out_sampled.max() > 1:
            # count sampled channels whose result code reports a lost FIFO entry.
            self.fifo_lost += int(np.count_nonzero(self.out_sampled == 2))
        return self.out_sampled

    tick = physics_sample_monitor_tick

    # return ready monitor samples as independent arrays at tick now.
    # release before the controller step.
    # copied arrays remain valid after later releases reuse bank buffers.
    def io_release_samples(
        self: MonitorBank,  # self = bank (mixed units) - detector, converter and sample history - type MonitorBank
        now: int,  # now = k_now (ticks) - controller edge at which samples become visible - type int scalar
    ) -> (
        MonitorRelease  # return = samples (mixed units) - release-window codes with timestamps, counts and converter flags - type MonitorRelease
    ):
        lost = io_release_monitor_samples(np.int64(now), self.hw.latency_ticks, self.fv, self.fr, self.fm, self._samples,
                               self._ticks, self._count, self._latest, self._valid, self._over, self._new)
        # copy outputs - later releases reuse the bank buffers
        return MonitorRelease(self._samples.astype(self._dtype), self._ticks.copy(), self._count.astype(np.int32),
                              self._latest.astype(self._dtype), self._valid.copy(), self._over.copy(),
                              self._new.copy(), int(lost))

    release = io_release_samples

    # return (sensor_values, new_flags) using the configured channel names.
    # sample and latest flags mark delivery.
    # count, validity, and overrange flags update at every release, even when no sample arrives.
    def packing_monitor_channels(
        self: MonitorBank,  # self = bank (mixed units) - detector, converter and sample history - type MonitorBank
        rel: MonitorRelease,  # rel = samples (mixed units) - released codes, sample times, counts and validity - type MonitorRelease
    ) -> tuple[
        dict,  # return[0] = channels (channel units) - released values keyed by controller channel name - type dict
        dict,  # return[1] = new (1) - per-channel freshness flags - type dict
    ]:
        p = self.prefix
        always = np.ones_like(rel.new)
        sensors = {f"{p}.samples": rel.samples, f"{p}.sample_ticks": rel.sample_ticks, f"{p}.count": rel.count,
                   f"{p}.latest": rel.latest, self.valid_name: rel.valid, self.overrange_name: rel.overrange}
        new = {f"{p}.samples": rel.new, f"{p}.sample_ticks": rel.new, f"{p}.count": always, f"{p}.latest": rel.new,
               self.valid_name: always, self.overrange_name: always}
        return (
            sensors,
            new,
        )

    channels = packing_monitor_channels

    # (mu1, mu0, sig1, sig0) (B, N) codes of the two NRZ levels for the bit-statistics sampler (`monitor_level_codes_row`).
    # noise_a_per_rt_hz - input noise density of the bit-rate sampler front end (one-sided, A/sqrt(Hz)) - None uses the monitor's own input_noise_a_per_rt_hz.
    # rin_per_hz - laser RIN (1/Hz, scalar or (B,)) seen at the sampler bandwidth.
    # t_adc_k / t_base_k as in `tick`.
    # axes - B = simulated worlds, N = rings or lanes.
    def physics_binary_level_statistics(
        self: MonitorBank,  # self = bank (mixed units) - detector, converter and sample history - type MonitorBank
        p1_w: ArrayLike,  # p1_w = P_1 (W) - drop power at data level one - type array-like, broadcast to (B,N)
        p0_w: ArrayLike,  # p0_w = P_0 (W) - drop power at data level zero - type array-like, broadcast to (B,N)
        p_bg_w: ArrayLike = 0.0,  # p_bg_w = P_bg (W) - background optical power before stray-light coupling - type array-like, broadcast to (B,N)
        t_pd_k: ArrayLike | None = None,  # t_pd_k = T_PD (K) - photodiode temperature used for dark current - type array-like, broadcast to (B,N) or None
        t_adc_k: ArrayLike | None = None,  # t_adc_k = T_ADC (K) - converter reference temperature used for gain drift - type array-like, broadcast to (B,N) or None
        pga_select: ArrayLike | None = None,  # pga_select = i_g (1) - programmable amplifier gain index - type array-like, broadcast to (B,N) or None
        tau_s: float = 0.0,  # tau_s = tau (s) - first-order analog front-end time constant - type float scalar
        noise_a_per_rt_hz: float | None = None,  # noise_a_per_rt_hz = i_n (A/sqrt(Hz)) - input-referred white current noise amplitude density - type float scalar or None
        rin_per_hz: ArrayLike = 0.0,  # rin_per_hz = S_RIN (1/Hz) - relative laser intensity noise density - type array-like, broadcast to (B,)
        t_base_k: ArrayLike | None = None,  # t_base_k = T_base (K) - shared package reference temperature - type array-like, broadcast to (B,) or None
    ) -> tuple[
        NDArray[np.float64],  # return[0] = mu_1 (codes) - mean high-level code - type float64 ndarray, shape (B,N)
        NDArray[np.float64],  # return[1] = mu_0 (codes) - mean low-level code - type float64 ndarray, shape (B,N)
        NDArray[np.float64],  # return[2] = sigma_1 (codes) - RMS high-level noise - type float64 ndarray, shape (B,N)
        NDArray[np.float64],  # return[3] = sigma_0 (codes) - RMS low-level noise - type float64 ndarray, shape (B,N)
    ]:
        hw = self.hw
        B, N = hw.B, hw.N
        p1 = packing_ring_parameter_array(p1_w, B, N, "p1_w")
        p0 = packing_ring_parameter_array(p0_w, B, N, "p0_w")
        pb = packing_ring_parameter_array(p_bg_w, B, N, "p_bg_w")
        # use each world's calibrated diode reference temperature when no actual temperature is available.
        t_pd = (np.ascontiguousarray(np.broadcast_to(hw.pw[:, PW_DARK_T0][:, None], (B, N))) if t_pd_k is None
                else packing_ring_parameter_array(t_pd_k, B, N, "t_pd_k"))
        # select ADC temperature at the physical reference site unless explicitly overridden.
        t_adc = hw.adc_temperature(t_pd, t_base_k) if t_adc_k is None else packing_ring_parameter_array(t_adc_k, B, N, "t_adc_k")
        # use the first programmable gain when no selector was given.
        sel = self._zeros_i64 if pga_select is None else packing_ring_parameter_array(pga_select, B, N, "pga_select", np.int64)
        # square the input-referred noise amplitude to get a one-sided power spectral density.
        s_tia = -1.0 if noise_a_per_rt_hz is None else float(noise_a_per_rt_hz) ** 2
        rin = packing_world_parameter_array(rin_per_hz, B, "rin_per_hz")
        out = [np.zeros((B, N)) for _ in range(4)]
        # evaluate both data levels with each world's own gains, noise and thermal conditions.
        for b in range(B):
            physics_monitor_level_statistics_row(p1[b], p0[b], pb[b], t_pd[b], t_adc[b], sel[b], hw.pr[b], hw.pw[b],
                                    hw.pga_gains, hw.shot_on, float(tau_s), out[0][b], out[1][b], out[2][b],
                                    out[3][b], s_tia, float(rin[b]))
        # retain separate mean and standard deviation arrays for both binary levels.
        return tuple(out)

    level_codes = physics_binary_level_statistics


# temperature sensors
# Realized temperature sensors (`temp_sensors`) for B worlds and S sensors, SI (K, s).
@dataclass
class TempSensorsHw:

    B: int
    S: int
    dt_s: float                # plant tick, s
    names: tuple               # the S sensor names (channel temp.<name>)
    types: np.ndarray          # (S,) int64 TEMP_SENSOR_TYPES (recorded - the model is the same for every type)
    period_ticks: np.ndarray   # (S,) int64 sample period, ticks
    latency_ticks: np.ndarray  # (B, S) int64 conversion latency, ticks
    code_max: np.ndarray       # (S,) int64 largest code, 2^adc_bits - 1
    tp: np.ndarray             # (B, S, NTP) packed per-sensor parameters (_TP_*)
    fl_coef: np.ndarray        # (B, S, J, N_FLICKER_COEF) flicker coefficients (columns _FL_*)

    # build the on-die temperature sensors of B worlds from their settings (plant tick dt_s, s).
    # sensors contains one mapping per sensor, with scalars or (B,) arrays.
    # name identifies the sensor, and type selects diode, rtd, or thermistor.
    # sample_rate_hz must give whole ticks, and latency_s sets delivery delay.
    # noise_rms_k sets per-sample white noise, and flicker_corner_hz sets flicker bandwidth.
    # resolution_k is the code LSB, and offset_k and gain_error_frac are per-device draws.
    # self_heating_k sets the sensor's temperature rise.
    # adc_bits defaults to an assumed 12 bits.
    # code_zero_k defaults to an assumed 233.15 K, and gain_ref_k defaults to 298.15 K.
    # these defaults come from mrm.core.channels.TempSensorHw.
    @classmethod
    def assembly_temperature_hardware(
        cls: type[TempSensorsHw],  # cls = record (1) - sensor hardware record type - type type[TempSensorsHw]
        B: int,  # B = B (1) - number of independent simulated devices - type int scalar
        dt_s: float,  # dt_s = dt (s) - plant tick duration - type float scalar
        sensors: list[dict],  # sensors = sites (mixed units) - temperature sensor configurations in physical channel order - type list[dict]
    ) -> (
        TempSensorsHw  # return = hardware (mixed units) - configured sensor transfer, timing and noise model - type TempSensorsHw
    ):
        dt = float(dt_s)
        S = len(sensors)
        names, types, per, cmax = [], [], [], []
        lat = np.zeros((B, S), np.int64)
        tp = np.zeros((B, S, NTP))
        # each sensor can need a different number of flicker poles in each device.
        coefs = [[None] * S for _ in range(B)]
        # resolve each physical sensor's sample period, transfer and noise parameters.
        for i, s in enumerate(sensors):
            names.append(str(s.get("name", f"t{i}")))
            types.append(TEMP_SENSOR_TYPES[str(s.get("type", "diode"))])
            p = rate_to_period_ticks(float(s.get("sample_rate_hz", 1e3)), dt, f"temp_sensors[{i}].sample_rate_hz")
            per.append(p)
            bits = int(s.get("adc_bits", 12))
            # a b-bit sensor has a highest unsigned code of two to the power b minus one.
            cmax.append((1 << bits) - 1)
            # convert device latencies to release ticks on the common simulation clock.
            lat_s = packing_world_parameter_array(s.get("latency_s", 1e-3), B, "latency_s")
            lat[:, i] = [seconds_to_ticks(float(x), dt, f"temp_sensors[{i}].latency_s") for x in lat_s]
            noise = packing_world_parameter_array(s.get("noise_rms_k", 0.0), B, "noise_rms_k")
            res = packing_world_parameter_array(s.get("resolution_k", 0.0625), B, "resolution_k")
            # temperature quantization requires a positive kelvin-per-code resolution.
            if np.any(res <= 0):
                raise ValueError(f"temp_sensors[{i}].resolution_k must be > 0")
            tp[:, i, _TP_NOISE] = noise
            # store the resolution alongside the offset, gain, self-heating and thermal references.
            tp[:, i, _TP_RESOLUTION] = res
            tp[:, i, _TP_OFFSET] = packing_world_parameter_array(s.get("offset_k", 0.0), B, "offset_k")
            tp[:, i, _TP_GAIN_ERR] = packing_world_parameter_array(s.get("gain_error_frac", 0.0), B, "gain_error_frac")
            tp[:, i, _TP_SELF_HEAT] = packing_world_parameter_array(s.get("self_heating_k", 0.0), B, "self_heating_k")
            tp[:, i, _TP_ZERO_K] = packing_world_parameter_array(s.get("code_zero_k", 233.15), B, "code_zero_k")
            tp[:, i, _TP_GAIN_REF_K] = packing_world_parameter_array(s.get("gain_ref_k", _TEMP_GAIN_REF_K), B, "gain_ref_k")
            # each sensor's white noise and flicker corner set its low-frequency spectrum.
            fcn = packing_world_parameter_array(s.get("flicker_corner_hz", 0.0), B, "flicker_corner_hz")
            # the sensor's whole sample period is its temperature averaging window.
            t_s = p * dt
            for b in range(B):
                # white PSD equivalent to sigma^2 per boxcar sample of length T_s - S = 2 sigma^2 T_s
                coefs[b][i] = physics_front_end_flicker_coefficients(2.0 * noise[b] ** 2 * t_s, float(fcn[b]),
                                                   afe_type=AFE_INTEGRATE_DUMP, period_s=t_s, window_s=t_s)
        jmax = max((c.shape[0] for row in coefs for c in row), default=0)
        fl = np.zeros((B, S, jmax, N_FLICKER_COEF))
        # pack all devices into dense storage sized for the largest active pole bank.
        for b in range(B):
            # pad each sensor's unused pole rows with zeros.
            for i in range(S):
                fl[b, i, :coefs[b][i].shape[0]] = coefs[b][i]
        return cls(B=int(B), S=S, dt_s=dt, names=tuple(names), types=np.array(types, np.int64),
                   period_ticks=np.array(per, np.int64), latency_ticks=lat, code_max=np.array(cmax, np.int64),
                   tp=tp, fl_coef=fl)

    build = assembly_temperature_hardware

    # from `PlantParams.temp_sensors` (TempSensorParams) and pp.timing.dt_s.
    # each sensor's adc_bits and code_zero_k come from TempSensorParams (temp_sensors[].adc_bits, code_zero_c) - a sensor that leaves them out takes the keyword defaults, those of mrm.core.channels.TempSensorHw (12 bits, -40 degC - assumed).
    @classmethod
    def assembly_temperature_hardware_from_plant(
        cls: type[TempSensorsHw],  # cls = record (1) - sensor hardware record type - type type[TempSensorsHw]
        pp: PlantParams,  # pp = device (mixed units) - realized plant hardware and timing - type PlantParams
        *,
        adc_bits: int = 12,  # adc_bits = b (bits) - converter code width - type int scalar
        code_zero_k: float = 233.15,  # code_zero_k = T_zero (K) - temperature represented by code zero - type float scalar
    ) -> (
        TempSensorsHw  # return = hardware (mixed units) - configured sensor transfer, timing and noise model - type TempSensorsHw
    ):
        ts = pp.temp_sensors
        dt = float(pp.timing.dt_s)
        B = int(pp.batch)
        inv = {v: k for k, v in TEMP_SENSOR_TYPES.items()}
        sensors = []
        # resolve only the physical sensor channels enabled by the device configuration.
        for i, name in enumerate(ts.names):
            # a period below one tick identifies a disabled channel.
            if int(ts.sample_period_ticks[i]) < 1:
                raise ValueError(f"temp_sensors[{i}] ({name}): sample_rate_hz is missing or gives a period below one "
                                 "tick")
            # convert stored hardware parameters back to the builder's named physical quantities.
            sensors.append(dict(
                name=name, type=inv[int(ts.type[i])], sample_rate_hz=1.0 / (int(ts.sample_period_ticks[i]) * dt),
                latency_s=np.asarray(ts.latency_ticks)[:, i] * dt, noise_rms_k=np.asarray(ts.noise_rms_k)[:, i],
                flicker_corner_hz=np.nan_to_num(np.asarray(ts.flicker_corner_hz)[:, i]),
                resolution_k=np.asarray(ts.resolution_k)[:, i], offset_k=np.asarray(ts.offset_k)[:, i],
                gain_error_frac=np.asarray(ts.gain_error_frac)[:, i],
                self_heating_k=np.asarray(ts.self_heating_k)[:, i], adc_bits=helper_sensor_adc_width(ts, i, adc_bits),
                code_zero_k=helper_sensor_zero_temperature(ts, i, code_zero_k)))
        # build timing and transfer columns from the selected sensor definitions.
        return cls.build(B, dt, sensors)

    from_plant_params = assembly_temperature_hardware_from_plant


# temp_sensors[i].adc_bits from TempSensorParams (0 or absent -> default).
def helper_sensor_adc_width(
    ts: TempSensorParams,  # ts = sensors (mixed units) - realized configuration for temperature sensors - type TempSensorParams
    i: int,  # i = s (1) - temperature sensor index - type int scalar
    default: int,  # default = b_default (bits) - fallback converter width - type int scalar
) -> (
    int  # return = b (bits) - effective sensor ADC width - type int scalar
):
    a = getattr(ts, "adc_bits", None)
    # an older parameter record can omit the sensor's ADC resolution.
    v = int(np.asarray(a)[i]) if a is not None and np.asarray(a).size > i else 0
    # a positive bit count overrides the caller's fallback resolution.
    return v if v > 0 else int(default)

_ts_bits = helper_sensor_adc_width


# temp_sensors[i].code_zero_c (as K) from TempSensorParams (nan or absent -> default).
def helper_sensor_zero_temperature(
    ts: TempSensorParams,  # ts = sensors (mixed units) - realized configuration for temperature sensors - type TempSensorParams
    i: int,  # i = s (1) - temperature sensor index - type int scalar
    default: float,  # default = T_default (K) - fallback temperature mapped to code zero - type float scalar
) -> (
    float  # return = T_zero (K) - temperature represented by code zero - type float scalar
):
    a = getattr(ts, "code_zero_k", None)
    # an older parameter record can omit the temperature mapped to code zero.
    v = float(np.asarray(a)[i]) if a is not None and np.asarray(a).size > i else math.nan
    # a finite configured temperature takes precedence over the fallback.
    return v if math.isfinite(v) else float(default)

_ts_zero = helper_sensor_zero_temperature


# State of the temperature sensors (channels `temp.<name>`, held, with new-sample flags).
class TempSensorBank:

    # allocate per-sensor averaging, noise and delayed-conversion state.
    # axes - B = simulated worlds.
    def assembly_temperature_sensor_bank(
        self: TempSensorBank,  # self = bank (mixed units) - temperature sampling and release history - type TempSensorBank
        hw: TempSensorsHw,  # hw = hardware (mixed units) - sensor calibration, channel layout and timings - type TempSensorsHw
        noise_seeds: ArrayLike,  # noise_seeds = s (1) - per-world seed for the requested random process - type array-like, broadcast to (B,)
        pop_period_ticks: int = 1,  # pop_period_ticks = d_pop (ticks) - interval between controller reads - type int scalar
    ) -> (
        None  # return = None - initialize the installed hardware and its sampling state - type None
    ):
        self.hw = hw
        B, S = hw.B, hw.S
        cap = max([fifo_capacity(int(hw.latency_ticks[:, i].max()), int(hw.period_ticks[i]),
                                 max(int(pop_period_ticks), 1)) for i in range(S)] or [1])
        J = hw.fl_coef.shape[2]
        self.fv = np.zeros((B, S, cap), np.int64)
        self.fr = np.zeros((B, S, cap), np.int64)
        # each queue tracks its read position and pending count.
        self.fm = np.zeros((B, S, 2), np.int64)
        self.st = np.zeros((B, S, 2))
        self.fx = np.zeros((B, S, J))
        self.fc = np.zeros((B, S, J))
        self.primed = np.zeros((B, S), np.int64)
        self.latest = np.zeros((B, S), np.int64)
        # hold a freshness flag for each temperature code between controller reads.
        self.new = np.zeros((B, S), np.bool_)
        self.out_sampled = np.zeros((B, S), np.int8)
        self.reset(noise_seeds)

    __init__ = assembly_temperature_sensor_bank

    # Clear the state and FIFOs - optionally re-key the noise (device offsets and gains are kept).
    # axes - B = simulated worlds.
    def assembly_reset_temperature_sensor_state(
        self: TempSensorBank,  # self = bank (mixed units) - temperature sampling and release history - type TempSensorBank
        noise_seeds: ArrayLike | None = None,  # noise_seeds = s (1) - per-world seed for the requested random process - type array-like, broadcast to (B,) or None
    ) -> (
        None  # return = None - clear sampled history and optionally replace noise streams - type None
    ):
        # change noise trajectories only when replacement seeds are requested.
        if noise_seeds is not None:
            self.key = assembly_sensor_stream_keys(noise_seeds, self.hw.B, "adc_temp")
        self.st[:] = 0.0
        self.fx[:] = 0.0
        self.fc[:] = 0.0
        self.primed[:] = 0
        self.fm[:] = 0
        # discard old released codes and flags when restarting the sensor trajectory.
        self.latest[:] = 0
        self.new[:] = False
        self.out_sampled[:] = 0

    reset = assembly_reset_temperature_sensor_state

    # Integrate interval [k, k+1) - t_site_k (B, S) in K.
    # returns out_sampled (B, S) int8.
    # axes - B = simulated worlds, S = temperature sensors.
    def physics_sample_temperature_tick(
        self: TempSensorBank,  # self = bank (mixed units) - temperature sampling and release history - type TempSensorBank
        k: int,  # k = k (ticks) - start of the plant interval or noise update edge - type int scalar
        t_site_k: ArrayLike,  # t_site_k = T_site (K) - physical temperature at each installed sensor site - type array-like, broadcast to (B,S)
    ) -> (
        NDArray[np.int8]  # return = sampled (1) - conversion status by channel for this tick - type int8 ndarray, shape (B,S)
    ):
        hw = self.hw
        # t is the matrix of site temperatures in kelvin, with one row per world.
        t = np.ascontiguousarray(np.broadcast_to(np.asarray(t_site_k, dtype=np.float64), (hw.B, hw.S)))
        physics_temperature_sensor_tick(np.int64(k), t, hw.tp, hw.period_ticks, hw.latency_ticks, hw.code_max, hw.fl_coef, self.key,
                  self.st, self.fx, self.fc, self.primed, self.fv, self.fr, self.fm, self.out_sampled)
        return self.out_sampled

    tick = physics_sample_temperature_tick

    # ({'temp.<name>': (B, 1) codes}, {'temp.<name>': (B, 1) new flags}) at tick `now`.
    def io_release_temperature_channels(
        self: TempSensorBank,  # self = bank (mixed units) - temperature sampling and release history - type TempSensorBank
        now: int,  # now = k_now (ticks) - controller edge at which samples become visible - type int scalar
    ) -> tuple[
        dict,  # return[0] = channels (channel units) - released values keyed by controller channel name - type dict
        dict,  # return[1] = new (1) - per-channel freshness flags - type dict
    ]:
        io_release_temperature_samples(np.int64(now), self.fv, self.fr, self.fm, self.latest, self.new)
        sensors, new = {}, {}
        # export one named controller channel for each physical temperature sensor.
        for i, name in enumerate(self.hw.names):
            bits = int(self.hw.code_max[i]).bit_length()
            # preserve the singleton channel axis and choose signed storage wide enough for its ADC.
            sensors[f"temp.{name}"] = self.latest[:, i:i + 1].astype(helper_adc_storage_type(bits))
            new[f"temp.{name}"] = self.new[:, i:i + 1].copy()
        return (
            sensors,
            new,
        )

    release = io_release_temperature_channels


# heater readback
# Heater V/I readback converter (ring.heater.readback), realized.
@dataclass
class ReadbackHw:

    B: int
    N: int
    dt_s: float                 # plant tick, s
    adc_bits: int               # readback ADC resolution, bits (1..31)
    code_max: int               # 2^adc_bits - 1
    period_ticks: int           # sample period, ticks
    latency_ticks: np.ndarray   # (B,) int64 conversion latency, ticks
    lsb_v: np.ndarray           # (B,) V per code
    lsb_i: np.ndarray           # (B,) A per code
    noise_codes: np.ndarray     # (B,) rms codes
    average: int                # 0 - track-and-hold of the last tick, 1 - boxcar mean over the period

    # build the heater voltage and current readback of B worlds and N rings (plant tick dt_s, s).
    # the defaults are the assumed fallbacks of mrm.core.channels.ChannelHardware (12 bits, 2.0 V, 32 mA, 10 kHz, 100 us).
    # noise_rms_codes has no schema key (assumed 0).
    # average=False - track-and-hold of the last tick.
    # adc_bits must be 1..31 - the V and I codes share one int64 FIFO word (v | i << 32).
    # axes - B = simulated worlds.
    @classmethod
    def assembly_readback_hardware(
        cls: type[ReadbackHw],  # cls = record (1) - sensor hardware record type - type type[ReadbackHw]
        B: int,  # B = B (1) - number of independent simulated devices - type int scalar
        N: int,  # N = N (1) - rings per device - type int scalar
        dt_s: float,  # dt_s = dt (s) - plant tick duration - type float scalar
        *,
        adc_bits: int = 12,  # adc_bits = b (bits) - converter code width - type int scalar
        v_full_scale_v: ArrayLike = 2.0,  # v_full_scale_v = V_FS (V) - maximum measurable heater voltage - type array-like, broadcast to (B,)
        i_full_scale_a: ArrayLike = 0.032,  # i_full_scale_a = I_FS (A) - maximum measurable heater current - type array-like, broadcast to (B,)
        rate_hz: float = 10e3,  # rate_hz = f_s (Hz) - conversion sample rate - type float scalar
        latency_s: ArrayLike = 1e-4,  # latency_s = d (s) - delay from sampling to digital release - type array-like, broadcast to (B,)
        noise_rms_codes: ArrayLike = 0.0,  # noise_rms_codes = sigma_c (codes) - RMS readback noise per conversion - type array-like, broadcast to (B,)
        average: bool = False,  # average = mean_enabled (1) - average electrical values across the sample interval - type bool scalar
    ) -> (
        ReadbackHw  # return = hardware (mixed units) - configured sensor transfer, timing and noise model - type ReadbackHw
    ):
        dt = float(dt_s)
        bits = int(adc_bits)
        # two unsigned readbacks share one packed word and each readback supports up to 31 bits.
        if not 1 <= bits <= 31:
            raise ValueError(f"ring.heater.readback.adc_bits = {bits}: the readback model supports 1..31 bits")
        # divide the full-scale voltage and current by the number of code intervals.
        code_max = (1 << bits) - 1
        per = rate_to_period_ticks(rate_hz, dt, "ring.heater.readback.rate_hz")
        lat = packing_world_parameter_array(latency_s, B, "latency_s")
        # keep each world's transport delay as an integer count of plant ticks.
        lat_t = np.array([seconds_to_ticks(float(x), dt, "ring.heater.readback.latency_s") for x in lat], np.int64)
        return cls(B=int(B), N=int(N), dt_s=dt, adc_bits=bits, code_max=code_max, period_ticks=per,
                   latency_ticks=lat_t, lsb_v=packing_world_parameter_array(v_full_scale_v, B, "v_full_scale_v") / code_max,
                   lsb_i=packing_world_parameter_array(i_full_scale_a, B, "i_full_scale_a") / code_max,
                   noise_codes=packing_world_parameter_array(noise_rms_codes, B, "noise_rms_codes"), average=int(bool(average)))

    build = assembly_readback_hardware

    # use pp.timing.readback_period_ticks and readback_latency_ticks after latency scaling.
    # full scales come from ring.heater.readback.v_full_scale_v and i_full_scale_a.
    # missing keys use ChannelHardware assumptions of 2.0 V, 32 mA, and 10 kHz.
    # adc_bits, noise_rms_codes and average default to HeaterParams.readback_adc_bits / readback_noise_rms_codes / readback_average (ring.heater.readback.adc_bits, noise_rms_codes, average - 12 bits assumed when absent) - keyword arguments override them.
    # raises if ring.heater.readback.present is False.
    # axes - B = simulated worlds.
    @classmethod
    def assembly_readback_from_plant(
        cls: type[ReadbackHw],  # cls = record (1) - sensor hardware record type - type type[ReadbackHw]
        pp: PlantParams,  # pp = device (mixed units) - realized plant hardware and timing - type PlantParams
        *,
        adc_bits: int | None = None,  # adc_bits = b (bits) - converter code width - type int scalar or None
        noise_rms_codes: ArrayLike | None = None,  # noise_rms_codes = sigma_c (codes) - RMS readback noise per conversion - type array-like, broadcast to (B,) or None
        average: bool | None = None,  # average = mean_enabled (1) - average electrical values across the sample interval - type bool scalar or None
    ) -> (
        ReadbackHw  # return = hardware (mixed units) - configured sensor transfer, timing and noise model - type ReadbackHw
    ):
        # an absent readback circuit cannot produce heater voltage or current samples.
        if not bool(getattr(pp.heater, "readback_present", False)):
            raise ValueError("ring.heater.readback.present is False: no heater readback channel")
        dt = float(pp.timing.dt_s)
        vals = getattr(pp, "values", {}) or {}


        per = int(pp.timing.readback_period_ticks)
        rate = 1.0 / (per * dt) if per > 0 else 10e3      # assumed fallback, mrm.core.channels.ChannelHardware
        h = pp.heater
        # use the hardware bit width or the configured default if the caller supplied neither.
        if adc_bits is None:
            adc_bits = int(getattr(h, "readback_adc_bits", 0) or 0) or int(helper_scalar_readback_setting(vals, "ring.heater.readback.adc_bits", 12))
            # 12 - assumed, ChannelHardware
        # use the hardware noise specification when the caller leaves it unspecified.
        if noise_rms_codes is None:
            nz = getattr(h, "readback_noise_rms_codes", None)
            # an omitted noise setting gives deterministic voltage and current conversion.
            noise_rms_codes = 0.0 if nz is None else np.asarray(nz, dtype=float).reshape(-1)
        # choose hardware averaging policy when the caller did not override it.
        if average is None:
            average = bool(getattr(h, "readback_average", False))
        # fallbacks 2.0 V and 32 mA - assumed, mrm.core.channels.ChannelHardware (above the 1.5-1.6 V, ~29 mA drive)
        return cls.build(int(pp.batch), int(pp.n_rings), dt, adc_bits=int(adc_bits),
                         v_full_scale_v=helper_per_world_readback_setting(vals, "ring.heater.readback.v_full_scale_v", 2.0),
                         i_full_scale_a=helper_per_world_readback_setting(vals, "ring.heater.readback.i_full_scale_a", 0.032), rate_hz=rate,
                         latency_s=np.asarray(pp.timing.readback_latency_ticks).reshape(-1) * dt,
                         noise_rms_codes=noise_rms_codes, average=average)

    from_plant_params = assembly_readback_from_plant


# State of the heater readback channels `heater.readback_v` / `heater.readback_i` (held, with new flags).
class ReadbackBank:

    # allocate separate sampled and held voltage and current channels for each actuator.
    # axes - B = simulated worlds.
    def assembly_readback_bank(
        self: ReadbackBank,  # self = bank (mixed units) - heater readback conversion state - type ReadbackBank
        hw: ReadbackHw,  # hw = hardware (mixed units) - sensor calibration, channel layout and timings - type ReadbackHw
        noise_seeds: ArrayLike,  # noise_seeds = s (1) - per-world seed for the requested random process - type array-like, broadcast to (B,)
        pop_period_ticks: int = 1,  # pop_period_ticks = d_pop (ticks) - interval between controller reads - type int scalar
    ) -> (
        None  # return = None - initialize the installed hardware and its sampling state - type None
    ):
        self.hw = hw
        B, N = hw.B, hw.N
        cap = fifo_capacity(int(hw.latency_ticks.max()), hw.period_ticks, max(int(pop_period_ticks), 1))
        self.fv = np.zeros((B, N, cap), np.int64)
        self.fr = np.zeros((B, N, cap), np.int64)
        self.fm = np.zeros((B, N, 2), np.int64)
        # keep voltage sum, current sum and count for each averaging window.
        self.st = np.zeros((B, N, 3))
        self.latest_v = np.zeros((B, N), np.int64)
        self.latest_i = np.zeros((B, N), np.int64)
        self.new = np.zeros((B, N), np.bool_)
        self.out_sampled = np.zeros((B, N), np.int8)
        self.reset(noise_seeds)

    __init__ = assembly_readback_bank

    # clear readback accumulators and queued samples, and optionally reset the noise keys.
    # axes - B = simulated worlds.
    def assembly_reset_readback_state(
        self: ReadbackBank,  # self = bank (mixed units) - heater readback conversion state - type ReadbackBank
        noise_seeds: ArrayLike | None = None,  # noise_seeds = s (1) - per-world seed for the requested random process - type array-like, broadcast to (B,) or None
    ) -> (
        None  # return = None - clear sampled history and optionally replace noise streams - type None
    ):
        # reseed the measurement stream only when a new trajectory seed was supplied.
        if noise_seeds is not None:
            self.key = assembly_sensor_stream_keys(noise_seeds, self.hw.B, "adc_readback")
        self.st[:] = 0.0
        self.fm[:] = 0
        self.latest_v[:] = 0
        self.latest_i[:] = 0
        self.new[:] = False
        # clear pending conversion status and held readback state when restarting.
        self.out_sampled[:] = 0

    reset = assembly_reset_readback_state

    # Interval [k, k+1) with heater voltage v_v and current i_a (B, N) (HeaterTickOut.v_v / i_a).
    # axes - B = simulated worlds, N = rings or lanes.
    def physics_sample_heater_readback_tick(
        self: ReadbackBank,  # self = bank (mixed units) - heater readback conversion state - type ReadbackBank
        k: int,  # k = k (ticks) - start of the plant interval or noise update edge - type int scalar
        v_v: ArrayLike,  # v_v = V_H (V) - measured heater voltage - type array-like, broadcast to (B,N)
        i_a: ArrayLike,  # i_a = I_H (A) - measured heater current - type array-like, broadcast to (B,N)
    ) -> (
        NDArray[np.int8]  # return = sampled (1) - conversion status by channel for this tick - type int8 ndarray, shape (B,N)
    ):
        hw = self.hw
        # v is the voltage in volts at each ring's heater.
        v = packing_ring_parameter_array(v_v, hw.B, hw.N, "v_v")
        # i is the current in amperes at each ring's heater.
        i = packing_ring_parameter_array(i_a, hw.B, hw.N, "i_a")
        physics_heater_readback_tick(np.int64(k), v, i, hw.lsb_v, hw.lsb_i, hw.noise_codes, hw.period_ticks, hw.latency_ticks,
                      hw.code_max, hw.average, self.key, self.st, self.fv, self.fr, self.fm, self.out_sampled)
        return self.out_sampled

    tick = physics_sample_heater_readback_tick

    # return held heater V/I codes and delivery flags at tick now.
    # returned arrays are copies.
    # each new flag marks delivery since the previous release.
    def io_release_readback_channels(
        self: ReadbackBank,  # self = bank (mixed units) - heater readback conversion state - type ReadbackBank
        now: int,  # now = k_now (ticks) - controller edge at which samples become visible - type int scalar
    ) -> tuple[
        dict,  # return[0] = channels (channel units) - released values keyed by controller channel name - type dict
        dict,  # return[1] = new (1) - per-channel freshness flags - type dict
    ]:
        io_release_heater_readbacks(np.int64(now), self.fv, self.fr, self.fm, self.latest_v, self.latest_i, self.new)
        dt = helper_adc_storage_type(self.hw.adc_bits)
        return ({"heater.readback_v": self.latest_v.astype(dt), "heater.readback_i": self.latest_i.astype(dt)},
                {"heater.readback_v": self.new.copy(), "heater.readback_i": self.new.copy()})

    release = io_release_readback_channels


# composite
# every sensor of the plant for the Python slow path - monitor (+ optional reference tap), temperature sensors and heater readback, with one `tick` per plant interval and one `release` per controller edge.
# release(now) returns sensor and new-sample dictionaries.
# channels include tx.monitor.*, monitor_valid, adc_overrange, and temp.<name>.
# heater.readback_v and heater.readback_i supply actuator readback.
# a reference tap also adds tx.monitor_ref.*, monitor_ref_valid, and adc_ref_overrange.
# reference-tap channels do not yet have ChannelSpec entries.
class SensingBank:

    # connect the monitor with the optional sensor, reference and readback banks.
    def assembly_sensor_banks(
        self: SensingBank,  # self = bank (mixed units) - installed sensor banks and their clocks - type SensingBank
        monitor: MonitorBank,  # monitor = monitor (mixed units) - ring photodiode monitor bank - type MonitorBank
        temps: TempSensorBank | None = None,  # temps = temps (mixed units) - optional device temperature sensor bank - type TempSensorBank or None
        readback: ReadbackBank | None = None,  # readback = readback (mixed units) - optional heater voltage and current converters - type ReadbackBank or None
        ref_tap: MonitorBank | None = None,  # ref_tap = tap (mixed units) - optional reference optical monitor - type MonitorBank or None
    ) -> (
        None  # return = None - initialize the installed hardware and its sampling state - type None
    ):
        self.monitor, self.temps, self.readback, self.ref_tap = monitor, temps, readback, ref_tap

    __init__ = assembly_sensor_banks

    # restart every installed measurement chain at the same simulation origin.
    # axes - B = simulated worlds.
    def assembly_reset_sensor_banks(
        self: SensingBank,  # self = bank (mixed units) - installed sensor banks and their clocks - type SensingBank
        noise_seeds: ArrayLike | None = None,  # noise_seeds = s (1) - per-world seed for the requested random process - type array-like, broadcast to (B,) or None
    ) -> (
        None  # return = None - clear sampled history and optionally replace noise streams - type None
    ):
        # all installed banks need their own accumulated samples and noise history reset.
        for bank in (self.monitor, self.temps, self.readback, self.ref_tap):
            # an omitted optional bank has no state to reset.
            if bank is not None:
                bank.reset(noise_seeds)

    reset = assembly_reset_sensor_banks

    # one plant interval [k, k+1) of every bank (arguments as in `MonitorBank.tick` - t_base_k is the package base temperature the ADC reference sees under adc_ref_site package_base).
    # axes - B = simulated worlds, N = rings or lanes, S = temperature sensors.
    def physics_sample_all_sensors(
        self: SensingBank,  # self = bank (mixed units) - installed sensor banks and their clocks - type SensingBank
        k: int,  # k = k (ticks) - start of the plant interval or noise update edge - type int scalar
        *,
        p_pd_w: ArrayLike,  # p_pd_w = P_PD (W) - optical power reaching the monitor diode - type array-like, broadcast to (B,N)
        p_bg_w: ArrayLike = 0.0,  # p_bg_w = P_bg (W) - background optical power before stray-light coupling - type array-like, broadcast to (B,N)
        t_pd_k: ArrayLike | None = None,  # t_pd_k = T_PD (K) - photodiode temperature used for dark current - type array-like, broadcast to (B,N) or None
        t_adc_k: ArrayLike | None = None,  # t_adc_k = T_ADC (K) - converter reference temperature used for gain drift - type array-like, broadcast to (B,N) or None
        pga_select: ArrayLike | None = None,  # pga_select = i_g (1) - programmable amplifier gain index - type array-like, broadcast to (B,N) or None
        fault: ArrayLike | None = None,  # fault = fault (1) - hardware fault bit mask - type array-like, broadcast to (B,N) or None
        t_site_k: ArrayLike | None = None,  # t_site_k = T_site (K) - physical temperature at each installed sensor site - type array-like, broadcast to (B,S) or None
        heater_v: ArrayLike | None = None,  # heater_v = V_H (V) - measured heater voltage - type array-like, broadcast to (B,N) or None
        heater_i: ArrayLike | None = None,  # heater_i = I_H (A) - measured heater current - type array-like, broadcast to (B,N) or None
        p_ref_w: ArrayLike | None = None,  # p_ref_w = P_ref (W) - optical power at the reference monitor tap - type array-like, broadcast to (B,N) or None
        t_base_k: ArrayLike | None = None,  # t_base_k = T_base (K) - shared package reference temperature - type array-like, broadcast to (B,) or None
    ) -> (
        None  # return = None - advance each installed sensor bank through this plant interval - type None
    ):
        self.monitor.tick(k, p_pd_w, p_bg_w, t_pd_k, t_adc_k, pga_select, fault, t_base_k=t_base_k)
        # a reference tap measures a separate optical input using its own converter stream.
        if self.ref_tap is not None:
            # a disconnected reference optical input supplies zero signal power.
            self.ref_tap.tick(k, 0.0 if p_ref_w is None else p_ref_w, 0.0, t_pd_k, t_adc_k, pga_select, None,
                              t_base_k=t_base_k)
        # temperature sensors consume modeled site temperatures only when at least one sensor exists.
        if self.temps is not None and self.temps.hw.S > 0:
            # an enabled temperature bank requires values at its physical observer sites.
            if t_site_k is None:
                raise ValueError("temperature sensors need t_site_k (B, S)")
            self.temps.tick(k, t_site_k)
        # an enabled readback circuit samples actual heater voltage and current.
        if self.readback is not None:
            # both physical quantities are needed to form the paired readback code.
            if heater_v is None or heater_i is None:
                raise ValueError("heater readback needs heater_v and heater_i (B, N)")
            self.readback.tick(k, heater_v, heater_i)

    tick = physics_sample_all_sensors

    # combine every bank's ready sensor arrays and new-sample flags at tick now.
    def io_release_all_channels(
        self: SensingBank,  # self = bank (mixed units) - installed sensor banks and their clocks - type SensingBank
        now: int,  # now = k_now (ticks) - controller edge at which samples become visible - type int scalar
    ) -> tuple[
        dict,  # return[0] = channels (channel units) - released values keyed by controller channel name - type dict
        dict,  # return[1] = new (1) - per-channel freshness flags - type dict
    ]:
        sensors, new = self.monitor.channels(self.monitor.release(now))
        # merge ready temperature and electrical readbacks with the optical monitor samples.
        for bank in (self.temps, self.readback):
            # only installed sensor banks contribute controller channels.
            if bank is not None:
                bank_sensors, bank_new_flags = bank.release(now)
                sensors.update(bank_sensors)
                new.update(bank_new_flags)
        # reference-tap codes carry their own validity and overrange channels.
        if self.ref_tap is not None:
            bank_sensors, bank_new_flags = self.ref_tap.channels(self.ref_tap.release(now))
            sensors.update(bank_sensors)
            new.update(bank_new_flags)
        return (
            sensors,
            new,
        )

    release = io_release_all_channels

__all__ += [
    "physics_photodiode_dark_current",
    "physics_quantize_adc_input",
    "physics_update_flicker_poles",
    "physics_monitor_tick_row",
    "physics_monitor_bank_tick",
    "physics_parallel_monitor_bank_tick",
    "io_release_monitor_row",
    "io_release_monitor_samples",
    "physics_monitor_level_statistics_row",
    "physics_temperature_sensor_tick_row",
    "physics_temperature_sensor_tick",
    "io_release_temperature_row",
    "io_release_temperature_samples",
    "physics_heater_readback_tick_row",
    "physics_heater_readback_tick",
    "io_release_heater_readback_row",
    "io_release_heater_readbacks",
    "physics_dac_glitch_row",
    "physics_dac_glitch_codes",
    "packing_ring_fault_flags",
    "packing_device_fault_flags",
    "physics_flicker_pole_spectrum",
    "physics_flicker_spectral_density",
    "physics_integrating_flicker_coefficients",
    "physics_rc_flicker_coefficients",
    "physics_front_end_flicker_coefficients",
    "assembly_sensor_stream_keys",
    "helper_adc_storage_type",
    "physics_integrator_full_scale_current",
    "physics_device_converter_bow",
]
