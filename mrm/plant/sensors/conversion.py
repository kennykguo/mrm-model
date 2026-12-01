# Convert detector current into ADC codes, including dark current and converter error.
from __future__ import annotations

from mrm.units import K_B
from numpy.typing import NDArray
import math
from numba import njit
import numpy as np
from mrm.core import rng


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
    return c - 0.5 + dnl * (rng.helper_uniform_draw(key, ring, c, slot) - 0.5)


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
