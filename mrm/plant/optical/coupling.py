# Convert ring loss, coupler power and backscatter into field and decay parameters.
from __future__ import annotations

import math

import numpy as np
from numba import njit
from numpy.typing import ArrayLike

from mrm.plant.optical.layout import (
    TWO_PI,
    ComplexValue,
    NumericValue,
    RealValue,
)
from mrm.units import C0

# mapping between exact ring and TCMT rates + helper functions - - - -


## tcmt - total coupled mode theory
# map round-trip losses to temporal coupled-mode theory energy decay rates.
# kappa_i = -2*ln(a)/T_rt.
# kappa_e = -ln(1-K_th^2)/T_rt.
# kappa_d = -ln(1-K_dr^2)/T_rt.
# x
@njit(cache=True)
def physics_energy_decay_rates_from_ring(
    k2_th: float,  # k2_th = K_th^2 (1) - through-coupler power fraction - type float scalar
    k2_dr: float,  # k2_dr = K_dr^2 (1) - drop-coupler power fraction - type float scalar
    a_rt: float,  # a_rt = a (1) - field amplitude retained per round trip - type float scalar
    t_rt_s: float,  # t_rt_s = T_rt (s) - round-trip group delay - type float scalar
) -> tuple[
    float,  # intrinsic_decay_rate = kappa_i (1/s) - intrinsic energy loss - type float scalar
    float,  # through_coupling_decay_rate = kappa_e (1/s) - energy leakage to the bus - type float scalar
    float,  # drop_coupling_decay_rate = kappa_d (1/s) - energy leakage to the drop guide - type float scalar
]:
    ### given a loss a, how do i model this as an exponential decay? calculate the correct constants?
    # stored energy scales as field magnitude squared, so intrinsic field loss contributes twice its logarithm.
    intrinsic_decay_rate = -2.0 * math.log(a_rt) / t_rt_s
    # through-port coupling leaves a power fraction 1 - k2_th per lap. its negative log per second is the decay rate.
    through_coupling_decay_rate = -math.log1p(-k2_th) / t_rt_s
    # use the drop coupler's retained power fraction to obtain its separate decay rate.
    drop_coupling_decay_rate = -math.log1p(-k2_dr) / t_rt_s
    return (
        intrinsic_decay_rate,
        through_coupling_decay_rate,
        drop_coupling_decay_rate,
    )

### light in a ring depends on how much energy is staying, how much energy is not going through, and how much energy is not dropping

### convert coupling between cc and ccw into rate - rad/s
# convert round-trip backscatter to the complex mode-coupling rate.
# intuition - divide by time to get units per time instead of per trip
# x
@njit(cache=True)
def physics_coupled_mode_backscatter_rate(
    rb: NumericValue,  # rb = r_b (1) - complex round-trip coupling - type numeric scalar or NumPy array, broadcast sample shape
    t_rt_s: RealValue,  # t_rt_s = T_rt (s) - round-trip group delay - type real scalar or real NumPy array, broadcast sample shape
) -> (
    NumericValue  # return = g (rad/s), with g = r_b/T_rt - complex mode-coupling rate - type numeric scalar or NumPy array, broadcast sample shape
):
    # divide coupling per round trip by the transit time to obtain coupling per second.
    return rb / t_rt_s

# array version of energy decay from ring, for mult rings at once
# convert exact ring parameters to broadcast arrays of TCMT rates.
# align array axes for NumPy broadcasting.
# for order n, Delta = (phi + psi - 2*pi*n)/T_rt (rad/s).
# x
def physics_exact_ring_to_coupled_mode_parameters(
    k2_th: ArrayLike,  # k2_th = K_th^2 (1) - through-coupler power fraction - type scalar, sequence, or NumPy array, broadcast sample shape
    k2_dr: ArrayLike,  # k2_dr = K_dr^2 (1) - drop-coupler power fraction - type scalar, sequence, or NumPy array, broadcast sample shape
    a_rt: ArrayLike,  # a_rt = a (1) - retained round-trip field amplitude - type scalar, sequence, or NumPy array, broadcast sample shape
    t_rt_s: ArrayLike,  # t_rt_s = T_rt (s) - round-trip group delay - type scalar, sequence, or NumPy array, broadcast sample shape
    rb: ArrayLike | None = None,  # rb = r_b (1) - optional complex round-trip backscatter - type scalar, sequence, NumPy array, or None, broadcast sample shape
) -> (
    tuple[
        RealValue,  # intrinsic_decay_rate = kappa_i (1/s) - intrinsic energy decay rate - type float64 scalar or float64 ndarray, broadcast input shape
        RealValue,  # through_coupling_decay_rate = kappa_e (1/s) - energy leakage rate to the through bus - type float64 scalar or float64 ndarray, broadcast input shape
        RealValue,  # drop_coupling_decay_rate = kappa_d (1/s) - energy leakage rate to the drop bus - type float64 scalar or float64 ndarray, broadcast input shape
    ]
    | tuple[
        RealValue,  # intrinsic_decay_rate = kappa_i (1/s) - intrinsic energy decay rate - type float64 scalar or float64 ndarray, broadcast input shape
        RealValue,  # through_coupling_decay_rate = kappa_e (1/s) - energy leakage rate to the through bus - type float64 scalar or float64 ndarray, broadcast input shape
        RealValue,  # drop_coupling_decay_rate = kappa_d (1/s) - energy leakage rate to the drop bus - type float64 scalar or float64 ndarray, broadcast input shape
        ComplexValue,  # beta_hz = g/(2*pi) (Hz) - returned only when rb is supplied - type complex scalar or complex NumPy array, broadcast sample shape
    ]
):
    # broadcast the parameters so each sample describes one consistent ring.
    k2_th, k2_dr, a_rt, t_rt_s = np.broadcast_arrays(
        *(np.asarray(input_value, dtype=float) for input_value in (k2_th, k2_dr, a_rt, t_rt_s))
    )
    # a round trip multiplies stored energy by a_rt squared. take its logarithm per transit time to get the decay rate.
    intrinsic_decay_rate = -2.0 * np.log(a_rt) / t_rt_s
    # through-port coupling leaves a power fraction 1 - k2_th per lap. its negative log per second is the decay rate.
    through_coupling_decay_rate = -np.log1p(-k2_th) / t_rt_s
    # use the drop coupler's retained power fraction to obtain its separate decay rate.
    drop_coupling_decay_rate = -np.log1p(-k2_dr) / t_rt_s
    # the three losses determine the uncoupled modes. only a supplied backscatter amplitude defines a coupling rate.
    if rb is None:
        return (
            intrinsic_decay_rate,
            through_coupling_decay_rate,
            drop_coupling_decay_rate,
        )
    # divide radians per second by two pi to express the coupling rate in hertz.
    beta_hz = np.asarray(rb, dtype=complex) / (TWO_PI * t_rt_s)
    # include the coupling rate in cycles per second alongside the three energy decay rates.
    return (
        intrinsic_decay_rate,
        through_coupling_decay_rate,
        drop_coupling_decay_rate,
        beta_hz,
    )

# reverse func of above
# recover exact ring parameters from energy decay rates.
# x
def physics_coupled_mode_to_exact_ring_parameters(
    kappa_i: ArrayLike,  # kappa_i = kappa_i (1/s) - intrinsic energy loss - type scalar, sequence, or NumPy array, broadcast sample shape
    kappa_e: ArrayLike,  # kappa_e = kappa_e (1/s) - leakage to the bus - type scalar, sequence, or NumPy array, broadcast sample shape
    kappa_d: ArrayLike,  # kappa_d = kappa_d (1/s) - leakage to the drop guide - type scalar, sequence, or NumPy array, broadcast sample shape
    t_rt_s: ArrayLike,  # t_rt_s = T_rt (s) - round-trip group delay - type scalar, sequence, or NumPy array, broadcast sample shape
) -> tuple[
    RealValue,  # return[0] = K_th^2 (1), with K_th^2 = 1-exp(-kappa_e*T_rt) - through-coupler power fraction - type float64 scalar or float64 ndarray, broadcast input shape
    RealValue,  # return[1] = K_dr^2 (1), with K_dr^2 = 1-exp(-kappa_d*T_rt) - drop-coupler power fraction - type float64 scalar or float64 ndarray, broadcast input shape
    RealValue,  # return[2] = a (1), with a = exp(-kappa_i*T_rt/2) - retained round-trip field amplitude - type float64 scalar or float64 ndarray, broadcast input shape
]:
    kappa_i, kappa_e, kappa_d, t_rt_s = (
        np.asarray(x, dtype=float) for x in (kappa_i, kappa_e, kappa_d, t_rt_s)
    )
    # exponentiate each decay over one transit to recover the retained field and coupled power fractions.
    return (
        -np.expm1(-kappa_e * t_rt_s),
        -np.expm1(-kappa_d * t_rt_s),
        np.exp(-0.5 * kappa_i * t_rt_s),
    )

### (todo) not sure rn how this works yet
# convert a complex backscatter rate to round-trip coupling.
# x
@njit(cache=True)
def physics_backscatter_hz_to_round_trip_coupling(
    beta_hz: NumericValue,  # beta_hz = g/(2*pi) (Hz) - complex coupling rate - type numeric scalar or NumPy array, broadcast sample shape
    fsr_hz: RealValue,  # fsr_hz = FSR (Hz) - free spectral range - type real scalar or real NumPy array, broadcast sample shape
) -> (
    NumericValue  # return = r_b (1), with r_b = 2*pi*beta_hz/FSR - round-trip backscatter coupling - type numeric scalar or NumPy array, broadcast sample shape
):
    # one round trip lasts the inverse free spectral range. convert cycles of coupling to radians.
    return TWO_PI * beta_hz / fsr_hz

### how does change in resonance lead to change in phase?
# find the phase change caused by a resonance shift at a fixed laser wavelength.
# dphi/dlambda_r = 2*pi*c*T_rt/lambda_L^2 is positive.
# the derivative with respect to laser wavelength has the opposite sign.
# x
@njit(cache=True)
def physics_phase_sensitivity_to_resonance_shift(
    t_rt_s: RealValue,  # t_rt_s = T_rt (s) - round-trip group delay - type real scalar or real NumPy array, broadcast sample shape
    lam_m: RealValue,  # lam_m = lambda_L (m) - laser wavelength - type real scalar or real NumPy array
) -> (
    RealValue  # return = dphi/dlambda_r (rad/m) - phase change per resonance-wavelength shift - type real scalar or real NumPy array
):
    # wavelength changes optical angular frequency at a rate of magnitude 2*pi*c/lambda squared.
    return TWO_PI * C0 * t_rt_s / (lam_m * lam_m)

### fraction of 1s is p1, so this returns the avg data value between 0 and 1
# average a quantity over binary data.
# mean(x) = p1*x1 + (1-p1)*x0.
# x
@njit(cache=True)
def physics_average_binary_data_levels(
    p1: RealValue,  # p1 = Pr(bit=1) (1) - fraction of ones - type real scalar or real NumPy array, broadcast sample shape
    x1: NumericValue,  # x1 = x_1 (same units as x0) - value at level one - type numeric scalar or NumPy array, broadcast sample shape
    x0: NumericValue,  # x0 = x_0 (same units as x1) - value at level zero - type numeric scalar or NumPy array, broadcast sample shape
) -> (
    NumericValue  # return = mean(x) (same units as x1 and x0) - binary-data average - type numeric scalar or NumPy array, broadcast sample shape
):
    # weight each binary level by the fraction of symbols that occupy it.
    return p1 * x1 + (1.0 - p1) * x0
