# Interpolate the scatterer between adjacent ring orders and account for material loss along an arc.
from __future__ import annotations

import math

import numpy as np
from numba import njit

from mrm.plant.optical.layout import (
    TWO_PI,
    Complex128Vector,
)


# exact ring - per-line kernels - - - - -
# wrap an absolute resonance order into a repeating table
# assume positive passed in idx
# x
@njit(cache=True)
def _helper_wrap_order_index(
    order_index: int,  # order_index = n (1) - signed absolute resonance order - type int scalar
    order_count: int,  # order_count = M_b (1) - positive number of table entries - type int scalar
) -> (
    int  # return = n mod M_b (1) - index in the repeating order table - type int scalar
):
    # reduce the order modulo the table length to repeat the stored scatterer sequence.
    wrapped_index = order_index % order_count
    # count backward from the end of the repeated order table for negative indices.
    if wrapped_index < 0:
        wrapped_index += order_count
    return wrapped_index

# interpolate each scatterer's complex amplitude reflection coefficient and phase derivative.
# APPROXIMATION: the two scatterers lie at one-quarter and three-quarters of a ring trip.
# n=floor(phi/(2*pi)) selects the lower order, and theta=phi-2*pi*n (rad) locates phase within that order.
# rho_n = -(i/2)*(-1)^n*conj(r_b[n]) maps each table entry to a scatterer reflection coefficient.
# rho(phi) = cos^2(theta/4)*rho_n + sin^2(theta/4)*rho_(n+1).
# wrap indices by the backscatter table length and retain the absolute order's alternating sign.
# both interpolation weights have zero phase slope at each resonance.
# x
@njit(cache=True)
def physics_interpolate_scatterer_reflection_and_phase_derivative(
    round_trip_phase_rad: float,  # round_trip_phase_rad = phi (rad) - absolute round-trip phase including coupler phase - type float scalar
    round_trip_backscatter: Complex128Vector,  # round_trip_backscatter = r_b[n] (1) - complex round-trip backscatter coupling by resonance order - type complex128 ndarray, shape (backscatter_order_count,)
) -> tuple[
    complex,  # scatterer_reflection = rho(phi) (1) - complex field reflection coefficient - type complex scalar
    complex,  # d_scatterer_reflection_dphi = d rho/d phi (1/rad) - reflection coefficient's phase derivative - type complex scalar
]:
    backscatter_order_count = round_trip_backscatter.shape[0]
    lower_order = int(
        np.floor(round_trip_phase_rad / TWO_PI)
    )  # floor calculation to find lowest resonance order
    # theta is the phase remaining after subtracting the lower order's whole turns of two pi.
    phase_within_order_rad = round_trip_phase_rad - TWO_PI * lower_order
    # the real quarter-lap rotation component is cos(theta/4).
    quarter_phase_cos = math.cos(0.25 * phase_within_order_rad)
    # the imaginary quarter-lap rotation component uses sin(theta/4).
    quarter_phase_sin = math.sin(0.25 * phase_within_order_rad)

    # weights w
    # cos squared and sin squared sum to one, so the weights exchange the two neighbouring orders smoothly.
    lower_order_weight = quarter_phase_cos * quarter_phase_cos
    # sin(theta/4) squared weights the upper order and reaches one at the next resonance.
    upper_order_weight = quarter_phase_sin * quarter_phase_sin
    # the two interpolation weights sum to one, so a single weight derivative determines both slopes.
    d_upper_weight_dphi = 0.25 * math.sin(0.5 * phase_within_order_rad)
    # dw_hi/dphi = sin(theta/2)/4, and dw_lo/dphi = -dw_hi/dphi
    lower_order_sign = 1.0 if _helper_wrap_order_index(lower_order, 2) == 0 else -1.0  # (-1) ^n

    # convert r.b.n into p.n
    lower_order_reflection = (
        -0.5j
        * lower_order_sign
        * round_trip_backscatter[_helper_wrap_order_index(lower_order, backscatter_order_count)].conjugate()
    )
    # convert r.b.n+1 into p.n+1
    upper_order_reflection = (
        0.5j
        * lower_order_sign
        * round_trip_backscatter[_helper_wrap_order_index(lower_order + 1, backscatter_order_count)].conjugate()
    )
    # (-1)^(n+1) = -(-1)^n

    # p(theta) = (1-w)(...) + (w)(...)
    scatterer_reflection = (
        lower_order_weight * lower_order_reflection + upper_order_weight * upper_order_reflection
    )
    # approx. slope
    # the chain rule multiplies the reflection change per unit weight by the weight change per radian of phi.
    d_scatterer_reflection_dphi = d_upper_weight_dphi * (upper_order_reflection - lower_order_reflection)
    return (
        scatterer_reflection,
        d_scatterer_reflection_dphi,
    )

# return amplitude.real**2 + amplitude.imag**2 - for a travelling field, this is power.
# (todo) move to general helper function file
# A uses 1 for a coefficient, sqrt(W) for a port field, or sqrt(J) for a TCMT mode.
# x
@njit(cache=True)
def _helper_squared_magnitude(
    amplitude: complex,  # amplitude = A (input amplitude units) - complex field, mode, or normalized coefficient - type complex scalar
) -> (
    float  # return = |A|^2 (squared input units) - squared amplitude magnitude - type float scalar
):
    # the squared magnitude is the sum of the in-phase and quadrature components squared.
    return amplitude.real * amplitude.real + amplitude.imag * amplitude.imag

# differentiate squared magnitude - 2*Re(conj(amplitude)*d_amplitude_dphi).
# (todo) move to helper file
# x
@njit(cache=True)
def _helper_squared_magnitude_derivative(
    amplitude: complex,  # amplitude = A (input amplitude units) - complex field, mode, or normalized coefficient - type complex scalar
    d_amplitude_dphi: complex,  # d_amplitude_dphi = dA/dphi (input amplitude units/rad) - phase derivative of amplitude - type complex scalar
) -> (
    float  # return = d|A|^2/dphi (squared input units/rad) - phase derivative of squared amplitude magnitude - type float scalar
):
    # differentiate both squared components to find the power slope from the complex field slope.
    return 2.0 * (amplitude.real * d_amplitude_dphi.real + amplitude.imag * d_amplitude_dphi.imag)

# integrate stored energy and loss along one quarter of the ring.
# a lossless segment retains finite energy and loses no power.
# x
@njit(cache=True)
def physics_quarter_ring_energy_per_power_and_loss_fraction(
    round_trip_field_loss_exponent: float,  # round_trip_field_loss_exponent = -ln(a) (1) - full-trip field attenuation - type float scalar
    round_trip_delay_s: float,  # round_trip_delay_s = T_rt (s) - full-trip group delay - type float scalar
) -> tuple[
    float,  # return[0] = U_segment/P_entering (J/W) - energy per entering watt - type float scalar
    float,  # return[1] = P_lost/P_entering (1) - lost power fraction - type float scalar
]:
    # the quarter-segment power exponent q is twice the full-trip field exponent times one quarter.
    quarter_power_loss_exponent = 0.5 * round_trip_field_loss_exponent # sqiggle/2 = q
    # one minus the transmitted power fraction gives the power lost over this segment.
    quarter_ring_loss_fraction = -math.expm1(-quarter_power_loss_exponent) # loss fraction
    # a passive ring has nonnegative loss, so only the near-zero limit needs a separate mean.
    if quarter_power_loss_exponent > 1e-300:
        # at fractional distance u the power ratio is exp(-q*u), so its mean from u = 0 to 1 is (1-exp(-q))/q.
        mean_quarter_power_ratio = quarter_ring_loss_fraction / quarter_power_loss_exponent
    else:
        # in the lossless limit power stays constant throughout the segment.
        mean_quarter_power_ratio = 1.0
    # light spends one quarter of the round-trip delay in this segment, so mean power times that delay gives stored energy.
    return (
        0.25 * round_trip_delay_s * mean_quarter_power_ratio,
        quarter_ring_loss_fraction,
    )
