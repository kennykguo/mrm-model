# integrate the coupled clockwise and counterclockwise optical fields on the waveform grid.
from __future__ import annotations

import cmath
import math

import numpy as np
from numba import njit


# kernels
# solve steady clockwise and counter-clockwise mode amplitudes.
# D = (kappa_i+kappa_e+kappa_d)/2 + i*Delta (1/s).
# a_cw = -i*sqrt(kappa_e)*D*s_in/(D^2+|g|^2).
# a_ccw = -sqrt(kappa_e)*conj(g)*s_in/(D^2+|g|^2).
@njit(cache=True)
def solver_steady_ring_fields(
    delta: float,  # delta = Delta = omega_L-omega_r (rad/s) - laser detuning - type float scalar
    kappa_i: float,  # kappa_i = kappa_i (1/s) - intrinsic energy decay - type float scalar
    kappa_e: float,  # kappa_e = kappa_e (1/s) - energy leakage to the bus - type float scalar
    kappa_d: float,  # kappa_d = kappa_d (1/s) - energy leakage to the drop guide - type float scalar
    g: complex,  # g = g (rad/s) - complex CW/CCW coupling rate - type complex scalar
    s_in: complex,  # s_in = s_in (sqrt(W)) - incoming optical field - type complex scalar
) -> tuple[
    complex,  # cw_mode_amplitude = a_cw (sqrt(J)) - clockwise mode amplitude - type complex scalar
    complex,  # ccw_mode_amplitude = a_ccw (sqrt(J)) - counter-clockwise mode amplitude - type complex scalar
]:
    # energy decays twice as fast as the field, and laser detuning rotates the field phase.
    complex_mode_decay_rate_per_s = 0.5 * (kappa_i + kappa_e + kappa_d) + 1j * delta
    backscatter_rate_magnitude_squared = g.real * g.real + g.imag * g.imag
    # eliminating the counterpropagating field adds the squared backscatter magnitude to the determinant.
    coupled_mode_determinant = (
        complex_mode_decay_rate_per_s * complex_mode_decay_rate_per_s + backscatter_rate_magnitude_squared
    )
    # taking the square root converts the bus energy leakage rate to a field coupling coefficient.
    through_mode_drive_coefficient = math.sqrt(kappa_e)
    cw_mode_amplitude = (
        -1j * through_mode_drive_coefficient * complex_mode_decay_rate_per_s * s_in / coupled_mode_determinant
    )
    ccw_mode_amplitude = -through_mode_drive_coefficient * g.conjugate() * s_in / coupled_mode_determinant
    return (
        cw_mode_amplitude,
        ccw_mode_amplitude,
    )


# advance du/dt = lambda(t) u + beta with an exponential step.
# lambda_0, lambda_mid, and lambda_1 are the start, midpoint, and end rates.
# h uses the matching time unit.
# Simpson integration supplies the exponent.
# the forcing correction accounts for changing rates.
# constant rates are exact to rounding.
# the LUT reuses this step with time measured in UI.
@njit(cache=True)
def _physics_mode_step(
    mode_amplitude: complex,  # mode_amplitude = u (mode amplitude units) - field at the start of the step - type complex scalar
    mode_drive: complex,  # mode_drive = beta (mode amplitude units/time unit) - constant drive - type complex scalar
    start_growth_rate: complex,  # start_growth_rate = lambda_0 (1/time unit) - complex field evolution rate at the start - type complex scalar
    midpoint_growth_rate: complex,  # midpoint_growth_rate = lambda_mid (1/time unit) - complex field evolution rate at the midpoint - type complex scalar
    end_growth_rate: complex,  # end_growth_rate = lambda_1 (1/time unit) - complex field evolution rate at the end - type complex scalar
    step_duration: float,  # step_duration = h (time unit) - seconds or normalized unit intervals - type float scalar
) -> complex:  # return = u_next (mode amplitude units) - field at the end of the step - type complex scalar
    # Simpson's rule integrates the complex growth rate over the step to obtain a dimensionless exponent.
    exponent = (
        step_duration * (start_growth_rate + 4.0 * midpoint_growth_rate + end_growth_rate) / 6.0
    )  # Lambda - Simpson's rule for int lambda dt
    # use half of the integrated exponent to propagate the midpoint forcing correction.
    half_step_propagator = cmath.exp(0.5 * exponent)
    # two half propagators give the homogeneous field evolution for the whole step.
    full_step_propagator = half_step_propagator * half_step_propagator
    # the constant rate with the same integrated exponent produces the same final homogeneous field.
    mean_growth_rate = exponent / step_duration
    # integrate the drive exactly at the mean rate, then correct for the endpoint rate difference.
    drive_integral_weight = (
        full_step_propagator - 1.0
    ) / mean_growth_rate + step_duration * step_duration * (
        end_growth_rate - start_growth_rate
    ) * half_step_propagator / 12.0
    # add the propagated initial field to the field accumulated from the constant drive.
    return full_step_propagator * mode_amplitude + mode_drive * drive_integral_weight


# integrate the CW/CCW TCMT over K = out_a1.shape[0] - 1 steps of h (s).
# delta_half, kappa_i_half (2K+1,) — Delta (rad/s) and kappa_i (1/s) at the half-step instants t0 + j h/2 (even j — grid points, odd j — midpoints).
# kappa_e, kappa_d (1/s) and g (rad/s, complex) are constant.
# s_in (sqrt(W), complex) is the constant input amplitude.
# a1_0, a2_0 — the state at t0 (use `solver_steady_ring_fields` for a start in steady state).
# Writes out_a1, out_a2 (K+1,) complex (J^0.5) at the grid points.
@njit(cache=True)
def solver_time_dependent_ring_fields(
    h: float,  # h = h (s) - integration step duration - type float scalar
    s_in: complex,  # s_in = s_in (sqrt(W)) - incident bus field amplitude - type complex scalar
    kappa_e: float,  # kappa_e = kappa_e (1/s) - energy leakage rate into the bus - type float scalar
    kappa_d: float,  # kappa_d = kappa_d (1/s) - energy leakage rate into the drop waveguide - type float scalar
    g: complex,  # g = g (rad/s) - complex backscatter coupling between the traveling fields - type complex scalar
    delta_half: np.ndarray,  # delta_half = delta (rad/s) - laser angular frequency minus ring resonance at each half step - type float array of length 2K+1 for K integration steps
    kappa_i_half: np.ndarray,  # kappa_i_half = kappa_i (1/s) - intrinsic energy decay rate at each half step - type float array of length 2K+1 for K integration steps
    a1_0: complex,  # a1_0 = a_cw (sqrt(J)) - initial clockwise field - type complex scalar
    a2_0: complex,  # a2_0 = a_ccw (sqrt(J)) - initial counterclockwise field - type complex scalar
    out_a1: np.ndarray,  # out_a1 = a_cw (sqrt(J)) - destination for clockwise field at each full step - type complex array of length K+1
    out_a2: np.ndarray,  # out_a2 = a_ccw (sqrt(J)) - destination for counterclockwise field at each full step - type complex array of length K+1
) -> None:  # return = effect (1) - fill both traveling-field arrays on the full-step grid - type None
    # energy leaks into both waveguides, so their decay rates add.
    total_coupling_decay_rate = kappa_e + kappa_d  # coupling part of kappa - constant
    backscatter_rate_magnitude = abs(g)
    # extract the phase of nonzero backscatter so the standing modes decouple.
    if backscatter_rate_magnitude > 0.0:
        backscatter_phase_factor = g / backscatter_rate_magnitude  # e^{i theta}
    else:
        # at zero backscatter the modes are degenerate, so either relative phase is valid.
        backscatter_phase_factor = 1.0 + 0j
    # the bus drives the clockwise field, which projects equally onto both normalized standing modes.
    eigenmode_drive = -1j * math.sqrt(kappa_e) * s_in / math.sqrt(2.0)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    symmetric_mode_amplitude = (
        a1_0 + backscatter_phase_factor * a2_0
    ) * inv_sqrt2  # eigenmodes of the backscatter coupling
    antisymmetric_mode_amplitude = (a1_0 - backscatter_phase_factor * a2_0) * inv_sqrt2
    out_a1[0] = a1_0
    out_a2[0] = a2_0
    # grid points bound intervals, with the initial field already stored at index zero.
    n_steps = out_a1.shape[0] - 1
    # advance each standing mode across one full interval before reconstructing the traveling fields.
    for k in range(n_steps):
        # read the start, midpoint and end rates from three consecutive half-step samples.
        j = 2 * k
        start_growth_rate = -(1j * delta_half[j] + 0.5 * (kappa_i_half[j] + total_coupling_decay_rate))
        midpoint_growth_rate = -(
            1j * delta_half[j + 1] + 0.5 * (kappa_i_half[j + 1] + total_coupling_decay_rate)
        )
        end_growth_rate = -(1j * delta_half[j + 2] + 0.5 * (kappa_i_half[j + 2] + total_coupling_decay_rate))
        # backscatter shifts the two standing-mode frequencies by equal and opposite amounts.
        imaginary_mode_splitting_rate = 1j * backscatter_rate_magnitude
        symmetric_mode_amplitude = _physics_mode_step(
            symmetric_mode_amplitude,
            eigenmode_drive,
            start_growth_rate - imaginary_mode_splitting_rate,
            midpoint_growth_rate - imaginary_mode_splitting_rate,
            end_growth_rate - imaginary_mode_splitting_rate,
            h,
        )
        antisymmetric_mode_amplitude = _physics_mode_step(
            antisymmetric_mode_amplitude,
            eigenmode_drive,
            start_growth_rate + imaginary_mode_splitting_rate,
            midpoint_growth_rate + imaginary_mode_splitting_rate,
            end_growth_rate + imaginary_mode_splitting_rate,
            h,
        )
        # invert the normalized standing-mode transform to recover clockwise and counterclockwise fields.
        out_a1[k + 1] = (symmetric_mode_amplitude + antisymmetric_mode_amplitude) * inv_sqrt2
        out_a2[k + 1] = (
            (symmetric_mode_amplitude - antisymmetric_mode_amplitude)
            * inv_sqrt2
            * backscatter_phase_factor.conjugate()
        )


# delta(V) (rad/s) and kappa_i(V) (1/s) at the junction voltages v (V, reverse positive).
# Linear interpolation of the tables on the increasing grid.
# the end values are held outside it, as mrm.plant.electrical does.
@njit(cache=True)
def helper_interpolate_optical_rates(
    v: np.ndarray,  # v = V (V) - junction voltage at each sampling instant - type float array of length equal to the voltage samples
    grid: np.ndarray,  # grid = V_grid (V) - increasing junction voltage interpolation points - type float array of length equal to the voltage grid
    delta_tab: np.ndarray,  # delta_tab = delta_grid (rad/s) - laser angular frequency minus ring resonance at each grid voltage - type float array of length equal to the voltage grid
    kappa_i_tab: np.ndarray,  # kappa_i_tab = kappa_grid (1/s) - intrinsic energy decay rate at each grid voltage - type float array of length equal to the voltage grid
    out_delta: np.ndarray,  # out_delta = delta (rad/s) - destination for detuning at the sampled voltages - type float array of length equal to the voltage samples
    out_kappa_i: np.ndarray,  # out_kappa_i = kappa_i (1/s) - destination for intrinsic decay at the sampled voltages - type float array of length equal to the voltage samples
) -> None:  # return = effect (1) - fill both optical rate arrays at the supplied voltages - type None
    # each voltage samples both tables at the same instant, holding endpoint values beyond the grid.
    for j in range(v.shape[0]):
        # linear interpolation uses the two bracketing voltages or holds the nearest endpoint.
        out_delta[j] = np.interp(v[j], grid, delta_tab)
        out_kappa_i[j] = np.interp(v[j], grid, kappa_i_tab)


# a run driven by the junction voltage — v_half (2K+1,) is V_j (V) at the half-step instants.
# the tables give Delta and kappa_i at the instantaneous V_j.
# the run starts in the steady state of v_half[0].
# work_delta and work_kappa_i (2K+1,) are work arrays.
# they hold Delta and kappa_i on the half-step grid afterwards.
@njit(cache=True)
def solver_voltage_driven_ring_fields(
    h: float,  # h = h (s) - integration step duration - type float scalar
    s_in: complex,  # s_in = s_in (sqrt(W)) - incident bus field amplitude - type complex scalar
    kappa_e: float,  # kappa_e = kappa_e (1/s) - energy leakage rate into the bus - type float scalar
    kappa_d: float,  # kappa_d = kappa_d (1/s) - energy leakage rate into the drop waveguide - type float scalar
    g: complex,  # g = g (rad/s) - complex backscatter coupling between the traveling fields - type complex scalar
    v_half: np.ndarray,  # v_half = V (V) - junction voltage at each half step - type float array of length 2K+1 for K integration steps
    grid: np.ndarray,  # grid = V_grid (V) - increasing junction voltage interpolation points - type float array of length equal to the voltage grid
    delta_tab: np.ndarray,  # delta_tab = delta_grid (rad/s) - laser angular frequency minus ring resonance at each grid voltage - type float array of length equal to the voltage grid
    kappa_i_tab: np.ndarray,  # kappa_i_tab = kappa_grid (1/s) - intrinsic energy decay rate at each grid voltage - type float array of length equal to the voltage grid
    out_a1: np.ndarray,  # out_a1 = a_cw (sqrt(J)) - destination for clockwise field at each full step - type complex array of length K+1
    out_a2: np.ndarray,  # out_a2 = a_ccw (sqrt(J)) - destination for counterclockwise field at each full step - type complex array of length K+1
    work_delta: np.ndarray,  # work_delta = delta (rad/s) - buffer for detuning at each half step - type float array of length 2K+1 for K integration steps
    work_kappa_i: np.ndarray,  # work_kappa_i = kappa_i (1/s) - buffer for intrinsic energy decay at each half step - type float array of length 2K+1 for K integration steps
) -> None:  # return = effect (1) - fill the full-step fields and half-step rate buffers - type None
    # evaluate both voltage-dependent optical rates before setting the initial steady state.
    helper_interpolate_optical_rates(v_half, grid, delta_tab, kappa_i_tab, work_delta, work_kappa_i)
    initial_cw_mode_amplitude, initial_ccw_mode_amplitude = solver_steady_ring_fields(
        work_delta[0], work_kappa_i[0], kappa_e, kappa_d, g, s_in
    )
    solver_time_dependent_ring_fields(
        h,
        s_in,
        kappa_e,
        kappa_d,
        g,
        work_delta,
        work_kappa_i,
        initial_cw_mode_amplitude,
        initial_ccw_mode_amplitude,
        out_a1,
        out_a2,
    )
