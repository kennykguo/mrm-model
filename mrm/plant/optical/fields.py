# Solve the four port fields and stored energy of one ring for one laser wavelength.
from __future__ import annotations

import cmath
import math

import numpy as np
from numba import njit

from mrm.plant.optical.layout import (
    TWO_PI,
    Complex128Vector,
)
from mrm.plant.optical.scatterer import (
    _helper_squared_magnitude,
    _helper_squared_magnitude_derivative,
    _helper_wrap_order_index,
    physics_interpolate_scatterer_reflection_and_phase_derivative,
    physics_quarter_ring_energy_per_power_and_loss_fraction,
)


# exact steady state of one ring at one line - the plain form of the loop, kept as the reference.
# nothing in the package calls it (the structure is in the physics_evaluate_exact_ring_response comments).
# the derivative solver carries the same loop and its phase derivatives.
# the staged solver evaluates all wavelengths for unit forward input.
# tests/verification/test_optics.py checks that it agrees with `solver_exact_ring_fields_and_phase_derivatives`.
# solve x=M*x+c for the clockwise and counterclockwise fields at z=0+.
# M=C1*H*C2*H maps the fields through one round trip.
# H=Q*S*Q maps the fields through half a ring.
# Q=diag(p,1/p) propagates a quarter trip, with p=exp(-(xi+i*phi)/4).
# P2=p^2 and H=[[P2,-conj(rho)],[-rho,1/P2]]/tau.
# C_j=diag(t_j,1/t_j) maps fields through coupler j.
# c contains the bus-input drive terms.
# one 2x2 solve, then one pass for fields and energies.
# (todo) convert to numpy matmul to reduce code size
# x
# find the circulating fields that reproduce themselves after one round trip, then calculate the outgoing light and stored energy.
@njit(cache=True)
def solver_exact_ring_fields_and_energy(
    round_trip_phase_rad: float,  # round_trip_phase_rad = phi (rad) - round-trip phase including coupler phase - type float scalar
    round_trip_field_loss_exponent: float,  # round_trip_field_loss_exponent = -ln(a_rt) (1) - round-trip field attenuation exponent - type float scalar
    through_self_coupling: float,  # through_self_coupling = t_th (1) - through-coupler field self-coupling - type float scalar
    through_cross_coupling: float,  # through_cross_coupling = K_th (1) - through-coupler field cross-coupling - type float scalar
    drop_self_coupling: float,  # drop_self_coupling = t_dr (1) - drop-coupler field self-coupling - type float scalar
    drop_cross_coupling: float,  # drop_cross_coupling = K_dr (1) - drop-coupler field cross-coupling - type float scalar
    round_trip_delay_s: float,  # round_trip_delay_s = T_rt (s) - round-trip group delay - type float scalar
    round_trip_backscatter: Complex128Vector,  # round_trip_backscatter = r_b[n] (1) - complex round-trip backscatter coupling by order - type complex128 ndarray, shape (backscatter_order_count,)
    input_field: complex,  # input_field = s_in,0 (sqrt(W)) - incoming field at the input port - type complex scalar
    backward_through_field: complex,  # backward_through_field = s_in,1 (sqrt(W)) - incoming field at the through port - type complex scalar
    backward_drop_field: complex,  # backward_drop_field = s_in,2 (sqrt(W)) - incoming field at the drop port - type complex scalar
    add_input_field: complex,  # add_input_field = s_in,3 (sqrt(W)) - incoming field at the add port - type complex scalar
) -> tuple[
    complex,  # reflected_field = s_out,0 (sqrt(W)) - reflected field at the input port - type complex scalar
    complex,  # through_field = s_out,1 (sqrt(W)) - through-port field - type complex scalar
    complex,  # drop_field = s_out,2 (sqrt(W)) - clockwise drop-port field - type complex scalar
    complex,  # add_output_field = s_out,3 (sqrt(W)) - counter-clockwise add-port field - type complex scalar
    float,  # return[4] = U_cw (J) - clockwise stored energy - type float scalar
    float,  # return[5] = U_ccw (J) - counter-clockwise stored energy - type float scalar
    float,  # return[6] = P_loss (W) - total intrinsic-loss power - type float scalar
]:
    # s0/s1 enter the input/through ports and drive CW/CCW fields [sqrt(W)].
    # s2/s3 enter the drop/add ports and drive CCW/CW fields [sqrt(W)].
    # rho is each scatterer's reflection coefficient - tau = sqrt(1 - |rho|^2).
    scatterer_reflection, _ = physics_interpolate_scatterer_reflection_and_phase_derivative(round_trip_phase_rad, round_trip_backscatter)
    scatterer_reflection_conj = scatterer_reflection.conjugate()
    inverse_scatterer_field_transmission = 1.0 / math.sqrt(1.0 - _helper_squared_magnitude(scatterer_reflection))

    # quarter-trip attenuation and phase
    quarter_propagation = cmath.exp(-0.25 * (round_trip_field_loss_exponent + 1j * round_trip_phase_rad))
    # undo propagation when tracing CCW light in the clockwise coordinate
    inverse_quarter_propagation = 1.0 / quarter_propagation
    # half-trip attenuation and phase
    half_propagation = quarter_propagation * quarter_propagation
    # inverse half-trip attenuation and phase
    inverse_half_propagation = inverse_quarter_propagation * inverse_quarter_propagation

    # | step | field pair after that step |
    # |---|---|
    # | start | \(x_0\) |
    # | first half-ring | \(Hx_0\) |
    # | drop coupler | \(C_2Hx_0+e\) |
    # | second half-ring | \(HC_2Hx_0+He\) |
    # | input coupler | \(C_1HC_2Hx_0+C_1He+d\) |

    # | incoming field | enters through | couples into |
    # |---|---|---|
    # | `s0` | input port | clockwise ring wave |
    # | `s1` | through port, travelling backward | counterclockwise ring wave |

    # with only the usual forward laser input, s1 = s2 = s3 = 0, e= 0, d only has upper term != 0

    # inverse coupler transmissions for the CCW transfer equations
    inverse_through_self_coupling = 1.0 / through_self_coupling
    inverse_drop_self_coupling = 1.0 / drop_self_coupling

    # H maps [CW, CCW] across one half-ring - h_ij maps component j to i.
    half_transfer_11 = half_propagation * inverse_scatterer_field_transmission
    half_transfer_12 = -scatterer_reflection_conj * inverse_scatterer_field_transmission
    half_transfer_21 = -scatterer_reflection * inverse_scatterer_field_transmission
    half_transfer_22 = inverse_half_propagation * inverse_scatterer_field_transmission

    # K includes both half-rings and the drop coupler, without external drive.
    internal_transfer_11 = (
        half_transfer_11 * drop_self_coupling * half_transfer_11
        + half_transfer_12 * inverse_drop_self_coupling * half_transfer_21
    )  # K = H C2 H
    internal_transfer_12 = (
        half_transfer_11 * drop_self_coupling * half_transfer_12
        + half_transfer_12 * inverse_drop_self_coupling * half_transfer_22
    )
    internal_transfer_21 = (
        half_transfer_21 * drop_self_coupling * half_transfer_11
        + half_transfer_22 * inverse_drop_self_coupling * half_transfer_21
    )
    internal_transfer_22 = (
        half_transfer_21 * drop_self_coupling * half_transfer_12
        + half_transfer_22 * inverse_drop_self_coupling * half_transfer_22
    )
    # e = [e3, e2] adds external drive at the drop coupler.
    cw_drop_coupler_drive = -1j * drop_cross_coupling * add_input_field  # add port -> CW at L/2+
    ccw_drop_coupler_drive = (
        1j * drop_cross_coupling * backward_drop_field * inverse_drop_self_coupling
    )  # drop-port input -> CCW at L/2+
    # c = C1*H*e + d, with d = [-i*k1*s0, i*k1*s1/t1].
    cw_loop_drive = (
        through_self_coupling
        * (half_transfer_11 * cw_drop_coupler_drive + half_transfer_12 * ccw_drop_coupler_drive)
        - 1j * through_cross_coupling * input_field
    )
    ccw_loop_drive = (
        inverse_through_self_coupling
        * (half_transfer_21 * cw_drop_coupler_drive + half_transfer_22 * ccw_drop_coupler_drive)
        + 1j * through_cross_coupling * backward_through_field * inverse_through_self_coupling
    )
    # A = I - M, with M = C1*K - match the fields when the loop closes.
    loop_matrix_11 = 1.0 - through_self_coupling * internal_transfer_11
    loop_matrix_12 = -through_self_coupling * internal_transfer_12
    loop_matrix_21 = -inverse_through_self_coupling * internal_transfer_21
    loop_matrix_22 = 1.0 - inverse_through_self_coupling * internal_transfer_22
    loop_determinant = loop_matrix_11 * loop_matrix_22 - loop_matrix_12 * loop_matrix_21
    # solve A*[CW, CCW] = [cu, cv] just after the input coupler
    cw_field = (
        loop_matrix_22 * cw_loop_drive - loop_matrix_12 * ccw_loop_drive
    ) / loop_determinant  # CW at 0+
    ccw_field = (
        loop_matrix_11 * ccw_loop_drive - loop_matrix_21 * cw_loop_drive
    ) / loop_determinant  # CCW at 0+

    # trace the solved fields around the ring to read outputs and segment powers
    # CW enters a segment at its left end - CCW enters at its right end
    reflected_field = (
        through_self_coupling * backward_through_field - 1j * through_cross_coupling * ccw_field
    )  # reflection out of the input port
    cw_segment_power_sum = _helper_squared_magnitude(cw_field)  # segment 1 (0 -> L/4)
    cw_field = quarter_propagation * cw_field
    ccw_field = ccw_field * inverse_quarter_propagation
    ccw_segment_power_sum = _helper_squared_magnitude(ccw_field)
    cw_field, ccw_field = (
        (cw_field - scatterer_reflection_conj * ccw_field) * inverse_scatterer_field_transmission,
        (ccw_field - scatterer_reflection * cw_field) * inverse_scatterer_field_transmission,
    )  # scatterer A
    cw_segment_power_sum += _helper_squared_magnitude(cw_field)  # segment 2 (L/4 -> L/2)
    cw_field = quarter_propagation * cw_field
    ccw_field = ccw_field * inverse_quarter_propagation
    ccw_segment_power_sum += _helper_squared_magnitude(ccw_field)
    drop_field = (
        drop_self_coupling * add_input_field - 1j * drop_cross_coupling * cw_field
    )  # CW drop (monitor)
    cw_field = drop_self_coupling * cw_field - 1j * drop_cross_coupling * add_input_field
    ccw_field = (
        ccw_field + 1j * drop_cross_coupling * backward_drop_field
    ) * inverse_drop_self_coupling  # CCW at L/2+
    add_output_field = (
        drop_self_coupling * backward_drop_field - 1j * drop_cross_coupling * ccw_field
    )  # CCW drop out of the add port
    cw_segment_power_sum += _helper_squared_magnitude(cw_field)  # segment 3 (L/2 -> 3L/4)
    cw_field = quarter_propagation * cw_field
    ccw_field = ccw_field * inverse_quarter_propagation
    ccw_segment_power_sum += _helper_squared_magnitude(ccw_field)
    cw_field, ccw_field = (
        (cw_field - scatterer_reflection_conj * ccw_field) * inverse_scatterer_field_transmission,
        (ccw_field - scatterer_reflection * cw_field) * inverse_scatterer_field_transmission,
    )  # scatterer B
    cw_segment_power_sum += _helper_squared_magnitude(cw_field)  # segment 4 (3L/4 -> L)
    cw_field = quarter_propagation * cw_field
    ccw_field = ccw_field * inverse_quarter_propagation
    ccw_segment_power_sum += _helper_squared_magnitude(ccw_field)
    through_field = through_self_coupling * input_field - 1j * through_cross_coupling * cw_field  # through
    # convert segment-entry powers to stored energy and intrinsic lost power
    quarter_ring_energy_per_power, quarter_ring_loss_fraction = physics_quarter_ring_energy_per_power_and_loss_fraction(
        round_trip_field_loss_exponent, round_trip_delay_s
    )
    return (
        reflected_field,
        through_field,
        drop_field,
        add_output_field,
        cw_segment_power_sum * quarter_ring_energy_per_power,
        ccw_segment_power_sum * quarter_ring_energy_per_power,
        (cw_segment_power_sum + ccw_segment_power_sum) * quarter_ring_loss_fraction,
    )

# `solver_exact_ring_fields_and_energy` plus analytic derivatives with respect to the round-trip phase.
# return port fields, directional energies, intrinsic loss, and the loss/through/drop phase derivatives.
# differentiate each field with respect to round-trip phase phi.
# dM=C1*(dH*C2*H+H*C2*dH).
# differentiating (I-M)*x=c gives dx=(I-M)^-1*(dc+dM*x).
# then the field pass carries (field, d field).
# coupling and loss are held fixed (they do not depend on phi).
# complex set of chain rules and derivatives. not worth rlly reading. worth just verifying end to end though
# x
# shift the round-trip phase at fixed incident fields and calculate how the steady optical solution changes per radian.
@njit(cache=True)
def solver_exact_ring_fields_and_phase_derivatives(
    round_trip_phase_rad: float,  # round_trip_phase_rad = phi (rad) - absolute round-trip phase including coupler phase - type float scalar
    round_trip_field_loss_exponent: float,  # round_trip_field_loss_exponent = -ln(a_rt) (1) - round-trip field attenuation exponent - type float scalar
    through_self_coupling: float,  # through_self_coupling = t_th (1) - through-coupler field self-coupling - type float scalar
    through_cross_coupling: float,  # through_cross_coupling = K_th (1) - through-coupler field cross-coupling - type float scalar
    drop_self_coupling: float,  # drop_self_coupling = t_dr (1) - drop-coupler field self-coupling - type float scalar
    drop_cross_coupling: float,  # drop_cross_coupling = K_dr (1) - drop-coupler field cross-coupling - type float scalar
    round_trip_delay_s: float,  # round_trip_delay_s = T_rt (s) - round-trip group delay - type float scalar
    round_trip_backscatter: Complex128Vector,  # round_trip_backscatter = r_b (1) - complex round-trip backscatter coupling by resonance order - type complex128 ndarray, shape (backscatter_order_count,)
    input_field: complex,  # input_field = s_in,0 (sqrt(W)) - incoming field at port 0 - type complex scalar
    backward_through_field: complex,  # backward_through_field = s_in,1 (sqrt(W)) - incoming field at port 1 - type complex scalar
    backward_drop_field: complex,  # backward_drop_field = s_in,2 (sqrt(W)) - incoming field at port 2 - type complex scalar
    add_input_field: complex,  # add_input_field = s_in,3 (sqrt(W)) - incoming field at port 3 - type complex scalar
) -> tuple[
    complex,  # reflected_field = s_out,0 (sqrt(W)) - reflected field at the input port - type complex scalar
    complex,  # through_field = s_out,1 (sqrt(W)) - through-port field - type complex scalar
    complex,  # drop_field = s_out,2 (sqrt(W)) - clockwise drop-port field - type complex scalar
    complex,  # add_output_field = s_out,3 (sqrt(W)) - counter-clockwise add-port field - type complex scalar
    float,  # return[4] = U_cw (J) - clockwise stored energy - type float scalar
    float,  # return[5] = U_ccw (J) - counter-clockwise stored energy - type float scalar
    float,  # return[6] = P_loss (W) - total intrinsic-loss power - type float scalar
    float,  # return[7] = dP_loss/dphi (W/rad) - intrinsic-loss power derivative with respect to phase - type float scalar
    float,  # return[8] = dP_through/dphi (W/rad) - through-port power derivative with respect to phase - type float scalar
    float,  # return[9] = dP_drop/dphi (W/rad) - drop-port power derivative with respect to phase - type float scalar
]:
    scatterer_reflection, d_scatterer_reflection_dphi = physics_interpolate_scatterer_reflection_and_phase_derivative(
        round_trip_phase_rad, round_trip_backscatter
    )
    scatterer_reflection_conj = scatterer_reflection.conjugate()
    d_scatterer_reflection_conj_dphi = d_scatterer_reflection_dphi.conjugate()
    # energy conservation sets transmitted power to one minus reflected power at a scatterer.
    inverse_scatterer_field_transmission = 1.0 / math.sqrt(1.0 - _helper_squared_magnitude(scatterer_reflection))
    d_inverse_scatterer_transmission_dphi = (
        (scatterer_reflection_conj * d_scatterer_reflection_dphi).real
        * inverse_scatterer_field_transmission
        * inverse_scatterer_field_transmission
        * inverse_scatterer_field_transmission
    )  # d(1/tau) = Re(conj(rho) d rho)/tau^3
    quarter_propagation = cmath.exp(-0.25 * (round_trip_field_loss_exponent + 1j * round_trip_phase_rad))
    inverse_quarter_propagation = 1.0 / quarter_propagation
    d_quarter_propagation_dphi = -0.25j * quarter_propagation
    d_inverse_quarter_propagation_dphi = 0.25j * inverse_quarter_propagation
    half_propagation = quarter_propagation * quarter_propagation
    # a backward wave traverses the same half ring in the opposite transfer direction.
    inverse_half_propagation = inverse_quarter_propagation * inverse_quarter_propagation
    inverse_through_self_coupling = 1.0 / through_self_coupling
    inverse_drop_self_coupling = 1.0 / drop_self_coupling
    half_transfer_11 = half_propagation * inverse_scatterer_field_transmission
    half_transfer_12 = -scatterer_reflection_conj * inverse_scatterer_field_transmission
    half_transfer_21 = -scatterer_reflection * inverse_scatterer_field_transmission
    # pair both propagation directions in one half-ring transfer matrix.
    half_transfer_22 = inverse_half_propagation * inverse_scatterer_field_transmission
    d_half_transfer_11_dphi = (
        -0.5j * half_propagation * inverse_scatterer_field_transmission
        + half_propagation * d_inverse_scatterer_transmission_dphi
    )
    d_half_transfer_12_dphi = -(
        d_scatterer_reflection_conj_dphi * inverse_scatterer_field_transmission
        + scatterer_reflection_conj * d_inverse_scatterer_transmission_dphi
    )
    d_half_transfer_21_dphi = -(
        d_scatterer_reflection_dphi * inverse_scatterer_field_transmission
        + scatterer_reflection * d_inverse_scatterer_transmission_dphi
    )
    d_half_transfer_22_dphi = (
        0.5j * inverse_half_propagation * inverse_scatterer_field_transmission
        + inverse_half_propagation * d_inverse_scatterer_transmission_dphi
    )
    internal_transfer_11 = (
        half_transfer_11 * drop_self_coupling * half_transfer_11
        + half_transfer_12 * inverse_drop_self_coupling * half_transfer_21
    )
    # the off-diagonal entries carry light scattered between circulation directions.
    internal_transfer_12 = (
        half_transfer_11 * drop_self_coupling * half_transfer_12
        + half_transfer_12 * inverse_drop_self_coupling * half_transfer_22
    )
    internal_transfer_21 = (
        half_transfer_21 * drop_self_coupling * half_transfer_11
        + half_transfer_22 * inverse_drop_self_coupling * half_transfer_21
    )
    internal_transfer_22 = (
        half_transfer_21 * drop_self_coupling * half_transfer_12
        + half_transfer_22 * inverse_drop_self_coupling * half_transfer_22
    )
    d_internal_transfer_11_dphi = (
        d_half_transfer_11_dphi * drop_self_coupling * half_transfer_11
        + d_half_transfer_12_dphi * inverse_drop_self_coupling * half_transfer_21
        + half_transfer_11 * drop_self_coupling * d_half_transfer_11_dphi
        + half_transfer_12 * inverse_drop_self_coupling * d_half_transfer_21_dphi
    )
    d_internal_transfer_12_dphi = (
        d_half_transfer_11_dphi * drop_self_coupling * half_transfer_12
        + d_half_transfer_12_dphi * inverse_drop_self_coupling * half_transfer_22
        + half_transfer_11 * drop_self_coupling * d_half_transfer_12_dphi
        + half_transfer_12 * inverse_drop_self_coupling * d_half_transfer_22_dphi
    )
    d_internal_transfer_21_dphi = (
        d_half_transfer_21_dphi * drop_self_coupling * half_transfer_11
        + d_half_transfer_22_dphi * inverse_drop_self_coupling * half_transfer_21
        + half_transfer_21 * drop_self_coupling * d_half_transfer_11_dphi
        + half_transfer_22 * inverse_drop_self_coupling * d_half_transfer_21_dphi
    )
    # differentiate the two half-ring transfers and their intervening coupler by the product rule.
    d_internal_transfer_22_dphi = (
        d_half_transfer_21_dphi * drop_self_coupling * half_transfer_12
        + d_half_transfer_22_dphi * inverse_drop_self_coupling * half_transfer_22
        + half_transfer_21 * drop_self_coupling * d_half_transfer_12_dphi
        + half_transfer_22 * inverse_drop_self_coupling * d_half_transfer_22_dphi
    )
    cw_drop_coupler_drive = -1j * drop_cross_coupling * add_input_field
    ccw_drop_coupler_drive = 1j * drop_cross_coupling * backward_drop_field * inverse_drop_self_coupling
    cw_loop_drive = (
        through_self_coupling
        * (half_transfer_11 * cw_drop_coupler_drive + half_transfer_12 * ccw_drop_coupler_drive)
        - 1j * through_cross_coupling * input_field
    )
    ccw_loop_drive = (
        inverse_through_self_coupling
        * (half_transfer_21 * cw_drop_coupler_drive + half_transfer_22 * ccw_drop_coupler_drive)
        + 1j * through_cross_coupling * backward_through_field * inverse_through_self_coupling
    )
    d_cw_loop_drive_dphi = through_self_coupling * (
        d_half_transfer_11_dphi * cw_drop_coupler_drive + d_half_transfer_12_dphi * ccw_drop_coupler_drive
    )
    # changes in the internal transfer also change how external fields drive the ring.
    d_ccw_loop_drive_dphi = inverse_through_self_coupling * (
        d_half_transfer_21_dphi * cw_drop_coupler_drive + d_half_transfer_22_dphi * ccw_drop_coupler_drive
    )
    loop_matrix_11 = 1.0 - through_self_coupling * internal_transfer_11
    loop_matrix_12 = -through_self_coupling * internal_transfer_12
    loop_matrix_21 = -inverse_through_self_coupling * internal_transfer_21
    loop_matrix_22 = 1.0 - inverse_through_self_coupling * internal_transfer_22
    loop_determinant = loop_matrix_11 * loop_matrix_22 - loop_matrix_12 * loop_matrix_21
    # solve the two simultaneous closure equations for the circulating field amplitudes.
    cw_field = (loop_matrix_22 * cw_loop_drive - loop_matrix_12 * ccw_loop_drive) / loop_determinant
    ccw_field = (loop_matrix_11 * ccw_loop_drive - loop_matrix_21 * cw_loop_drive) / loop_determinant
    # solve (I-M)*dx/dphi = dc/dphi + (dM/dphi)*x for the field phase derivatives.
    # cw_derivative_rhs = b_cw (sqrt(W)/rad) - clockwise entry on the right-hand side.
    cw_derivative_rhs = d_cw_loop_drive_dphi + through_self_coupling * (
        d_internal_transfer_11_dphi * cw_field + d_internal_transfer_12_dphi * ccw_field
    )
    # ccw_derivative_rhs = b_ccw (sqrt(W)/rad) - counter-clockwise entry on the right-hand side.
    ccw_derivative_rhs = d_ccw_loop_drive_dphi + inverse_through_self_coupling * (
        d_internal_transfer_21_dphi * cw_field + d_internal_transfer_22_dphi * ccw_field
    )
    d_cw_field_dphi = (
        loop_matrix_22 * cw_derivative_rhs - loop_matrix_12 * ccw_derivative_rhs
    ) / loop_determinant
    d_ccw_field_dphi = (
        loop_matrix_11 * ccw_derivative_rhs - loop_matrix_21 * cw_derivative_rhs
    ) / loop_determinant
    reflected_field = through_self_coupling * backward_through_field - 1j * through_cross_coupling * ccw_field
    # segment 1
    cw_segment_power_sum = _helper_squared_magnitude(cw_field)
    d_cw_segment_power_sum_dphi = _helper_squared_magnitude_derivative(cw_field, d_cw_field_dphi)
    # differentiating propagation requires both the field slope and the propagation-factor slope.
    d_cw_field_dphi = d_quarter_propagation_dphi * cw_field + quarter_propagation * d_cw_field_dphi
    cw_field = quarter_propagation * cw_field
    d_ccw_field_dphi = (
        d_ccw_field_dphi * inverse_quarter_propagation + ccw_field * d_inverse_quarter_propagation_dphi
    )
    ccw_field = ccw_field * inverse_quarter_propagation
    ccw_segment_power_sum = _helper_squared_magnitude(ccw_field)
    d_ccw_segment_power_sum_dphi = _helper_squared_magnitude_derivative(ccw_field, d_ccw_field_dphi)
    # a scatterer mixes the forward field with a reflected counterpropagating field.
    cw_scatter_numerator = cw_field - scatterer_reflection_conj * ccw_field
    ccw_scatter_numerator = ccw_field - scatterer_reflection * cw_field
    d_cw_field_dphi, d_ccw_field_dphi = (
        (
            d_cw_field_dphi
            - d_scatterer_reflection_conj_dphi * ccw_field
            - scatterer_reflection_conj * d_ccw_field_dphi
        )
        * inverse_scatterer_field_transmission
        + cw_scatter_numerator * d_inverse_scatterer_transmission_dphi,
        (d_ccw_field_dphi - d_scatterer_reflection_dphi * cw_field - scatterer_reflection * d_cw_field_dphi)
        * inverse_scatterer_field_transmission
        + ccw_scatter_numerator * d_inverse_scatterer_transmission_dphi,
    )
    cw_field, ccw_field = (
        cw_scatter_numerator * inverse_scatterer_field_transmission,
        ccw_scatter_numerator * inverse_scatterer_field_transmission,
    )
    # segment 2
    cw_segment_power_sum += _helper_squared_magnitude(cw_field)
    d_cw_segment_power_sum_dphi += _helper_squared_magnitude_derivative(cw_field, d_cw_field_dphi)
    # carry each outgoing field and its phase slope to the drop coupler.
    d_cw_field_dphi = d_quarter_propagation_dphi * cw_field + quarter_propagation * d_cw_field_dphi
    cw_field = quarter_propagation * cw_field
    d_ccw_field_dphi = (
        d_ccw_field_dphi * inverse_quarter_propagation + ccw_field * d_inverse_quarter_propagation_dphi
    )
    ccw_field = ccw_field * inverse_quarter_propagation
    ccw_segment_power_sum += _helper_squared_magnitude(ccw_field)
    d_ccw_segment_power_sum_dphi += _helper_squared_magnitude_derivative(ccw_field, d_ccw_field_dphi)
    # drop coupler
    # combine incident bus and ring fields coherently before measuring port power.
    drop_field = drop_self_coupling * add_input_field - 1j * drop_cross_coupling * cw_field
    d_drop_field_dphi = -1j * drop_cross_coupling * d_cw_field_dphi
    d_cw_field_dphi = drop_self_coupling * d_cw_field_dphi
    cw_field = drop_self_coupling * cw_field - 1j * drop_cross_coupling * add_input_field
    d_ccw_field_dphi = d_ccw_field_dphi * inverse_drop_self_coupling
    ccw_field = (ccw_field + 1j * drop_cross_coupling * backward_drop_field) * inverse_drop_self_coupling
    # the opposite circulation direction exits through the add port.
    add_output_field = drop_self_coupling * backward_drop_field - 1j * drop_cross_coupling * ccw_field
    # segment 3
    cw_segment_power_sum += _helper_squared_magnitude(cw_field)
    d_cw_segment_power_sum_dphi += _helper_squared_magnitude_derivative(cw_field, d_cw_field_dphi)
    d_cw_field_dphi = d_quarter_propagation_dphi * cw_field + quarter_propagation * d_cw_field_dphi
    cw_field = quarter_propagation * cw_field
    d_ccw_field_dphi = (
        d_ccw_field_dphi * inverse_quarter_propagation + ccw_field * d_inverse_quarter_propagation_dphi
    )
    # propagate the backward field with the reciprocal transfer factor.
    ccw_field = ccw_field * inverse_quarter_propagation
    ccw_segment_power_sum += _helper_squared_magnitude(ccw_field)
    d_ccw_segment_power_sum_dphi += _helper_squared_magnitude_derivative(ccw_field, d_ccw_field_dphi)
    cw_scatter_numerator = cw_field - scatterer_reflection_conj * ccw_field
    ccw_scatter_numerator = ccw_field - scatterer_reflection * cw_field
    d_cw_field_dphi, d_ccw_field_dphi = (
        (
            d_cw_field_dphi
            - d_scatterer_reflection_conj_dphi * ccw_field
            - scatterer_reflection_conj * d_ccw_field_dphi
        )
        * inverse_scatterer_field_transmission
        + cw_scatter_numerator * d_inverse_scatterer_transmission_dphi,
        (d_ccw_field_dphi - d_scatterer_reflection_dphi * cw_field - scatterer_reflection * d_cw_field_dphi)
        * inverse_scatterer_field_transmission
        + ccw_scatter_numerator * d_inverse_scatterer_transmission_dphi,
    )
    # update both fields together so each scattering equation uses the same incident pair.
    cw_field, ccw_field = (
        cw_scatter_numerator * inverse_scatterer_field_transmission,
        ccw_scatter_numerator * inverse_scatterer_field_transmission,
    )
    # segment 4
    cw_segment_power_sum += _helper_squared_magnitude(cw_field)
    d_cw_segment_power_sum_dphi += _helper_squared_magnitude_derivative(cw_field, d_cw_field_dphi)
    d_cw_field_dphi = d_quarter_propagation_dphi * cw_field + quarter_propagation * d_cw_field_dphi
    cw_field = quarter_propagation * cw_field
    d_ccw_field_dphi = (
        d_ccw_field_dphi * inverse_quarter_propagation + ccw_field * d_inverse_quarter_propagation_dphi
    )
    # complete the last quarter turn before counting the segment contributions.
    ccw_field = ccw_field * inverse_quarter_propagation
    ccw_segment_power_sum += _helper_squared_magnitude(ccw_field)
    d_ccw_segment_power_sum_dphi += _helper_squared_magnitude_derivative(ccw_field, d_ccw_field_dphi)
    through_field = through_self_coupling * input_field - 1j * through_cross_coupling * cw_field
    d_through_field_dphi = -1j * through_cross_coupling * d_cw_field_dphi
    quarter_ring_energy_per_power, quarter_ring_loss_fraction = physics_quarter_ring_energy_per_power_and_loss_fraction(
        round_trip_field_loss_exponent, round_trip_delay_s
    )
    # return port amplitudes together with the internal energy sums needed for loss and its slope.
    return (
        reflected_field,
        through_field,
        drop_field,
        add_output_field,
        cw_segment_power_sum * quarter_ring_energy_per_power,
        ccw_segment_power_sum * quarter_ring_energy_per_power,
        (cw_segment_power_sum + ccw_segment_power_sum) * quarter_ring_loss_fraction,
        (d_cw_segment_power_sum_dphi + d_ccw_segment_power_sum_dphi) * quarter_ring_loss_fraction,
        _helper_squared_magnitude_derivative(through_field, d_through_field_dphi),
        _helper_squared_magnitude_derivative(drop_field, d_drop_field_dphi),
    )

# return 1/value for a finite nonzero complex value, using its squared magnitude.
# exact-model determinants use 1, while TCMT determinants use 1/s^2.
# x
@njit(cache=True)
def _helper_complex_reciprocal(
    value: complex,  # value = z (input units) - finite nonzero complex value - type complex scalar
) -> (
    complex  # return = 1/z (inverse input units) - complex reciprocal - type complex scalar
):
    # 1/z = conj(z)/|z|^2 - reverse the angle and invert the magnitude.
    if value == 0j:
        raise ZeroDivisionError("singular ring field calculation")
    # the reciprocal equals the conjugate divided by the squared magnitude.
    inverse_squared_magnitude = 1.0 / (value.real * value.real + value.imag * value.imag)
    return complex(value.real * inverse_squared_magnitude, -value.imag * inverse_squared_magnitude)

# prepare quarter-ring propagation and scatterer terms for one laser line.
# return (p, 1/p, rho, d rho/d phi).
# p = exp(-(xi + i*phi)/4) is the field propagation factor.
# rho is each scatterer's complex amplitude reflection coefficient.
# xi = -ln(a_rt) is dimensionless.
# phi includes the coupler phase, in rad.
# reuse the sine and cosine within one resonance order for propagation and interpolation.
# the absolute order supplies the remaining quarter turns.
# x
# convert total phase and loss into the field factors for one quarter ring and the reflection from each scatterer.
@njit(cache=True)
def physics_propagation_and_scatterer_coefficients(
    round_trip_phase_rad: float,  # round_trip_phase_rad = phi (rad) - absolute round-trip phase including coupler phase - type float scalar
    round_trip_backscatter: Complex128Vector,  # round_trip_backscatter = r_b (1) - complex round-trip backscatter coupling by resonance order - type complex128 ndarray, shape (backscatter_order_count,)
    round_trip_field_loss_exponent: float,  # round_trip_field_loss_exponent = -ln(a_rt) (1) - round-trip field attenuation exponent - type float scalar
) -> tuple[
    complex,  # return[0] = p (1) - quarter-trip field propagation factor - type complex scalar
    complex,  # return[1] = 1/p (1) - inverse quarter-trip propagation factor - type complex scalar
    complex,  # return[2] = rho (1) - complex scatterer reflection coefficient - type complex scalar
    complex,  # return[3] = drho/dphi (1/rad) - scatterer reflection derivative with respect to phase - type complex scalar
]:
    backscatter_order_count = round_trip_backscatter.shape[0]
    # divide phase by two pi to select the adjacent longitudinal orders.
    lower_order = int(np.floor(round_trip_phase_rad / TWO_PI)) # n
    # theta is the phase remaining after subtracting the lower order's whole turns of two pi.
    phase_within_order_rad = round_trip_phase_rad - TWO_PI * lower_order # theta
    # the real quarter-lap rotation component is cos(theta/4).
    quarter_phase_cos = math.cos(0.25 * phase_within_order_rad)
    # the imaginary quarter-lap rotation component uses sin(theta/4).
    quarter_phase_sin = math.sin(0.25 * phase_within_order_rad)
    # adjacent orders alternate sign because a half lap adds pi radians per order.
    order_sign = 1.0 - 2.0 * (lower_order & 1)
    # adjacent longitudinal orders contribute signed amplitudes to the interpolated reflection.
    lower_order_reflection = (
        -0.5j
        * order_sign
        * round_trip_backscatter[_helper_wrap_order_index(lower_order, backscatter_order_count)].conjugate()
    )
    # the upper order reverses the sign of the half-lap phase factor.
    upper_order_reflection = (
        0.5j
        * order_sign
        * round_trip_backscatter[_helper_wrap_order_index(lower_order + 1, backscatter_order_count)].conjugate()
    )
    # interpolate the two complex reflections with complementary squared sine and cosine weights.
    scatterer_reflection = (
        quarter_phase_cos * quarter_phase_cos * lower_order_reflection
        + quarter_phase_sin * quarter_phase_sin * upper_order_reflection
    )
    # the chain rule gives d sin(theta/4)^2 / dphi = sin(theta/4)*cos(theta/4)/2 within this order.
    d_scatterer_reflection_dphi = (
        0.5 * quarter_phase_sin * quarter_phase_cos * (upper_order_reflection - lower_order_reflection)
    )
    # phi/4 = theta/4 + n*pi/2 - restore the resonance order's quarter turns.
    # mainly for efficiency - implementing this w/this logic
    quarter_turn_index = lower_order & 3
    # a whole round trip changes the quarter-ring phase by pi/2. restore the corresponding quadrant.
    if quarter_turn_index == 0:
        quarter_total_phase_cos = quarter_phase_cos
        quarter_total_phase_sin = quarter_phase_sin
    # one quarter turn rotates the complex propagation factor by a right angle.
    elif quarter_turn_index == 1:
        quarter_total_phase_cos = -quarter_phase_sin
        quarter_total_phase_sin = quarter_phase_cos
    # two quarter turns reverse both components of the propagation factor.
    elif quarter_turn_index == 2:
        quarter_total_phase_cos = -quarter_phase_cos
        quarter_total_phase_sin = -quarter_phase_sin
    else:
        # the final quadrant rotates both phase components into the fourth quarter turn.
        quarter_total_phase_cos = quarter_phase_sin
        quarter_total_phase_sin = -quarter_phase_cos

    # distribute the round-trip field attenuation equally among the four segments.
    quarter_field_transmission = math.exp(-0.25 * round_trip_field_loss_exponent)

    # return a weighted sum
    # p applies negative phase and field attenuation.
    # 1/p applies positive phase and inverse attenuation.
    return (
        complex(
            quarter_field_transmission * quarter_total_phase_cos,
            -quarter_field_transmission * quarter_total_phase_sin,
        ),
        complex(
            quarter_total_phase_cos / quarter_field_transmission,
            quarter_total_phase_sin / quarter_field_transmission,
        ),
        scatterer_reflection,
        d_scatterer_reflection_dphi,
    )
