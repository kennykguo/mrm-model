# archived steady-state TCMT model for analytic comparisons only
# the control simulation uses mrm.plant.optics.physics_evaluate_exact_ring_response

import math

import numpy as np
from numba import njit

from mrm.plant.optics import (
    TWO_PI,
    RingResponse,
    _helper_complex_reciprocal,
    _helper_squared_magnitude,
    _helper_squared_magnitude_derivative,
    _validation_backscatter_array,
    _helper_wrap_order_index,
    physics_energy_decay_rates_from_ring,
)


# TCMT - per-line kernel (sum over M orders)


# TCMT steady state (compact-model notes, sections 2.2-2.5), summed in complex amplitude over the m_orders orders nearest the line.
# the window is centred on the line for every M - n0 = floor(phi/2 pi + 1/2 - (M - 1)/2), i.e. orders round(phi/2 pi) -+ (M - 1)/2 for odd M, and floor(phi/2 pi) - M/2 + 1 ..
# floor(phi/2 pi) + M/2 for even M.
# for order n - Delta_n = (phi_tot - 2 pi n)/T_rt, D_n = kappa/2 + i Delta_n, g_n = r_b,n/T_rt, sigma_n = (-1)^n on the drop-coupler terms (notes section 2.7 - the drop coupler sits half a round trip away).
# Steady state of D a1 + i g a2   = -i sqrt(ke) s0 - i sqrt(kd) sigma s3
# i g* a1 + D a2  = -i sqrt(ke) s1 - i sqrt(kd) sigma s2
# outputs - o1 = s0 - i sqrt(ke) sum a1 - o2 = s3 - i sqrt(kd) sum sigma a1 - o0 = s1 - i sqrt(ke) sum a2 -
# o3 = s2 - i sqrt(kd) sum sigma a2.
# Energies sum |a|^2 over orders (orthogonal modes) - p_loss = ki*(U1 + U2).
# returns the same tuple as `solver_exact_ring_fields_and_phase_derivatives` (derivatives with respect to phi included).
# input - round_trip_phase_rad = phi (rad) - absolute round-trip phase including coupler phase
# input - intrinsic_decay_rate = kappa_i (1/s) - intrinsic energy decay rate
# input - through_coupling_decay_rate = kappa_e (1/s) - energy leakage rate to the bus
# input - drop_coupling_decay_rate = kappa_d (1/s) - energy leakage rate to the drop guide
# input - round_trip_delay_s = T_rt (s) - round-trip group delay
# input - round_trip_backscatter = r_b (1) - complex round-trip backscatter coupling by resonance order
# input - m_orders = M (1) - total number of TCMT resonance orders to sum
# input - input_field = s_in,0 (sqrt(W)) - incoming field at port 0
# input - backward_through_field = s_in,1 (sqrt(W)) - incoming field at port 1
# input - backward_drop_field = s_in,2 (sqrt(W)) - incoming field at port 2
# input - add_input_field = s_in,3 (sqrt(W)) - incoming field at port 3
# output - reflected_field = s_out,0 (sqrt(W)) - reflected field at the input port
# output - through_field = s_out,1 (sqrt(W)) - through-port field
# output - drop_field = s_out,2 (sqrt(W)) - clockwise drop-port field
# output - add_output_field = s_out,3 (sqrt(W)) - counter-clockwise add-port field
# output - cw_energy_j = U_cw (J) - clockwise stored energy
# output - ccw_energy_j = U_ccw (J) - counter-clockwise stored energy
# output - return[6] = P_loss (W) - total intrinsic-loss power
# output - return[7] = dP_loss/dphi (W/rad)
# output - return[8] = dP_through/dphi (W/rad)
# output - return[9] = dP_drop/dphi (W/rad)
@njit(cache=True)
def _tcmt_line(
    round_trip_phase_rad,
    intrinsic_decay_rate,
    through_coupling_decay_rate,
    drop_coupling_decay_rate,
    round_trip_delay_s,
    round_trip_backscatter,
    m_orders,
    input_field,
    backward_through_field,
    backward_drop_field,
    add_input_field,
):
    total_decay_rate = intrinsic_decay_rate + through_coupling_decay_rate + drop_coupling_decay_rate
    through_mode_drive_coefficient = math.sqrt(through_coupling_decay_rate)
    drop_mode_drive_coefficient = math.sqrt(drop_coupling_decay_rate)
    backscatter_order_count = round_trip_backscatter.shape[0]
    # retain the m_orders nearest round-trip resonances at this laser line
    first_order = int(np.floor(round_trip_phase_rad / TWO_PI + 0.5 - 0.5 * (m_orders - 1)))
    cw_mode_amplitude_sum = 0j
    cw_drop_mode_sum = 0j
    ccw_mode_amplitude_sum = 0j
    ccw_drop_mode_sum = 0j
    d_cw_mode_sum_dphi = 0j
    d_cw_drop_mode_sum_dphi = 0j
    cw_energy_j = 0.0
    ccw_energy_j = 0.0
    d_total_mode_energy_dphi = 0.0
    d_mode_denominator_dphi = 1j / round_trip_delay_s
    for order_offset in range(m_orders):
        order_index = first_order + order_offset
        drop_port_sign = 1.0 - 2.0 * (order_index & 1)
        backscatter_rate = (
            round_trip_backscatter[_helper_wrap_order_index(order_index, backscatter_order_count)]
            / round_trip_delay_s
            if backscatter_order_count > 0
            else 0j
        )  # M_b = 0 - no backscatter
        backscatter_rate_magnitude_squared = (
            backscatter_rate.real * backscatter_rate.real + backscatter_rate.imag * backscatter_rate.imag
        )
        mode_denominator_per_s = (
            0.5 * total_decay_rate + 1j * (round_trip_phase_rad - TWO_PI * order_index) / round_trip_delay_s
        )
        cw_mode_drive = -1j * (
            through_mode_drive_coefficient * input_field
            + drop_mode_drive_coefficient * drop_port_sign * add_input_field
        )
        ccw_mode_drive = -1j * (
            through_mode_drive_coefficient * backward_through_field
            + drop_mode_drive_coefficient * drop_port_sign * backward_drop_field
        )
        inverse_mode_determinant = _helper_complex_reciprocal(
            mode_denominator_per_s * mode_denominator_per_s + backscatter_rate_magnitude_squared
        )
        cw_mode_amplitude = (
            mode_denominator_per_s * cw_mode_drive - 1j * backscatter_rate * ccw_mode_drive
        ) * inverse_mode_determinant
        ccw_mode_amplitude = (
            mode_denominator_per_s * ccw_mode_drive - 1j * backscatter_rate.conjugate() * cw_mode_drive
        ) * inverse_mode_determinant
        # differentiate within this fixed order window, with rates and drives held.
        d_determinant_dphi = 2.0 * mode_denominator_per_s * d_mode_denominator_dphi
        d_cw_mode_amplitude_dphi = (
            d_mode_denominator_dphi * cw_mode_drive - cw_mode_amplitude * d_determinant_dphi
        ) * inverse_mode_determinant
        d_ccw_mode_amplitude_dphi = (
            d_mode_denominator_dphi * ccw_mode_drive - ccw_mode_amplitude * d_determinant_dphi
        ) * inverse_mode_determinant
        # emitted fields interfere at each port; orthogonal mode energies add.
        cw_mode_amplitude_sum += cw_mode_amplitude
        cw_drop_mode_sum += drop_port_sign * cw_mode_amplitude
        ccw_mode_amplitude_sum += ccw_mode_amplitude
        ccw_drop_mode_sum += drop_port_sign * ccw_mode_amplitude
        d_cw_mode_sum_dphi += d_cw_mode_amplitude_dphi
        d_cw_drop_mode_sum_dphi += drop_port_sign * d_cw_mode_amplitude_dphi
        cw_energy_j += _helper_squared_magnitude(cw_mode_amplitude)
        ccw_energy_j += _helper_squared_magnitude(ccw_mode_amplitude)
        d_total_mode_energy_dphi += _helper_squared_magnitude_derivative(
            cw_mode_amplitude, d_cw_mode_amplitude_dphi
        ) + _helper_squared_magnitude_derivative(ccw_mode_amplitude, d_ccw_mode_amplitude_dphi)
    through_field = input_field - 1j * through_mode_drive_coefficient * cw_mode_amplitude_sum
    drop_field = add_input_field - 1j * drop_mode_drive_coefficient * cw_drop_mode_sum
    reflected_field = backward_through_field - 1j * through_mode_drive_coefficient * ccw_mode_amplitude_sum
    add_output_field = backward_drop_field - 1j * drop_mode_drive_coefficient * ccw_drop_mode_sum
    d_through_field_dphi = -1j * through_mode_drive_coefficient * d_cw_mode_sum_dphi
    d_drop_field_dphi = -1j * drop_mode_drive_coefficient * d_cw_drop_mode_sum_dphi
    return (
        reflected_field,
        through_field,
        drop_field,
        add_output_field,
        cw_energy_j,
        ccw_energy_j,
        intrinsic_decay_rate * (cw_energy_j + ccw_energy_j),
        intrinsic_decay_rate * d_total_mode_energy_dphi,
        _helper_squared_magnitude_derivative(through_field, d_through_field_dphi),
        _helper_squared_magnitude_derivative(drop_field, d_drop_field_dphi),
    )


# the loop of `_evaluate_ring_response` over flattened inputs.
# out_c (4, n) - outgoing amplitudes (refl, thru, drop, add_out) [sqrt(W)] - out_f (6, n) - u_cw, u_ccw [J], p_loss [W], dloss/dphi, dthru/dphi, ddrop/dphi [W/rad].
# input - phi = phi (rad) - total round-trip phase including coupler phase
# input - k2_th = K_th^2 (1) - through-coupler power fraction
# input - k2_dr = K_dr^2 (1) - drop-coupler power fraction
# input - a_rt = a (1) - retained round-trip field amplitude
# input - t_rt = T_rt (s) - round-trip group delay
# input - rb = r_b (1) - complex round-trip backscatter coupling by resonance order
# input - s0 = s_in,0 (sqrt(W)) - incoming field at port 0
# input - s1 = s_in,1 (sqrt(W)) - incoming field at port 1
# input - s2 = s_in,2 (sqrt(W)) - incoming field at port 2
# input - s3 = s_in,3 (sqrt(W)) - incoming field at port 3
# input - m_orders = M (1) - total number of TCMT resonance orders to sum
# input/output - out_c = S_out (sqrt(W)) - complex outgoing fields at ports zero through three
# input/output - out_f = R_out (mixed units) - rows U_cw/U_ccw (J), P_loss (W), then three power slopes (W/rad)
# output - return = None - results are written into the output buffers
@njit(cache=True)
def _evaluate_ring_input_array(
    phi, k2_th, k2_dr, a_rt, t_rt, rb, s0, s1, s2, s3, m_orders, out_c, out_f
):
    evaluation_count = phi.shape[0]
    for evaluation_index in range(evaluation_count):
        intrinsic_decay_rate, through_coupling_decay_rate, drop_coupling_decay_rate = (
            physics_energy_decay_rates_from_ring(
                k2_th[evaluation_index],
                k2_dr[evaluation_index],
                a_rt[evaluation_index],
                t_rt[evaluation_index],
            )
        )
        line_response = _tcmt_line(
            phi[evaluation_index],
            intrinsic_decay_rate,
            through_coupling_decay_rate,
            drop_coupling_decay_rate,
            t_rt[evaluation_index],
            rb,
            m_orders,
            s0[evaluation_index],
            s1[evaluation_index],
            s2[evaluation_index],
            s3[evaluation_index],
        )
        out_c[0, evaluation_index] = line_response[0]
        out_c[1, evaluation_index] = line_response[1]
        out_c[2, evaluation_index] = line_response[2]
        out_c[3, evaluation_index] = line_response[3]
        out_f[0, evaluation_index] = line_response[4]
        out_f[1, evaluation_index] = line_response[5]
        out_f[2, evaluation_index] = line_response[6]
        out_f[3, evaluation_index] = line_response[7]
        out_f[4, evaluation_index] = line_response[8]
        out_f[5, evaluation_index] = line_response[9]


# Broadcast inputs to a shared shape, validate them, solve, and return RingResponse.
# input - phi_rad = phi (rad) - round-trip phase before adding coupler phase
# input - k2_th = K_th^2 (1) - through-coupler power fraction
# input - k2_dr = K_dr^2 (1) - drop-coupler power fraction
# input - a_rt = a (1) - retained round-trip field amplitude
# input - t_rt_s = T_rt (s) - round-trip group delay
# input - rb = r_b (1) - complex round-trip backscatter coupling by resonance order
# input - psi_rad = psi (rad) - additional coupler phase
# input - s_in = s_in,0 (sqrt(W)) - incoming field at port 0
# input - s_thru_in = s_in,1 (sqrt(W)) - incoming field at port 1
# input - s_drop_in = s_in,2 (sqrt(W)) - incoming field at port 2
# input - s_add = s_in,3 (sqrt(W)) - incoming field at port 3
# input - m_orders = M (1) - total number of TCMT resonance orders to sum
# output - return = RingResponse (mixed units) - fields (sqrt(W)), energies (J), loss (W), and power slopes (W/rad)
def _evaluate_ring_response(
    phi_rad, k2_th, k2_dr, a_rt, t_rt_s, rb, psi_rad, s_in, s_thru_in, s_drop_in, s_add, m_orders
):
    broadcast_inputs = np.broadcast_arrays(
        np.asarray(phi_rad, float),
        np.asarray(k2_th, float),
        np.asarray(k2_dr, float),
        np.asarray(a_rt, float),
        np.asarray(t_rt_s, float),
        np.asarray(psi_rad, float),
        np.asarray(s_in, complex),
        np.asarray(s_thru_in, complex),
        np.asarray(s_drop_in, complex),
        np.asarray(s_add, complex),
    )
    output_shape = broadcast_inputs[0].shape
    (
        round_trip_phase,
        through_power_coupling,
        drop_power_coupling,
        round_trip_field_transmission,
        round_trip_delay_s,
        coupler_phase,
        input_field,
        backward_through_field,
        backward_drop_field,
        add_field,
    ) = (np.ascontiguousarray(input_array).ravel() for input_array in broadcast_inputs)
    if not all(
        np.all(np.isfinite(input_array))
        for input_array in (
            round_trip_phase,
            through_power_coupling,
            drop_power_coupling,
            round_trip_field_transmission,
            round_trip_delay_s,
            coupler_phase,
            input_field,
            backward_through_field,
            backward_drop_field,
            add_field,
        )
    ):
        raise ValueError("inputs must be finite")
    if np.any((through_power_coupling < 0) | (through_power_coupling >= 1)) or np.any(
        (drop_power_coupling < 0) | (drop_power_coupling >= 1)
    ):
        raise ValueError("K^2 must lie in [0, 1)")
    if np.any((round_trip_field_transmission <= 0) | (round_trip_field_transmission > 1)):
        raise ValueError("a_rt must lie in (0, 1]")
    if np.any(round_trip_delay_s <= 0):
        raise ValueError("t_rt_s must be > 0")
    outgoing_fields = np.empty((4, round_trip_phase.size), np.complex128)
    power_energy_and_slopes = np.empty((6, round_trip_phase.size), np.float64)
    _evaluate_ring_input_array(
        round_trip_phase + coupler_phase,
        through_power_coupling,
        drop_power_coupling,
        round_trip_field_transmission,
        round_trip_delay_s,
        _validation_backscatter_array(rb),
        input_field,
        backward_through_field,
        backward_drop_field,
        add_field,
        int(m_orders),
        outgoing_fields,
        power_energy_and_slopes,
    )
    field_outputs = [input_array.reshape(output_shape) for input_array in outgoing_fields]
    scalar_outputs = [input_array.reshape(output_shape) for input_array in power_energy_and_slopes]
    return RingResponse(
        field_outputs[0],
        field_outputs[1],
        field_outputs[2],
        field_outputs[3],
        scalar_outputs[0],
        scalar_outputs[1],
        scalar_outputs[2],
        scalar_outputs[3],
        scalar_outputs[4],
        scalar_outputs[5],
    )


# solve the settled ring response with temporal coupled-mode theory.
# input - phi_rad = phi (rad) - absolute round-trip phase
# input - k2_th = K_th^2 (1) - through-coupler power fraction
# input - k2_dr = K_dr^2 (1) - drop-coupler power fraction
# input - a_rt = a (1) - retained round-trip field amplitude
# input - t_rt_s = T_rt (s) - round-trip group delay
# input - rb = r_b (1) - optional complex backscatter by resonance order
# input - psi_rad = psi (rad) - additional coupler phase
# input - s_in = s_0 (sqrt(W)) - incoming field at port 0
# input - s_thru_in = s_1 (sqrt(W)) - incoming field at port 1
# input - s_drop_in = s_2 (sqrt(W)) - incoming field at port 2
# input - s_add = s_3 (sqrt(W)) - incoming field at port 3
# input - m_orders = M (1) - total number of nearby resonance orders
# output - return = RingResponse (mixed units) - field, energy, power, and slope units are defined above
# sum complex mode amplitudes with alternating drop-coupler signs.
# sum stored energies across modes.
# near resonance, TCMT differs from the exact model by order 1/finesse^2.
# a finite mode sum limits tail accuracy and does not conserve energy exactly.
# more modes recover much of the neighbouring-line drop power.
# this function solves steady state.
def ring_tcmt(
    phi_rad,
    k2_th,
    k2_dr,
    a_rt,
    t_rt_s,
    rb=None,
    psi_rad=0.0,
    m_orders=3,
    s_in=1.0,
    s_thru_in=0.0,
    s_drop_in=0.0,
    s_add=0.0,
) -> RingResponse:
    if int(m_orders) < 1:
        raise ValueError("m_orders must be >= 1")
    return _evaluate_ring_response(
        phi_rad, k2_th, k2_dr, a_rt, t_rt_s, rb, psi_rad, s_in, s_thru_in, s_drop_in, s_add, m_orders
    )


# return S[output_port, input_port], the 4×4 complex field scattering matrix.
# Excite one port at a time with unit amplitude.
# Ports follow the module's 0–3 order.
# this archived approximation is reciprocal but does not conserve power exactly.
# input - phi_rad = phi (rad) - round-trip phase before adding coupler phase
# input - k2_th = K_th^2 (1) - through-coupler power fraction
# input - k2_dr = K_dr^2 (1) - drop-coupler power fraction
# input - a_rt = a (1) - retained round-trip field amplitude
# input - t_rt_s = T_rt (s) - round-trip group delay
# input - rb = r_b (1) - complex round-trip backscatter coupling by resonance order
# input - psi_rad = psi (rad) - additional coupler phase
# input - m_orders = M (1) - total number of TCMT resonance orders to sum
# output - scattering_matrix = S (1) - output field divided by input field at each port pair
def ring_scattering_matrix(
    phi_rad, k2_th, k2_dr, a_rt, t_rt_s, rb=None, psi_rad=0.0, m_orders=3
):
    scattering_matrix = np.empty((4, 4), np.complex128)
    for input_port, input_argument in enumerate(("s_in", "s_thru_in", "s_drop_in", "s_add")):
        response = ring_tcmt(
            float(phi_rad),
            float(k2_th),
            float(k2_dr),
            float(a_rt),
            float(t_rt_s),
            rb=rb,
            m_orders=m_orders,
            psi_rad=float(psi_rad),
            **{"s_in": 0.0, input_argument: 1.0},
        )
        scattering_matrix[:, input_port] = [
            complex(response.refl),
            complex(response.thru),
            complex(response.drop),
            complex(response.add_out),
        ]
    return scattering_matrix
