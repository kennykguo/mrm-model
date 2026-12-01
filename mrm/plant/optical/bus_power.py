# Carry forward optical power from ring to ring and bound the effect of returned reflections.
from __future__ import annotations

import math

import numpy as np
from numba import njit

from mrm.plant.optical.layout import (
    LASER_LINE_OUTPUT_ROW_BUS_INPUT_RETURNED_REFLECTION_POWER,
    LASER_LINE_OUTPUT_ROW_BUS_OUTPUT_POWER,
    LASER_LINE_OUTPUT_ROW_FORWARD_POWER_RELATIVE_ERROR_BOUND,
    RING_LINE_OUTPUT_ROW_INPUT_POWER,
    RING_LINE_OUTPUT_ROW_LEVEL_ONE_BUS_OUTPUT_POWER,
    RING_LINE_OUTPUT_ROW_LEVEL_ONE_THROUGH_POWER,
    RING_LINE_OUTPUT_ROW_LEVEL_ZERO_BUS_OUTPUT_POWER,
    RING_LINE_OUTPUT_ROW_LEVEL_ZERO_THROUGH_POWER,
    RING_LINE_OUTPUT_ROW_REFLECTED_POWER,
    RING_LINE_OUTPUT_ROW_THROUGH_POWER,
    Complex128Matrix,
    ComplexWorkspace,
    Float64Matrix,
    Float64Vector,
    Int64Vector,
    LaserLineOutputs,
    RealWorkspace,
    RingLineOutputs,
    RingOutputs,
)
from mrm.plant.optical.response import (
    physics_evaluate_ring_optical_outputs,
)


# after every ring has been solved - bus output, per-level outputs, reflection return and the single-pass bound.
# write each ring's conditional zero-level and one-level powers at the bus output.
# average the data levels of every other ring.
# write total bus power, returned reflection, and the forward-power error bound.
# LASER_LINE_OUTPUT_ROW_BUS_INPUT_RETURNED_REFLECTION_POWER is the incoherent sum of single reflections returned to the bus input.
# reciprocity gives equal forward and backward through transmission - S_01 = S_10.
# returned light crosses each upstream bus segment and ring twice.
# ring k returns P_in*E[R_k]*prod_{j<=k}(t2_j^2)*prod_{j<k}(E[T_j^2]).
# the light crosses ring j twice within one data state, so the mean of the SQUARE of T_j enters.
# average squared through transmission over the same binary state on both crossings.
# E[(P*T)^2]=p1*THRU1^2+(1-p1)*THRU0^2.
# this equals THRU0^2+(THRU-THRU0)*(THRU1+THRU0).
# the saved mean and level powers therefore remove the need to pass p1.
# exact for independent data on different rings.
# with CW optics it reduces to refl_k * pin_k / P_in.
# with NRZ the bound uses the RMS reflection amplitude sqrt(E[R]) of each ring.
# to leading order, the error grows with products of reflection amplitudes from ring pairs.
# independent data gives E[|r_i|*|r_j|]<=sqrt(E[|r_i|^2])*sqrt(E[|r_j|^2]).
# this bounds the data-averaged error to leading order in eps.
# it does not bound every possible data pattern.
# x
# axes - N = physical rings, L = laser lines.
@njit(cache=True, _nrt=False)
def physics_write_bus_output_and_returned_reflection_powers(
    p_in_w: Float64Vector,  # p_in_w = P_in (W) - bus input power per laser line - type float64 ndarray, shape (L,)
    bus_order: Int64Vector,  # bus_order = b_j (1) - physical ring index at bus position j - type int64 ndarray, shape (N,)
    bus_t2: Float64Vector,  # bus_t2 = B_k (1) - power transmission of the bus segment before each ring - type float64 ndarray, shape (N,)
    bus_t2_out: float,  # bus_t2_out = B_out (1) - power transmission of the final bus segment - type float scalar
    out_rl: RingLineOutputs,  # out_rl = Y_ring,line (mixed units) - RING_LINE_OUTPUT_* powers (W), energies (J), and power slope (W/rad) - type float64 ndarray, shape (16, N, L)
    out_l: LaserLineOutputs,  # out_l = Y_line (mixed units) - LASER_LINE_OUTPUT_* powers (W) and relative error bound (1) - type float64 ndarray, shape (3, L)
) -> (
    None  # return = None - fill terminal power and reflection rows of out_l and conditional output rows of out_rl - type None
):
    physics_write_bus_output_powers(p_in_w, bus_order, bus_t2, bus_t2_out, out_rl, out_l)
    physics_write_returned_reflection_power_and_forward_error_bound(p_in_w, bus_order, bus_t2, out_rl, out_l)

# write conditional ring-level powers and total power at the bus output.
# x
# axes - N = physical rings, L = laser lines.
@njit(cache=True, _nrt=False)
def physics_write_bus_output_powers(
    p_in_w: Float64Vector,  # p_in_w = P_in (W) - bus input power per laser line - type float64 ndarray, shape (L,)
    bus_order: Int64Vector,  # bus_order = b_j (1) - physical ring index at bus position j - type int64 ndarray, shape (N,)
    bus_t2: Float64Vector,  # bus_t2 = B_k (1) - power transmission of the bus segment before each ring - type float64 ndarray, shape (N,)
    bus_t2_out: float,  # bus_t2_out = B_out (1) - power transmission of the final bus segment - type float scalar
    out_rl: RingLineOutputs,  # out_rl = Y_ring,line (mixed units) - RING_LINE_OUTPUT_* powers (W), energies (J), and power slope (W/rad) - type float64 ndarray, shape (16, N, L)
    out_l: LaserLineOutputs,  # out_l = Y_line (mixed units) - LASER_LINE_OUTPUT_* powers (W) and relative error bound (1) - type float64 ndarray, shape (3, L)
) -> (
    None  # return = None - write bus output powers to out_l and conditional powers to out_rl - type None
):
    ring_count = bus_order.shape[0]
    line_count = p_in_w.shape[0]
    for line_index in range(line_count):
        # suffix product - averaged power transfer from just after ring at position pos to the bus output
        downstream_power_transmission = bus_t2_out
        # Walk upstream so each ring inherits the known transmission from its output to the end of the bus.
        for bus_position in range(ring_count - 1, -1, -1):
            ring_index = bus_order[bus_position]
            ring_input_power_w = out_rl[RING_LINE_OUTPUT_ROW_INPUT_POWER, ring_index, line_index]
            # divide out the incident power only for a ring that receives light.
            if ring_input_power_w > 0.0:
                # change only this ring's data level when estimating the corresponding bank output power.
                out_rl[RING_LINE_OUTPUT_ROW_LEVEL_ONE_BUS_OUTPUT_POWER, ring_index, line_index] = (
                    out_rl[RING_LINE_OUTPUT_ROW_LEVEL_ONE_THROUGH_POWER, ring_index, line_index]
                    * downstream_power_transmission
                )
                # attenuate the level-zero through power by the following bus segment.
                out_rl[RING_LINE_OUTPUT_ROW_LEVEL_ZERO_BUS_OUTPUT_POWER, ring_index, line_index] = (
                    out_rl[RING_LINE_OUTPUT_ROW_LEVEL_ZERO_THROUGH_POWER, ring_index, line_index]
                    * downstream_power_transmission
                )
                # divide mean transmitted watts by incident watts to get a dimensionless power transmission.
                mean_through_fraction = (
                    out_rl[RING_LINE_OUTPUT_ROW_THROUGH_POWER, ring_index, line_index] / ring_input_power_w
                )
            else:
                # an unilluminated ring contributes zero level-dependent bus power.
                out_rl[RING_LINE_OUTPUT_ROW_LEVEL_ONE_BUS_OUTPUT_POWER, ring_index, line_index] = 0.0
                out_rl[RING_LINE_OUTPUT_ROW_LEVEL_ZERO_BUS_OUTPUT_POWER, ring_index, line_index] = 0.0
                mean_through_fraction = 0.0
            # The preceding ring also sends its light through this segment and this ring.
            downstream_power_transmission *= mean_through_fraction * bus_t2[ring_index]
        # The last bus position supplies the through power entering the final output segment.
        last_ring_index = bus_order[ring_count - 1]
        # attenuate the last ring's through power by its output segment transmission.
        out_l[LASER_LINE_OUTPUT_ROW_BUS_OUTPUT_POWER, line_index] = (
            out_rl[RING_LINE_OUTPUT_ROW_THROUGH_POWER, last_ring_index, line_index] * bus_t2_out
        )

# write returned reflection and the forward-power error bound independently of bus-output powers.
# x
# axes - N = physical rings, L = laser lines.
@njit(cache=True, _nrt=False)
def physics_write_returned_reflection_power_and_forward_error_bound(
    p_in_w: Float64Vector,  # p_in_w = P_in (W) - bus input power per laser line - type float64 ndarray, shape (L,)
    bus_order: Int64Vector,  # bus_order = b_j (1) - physical ring index at bus position j - type int64 ndarray, shape (N,)
    bus_t2: Float64Vector,  # bus_t2 = B_k (1) - power transmission of the bus segment before each ring - type float64 ndarray, shape (N,)
    out_rl: RingLineOutputs,  # out_rl = Y_ring,line (mixed units) - RING_LINE_OUTPUT_* powers (W), energies (J), and power slope (W/rad) - type float64 ndarray, shape (16, N, L)
    out_l: LaserLineOutputs,  # out_l = Y_line (mixed units) - LASER_LINE_OUTPUT_* powers (W) and relative error bound (1) - type float64 ndarray, shape (3, L)
) -> (
    None  # return = None - write the returned power and relative error bound to out_l - type None
):
    ring_count = bus_order.shape[0]
    line_count = p_in_w.shape[0]
    for line_index in range(line_count):
        # reflection returned to the input (E[T^2] for the double crossing), and the double-reflection bound
        returned_power_w = 0.0
        reflection_amplitude_sum = 0.0  # sum of |r_k|
        reflection_power_sum = 0.0  # sum of |r_k|^2
        round_trip_bus_power_factor = (
            1.0  # mean round-trip power factor, bus input -> ring k's input -> bus input
        )
        # propagate each ring's reflection back along the bus in physical layout order.
        for bus_position in range(ring_count):
            ring_index = bus_order[bus_position]
            ring_input_power_w = out_rl[RING_LINE_OUTPUT_ROW_INPUT_POWER, ring_index, line_index]
            # reflected light crosses the bus segment twice on its way back to the input.
            round_trip_bus_power_factor *= bus_t2[ring_index] * bus_t2[ring_index]
            # normalized return transmission needs positive incident power at both reference planes.
            if ring_input_power_w > 0.0 and p_in_w[line_index] > 0.0:
                reflected_power_w = out_rl[RING_LINE_OUTPUT_ROW_REFLECTED_POWER, ring_index, line_index]
                if reflected_power_w == 0.0:
                    # rr = 0 / pk = 0 - no division and no square root (the same sums, bit for bit)
                    returned_power_w += 0.0 * p_in_w[line_index] * round_trip_bus_power_factor
                else:
                    # divide reflected watts by incident watts to recover the local reflected fraction.
                    reflection_fraction = reflected_power_w / ring_input_power_w
                    returned_power_w += reflection_fraction * p_in_w[line_index] * round_trip_bus_power_factor # original laser power × this ring’s reflection fraction × attenuation on the journey there and back
                    # sum reflection magnitudes in field units by taking square roots of power fractions.
                    reflection_amplitude_sum += math.sqrt(reflection_fraction)
                    # also sum the individual reflected power fractions for the diagonal terms.
                    reflection_power_sum += reflection_fraction
                mean_through_power_w = out_rl[RING_LINE_OUTPUT_ROW_THROUGH_POWER, ring_index, line_index]
                level0_through_power_w = out_rl[
                    RING_LINE_OUTPUT_ROW_LEVEL_ZERO_THROUGH_POWER, ring_index, line_index
                ]
                level1_through_power_w = out_rl[
                    RING_LINE_OUTPUT_ROW_LEVEL_ONE_THROUGH_POWER, ring_index, line_index
                ]
                # combine forward and return transmission through the current ring.
                round_trip_bus_power_factor *= (
                    level0_through_power_w * level0_through_power_w
                    + (mean_through_power_w - level0_through_power_w)
                    * (level1_through_power_w + level0_through_power_w)
                ) / (ring_input_power_w * ring_input_power_w)
            else:
                # no transmitted light remains to carry downstream reflections back to the input.
                round_trip_bus_power_factor = 0.0
        out_l[LASER_LINE_OUTPUT_ROW_BUS_INPUT_RETURNED_REFLECTION_POWER, line_index] = returned_power_w
        reflection_pair_sum = 0.5 * (
            reflection_amplitude_sum * reflection_amplitude_sum - reflection_power_sum
        )  # sum over all pairs i < j of |r_i| |r_j| (bus_propagate comments)
        # repeated reflections give a finite geometric bound only when their pair sum is below one.
        out_l[LASER_LINE_OUTPUT_ROW_FORWARD_POWER_RELATIVE_ERROR_BOUND, line_index] = (
            1.0 / ((1.0 - reflection_pair_sum) * (1.0 - reflection_pair_sum)) - 1.0
            if reflection_pair_sum < 1.0
            else np.inf
        )

# pass every laser line through the rings in bus_order, writing results in place.
# apply each preceding bus segment's power loss, solve that ring, and pass its through power on.
# finalize the bus after the last ring.
# this is the compiled full-bus entry point.
# the implicit thermal solver instead advances ring by ring as it solves their temperatures.
# outputs come from assembly_bus_outputs() - work, complex_workspace, and real_workspace come from assembly_ring_field_workspace().
# x
# axes - N = physical rings, L = laser lines.
@njit(cache=True, error_model="numpy", _nrt=False)
def physics_propagate_bus_optical_power_into_output_buffers(
    p_in_w: Float64Vector,  # p_in_w = P_in (W) - bus input power per laser line - type float64 ndarray, shape (L,)
    bus_order: Int64Vector,  # bus_order = b_j (1) - physical ring index at bus position j - type int64 ndarray, shape (N,)
    bus_t2: Float64Vector,  # bus_t2 = B_k (1) - power transmission of the bus segment before each ring - type float64 ndarray, shape (N,)
    bus_t2_out: float,  # bus_t2_out = B_out (1) - power transmission of the final bus segment - type float scalar
    p1: Float64Vector,  # p1 = p_1 (1) - probability of data level one - type float64 ndarray, shape (N,)
    phi0: Float64Matrix,  # phi0 = phi_0 (rad) - round-trip phase at data level zero - type float64 ndarray, shape (N, L)
    phi1: Float64Matrix,  # phi1 = phi_1 (rad) - round-trip phase at data level one - type float64 ndarray, shape (N, L)
    a0: Float64Matrix,  # a0 = a_0 (1) - retained round-trip field amplitude at data level zero - type float64 ndarray, shape (N, L)
    a1: Float64Matrix,  # a1 = a_1 (1) - retained round-trip field amplitude at data level one - type float64 ndarray, shape (N, L)
    eta0: Float64Matrix,  # eta0 = eta_0 (1) - absorbed share of intrinsic loss at data level zero - type float64 ndarray, shape (N, L)
    eta1: Float64Matrix,  # eta1 = eta_1 (1) - absorbed share of intrinsic loss at data level one - type float64 ndarray, shape (N, L)
    psi: Float64Matrix,  # psi = psi (rad) - additional coupler phase - type float64 ndarray, shape (N, L)
    k2_th: Float64Matrix,  # k2_th = K_th^2 (1) - through-coupler power fraction - type float64 ndarray, shape (N, L)
    k2_dr: Float64Matrix,  # k2_dr = K_dr^2 (1) - drop-coupler power fraction - type float64 ndarray, shape (N, L)
    t_rt: Float64Matrix,  # t_rt = T_rt (s) - round-trip group delay - type float64 ndarray, shape (N, L)
    rb: Complex128Matrix,  # rb = r_b (1) - complex round-trip backscatter coupling by resonance order - type complex128 ndarray, shape (N, backscatter_order_count)
    dphi_dlamres: Float64Matrix,  # dphi_dlamres = dphi/dlambda_r (rad/m) - phase slope for a resonance shift - type float64 ndarray, shape (N, L)
    two_level: bool,  # two_level = nrz_enabled (1) - evaluate and average both binary data levels - type bool scalar
    use_tcmt: bool,  # use_tcmt = reserved flag (1) - must be false to preserve the compiled call layout - type bool scalar
    m_orders: int,  # m_orders = reserved count (1) - retained for existing call layouts - type int scalar
    with_slope: bool,  # with_slope = slope_enabled (1) - also calculate absorbed-power slopes - type bool scalar
    out_rl: RingLineOutputs,  # out_rl = Y_ring,line (mixed units) - RING_LINE_OUTPUT_* powers (W), energies (J), and power slope (W/rad) - type float64 ndarray, shape (16, N, L)
    out_r: RingOutputs,  # out_r = Y_ring (mixed units) - RING_OUTPUT_* powers (W) and resonance-wavelength slope (W/m) - type float64 ndarray, shape (6, N)
    out_l: LaserLineOutputs,  # out_l = Y_line (mixed units) - LASER_LINE_OUTPUT_* powers (W) and relative error bound (1) - type float64 ndarray, shape (3, L)
    work: Float64Vector,  # work = P_forward (W) - reusable per-line forward-power buffer - type float64 ndarray, shape (L,)
    complex_workspace: ComplexWorkspace,  # complex_workspace = C_work (mixed units) - COMPLEX_WORKSPACE_* factors, fields, and field phase slopes - type complex128 ndarray, capacity at least (8, L)
    real_workspace: RealWorkspace,  # real_workspace = F_work (mixed units) - REAL_WORKSPACE_* factors, powers, slopes, and RING_RESPONSE_* response blocks - type float64 ndarray, capacity at least (27, L)
) -> (
    None  # return = None - write line-by-ring powers to out_rl, ring totals to out_r and bank outputs to out_l - type None
):
    line_count = p_in_w.shape[0]
    # initialize the forward power from the incident laser spectrum.
    for line_index in range(line_count):
        work[line_index] = p_in_w[line_index]
    # visit rings in bus order so each receives the power transmitted by its predecessor.
    for bus_position in range(bus_order.shape[0]):
        ring_index = bus_order[bus_position]
        # apply bus propagation independently to each laser line.
        for line_index in range(line_count):
            # apply the segment's power transmission before the next ring receives the line.
            work[line_index] *= bus_t2[ring_index]
        physics_evaluate_ring_optical_outputs(
            ring_index,
            work,
            p1[ring_index],
            phi0,
            phi1,
            a0,
            a1,
            eta0,
            eta1,
            psi,
            k2_th,
            k2_dr,
            t_rt,
            rb,
            dphi_dlamres,
            two_level,
            use_tcmt,
            m_orders,
            with_slope,
            out_rl,
            out_r,
            work,
            complex_workspace,
            real_workspace,
        )
    physics_write_bus_output_and_returned_reflection_powers(p_in_w, bus_order, bus_t2, bus_t2_out, out_rl, out_l)
