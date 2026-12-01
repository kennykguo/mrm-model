# Combine the two data levels into port powers and absorbed power for one ring.
from __future__ import annotations

import math

from numba import njit

from mrm.plant.optical.fields import (
    physics_propagation_and_scatterer_coefficients,
)
from mrm.plant.optical.layout import (
    COMPLEX_WORKSPACE_ROW_INVERSE_QUARTER_RING_FIELD_PROPAGATION_FACTOR,
    COMPLEX_WORKSPACE_ROW_QUARTER_RING_FIELD_PROPAGATION_FACTOR,
    COMPLEX_WORKSPACE_ROW_SCATTERER_FIELD_REFLECTION_COEFFICIENT,
    COMPLEX_WORKSPACE_ROW_SCATTERER_FIELD_REFLECTION_ROUND_TRIP_PHASE_DERIVATIVE,
    REAL_WORKSPACE_LEVEL_ONE_RESPONSE_START_ROW,
    REAL_WORKSPACE_LEVEL_ZERO_RESPONSE_START_ROW,
    REAL_WORKSPACE_ROW_DROP_COUPLER_FIELD_CROSS_COUPLING,
    REAL_WORKSPACE_ROW_DROP_COUPLER_FIELD_SELF_COUPLING,
    REAL_WORKSPACE_ROW_ROUND_TRIP_FIELD_LOSS_EXPONENT,
    REAL_WORKSPACE_ROW_THROUGH_COUPLER_FIELD_CROSS_COUPLING,
    REAL_WORKSPACE_ROW_THROUGH_COUPLER_FIELD_SELF_COUPLING,
    RING_LINE_OUTPUT_ROW_ABSORBED_POWER,
    RING_LINE_OUTPUT_ROW_ABSORBED_POWER_ROUND_TRIP_PHASE_DERIVATIVE,
    RING_LINE_OUTPUT_ROW_CLOCKWISE_DROP_POWER,
    RING_LINE_OUTPUT_ROW_CLOCKWISE_STORED_ENERGY,
    RING_LINE_OUTPUT_ROW_COUNTERCLOCKWISE_ADD_PORT_POWER,
    RING_LINE_OUTPUT_ROW_COUNTERCLOCKWISE_STORED_ENERGY,
    RING_LINE_OUTPUT_ROW_INPUT_POWER,
    RING_LINE_OUTPUT_ROW_INTRINSIC_LOSS_POWER,
    RING_LINE_OUTPUT_ROW_LEVEL_ONE_CLOCKWISE_DROP_POWER,
    RING_LINE_OUTPUT_ROW_LEVEL_ONE_THROUGH_POWER,
    RING_LINE_OUTPUT_ROW_LEVEL_ZERO_CLOCKWISE_DROP_POWER,
    RING_LINE_OUTPUT_ROW_LEVEL_ZERO_THROUGH_POWER,
    RING_LINE_OUTPUT_ROW_REFLECTED_POWER,
    RING_LINE_OUTPUT_ROW_THROUGH_POWER,
    RING_OUTPUT_ROW_ABSORBED_POWER_RESONANCE_WAVELENGTH_DERIVATIVE,
    RING_OUTPUT_ROW_LEVEL_ONE_TOTAL_CLOCKWISE_DROP_POWER,
    RING_OUTPUT_ROW_LEVEL_ZERO_TOTAL_CLOCKWISE_DROP_POWER,
    RING_OUTPUT_ROW_TOTAL_ABSORBED_POWER,
    RING_OUTPUT_ROW_TOTAL_CLOCKWISE_DROP_POWER,
    RING_OUTPUT_ROW_TOTAL_INTRINSIC_LOSS_POWER,
    RING_RESPONSE_ROW_CLOCKWISE_DROP_POWER_FRACTION,
    RING_RESPONSE_ROW_CLOCKWISE_STORED_ENERGY_PER_INPUT_POWER,
    RING_RESPONSE_ROW_COUNT,
    RING_RESPONSE_ROW_COUNTERCLOCKWISE_ADD_PORT_POWER_FRACTION,
    RING_RESPONSE_ROW_COUNTERCLOCKWISE_STORED_ENERGY_PER_INPUT_POWER,
    RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION,
    RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION_ROUND_TRIP_PHASE_DERIVATIVE,
    RING_RESPONSE_ROW_REFLECTED_POWER_FRACTION,
    RING_RESPONSE_ROW_THROUGH_POWER_FRACTION,
    Complex128Matrix,
    Complex128Vector,
    ComplexWorkspace,
    Float64Matrix,
    Float64Vector,
    RealWorkspace,
    RingLineOutputs,
    RingOutputs,
    RingResponseBlock,
)
from mrm.plant.optical.wavelengths import (
    _validation_ring_workspace_buffers,
    solver_ring_fields_and_loss_phase_derivative_at_all_laser_wavelengths,
    solver_ring_fields_at_all_laser_wavelengths,
)


# calculate one ring's response at every laser line, for one data level and one input watt.
# exact optics uses the same scattering solve for zero and nonzero backscatter.
# with_d requests the loss phase slope.
# write res[RING_RESPONSE_*, line].
# port entries are power fractions, energy entries are J/W, and the loss slope is per radian.
# inputs are per-line phase/coupling/loss/delay rows - rbk contains that ring's per-order backscatter.
# complex_workspace and real_workspace are reusable workspaces, not physical outputs.
# also doing similar things to the things above.
# x
# build one data level's optical coefficients and fill the response per incident watt at each wavelength.
# axes - L = laser lines.
@njit(cache=True, error_model="numpy", _nrt=False)
def physics_evaluate_ring_response_per_input_watt(
    phi_row: Float64Vector,  # phi_row = phi (rad) - round-trip phase before adding coupler phase - type float64 ndarray, shape (L,)
    psi_row: Float64Vector,  # psi_row = psi (rad) - additional coupler phase - type float64 ndarray, shape (L,)
    k2t_row: Float64Vector,  # k2t_row = K_th^2 (1) - through-coupler power fraction - type float64 ndarray, shape (L,)
    k2d_row: Float64Vector,  # k2d_row = K_dr^2 (1) - drop-coupler power fraction - type float64 ndarray, shape (L,)
    a_row: Float64Vector,  # a_row = a (1) - retained round-trip field amplitude - type float64 ndarray, shape (L,)
    trt_row: Float64Vector,  # trt_row = T_rt (s) - round-trip group delay - type float64 ndarray, shape (L,)
    rbk: Complex128Vector,  # rbk = r_b (1) - complex round-trip backscatter coupling by resonance order - type complex128 ndarray, shape (backscatter_order_count,)
    use_tcmt: bool,  # use_tcmt = reserved flag (1) - must be false to preserve the compiled call layout - type bool scalar
    m_orders: int,  # m_orders = reserved count (1) - retained for existing call layouts - type int scalar
    with_d: bool,  # with_d = slope_enabled (1) - also calculate the intrinsic-loss phase slope - type bool scalar
    complex_workspace: ComplexWorkspace,  # complex_workspace = C_work (mixed units) - COMPLEX_WORKSPACE_* factors, fields, and field phase slopes - type complex128 ndarray, capacity at least (8, L)
    real_workspace: RealWorkspace,  # real_workspace = F_work (mixed units) - REAL_WORKSPACE_* factors, powers, slopes, and RING_RESPONSE_* response blocks - type float64 ndarray, capacity at least (27, L)
    res: RingResponseBlock,  # res = R_opt (mixed units) - RING_RESPONSE_* power fractions (1), energies (J/W), and loss slope (1/rad) - type float64 ndarray, capacity at least (8, L)
) -> (
    None  # return = None - fill res with powers and energies normalized to one incident watt - type None
):
    line_count = phi_row.shape[0]
    # this workspace stores the exact ring response. the archived approximation uses a different model.
    if use_tcmt:
        raise ValueError("TCMT is archived - use exact ring optics")
    _validation_ring_workspace_buffers(
        line_count,
        complex_workspace,
        real_workspace,
        trt_row,
        res,
    )
    # assemble propagation and coupler coefficients for one wavelength at a time.
    for line_index in range(line_count):
        # solving a_rt = exp(-xi) gives the field loss exponent used for fractional ring segments.
        round_trip_field_loss_exponent = -math.log(a_row[line_index])
        real_workspace[REAL_WORKSPACE_ROW_ROUND_TRIP_FIELD_LOSS_EXPONENT, line_index] = round_trip_field_loss_exponent
        # take square roots to convert coupler power fractions into field amplitudes.
        real_workspace[REAL_WORKSPACE_ROW_THROUGH_COUPLER_FIELD_SELF_COUPLING, line_index] = math.sqrt(
            1.0 - k2t_row[line_index]
        )
        # take the positive square root of transferred power fraction to get the through coupler's cross-field magnitude.
        real_workspace[REAL_WORKSPACE_ROW_THROUGH_COUPLER_FIELD_CROSS_COUPLING, line_index] = math.sqrt(
            k2t_row[line_index]
        )
        # the retained drop-coupler field magnitude is the square root of its retained power fraction.
        real_workspace[REAL_WORKSPACE_ROW_DROP_COUPLER_FIELD_SELF_COUPLING, line_index] = math.sqrt(
            1.0 - k2d_row[line_index]
        )
        # the drop coupler's cross-field magnitude is the square root of the transferred fraction.
        real_workspace[REAL_WORKSPACE_ROW_DROP_COUPLER_FIELD_CROSS_COUPLING, line_index] = math.sqrt(k2d_row[line_index])
        # store the calculated coefficients in the rows consumed by the ring solve.
        (
            quarter_propagation,
            inverse_quarter_propagation,
            scatterer_reflection,
            d_scatterer_reflection_dphi,
        ) = physics_propagation_and_scatterer_coefficients(phi_row[line_index] + psi_row[line_index], rbk, round_trip_field_loss_exponent)
        complex_workspace[COMPLEX_WORKSPACE_ROW_QUARTER_RING_FIELD_PROPAGATION_FACTOR, line_index] = quarter_propagation
        complex_workspace[COMPLEX_WORKSPACE_ROW_INVERSE_QUARTER_RING_FIELD_PROPAGATION_FACTOR, line_index] = (
            inverse_quarter_propagation
        )
        complex_workspace[COMPLEX_WORKSPACE_ROW_SCATTERER_FIELD_REFLECTION_COEFFICIENT, line_index] = scatterer_reflection
        complex_workspace[COMPLEX_WORKSPACE_ROW_SCATTERER_FIELD_REFLECTION_ROUND_TRIP_PHASE_DERIVATIVE, line_index] = (
            d_scatterer_reflection_dphi
        )
    # the thermal solver also needs the phase derivative when it requests a slope.
    if with_d:
        solver_ring_fields_and_loss_phase_derivative_at_all_laser_wavelengths(line_count, complex_workspace, real_workspace, trt_row, res)
    else:
        # the power-only solve needs the circulating fields and energies at each laser line.
        solver_ring_fields_at_all_laser_wavelengths(line_count, complex_workspace, real_workspace, trt_row, res)

# one ring at every line (used by the bus and the self-heating solve)


# evaluate one ring at every laser wavelength and write its optical outputs.
# scale the response per input watt by the power arriving at this ring.
# average binary data levels with p1 when two_level is enabled, or use level zero alone.
# write powers and stored energies by wavelength to out_rl, and summed powers to out_r.
# write through power to p_thru for the next ring - p_thru may share storage with pin.
# with_slope also writes absorbed-power derivatives with respect to phase and resonance wavelength.
# update only ring k and reuse the supplied workspaces.
# x
# scale a ring's two data-level responses by incident power and symbol probability to find its output powers and heat.
# axes - N = physical rings, L = laser lines.
@njit(cache=True, error_model="numpy", _nrt=False)
def physics_evaluate_ring_optical_outputs(
    k: int,  # k = k (1) - physical ring index - type int scalar
    pin: Float64Vector,  # pin = P_in,k (W) - power delivered to this ring per laser line - type float64 ndarray, shape (L,)
    p1: float,  # p1 = p_1 (1) - probability of data level one - type float scalar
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
    p_thru: Float64Vector,  # p_thru = P_through (W) - per-line power sent toward the next ring - type float64 ndarray, shape (L,)
    complex_workspace: ComplexWorkspace,  # complex_workspace = C_work (mixed units) - COMPLEX_WORKSPACE_* factors, fields, and field phase slopes - type complex128 ndarray, capacity at least (8, L)
    real_workspace: RealWorkspace,  # real_workspace = F_work (mixed units) - REAL_WORKSPACE_* factors, powers, slopes, and RING_RESPONSE_* response blocks - type float64 ndarray, capacity at least (27, L)
) -> (
    None  # return = None - write per-line quantities to out_rl, ring totals to out_r and downstream powers to p_thru - type None
):
    line_count = pin.shape[0]
    ring_backscatter = rb[k]
    # keep the two data-level responses in separate blocks of the real workspace.
    level0_response = real_workspace[
        REAL_WORKSPACE_LEVEL_ZERO_RESPONSE_START_ROW : REAL_WORKSPACE_LEVEL_ZERO_RESPONSE_START_ROW
        + RING_RESPONSE_ROW_COUNT
    ]
    level1_response = real_workspace[
        REAL_WORKSPACE_LEVEL_ONE_RESPONSE_START_ROW : REAL_WORKSPACE_LEVEL_ONE_RESPONSE_START_ROW
        + RING_RESPONSE_ROW_COUNT
    ]
    # solve the response per input watt at data level zero.
    physics_evaluate_ring_response_per_input_watt(
        phi0[k],
        psi[k],
        k2_th[k],
        k2_dr[k],
        a0[k],
        t_rt[k],
        ring_backscatter,
        use_tcmt,
        m_orders,
        with_slope,
        complex_workspace,
        real_workspace,
        level0_response,
    )
    # solve data level one only when binary modulation is enabled.
    if two_level:
        physics_evaluate_ring_response_per_input_watt(
            phi1[k],
            psi[k],
            k2_th[k],
            k2_dr[k],
            a1[k],
            t_rt[k],
            ring_backscatter,
            use_tcmt,
            m_orders,
            with_slope,
            complex_workspace,
            real_workspace,
            level1_response,
        )
        one_probability = p1
    else:
        # a static ring spends all its time at level zero.
        one_probability = 0.0
    zero_probability = 1.0 - one_probability  # NRZ weights - q1 of the time at level 1, q0 at level 0
    total_drop_power_w = 0.0  # sums over the lines - drop, absorbed, loss, drop at level 1 and at level 0
    total_absorbed_power_w = 0.0
    total_lost_power_w = 0.0
    level1_drop_power_w = 0.0
    level0_drop_power_w = 0.0
    d_absorbed_power_d_resonance_wavelength = 0.0
    # scale each wavelength response to its actual input power and average the data levels.
    for line_index in range(line_count):
        input_power_w = pin[line_index]
        # use the level-zero response for both levels when binary modulation is disabled.
        if two_level:
            level1_through_fraction = level1_response[RING_RESPONSE_ROW_THROUGH_POWER_FRACTION, line_index]
            level1_drop_fraction = level1_response[
                RING_RESPONSE_ROW_CLOCKWISE_DROP_POWER_FRACTION, line_index
            ]
            level1_add_fraction = level1_response[
                RING_RESPONSE_ROW_COUNTERCLOCKWISE_ADD_PORT_POWER_FRACTION, line_index
            ]
            level1_reflection_fraction = level1_response[
                RING_RESPONSE_ROW_REFLECTED_POWER_FRACTION, line_index
            ]
            level1_loss_fraction = level1_response[
                RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION, line_index
            ]
            level1_cw_energy_per_power = level1_response[
                RING_RESPONSE_ROW_CLOCKWISE_STORED_ENERGY_PER_INPUT_POWER, line_index
            ]
            # include the counterclockwise energy when weighting both data levels.
            level1_ccw_energy_per_power = level1_response[
                RING_RESPONSE_ROW_COUNTERCLOCKWISE_STORED_ENERGY_PER_INPUT_POWER, line_index
            ]
            d_level1_loss_fraction_dphi = level1_response[
                RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION_ROUND_TRIP_PHASE_DERIVATIVE, line_index
            ]
            level1_absorbed_share_of_loss = eta1[k, line_index]
        else:
            # reuse the static solution for the second set of output fields.
            level1_through_fraction = level0_response[RING_RESPONSE_ROW_THROUGH_POWER_FRACTION, line_index]
            level1_drop_fraction = level0_response[
                RING_RESPONSE_ROW_CLOCKWISE_DROP_POWER_FRACTION, line_index
            ]
            level1_add_fraction = level0_response[
                RING_RESPONSE_ROW_COUNTERCLOCKWISE_ADD_PORT_POWER_FRACTION, line_index
            ]
            level1_reflection_fraction = level0_response[
                RING_RESPONSE_ROW_REFLECTED_POWER_FRACTION, line_index
            ]
            level1_loss_fraction = level0_response[
                RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION, line_index
            ]
            level1_cw_energy_per_power = level0_response[
                RING_RESPONSE_ROW_CLOCKWISE_STORED_ENERGY_PER_INPUT_POWER, line_index
            ]
            # a single optical data level supplies both entries of the binary average.
            level1_ccw_energy_per_power = level0_response[
                RING_RESPONSE_ROW_COUNTERCLOCKWISE_STORED_ENERGY_PER_INPUT_POWER, line_index
            ]
            d_level1_loss_fraction_dphi = level0_response[
                RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION_ROUND_TRIP_PHASE_DERIVATIVE, line_index
            ]
            level1_absorbed_share_of_loss = eta0[k, line_index]
        level0_through_fraction = level0_response[RING_RESPONSE_ROW_THROUGH_POWER_FRACTION, line_index]
        level0_drop_fraction = level0_response[RING_RESPONSE_ROW_CLOCKWISE_DROP_POWER_FRACTION, line_index]
        level0_absorbed_share_of_loss = eta0[k, line_index]
        out_rl[RING_LINE_OUTPUT_ROW_INPUT_POWER, k, line_index] = input_power_w
        # weight the through-port power fractions by data probability and scale by incident watts.
        out_rl[RING_LINE_OUTPUT_ROW_THROUGH_POWER, k, line_index] = input_power_w * (
            one_probability * level1_through_fraction + zero_probability * level0_through_fraction
        )
        # convert each unit-input port response to watts using the incident line power.
        out_rl[RING_LINE_OUTPUT_ROW_CLOCKWISE_DROP_POWER, k, line_index] = input_power_w * (
            one_probability * level1_drop_fraction + zero_probability * level0_drop_fraction
        )
        # multiply incident watts by the probability-weighted add-port power fractions.
        out_rl[RING_LINE_OUTPUT_ROW_COUNTERCLOCKWISE_ADD_PORT_POWER, k, line_index] = input_power_w * (
            one_probability * level1_add_fraction
            + zero_probability
            * level0_response[RING_RESPONSE_ROW_COUNTERCLOCKWISE_ADD_PORT_POWER_FRACTION, line_index]
        )
        # multiply incident watts by the probability-weighted reflected power fractions.
        out_rl[RING_LINE_OUTPUT_ROW_REFLECTED_POWER, k, line_index] = input_power_w * (
            one_probability * level1_reflection_fraction
            + zero_probability * level0_response[RING_RESPONSE_ROW_REFLECTED_POWER_FRACTION, line_index]
        )
        # weight each level's intrinsic loss fraction by its probability before converting to watts.
        out_rl[RING_LINE_OUTPUT_ROW_INTRINSIC_LOSS_POWER, k, line_index] = input_power_w * (
            one_probability * level1_loss_fraction
            + zero_probability * level0_response[RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION, line_index]
        )
        # multiply each level's lost power by its absorbed share before averaging the heat input.
        out_rl[RING_LINE_OUTPUT_ROW_ABSORBED_POWER, k, line_index] = input_power_w * (
            one_probability * level1_absorbed_share_of_loss * level1_loss_fraction
            + zero_probability
            * level0_absorbed_share_of_loss
            * level0_response[RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION, line_index]
        )
        # weight each level's clockwise energy per incident watt, then scale by incident power.
        out_rl[RING_LINE_OUTPUT_ROW_CLOCKWISE_STORED_ENERGY, k, line_index] = input_power_w * (
            one_probability * level1_cw_energy_per_power
            + zero_probability
            * level0_response[RING_RESPONSE_ROW_CLOCKWISE_STORED_ENERGY_PER_INPUT_POWER, line_index]
        )
        # convert reverse-wave energy per input watt to joules at the actual incident power.
        out_rl[RING_LINE_OUTPUT_ROW_COUNTERCLOCKWISE_STORED_ENERGY, k, line_index] = input_power_w * (
            one_probability * level1_ccw_energy_per_power
            + zero_probability
            * level0_response[RING_RESPONSE_ROW_COUNTERCLOCKWISE_STORED_ENERGY_PER_INPUT_POWER, line_index]
        )
        # multiply the selected level's through fraction by incident watts to retain its separate signal level.
        out_rl[RING_LINE_OUTPUT_ROW_LEVEL_ONE_THROUGH_POWER, k, line_index] = (
            input_power_w * level1_through_fraction
        )
        # multiply the selected level's through fraction by incident watts to retain its separate signal level.
        out_rl[RING_LINE_OUTPUT_ROW_LEVEL_ZERO_THROUGH_POWER, k, line_index] = (
            input_power_w * level0_through_fraction
        )
        # multiply the selected level's clockwise drop fraction by incident watts.
        out_rl[RING_LINE_OUTPUT_ROW_LEVEL_ONE_CLOCKWISE_DROP_POWER, k, line_index] = (
            input_power_w * level1_drop_fraction
        )
        # multiply the selected level's clockwise drop fraction by incident watts.
        out_rl[RING_LINE_OUTPUT_ROW_LEVEL_ZERO_CLOCKWISE_DROP_POWER, k, line_index] = (
            input_power_w * level0_drop_fraction
        )
        # convert the absorbed-power phase derivative to a resonance-wavelength derivative.
        if with_slope:
            # weight the absorption slopes at fixed incident power to obtain watts per radian.
            d_absorbed_power_dphi = input_power_w * (
                one_probability * level1_absorbed_share_of_loss * d_level1_loss_fraction_dphi
                + zero_probability
                * level0_absorbed_share_of_loss
                * level0_response[
                    RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION_ROUND_TRIP_PHASE_DERIVATIVE, line_index
                ]
            )
            out_rl[RING_LINE_OUTPUT_ROW_ABSORBED_POWER_ROUND_TRIP_PHASE_DERIVATIVE, k, line_index] = (
                d_absorbed_power_dphi
            )
            # chain rule through phase phi - dP/dlambda = (dP/dphi)*(dphi/dlambda) for each laser line.
            d_absorbed_power_d_resonance_wavelength += d_absorbed_power_dphi * dphi_dlamres[k, line_index]
        else:
            # clear the slope row when the caller requests only powers and energies.
            out_rl[RING_LINE_OUTPUT_ROW_ABSORBED_POWER_ROUND_TRIP_PHASE_DERIVATIVE, k, line_index] = 0.0
        # sum clockwise drop watts across wavelengths.
        total_drop_power_w += out_rl[RING_LINE_OUTPUT_ROW_CLOCKWISE_DROP_POWER, k, line_index]
        # sum the heat-producing optical power across wavelengths.
        total_absorbed_power_w += out_rl[RING_LINE_OUTPUT_ROW_ABSORBED_POWER, k, line_index]
        # sum all intrinsic optical losses across wavelengths.
        total_lost_power_w += out_rl[RING_LINE_OUTPUT_ROW_INTRINSIC_LOSS_POWER, k, line_index]
        # accumulate monitor drop power over all illuminated lines for this data level.
        level1_drop_power_w += input_power_w * level1_drop_fraction
        # accumulate level-zero clockwise drop watts before averaging the two data levels.
        level0_drop_power_w += input_power_w * level0_drop_fraction
        # the through port supplies the bus input for the next ring.
        p_thru[line_index] = out_rl[RING_LINE_OUTPUT_ROW_THROUGH_POWER, k, line_index]
    # save this ring's totals across all laser wavelengths.
    out_r[RING_OUTPUT_ROW_TOTAL_CLOCKWISE_DROP_POWER, k] = total_drop_power_w
    out_r[RING_OUTPUT_ROW_TOTAL_ABSORBED_POWER, k] = total_absorbed_power_w
    out_r[RING_OUTPUT_ROW_TOTAL_INTRINSIC_LOSS_POWER, k] = total_lost_power_w
    out_r[RING_OUTPUT_ROW_LEVEL_ONE_TOTAL_CLOCKWISE_DROP_POWER, k] = level1_drop_power_w
    out_r[RING_OUTPUT_ROW_LEVEL_ZERO_TOTAL_CLOCKWISE_DROP_POWER, k] = level0_drop_power_w
    out_r[RING_OUTPUT_ROW_ABSORBED_POWER_RESONANCE_WAVELENGTH_DERIVATIVE, k] = (
        d_absorbed_power_d_resonance_wavelength
    )

# calculate absorbed power and its resonance-wavelength slope for one ring.
# hold its input power fixed - upstream rings have already set that power.
# average binary levels, then sum every line and travelling direction.
# return power in W and slope in W/m.
# couplings, attenuation, and absorbed-loss fractions stay fixed during this derivative - phase changes with resonance wavelength.
# this is the slope used by the thermal solver.
# absorbed power sensitivity calculation
# (todo) maybe wrap things in enums to make it easier to understand what's going on clearly?
# x
# sum the heat from all incident lines and calculate its sensitivity to a shift in the ring's resonance.
# axes - N = physical rings, L = laser lines.
@njit(cache=True, error_model="numpy", _nrt=False)
def physics_evaluate_ring_absorbed_power_and_resonance_wavelength_derivative(
    k: int,  # k = k (1) - physical ring index - type int scalar
    pin: Float64Vector,  # pin = P_in,k (W) - power delivered to this ring per laser line - type float64 ndarray, shape (L,)
    p1: float,  # p1 = p_1 (1) - probability of data level one - type float scalar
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
    complex_workspace: ComplexWorkspace,  # complex_workspace = C_work (mixed units) - COMPLEX_WORKSPACE_* factors, fields, and field phase slopes - type complex128 ndarray, capacity at least (8, L)
    real_workspace: RealWorkspace,  # real_workspace = F_work (mixed units) - REAL_WORKSPACE_* factors, powers, slopes, and RING_RESPONSE_* response blocks - type float64 ndarray, capacity at least (27, L)
) -> tuple[
    float,  # return[0] = P_abs (W) - total absorbed power of ring k - type float scalar
    float,  # return[1] = dP_abs/dlambda_r (W/m) - rigid resonance-shift derivative - type float scalar
]:
    line_count = pin.shape[0]
    ring_backscatter = rb[k]
    # use distinct views so the two data-level responses can be averaged after both solves.
    level0_response = real_workspace[
        REAL_WORKSPACE_LEVEL_ZERO_RESPONSE_START_ROW : REAL_WORKSPACE_LEVEL_ZERO_RESPONSE_START_ROW
        + RING_RESPONSE_ROW_COUNT
    ]
    level1_response = real_workspace[
        REAL_WORKSPACE_LEVEL_ONE_RESPONSE_START_ROW : REAL_WORKSPACE_LEVEL_ONE_RESPONSE_START_ROW
        + RING_RESPONSE_ROW_COUNT
    ]
    physics_evaluate_ring_response_per_input_watt(
        phi0[k],
        psi[k],
        k2_th[k],
        k2_dr[k],
        a0[k],
        t_rt[k],
        ring_backscatter,
        use_tcmt,
        m_orders,
        True,
        complex_workspace,
        real_workspace,
        level0_response,
    )
    one_probability = 0.0
    # a second data level adds another optical response to the absorption average.
    if two_level:
        physics_evaluate_ring_response_per_input_watt(
            phi1[k],
            psi[k],
            k2_th[k],
            k2_dr[k],
            a1[k],
            t_rt[k],
            ring_backscatter,
            use_tcmt,
            m_orders,
            True,
            complex_workspace,
            real_workspace,
            level1_response,
        )
        one_probability = p1
    # complementary probabilities weight the two optical data states.
    zero_probability = 1.0 - one_probability
    absorbed_power_w = 0.0
    d_absorbed_power_d_resonance_wavelength = 0.0
    # sum absorption across laser lines because each line heats the same ring.
    for line_index in range(line_count):
        # multiply intrinsic loss by the share that turns into heat at data level zero.
        absorbed_input_fraction = (
            zero_probability
            * eta0[k, line_index]
            * level0_response[RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION, line_index]
        )
        # the level-zero loss slope contributes in proportion to its probability and absorbed loss share eta.
        d_absorbed_fraction_dphi = (
            zero_probability
            * eta0[k, line_index]
            * level0_response[
                RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION_ROUND_TRIP_PHASE_DERIVATIVE, line_index
            ]
        )
        # weight both absorption slopes with the same probabilities as the corresponding powers.
        if two_level:
            # add the heat contribution from data level one with its occurrence probability.
            absorbed_input_fraction += (
                one_probability
                * eta1[k, line_index]
                * level1_response[RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION, line_index]
            )
            # add the level-one loss slope with its probability and absorbed loss share eta.
            d_absorbed_fraction_dphi += (
                one_probability
                * eta1[k, line_index]
                * level1_response[
                    RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION_ROUND_TRIP_PHASE_DERIVATIVE, line_index
                ]
            )
        # scale the absorbed fraction by incident watts and sum heat from all lines.
        absorbed_power_w += pin[line_index] * absorbed_input_fraction
        # chain rule through phase phi - scale the fraction slope per radian by watts and by radians per metre of resonance shift.
        d_absorbed_power_d_resonance_wavelength += (
            pin[line_index] * d_absorbed_fraction_dphi * dphi_dlamres[k, line_index]
        )
    return (
        absorbed_power_w,
        d_absorbed_power_d_resonance_wavelength,
    )
