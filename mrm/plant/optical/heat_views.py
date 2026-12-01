# Expose typed views of the packed optical inputs, outputs and scratch arrays.
from __future__ import annotations

import numpy as np
from numba import njit

from mrm.plant.optical.layout import (
    COMPLEX_WORKSPACE_ROW_COUNT,
    LASER_LINE_OUTPUT_ROW_COUNT,
    REAL_WORKSPACE_ROW_COUNT,
    RING_LINE_OUTPUT_ROW_COUNT,
    RING_OUTPUT_ROW_COUNT,
    SELF_HEATING_HEADER_FIXED_FIELD_COUNT,
    SELF_HEATING_HEADER_INDEX_BACKSCATTER_COEFFICIENTS_OFFSET,
    SELF_HEATING_HEADER_INDEX_BACKSCATTER_ORDER_COUNT,
    SELF_HEATING_HEADER_INDEX_BUS_INPUT_POWER_OFFSET,
    SELF_HEATING_HEADER_INDEX_BUS_OUTPUT_SEGMENT_TRANSMISSION_OFFSET,
    SELF_HEATING_HEADER_INDEX_COMPLEX_WORKSPACE_OFFSET,
    SELF_HEATING_HEADER_INDEX_CURRENT_RING_INPUT_POWER_OFFSET,
    SELF_HEATING_HEADER_INDEX_FAR_LINE_HOLD_ENABLED_FLAG,
    SELF_HEATING_HEADER_INDEX_LASER_LINE_COUNT,
    SELF_HEATING_HEADER_INDEX_LASER_LINE_OUTPUTS_OFFSET,
    SELF_HEATING_HEADER_INDEX_REAL_WORKSPACE_OFFSET,
    SELF_HEATING_HEADER_INDEX_RING_COUNT,
    SELF_HEATING_HEADER_INDEX_RING_LINE_OUTPUTS_OFFSET,
    SELF_HEATING_HEADER_INDEX_RING_LINE_PARAMETER_BLOCK_OFFSET,
    SELF_HEATING_HEADER_INDEX_RING_OUTPUTS_OFFSET,
    SELF_HEATING_HEADER_INDEX_RING_PARAMETER_BLOCK_OFFSET,
    SELF_HEATING_RING_LINE_ROW_COUNT,
    SELF_HEATING_RING_LINE_ROW_COUPLER_PHASE,
    SELF_HEATING_RING_LINE_ROW_DROP_COUPLER_POWER_COUPLING,
    SELF_HEATING_RING_LINE_ROW_LEVEL_ONE_ABSORBED_SHARE_OF_INTRINSIC_LOSS,
    SELF_HEATING_RING_LINE_ROW_LEVEL_ONE_CURRENT_ROUND_TRIP_PHASE,
    SELF_HEATING_RING_LINE_ROW_LEVEL_ONE_REFERENCE_ROUND_TRIP_PHASE,
    SELF_HEATING_RING_LINE_ROW_LEVEL_ONE_ROUND_TRIP_FIELD_TRANSMISSION,
    SELF_HEATING_RING_LINE_ROW_LEVEL_ZERO_ABSORBED_SHARE_OF_INTRINSIC_LOSS,
    SELF_HEATING_RING_LINE_ROW_LEVEL_ZERO_CURRENT_ROUND_TRIP_PHASE,
    SELF_HEATING_RING_LINE_ROW_LEVEL_ZERO_REFERENCE_ROUND_TRIP_PHASE,
    SELF_HEATING_RING_LINE_ROW_LEVEL_ZERO_ROUND_TRIP_FIELD_TRANSMISSION,
    SELF_HEATING_RING_LINE_ROW_PHASE_RESONANCE_WAVELENGTH_DERIVATIVE,
    SELF_HEATING_RING_LINE_ROW_ROUND_TRIP_GROUP_DELAY,
    SELF_HEATING_RING_LINE_ROW_THROUGH_COUPLER_POWER_COUPLING,
    SELF_HEATING_RING_ROW_BUS_SEGMENT_POWER_TRANSMISSION,
    SELF_HEATING_RING_ROW_COUNT,
    SELF_HEATING_RING_ROW_PROBABILITY_OF_ONE,
    SELF_HEATING_RING_ROW_REFERENCE_TEMPERATURE,
    SELF_HEATING_RING_ROW_REFERENCE_THERMAL_TUNING_SLOPE,
    SELF_HEATING_RING_ROW_RELATIVE_THERMAL_TUNING_CURVATURE,
    SELF_HEATING_VIEW_FIELD_NAMES,
    SELF_HEATING_VIEW_INDEX_BUS_POSITIONS_BY_RING,
    Complex128Matrix,
    ComplexWorkspace,
    Float64Matrix,
    Float64Tensor,
    Float64Vector,
    Int64Vector,
    LaserLineOutputs,
    PackedOpticalIndices,
    PackedOpticalValues,
    RealWorkspace,
    RingLineOutputs,
    RingOutputs,
)

# self-heating adapter - packed layout
# the self-heating solve (mrm.plant.selfheat.solver_coupled_temperatures_for_world) walks the rings in bus order.
# for ring k it calls
# pabs_fn(t, k, packed_f, packed_i) -> (P_abs [W], dP_abs/dT [W/K])
# at every trial temperature t [K] of its Newton solve, and commit_fn(t, k, packed_f, packed_i) once ring k is solved.
# `physics_absorbed_power_at_trial_temperature` and `physics_commit_optics_at_solved_temperature` are these two functions for the exact ring.
# temperature enters only as a rigid shift of each ring's resonance comb.
# the law is the thermo-optic relation R1 of mrm/params/relations.py to second order (the same law as selfheat.physics_lorentzian_absorption_and_temperature_slope) -
# lambda_res,k(T) - lambda_res,k(T_ref) = s0_k [dT + beta_k dT^2/2],     dT = T - T_ref,k
# so the phase at line l is phi_kl(T) = phi_kl(T_ref) + (dphi/dlambda_res)_kl * that shift (`physics_phase_sensitivity_to_resonance_shift`).
# K^2, a_rt and eta are held at the values that the plant writes for the substep.
# evaluate a_rt and eta at the previous ring temperature.
# their roughly 1e-3/K temperature dependence is delayed by one substep.
# differentiate absorbed power while holding those values fixed.
# the root solver therefore uses the exact derivative of this frozen-parameter step.
# layout.
# packed_i holds the sizes, flags and block offsets SELF_HEATING_HEADER_* below, then bus_order (N,) and the bus position of every ring (N,).
# packed_f holds the blocks.
# store ring-line fields in one contiguous (SELF_HEATING_RING_LINE_ROW_COUNT, N, L) block.
# store ring-only fields in one contiguous (SELF_HEATING_RING_ROW_COUNT, N) block.
# each evaluation needs only a few shared views.
# a Numba reshape costs about 27 ns and a slice about 1 ns in the measured configuration.
# `packing_build_self_heating_optical_state` builds the arrays of one world.
# for a batch, stack them with np.stack - every world of a bank has the same layout, and the length is even, so the complex views stay 16-byte aligned.


# read views of bus input, current ring input, thermal/optical rows, backscatter, and workspaces.
# the views share packed_f storage.
# N is the ring count, L the line count, and M_b the number of backscatter orders.
# do not allocate copies inside the compiled thermal solve.
# x
# axes - N = physical rings, L = laser lines.
@njit(cache=True, inline="always")
def packing_view_self_heating_optical_inputs(
    packed_f: PackedOpticalValues,  # packed_f = optics_state (mixed units) - SELF_HEATING_HEADER_* blocks with SELF_HEATING_RING_ROW_*, SELF_HEATING_RING_LINE_ROW_*, and cache field units - type float64 ndarray, shape (packed_value_count,)
    packed_i: PackedOpticalIndices,  # packed_i = offsets (1) - SELF_HEATING_HEADER_* counts, flags, and packed-array positions - type int64 ndarray, shape (packed_index_count,)
) -> tuple[
    Float64Vector,  # bus_input_power_w = P_in (W) - bus input power by laser line - type float64 ndarray, shape (L,)
    Float64Vector,  # current_ring_input_power_w = P_current (W) - forward-pass input to the current ring - type float64 ndarray, shape (L,)
    Float64Matrix,  # ring_rows = R_ring (mixed units) - SELF_HEATING_RING_ROW_* parameter fields - type float64 ndarray, shape (5, N)
    Float64Tensor,  # line_rows = R_line (mixed units) - SELF_HEATING_RING_LINE_ROW_* parameter and phase fields - type float64 ndarray, shape (13, N, L)
    Complex128Matrix,  # rb = r_b (1) - complex round-trip backscatter by ring and order - type complex128 ndarray, shape (N, backscatter_order_count)
    ComplexWorkspace,  # complex_workspace = C_work (mixed units) - COMPLEX_WORKSPACE_* field layout - type complex128 ndarray, capacity at least (8, L)
    RealWorkspace,  # real_workspace = F_work (mixed units) - REAL_WORKSPACE_* field layout - type float64 ndarray, capacity at least (27, L)
]:
    # the packed state must describe a full optical solve for every laser line.
    if packed_i[SELF_HEATING_HEADER_INDEX_FAR_LINE_HOLD_ENABLED_FLAG] != 0:
        raise ValueError("far-line hold is retired - use the general ring calculation")
    ring_count = packed_i[SELF_HEATING_HEADER_INDEX_RING_COUNT]
    line_count = packed_i[SELF_HEATING_HEADER_INDEX_LASER_LINE_COUNT]
    backscatter_order_count = packed_i[SELF_HEATING_HEADER_INDEX_BACKSCATTER_ORDER_COUNT]
    block_offset = packed_i[SELF_HEATING_HEADER_INDEX_BUS_INPUT_POWER_OFFSET]
    # slice the incident laser spectrum from the flat state using its offset and line count.
    bus_input_power_w = packed_f[block_offset : block_offset + line_count]
    # locate the live spectrum incident on the ring being solved.
    block_offset = packed_i[SELF_HEATING_HEADER_INDEX_CURRENT_RING_INPUT_POWER_OFFSET]
    current_ring_input_power_w = packed_f[block_offset : block_offset + line_count]
    block_offset = packed_i[SELF_HEATING_HEADER_INDEX_RING_PARAMETER_BLOCK_OFFSET]
    ring_rows = packed_f[block_offset : block_offset + SELF_HEATING_RING_ROW_COUNT * ring_count].reshape(
        (SELF_HEATING_RING_ROW_COUNT, ring_count)
    )
    block_offset = packed_i[SELF_HEATING_HEADER_INDEX_RING_LINE_PARAMETER_BLOCK_OFFSET]
    line_rows = packed_f[
        block_offset : block_offset + SELF_HEATING_RING_LINE_ROW_COUNT * ring_count * line_count
    ].reshape((SELF_HEATING_RING_LINE_ROW_COUNT, ring_count, line_count))
    # recover complex backscatter amplitudes from their packed storage.
    block_offset = packed_i[SELF_HEATING_HEADER_INDEX_BACKSCATTER_COEFFICIENTS_OFFSET]
    rb = (
        packed_f[block_offset : block_offset + 2 * ring_count * backscatter_order_count]
        .view(np.complex128)
        .reshape((ring_count, backscatter_order_count))
    )
    block_offset = packed_i[SELF_HEATING_HEADER_INDEX_COMPLEX_WORKSPACE_OFFSET]
    complex_workspace = (
        packed_f[block_offset : block_offset + 2 * COMPLEX_WORKSPACE_ROW_COUNT * line_count]
        .view(np.complex128)
        .reshape((COMPLEX_WORKSPACE_ROW_COUNT, line_count))
    )
    block_offset = packed_i[SELF_HEATING_HEADER_INDEX_REAL_WORKSPACE_OFFSET]
    real_workspace = packed_f[block_offset : block_offset + REAL_WORKSPACE_ROW_COUNT * line_count].reshape(
        (REAL_WORKSPACE_ROW_COUNT, line_count)
    )
    # return views into the packed state so trial solves share the same scratch buffers.
    return (
        bus_input_power_w,
        current_ring_input_power_w,
        ring_rows,
        line_rows,
        rb,
        complex_workspace,
        real_workspace,
    )

# read shared views of packed outputs - per ring/line, per ring, and per laser line.
# x
# axes - N = physical rings, L = laser lines.
@njit(cache=True, inline="always")
def packing_view_self_heating_optical_outputs(
    packed_f: PackedOpticalValues,  # packed_f = optics_state (mixed units) - SELF_HEATING_HEADER_* blocks with SELF_HEATING_RING_ROW_*, SELF_HEATING_RING_LINE_ROW_*, and cache field units - type float64 ndarray, shape (packed_value_count,)
    packed_i: PackedOpticalIndices,  # packed_i = offsets (1) - SELF_HEATING_HEADER_* counts, flags, and packed-array positions - type int64 ndarray, shape (packed_index_count,)
) -> tuple[
    RingLineOutputs,  # ring_line_outputs = Y_ring,line (mixed units) - RING_LINE_OUTPUT_* powers (W), energies (J), and slope (W/rad) - type float64 ndarray, shape (16, N, L)
    RingOutputs,  # ring_outputs = Y_ring (mixed units) - RING_OUTPUT_* powers (W) and slope (W/m) - type float64 ndarray, shape (6, N)
    LaserLineOutputs,  # line_outputs = Y_line (mixed units) - LASER_LINE_OUTPUT_* powers (W) and relative error bound (1) - type float64 ndarray, shape (3, L)
]:
    ring_count = packed_i[SELF_HEATING_HEADER_INDEX_RING_COUNT]
    line_count = packed_i[SELF_HEATING_HEADER_INDEX_LASER_LINE_COUNT]
    block_offset = packed_i[SELF_HEATING_HEADER_INDEX_RING_LINE_OUTPUTS_OFFSET]
    # reshape the flat storage into output field, physical ring and laser-line axes.
    ring_line_outputs = packed_f[
        block_offset : block_offset + RING_LINE_OUTPUT_ROW_COUNT * ring_count * line_count
    ].reshape((RING_LINE_OUTPUT_ROW_COUNT, ring_count, line_count))
    block_offset = packed_i[SELF_HEATING_HEADER_INDEX_RING_OUTPUTS_OFFSET]
    ring_outputs = packed_f[block_offset : block_offset + RING_OUTPUT_ROW_COUNT * ring_count].reshape(
        (RING_OUTPUT_ROW_COUNT, ring_count)
    )
    # the per-line block stores bank-level outputs after the final ring.
    block_offset = packed_i[SELF_HEATING_HEADER_INDEX_LASER_LINE_OUTPUTS_OFFSET]
    line_outputs = packed_f[block_offset : block_offset + LASER_LINE_OUTPUT_ROW_COUNT * line_count].reshape(
        (LASER_LINE_OUTPUT_ROW_COUNT, line_count)
    )
    return (
        ring_line_outputs,
        ring_outputs,
        line_outputs,
    )

assert len(SELF_HEATING_VIEW_FIELD_NAMES) == SELF_HEATING_VIEW_INDEX_BUS_POSITIONS_BY_RING + 1  # one name per view

# expose named positions in the packed optical arrays without copying.
# the plant updates inputs through these views before a thermal substep, then reads outputs after the solve.
# select entries with SELF_HEATING_VIEW_INDEX_* constants - SELF_HEATING_VIEW_FIELD_NAMES gives their names.
# shapes, units, and fixed tuple positions are documented by SELF_HEATING_VIEW_INDEX_*, SELF_HEATING_RING_ROW_*, and SELF_HEATING_RING_LINE_ROW_* above.
# x
# expose the packed ring parameters, scratch space, and output arrays as shared views for the self-heating solve.
# axes - N = physical rings, L = laser lines.
@njit(cache=True, inline="always")
def packing_view_self_heating_optical_state(
    packed_f: PackedOpticalValues,  # packed_f = optics_state (mixed units) - SELF_HEATING_HEADER_* blocks with SELF_HEATING_RING_ROW_*, SELF_HEATING_RING_LINE_ROW_*, and cache field units - type float64 ndarray, shape (packed_value_count,)
    packed_i: PackedOpticalIndices,  # packed_i = offsets (1) - SELF_HEATING_HEADER_* counts, flags, and packed-array positions - type int64 ndarray, shape (packed_index_count,)
) -> tuple[
    Float64Vector,  # return[0] = P_bus_input (W) - input power per laser line - type float64 ndarray, shape (L,)
    Float64Vector,  # return[1] = T_bus (1) - bus segment power transmission per ring - type float64 ndarray, shape (N,)
    Float64Vector,  # return[2] = T_bus_output (1) - final bus segment power transmission - type float64 ndarray, shape (1,)
    Float64Vector,  # return[3] = p_one (1) - ones probability per ring - type float64 ndarray, shape (N,)
    Float64Matrix,  # return[4] = phi_zero,reference (rad) - level-zero reference phases - type float64 ndarray, shape (N, L)
    Float64Matrix,  # return[5] = phi_one,reference (rad) - level-one reference phases - type float64 ndarray, shape (N, L)
    Float64Matrix,  # return[6] = phi_zero (rad) - level-zero current phases - type float64 ndarray, shape (N, L)
    Float64Matrix,  # return[7] = phi_one (rad) - level-one current phases - type float64 ndarray, shape (N, L)
    Float64Matrix,  # return[8] = a_zero (1) - level-zero round-trip field transmissions - type float64 ndarray, shape (N, L)
    Float64Matrix,  # return[9] = a_one (1) - level-one round-trip field transmissions - type float64 ndarray, shape (N, L)
    Float64Matrix,  # return[10] = eta_zero (1) - level-zero absorbed shares of intrinsic loss - type float64 ndarray, shape (N, L)
    Float64Matrix,  # return[11] = eta_one (1) - level-one absorbed shares of intrinsic loss - type float64 ndarray, shape (N, L)
    Float64Matrix,  # return[12] = psi (rad) - coupler phases - type float64 ndarray, shape (N, L)
    Float64Matrix,  # return[13] = K_through^2 (1) - through-coupler power coupling - type float64 ndarray, shape (N, L)
    Float64Matrix,  # return[14] = K_drop^2 (1) - drop-coupler power coupling - type float64 ndarray, shape (N, L)
    Float64Matrix,  # return[15] = T_round_trip (s) - round-trip group delays - type float64 ndarray, shape (N, L)
    Float64Matrix,  # return[16] = dphi/dlambda_res (rad/m) - phase derivatives for resonance shifts - type float64 ndarray, shape (N, L)
    Float64Vector,  # return[17] = T_reference (K) - reference ring temperatures - type float64 ndarray, shape (N,)
    Float64Vector,  # return[18] = s_reference (m/K) - reference thermal tuning slopes - type float64 ndarray, shape (N,)
    Float64Vector,  # return[19] = beta (1/K) - relative thermal tuning curvatures - type float64 ndarray, shape (N,)
    Complex128Matrix,  # return[20] = r_backscatter (1) - complex round-trip backscatter by ring and order - type complex128 ndarray, shape (N, backscatter_order_count)
    Float64Vector,  # return[21] = P_current (W) - current ring input power by line - type float64 ndarray, shape (L,)
    RingLineOutputs,  # return[22] = Y_ring,line (mixed units) - per-ring and per-line outputs - type float64 ndarray, shape (16, N, L)
    RingOutputs,  # return[23] = Y_ring (mixed units) - per-ring outputs - type float64 ndarray, shape (6, N)
    LaserLineOutputs,  # return[24] = Y_line (mixed units) - per-line outputs - type float64 ndarray, shape (3, L)
    ComplexWorkspace,  # return[25] = C_work (mixed units) - complex field workspace - type complex128 ndarray, capacity at least (8, L)
    RealWorkspace,  # return[26] = F_work (mixed units) - real workspace - type float64 ndarray, capacity at least (27, L)
    Int64Vector,  # return[27] = bus_order (1) - ring indices in bus order - type int64 ndarray, shape (N,)
    Int64Vector,  # return[28] = bus_positions (1) - bus positions indexed by ring - type int64 ndarray, shape (N,)
]:
    p_in, current_ring_input_power_w, ring_rows, line_rows, rb, complex_workspace, real_workspace = packing_view_self_heating_optical_inputs(
        packed_f, packed_i
    )
    out_rl, out_r, out_l = packing_view_self_heating_optical_outputs(packed_f, packed_i)
    ring_count = packed_i[SELF_HEATING_HEADER_INDEX_RING_COUNT]
    block_offset = packed_i[SELF_HEATING_HEADER_INDEX_BUS_OUTPUT_SEGMENT_TRANSMISSION_OFFSET]
    # return views in the order expected by the packed optical state interface.
    return (
        p_in,
        ring_rows[SELF_HEATING_RING_ROW_BUS_SEGMENT_POWER_TRANSMISSION],
        packed_f[block_offset : block_offset + 1],
        ring_rows[SELF_HEATING_RING_ROW_PROBABILITY_OF_ONE],
        line_rows[SELF_HEATING_RING_LINE_ROW_LEVEL_ZERO_REFERENCE_ROUND_TRIP_PHASE],
        line_rows[SELF_HEATING_RING_LINE_ROW_LEVEL_ONE_REFERENCE_ROUND_TRIP_PHASE],
        line_rows[SELF_HEATING_RING_LINE_ROW_LEVEL_ZERO_CURRENT_ROUND_TRIP_PHASE],
        line_rows[SELF_HEATING_RING_LINE_ROW_LEVEL_ONE_CURRENT_ROUND_TRIP_PHASE],
        line_rows[SELF_HEATING_RING_LINE_ROW_LEVEL_ZERO_ROUND_TRIP_FIELD_TRANSMISSION],
        line_rows[SELF_HEATING_RING_LINE_ROW_LEVEL_ONE_ROUND_TRIP_FIELD_TRANSMISSION],
        line_rows[SELF_HEATING_RING_LINE_ROW_LEVEL_ZERO_ABSORBED_SHARE_OF_INTRINSIC_LOSS],
        line_rows[SELF_HEATING_RING_LINE_ROW_LEVEL_ONE_ABSORBED_SHARE_OF_INTRINSIC_LOSS],
        line_rows[SELF_HEATING_RING_LINE_ROW_COUPLER_PHASE],
        line_rows[SELF_HEATING_RING_LINE_ROW_THROUGH_COUPLER_POWER_COUPLING],
        line_rows[SELF_HEATING_RING_LINE_ROW_DROP_COUPLER_POWER_COUPLING],
        line_rows[SELF_HEATING_RING_LINE_ROW_ROUND_TRIP_GROUP_DELAY],
        line_rows[SELF_HEATING_RING_LINE_ROW_PHASE_RESONANCE_WAVELENGTH_DERIVATIVE],
        ring_rows[SELF_HEATING_RING_ROW_REFERENCE_TEMPERATURE],
        ring_rows[SELF_HEATING_RING_ROW_REFERENCE_THERMAL_TUNING_SLOPE],
        ring_rows[SELF_HEATING_RING_ROW_RELATIVE_THERMAL_TUNING_CURVATURE],
        rb,
        current_ring_input_power_w,
        out_rl,
        out_r,
        out_l,
        complex_workspace,
        real_workspace,
        packed_i[SELF_HEATING_HEADER_FIXED_FIELD_COUNT : SELF_HEATING_HEADER_FIXED_FIELD_COUNT + ring_count],
        packed_i[
            SELF_HEATING_HEADER_FIXED_FIELD_COUNT
            + ring_count : SELF_HEATING_HEADER_FIXED_FIELD_COUNT
            + 2 * ring_count
        ],
    )
