# Build the packed optical state used by the thermal solver.
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from mrm.plant.optical.heat_views import (
    packing_view_self_heating_optical_state,
)
from mrm.plant.optical.layout import (
    AIRY_CACHE_FIELD_COUNT,
    COMPLEX_WORKSPACE_ROW_COUNT,
    COUPLER_CACHE_FIELD_COUNT,
    FAR_LINE_CACHE_FIELD_COUNT,
    LASER_LINE_OUTPUT_ROW_COUNT,
    LAST_EVALUATION_CACHE_FIELD_COUNT,
    LAST_EVALUATION_METADATA_FIELD_COUNT,
    LAST_EVALUATION_METADATA_FIELD_RING_INDEX,
    REAL_WORKSPACE_ROW_COUNT,
    RING_LINE_OUTPUT_ROW_COUNT,
    RING_OUTPUT_ROW_COUNT,
    ROUND_TRIP_LOSS_CACHE_TOTAL_FIELD_COUNT,
    SELF_HEATING_HEADER_FIXED_FIELD_COUNT,
    SELF_HEATING_HEADER_INDEX_AIRY_CACHE_OFFSET,
    SELF_HEATING_HEADER_INDEX_BACKSCATTER_COEFFICIENTS_OFFSET,
    SELF_HEATING_HEADER_INDEX_BACKSCATTER_ORDER_COUNT,
    SELF_HEATING_HEADER_INDEX_BUS_INPUT_POWER_OFFSET,
    SELF_HEATING_HEADER_INDEX_BUS_OUTPUT_SEGMENT_TRANSMISSION_OFFSET,
    SELF_HEATING_HEADER_INDEX_COMMIT_OPTICAL_DERIVATIVES_FLAG,
    SELF_HEATING_HEADER_INDEX_COMPLEX_WORKSPACE_OFFSET,
    SELF_HEATING_HEADER_INDEX_COUPLER_CACHE_OFFSET,
    SELF_HEATING_HEADER_INDEX_CURRENT_RING_INPUT_POWER_OFFSET,
    SELF_HEATING_HEADER_INDEX_FAR_LINE_CACHE_OFFSET,
    SELF_HEATING_HEADER_INDEX_FAR_LINE_HOLD_ENABLED_FLAG,
    SELF_HEATING_HEADER_INDEX_LASER_LINE_COUNT,
    SELF_HEATING_HEADER_INDEX_LASER_LINE_OUTPUTS_OFFSET,
    SELF_HEATING_HEADER_INDEX_LAST_EVALUATION_CACHE_OFFSET,
    SELF_HEATING_HEADER_INDEX_NO_BACKSCATTER_FLAGS_OFFSET,
    SELF_HEATING_HEADER_INDEX_REAL_WORKSPACE_OFFSET,
    SELF_HEATING_HEADER_INDEX_RESERVED_MODE_ORDER_COUNT,
    SELF_HEATING_HEADER_INDEX_RESERVED_MODEL_FLAG,
    SELF_HEATING_HEADER_INDEX_RING_COUNT,
    SELF_HEATING_HEADER_INDEX_RING_LINE_OUTPUTS_OFFSET,
    SELF_HEATING_HEADER_INDEX_RING_LINE_PARAMETER_BLOCK_OFFSET,
    SELF_HEATING_HEADER_INDEX_RING_OUTPUTS_OFFSET,
    SELF_HEATING_HEADER_INDEX_RING_PARAMETER_BLOCK_OFFSET,
    SELF_HEATING_HEADER_INDEX_TWO_DATA_LEVELS_FLAG,
    SELF_HEATING_RING_LINE_ROW_COUNT,
    SELF_HEATING_RING_ROW_COUNT,
    TWO_PI,
    BinaryDataLevels,
    PackedOpticalIndices,
    PackedOpticalValues,
)
from mrm.plant.optical.spectrum import (
    _helper_broadcast_finite_array,
    _validation_check_and_broadcast_bus_inputs,
)
from mrm.units import C0


# prepare one world's optical arrays for the implicit thermal solver.
# if this ring ended the step at this temperature, how much optical power would it absorb?
# use the physics_propagate_bus_spectrum inputs, with phi_ref and nrz["phi1"] evaluated at t_ref_k.
# lam_m gives laser wavelengths in m.
# s0_m_per_k and beta_per_k define the resonance shift -
# shift = s0*(dT + beta*dT**2/2).
# commit_slope requests derivative outputs.
# (packed_f, packed_i) - float values/caches/outputs and integer sizes/flags/positions.
# offsets are even so complex views stay aligned.
# use packing_view_self_heating_optical_state() to update inputs before each substep and read results afterwards.
# for parallel worlds, allocate separate packed arrays.
# (todo) still has some confusing var names
# (todo) remove all retired/deprecated references
# x
# place ring parameters, incident spectra, scratch space and outputs in the flat buffers shared by the optical and thermal solves.
# axes - N = physical rings, L = laser lines.
def packing_build_self_heating_optical_state(
    p_in_w: ArrayLike,  # p_in_w = P_in (W) - bus input power per laser line - type scalar, sequence, or NumPy array, shape (L,)
    phi_ref: ArrayLike,  # phi_ref = phi_ref (rad) - round-trip phase at the reference temperature - type array-like, shape (N, L), converted to float64
    k2_th: ArrayLike,  # k2_th = K_th^2 (1) - through-coupler power fraction - type scalar, sequence, or NumPy array, broadcast to (N, L)
    k2_dr: ArrayLike,  # k2_dr = K_dr^2 (1) - drop-coupler power fraction - type scalar, sequence, or NumPy array, broadcast to (N, L)
    a_rt: ArrayLike,  # a_rt = a (1) - retained round-trip field amplitude - type scalar, sequence, or NumPy array, broadcast to (N, L)
    t_rt_s: ArrayLike,  # t_rt_s = T_rt (s) - round-trip group delay - type scalar, sequence, or NumPy array, broadcast to (N, L)
    eta: ArrayLike,  # eta = eta (1) - absorbed share of intrinsic loss - type scalar, sequence, or NumPy array, broadcast to (N, L)
    lam_m: ArrayLike,  # lam_m = lambda_L (m) - laser wavelength - type scalar, sequence, or NumPy array
    t_ref_k: ArrayLike,  # t_ref_k = T_ref (K) - reference temperature of the supplied optical phase - type scalar, sequence, or NumPy array, broadcast to (N,)
    s0_m_per_k: ArrayLike,  # s0_m_per_k = s_0 (m/K) - resonance tuning slope at the reference temperature - type scalar, sequence, or NumPy array, broadcast to (N,)
    beta_per_k: ArrayLike = 0.0,  # beta_per_k = beta (1/K) - relative curvature of the thermal tuning slope - type scalar, sequence, or NumPy array, broadcast to (N,)
    bus_order: ArrayLike | None = None,  # bus_order = b_j (1) - physical ring index at bus position j - type integer array-like, shape (N,), or None
    bus_t2: ArrayLike | None = None,  # bus_t2 = B_k (1) - power transmission of the bus segment before each ring - type scalar, sequence, NumPy array, or None, broadcast to (N,)
    bus_t2_out: float = 1.0,  # bus_t2_out = B_out (1) - power transmission of the final bus segment - type float scalar
    psi: ArrayLike | None = None,  # psi = psi (rad) - additional coupler phase - type scalar, sequence, NumPy array, or None, broadcast to (N, L)
    rb: ArrayLike | None = None,  # rb = r_b (1) - complex round-trip backscatter coupling by resonance order - type scalar, sequence, NumPy array, or None, shape (orders,) or (N, orders)
    nrz: BinaryDataLevels | None = None,  # nrz = data_levels (mixed units) - optional p1 (1), phi1 (rad), a1 (1), and eta1 (1) fields - type BinaryDataLevels dict or None
    method: str = "exact",  # method = model (1) - must be exact - type str
    m_orders: int = 3,  # m_orders = reserved count (1) - retained for existing call layouts - type int scalar
    commit_slope: bool = False,  # commit_slope = slope_enabled (1) - write phase and resonance-wavelength derivatives on commit - type bool scalar
) -> tuple[
    PackedOpticalValues,  # packed_f = optics_state (mixed units) - SELF_HEATING_HEADER_* blocks with typed parameters, caches, and outputs - type float64 ndarray, shape (packed_value_count,)
    PackedOpticalIndices,  # packed_i = offsets (1) - SELF_HEATING_HEADER_* sizes, selectors, bus indices, and block offsets - type int64 ndarray, shape (packed_index_count,)
]:
    prepared_inputs = _validation_check_and_broadcast_bus_inputs(
        p_in_w, phi_ref, k2_th, k2_dr, a_rt, t_rt_s, eta, bus_order, bus_t2, bus_t2_out, psi, rb, nrz
    )
    (
        bus_input_power_w,
        ordered_ring_indices,
        bus_segment_power_transmission,
        output_segment_power_transmission,
        one_probability,
        level0_phase,
        level1_phase,
        level0_round_trip_field_transmission,
        level1_round_trip_field_transmission,
        level0_absorbed_share_of_loss,
        level1_absorbed_share_of_loss,
        coupler_phase,
        through_power_coupling,
        drop_power_coupling,
        round_trip_delay_s,
        backscatter_by_ring,
        use_two_data_levels,
    ) = prepared_inputs
    # the packed state uses the exact-model coefficient layout.
    if method != "exact":
        raise ValueError("only exact ring optics is supported - TCMT is archived")
    # the scatterer table needs at least one longitudinal order.
    if int(m_orders) < 1:
        raise ValueError("m_orders must be >= 1")
    ring_count, line_count = level0_phase.shape
    backscatter_order_count = backscatter_by_ring.shape[1]
    # broadcast line wavelengths to match the phase of each ring and laser pair.
    line_wavelength_m = _helper_broadcast_finite_array(lam_m, (ring_count, line_count), "lam_m")
    d_phase_d_resonance_wavelength = (
        TWO_PI * C0 * round_trip_delay_s / (line_wavelength_m * line_wavelength_m)
    )
    reference_temperature_k = _helper_broadcast_finite_array(t_ref_k, (ring_count,), "t_ref_k")
    reference_tuning_slope_m_per_k = _helper_broadcast_finite_array(s0_m_per_k, (ring_count,), "s0_m_per_k")
    tuning_curvature_per_k = _helper_broadcast_finite_array(beta_per_k, (ring_count,), "beta_per_k")
    sizes = (
        (SELF_HEATING_HEADER_INDEX_BUS_INPUT_POWER_OFFSET, line_count),
        (SELF_HEATING_HEADER_INDEX_CURRENT_RING_INPUT_POWER_OFFSET, line_count),
        (SELF_HEATING_HEADER_INDEX_BUS_OUTPUT_SEGMENT_TRANSMISSION_OFFSET, 1),
        (SELF_HEATING_HEADER_INDEX_RING_PARAMETER_BLOCK_OFFSET, SELF_HEATING_RING_ROW_COUNT * ring_count),
        (
            SELF_HEATING_HEADER_INDEX_RING_LINE_PARAMETER_BLOCK_OFFSET,
            SELF_HEATING_RING_LINE_ROW_COUNT * ring_count * line_count,
        ),
        (SELF_HEATING_HEADER_INDEX_BACKSCATTER_COEFFICIENTS_OFFSET, 2 * ring_count * backscatter_order_count),
        (
            SELF_HEATING_HEADER_INDEX_RING_LINE_OUTPUTS_OFFSET,
            RING_LINE_OUTPUT_ROW_COUNT * ring_count * line_count,
        ),
        (SELF_HEATING_HEADER_INDEX_RING_OUTPUTS_OFFSET, RING_OUTPUT_ROW_COUNT * ring_count),
        (SELF_HEATING_HEADER_INDEX_LASER_LINE_OUTPUTS_OFFSET, LASER_LINE_OUTPUT_ROW_COUNT * line_count),
        (SELF_HEATING_HEADER_INDEX_COMPLEX_WORKSPACE_OFFSET, 2 * COMPLEX_WORKSPACE_ROW_COUNT * line_count),
        (SELF_HEATING_HEADER_INDEX_REAL_WORKSPACE_OFFSET, REAL_WORKSPACE_ROW_COUNT * line_count),
        (SELF_HEATING_HEADER_INDEX_COUPLER_CACHE_OFFSET, ring_count * line_count * COUPLER_CACHE_FIELD_COUNT),
        (SELF_HEATING_HEADER_INDEX_AIRY_CACHE_OFFSET, 2 * ring_count * line_count * AIRY_CACHE_FIELD_COUNT),
        (
            SELF_HEATING_HEADER_INDEX_NO_BACKSCATTER_FLAGS_OFFSET,
            ring_count + ROUND_TRIP_LOSS_CACHE_TOTAL_FIELD_COUNT,
        ),
        (
            SELF_HEATING_HEADER_INDEX_LAST_EVALUATION_CACHE_OFFSET,
            2 * line_count * LAST_EVALUATION_CACHE_FIELD_COUNT + LAST_EVALUATION_METADATA_FIELD_COUNT,
        ),
        (
            SELF_HEATING_HEADER_INDEX_FAR_LINE_CACHE_OFFSET,
            2 * ring_count * line_count * FAR_LINE_CACHE_FIELD_COUNT,
        ),
    )
    # the integer header holds block offsets and bus order for the numerical kernels.
    packed_i = np.zeros(SELF_HEATING_HEADER_FIXED_FIELD_COUNT + 2 * ring_count, np.int64)
    (
        packed_i[SELF_HEATING_HEADER_INDEX_RING_COUNT],
        packed_i[SELF_HEATING_HEADER_INDEX_LASER_LINE_COUNT],
        packed_i[SELF_HEATING_HEADER_INDEX_BACKSCATTER_ORDER_COUNT],
    ) = (ring_count, line_count, backscatter_order_count)
    (
        packed_i[SELF_HEATING_HEADER_INDEX_TWO_DATA_LEVELS_FLAG],
        packed_i[SELF_HEATING_HEADER_INDEX_RESERVED_MODEL_FLAG],
        packed_i[SELF_HEATING_HEADER_INDEX_RESERVED_MODE_ORDER_COUNT],
    ) = (
        int(use_two_data_levels),
        0,
        int(m_orders),
    )
    packed_i[SELF_HEATING_HEADER_INDEX_COMMIT_OPTICAL_DERIVATIVES_FLAG] = int(bool(commit_slope))
    packed_i[SELF_HEATING_HEADER_INDEX_FAR_LINE_HOLD_ENABLED_FLAG] = 0
    block_offset = 0
    # assign nonoverlapping ranges to variable-sized blocks in the flat buffer.
    for key, size in sizes:
        block_offset += block_offset % 2  # even offsets - the complex views stay 16-byte aligned
        packed_i[key] = block_offset
        block_offset += size
    # round up the flat allocation to an even number of floats for complex-valued views.
    packed_f = np.zeros(block_offset + block_offset % 2)
    packed_i[SELF_HEATING_HEADER_FIXED_FIELD_COUNT : SELF_HEATING_HEADER_FIXED_FIELD_COUNT + ring_count] = (
        ordered_ring_indices
    )
    packed_i[SELF_HEATING_HEADER_FIXED_FIELD_COUNT + ring_count + ordered_ring_indices] = np.arange(
        ring_count
    )
    input_output_views = packing_view_self_heating_optical_state(packed_f, packed_i)
    # copy the physical inputs into their assigned views so later kernels can reuse them.
    for destination_view, source_values in (
        (0, bus_input_power_w),
        (1, bus_segment_power_transmission),
        (2, output_segment_power_transmission),
        (3, one_probability),
        (4, level0_phase),
        (5, level1_phase),
        (6, level0_phase),
        (7, level1_phase),
        (8, level0_round_trip_field_transmission),
        (9, level1_round_trip_field_transmission),
        (10, level0_absorbed_share_of_loss),
        (11, level1_absorbed_share_of_loss),
        (12, coupler_phase),
        (13, through_power_coupling),
        (14, drop_power_coupling),
        (15, round_trip_delay_s),
        (16, d_phase_d_resonance_wavelength),
        (17, reference_temperature_k),
        (18, reference_tuning_slope_m_per_k),
        (19, tuning_curvature_per_k),
        (20, backscatter_by_ring),
    ):
        input_output_views[destination_view][...] = source_values
    # mark the cached ring index invalid so the first evaluation computes fresh fields.
    block_offset = (
        packed_i[SELF_HEATING_HEADER_INDEX_LAST_EVALUATION_CACHE_OFFSET]
        + 2 * line_count * LAST_EVALUATION_CACHE_FIELD_COUNT
    )
    packed_f[block_offset + LAST_EVALUATION_METADATA_FIELD_RING_INDEX] = (
        -1.0
    )
    return (
        packed_f,
        packed_i,
    )
