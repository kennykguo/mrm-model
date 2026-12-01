# Solve one ring across its laser lines using reusable output buffers.
from __future__ import annotations

import math

import numpy as np
from numba import njit

from mrm.plant.optical.fields import (
    _helper_complex_reciprocal,
)
from mrm.plant.optical.layout import (
    COMPLEX_WORKSPACE_ROW_CLOCKWISE_FIELD_AMPLITUDE,
    COMPLEX_WORKSPACE_ROW_CLOCKWISE_FIELD_AMPLITUDE_ROUND_TRIP_PHASE_DERIVATIVE,
    COMPLEX_WORKSPACE_ROW_COUNT,
    COMPLEX_WORKSPACE_ROW_COUNTERCLOCKWISE_FIELD_AMPLITUDE,
    COMPLEX_WORKSPACE_ROW_COUNTERCLOCKWISE_FIELD_AMPLITUDE_ROUND_TRIP_PHASE_DERIVATIVE,
    COMPLEX_WORKSPACE_ROW_INVERSE_QUARTER_RING_FIELD_PROPAGATION_FACTOR,
    COMPLEX_WORKSPACE_ROW_QUARTER_RING_FIELD_PROPAGATION_FACTOR,
    COMPLEX_WORKSPACE_ROW_SCATTERER_FIELD_REFLECTION_COEFFICIENT,
    COMPLEX_WORKSPACE_ROW_SCATTERER_FIELD_REFLECTION_ROUND_TRIP_PHASE_DERIVATIVE,
    LASER_LINE_OUTPUT_ROW_COUNT,
    REAL_WORKSPACE_ROW_CLOCKWISE_SEGMENT_INPUT_POWER_SUM,
    REAL_WORKSPACE_ROW_CLOCKWISE_SEGMENT_INPUT_POWER_SUM_ROUND_TRIP_PHASE_DERIVATIVE,
    REAL_WORKSPACE_ROW_COUNT,
    REAL_WORKSPACE_ROW_COUNTERCLOCKWISE_SEGMENT_INPUT_POWER_SUM,
    REAL_WORKSPACE_ROW_COUNTERCLOCKWISE_SEGMENT_INPUT_POWER_SUM_ROUND_TRIP_PHASE_DERIVATIVE,
    REAL_WORKSPACE_ROW_DROP_COUPLER_FIELD_CROSS_COUPLING,
    REAL_WORKSPACE_ROW_DROP_COUPLER_FIELD_SELF_COUPLING,
    REAL_WORKSPACE_ROW_INVERSE_SCATTERER_FIELD_TRANSMISSION,
    REAL_WORKSPACE_ROW_INVERSE_SCATTERER_FIELD_TRANSMISSION_ROUND_TRIP_PHASE_DERIVATIVE,
    REAL_WORKSPACE_ROW_ROUND_TRIP_FIELD_LOSS_EXPONENT,
    REAL_WORKSPACE_ROW_THROUGH_COUPLER_FIELD_CROSS_COUPLING,
    REAL_WORKSPACE_ROW_THROUGH_COUPLER_FIELD_SELF_COUPLING,
    RING_LINE_OUTPUT_ROW_COUNT,
    RING_OUTPUT_ROW_COUNT,
    RING_RESPONSE_ROW_CLOCKWISE_DROP_POWER_FRACTION,
    RING_RESPONSE_ROW_CLOCKWISE_STORED_ENERGY_PER_INPUT_POWER,
    RING_RESPONSE_ROW_COUNT,
    RING_RESPONSE_ROW_COUNTERCLOCKWISE_ADD_PORT_POWER_FRACTION,
    RING_RESPONSE_ROW_COUNTERCLOCKWISE_STORED_ENERGY_PER_INPUT_POWER,
    RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION,
    RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION_ROUND_TRIP_PHASE_DERIVATIVE,
    RING_RESPONSE_ROW_REFLECTED_POWER_FRACTION,
    RING_RESPONSE_ROW_THROUGH_POWER_FRACTION,
    ComplexWorkspace,
    Float64Vector,
    LaserLineOutputs,
    RealWorkspace,
    RingLineOutputs,
    RingOutputs,
    RingResponseBlock,
)
from mrm.plant.optical.scatterer import (
    _helper_squared_magnitude,
    _helper_squared_magnitude_derivative,
    physics_quarter_ring_energy_per_power_and_loss_fraction,
)

# exact ring - per-ring kernels over all rings
# the exact ring is latency-bound per line (a serial chain of ~20 dependent complex operations).
# so the ring kernels below run each stage as its own loop over the L lines ("vectorized over lines"), and independent lines overlap in the CPU pipeline.
# measured on the 16 GB M2 - about 80 ns per (ring, line) against about 150 ns for the scalar form.


# allocate reusable complex, real, and per-line scratch arrays for the ring kernels.
# return shapes (COMPLEX_WORKSPACE_ROW_COUNT, L), (REAL_WORKSPACE_ROW_COUNT, L), and (L,).
# each parallel simulated world needs its own arrays.
# x
# axes - L = laser lines.
def assembly_ring_field_workspace(
    n_lines: int,  # n_lines = L (1) - number of laser lines - type int scalar
) -> tuple[
    ComplexWorkspace,  # return[0] = C_work (mixed units) - complex scratch with COMPLEX_WORKSPACE_* field units - type complex128 ndarray, capacity at least (8, L)
    RealWorkspace,  # return[1] = F_work (mixed units) - real scratch with REAL_WORKSPACE_* and RING_RESPONSE_* field units - type float64 ndarray, capacity at least (27, L)
    Float64Vector,  # return[2] = P_forward (W) - scratch for propagated per-line power - type float64 ndarray, shape (L,)
]:
    return (
        np.zeros((COMPLEX_WORKSPACE_ROW_COUNT, n_lines), np.complex128),
        np.zeros((REAL_WORKSPACE_ROW_COUNT, n_lines), np.float64),
        np.zeros(n_lines, np.float64),
    )

# allocate outputs indexed by (field, ring, line), (field, ring), and (field, line).
# axes - N = physical rings, L = laser lines.
def assembly_bus_outputs(
    n_rings: int,  # n_rings = N (1) - number of rings - type int scalar
    n_lines: int,  # n_lines = L (1) - number of laser lines - type int scalar
) -> tuple[
    RingLineOutputs,  # return[0] = Y_ring,line (mixed units) - RING_LINE_OUTPUT_* powers (W), energies (J), and slope (W/rad) - type float64 ndarray, shape (16, N, L)
    RingOutputs,  # return[1] = Y_ring (mixed units) - RING_OUTPUT_* powers (W) and slope (W/m) - type float64 ndarray, shape (6, N)
    LaserLineOutputs,  # return[2] = Y_line (mixed units) - LASER_LINE_OUTPUT_* powers (W) and relative error bound (1) - type float64 ndarray, shape (3, L)
]:
    return (
        np.zeros((RING_LINE_OUTPUT_ROW_COUNT, n_rings, n_lines)),
        np.zeros((RING_OUTPUT_ROW_COUNT, n_rings)),
        np.zeros((LASER_LINE_OUTPUT_ROW_COUNT, n_lines)),
    )

# check whether any resonance order couples light into the opposite travelling direction.
# input - ring_backscatter = r_b (1) - complex round-trip backscatter coupling by resonance order
# output - return = backscatter_present (1) - true if any coupling coefficient is nonzero
# no callers since we always using backscatter now
# x
# @njit(cache=True)
# def _ring_has_backscatter(ring_backscatter):
#     for order_index in range(ring_backscatter.shape[0]):
#         if ring_backscatter[order_index].real != 0.0 or ring_backscatter[order_index].imag != 0.0:
#             return True
#     return False


# reject incompatible workspace storage before a ring solve reads or writes it.
# larger buffers and strided views remain valid when they contain every requested row and line.
# axes - L = laser lines.
@njit(cache=True, inline="always", _nrt=False)
def _validation_ring_workspace_buffers(
    line_count: int,  # line_count = L (1) - number of laser lines to evaluate - type int scalar
    complex_workspace: ComplexWorkspace,  # complex_workspace = C_work (mixed units) - two-dimensional complex128 workspace - type complex128 ndarray, capacity at least (8, L)
    real_workspace: RealWorkspace,  # real_workspace = F_work (mixed units) - two-dimensional float64 workspace - type float64 ndarray, capacity at least (27, L)
    round_trip_delay_row_s: Float64Vector,  # round_trip_delay_row_s = T_round_trip (s) - one-dimensional float64 delay row - type float64 ndarray, length at least L
    power_energy_response: RingResponseBlock,  # power_energy_response = R_opt (mixed units) - two-dimensional float64 response buffer - type float64 ndarray, capacity at least (8, L)
) -> (
    None  # return = None - incorrect dtypes, dimensions, or capacities raise an exception - type None
):
    # a negative number of laser lines has no physical interpretation.
    if line_count < 0:
        raise ValueError("line_count must be nonnegative")
    # each field or response row needs its own laser-line axis.
    if complex_workspace.ndim != 2 or real_workspace.ndim != 2 or power_energy_response.ndim != 2:
        raise ValueError("ring workspaces and response must be two-dimensional arrays")
    # the delay row supplies one transit time per laser line.
    if round_trip_delay_row_s.ndim != 1:
        raise ValueError("round-trip delays must be a one-dimensional array")
    # the field solve stores both amplitude and phase at double precision.
    if not (complex_workspace.dtype == np.dtype(np.complex128)):
        raise TypeError("complex workspace must use complex128 storage")
    # the real scratch rows hold double-precision coefficients and energy sums.
    if not (real_workspace.dtype == np.dtype(np.float64)):
        raise TypeError("real workspace must use float64 storage")
    # the compiled solver reads transit times as double-precision seconds.
    if not (round_trip_delay_row_s.dtype == np.dtype(np.float64)):
        raise TypeError("round-trip delays must use float64 storage")
    # the compiled solver writes power ratios and energies as double-precision values.
    if not (power_energy_response.dtype == np.dtype(np.float64)):
        raise TypeError("ring response must use float64 storage")
    # each field row must cover every active wavelength.
    if complex_workspace.shape[0] < COMPLEX_WORKSPACE_ROW_COUNT or complex_workspace.shape[1] < line_count:
        raise ValueError("complex workspace has insufficient rows or laser-line capacity")
    # each real scratch row must cover every active wavelength.
    if real_workspace.shape[0] < REAL_WORKSPACE_ROW_COUNT or real_workspace.shape[1] < line_count:
        raise ValueError("real workspace has insufficient rows or laser-line capacity")
    # reserve every response row before the solver starts writing results.
    if power_energy_response.shape[0] < RING_RESPONSE_ROW_COUNT or power_energy_response.shape[1] < line_count:
        raise ValueError("ring response has insufficient rows or laser-line capacity")
    # every active wavelength needs a corresponding round-trip delay.
    if round_trip_delay_row_s.shape[0] < line_count:
        raise ValueError("round-trip delay row has insufficient laser-line capacity")

# exact ring, unit forward input, values only - solve, then the field pass in two half-ring stages.
# use the closed-form half-ring matrix K=H*C2*H.
# P2=p^2, S=t2*P2+1/(t2*P2), and tau^2=1-|rho|^2.
# k11=(t2*P2^2+|rho|^2/t2)/tau^2.
# k22=(t2*|rho|^2+1/(t2*P2^2))/tau^2.
# k12=-conj(rho)*S/tau^2 and k21=-rho*S/tau^2.
# det(I-C1*K)=a11*a22-|rho|^2*S^2/tau^4.
# this is just doing prev. functions with multiple lasers and unpacking matrices
# x
# calculate how one watt at each laser wavelength divides among the ports, stored ring energy and intrinsic loss.
# axes - L = laser lines.
@njit(cache=True, error_model="numpy", _nrt=False)
def solver_ring_fields_at_all_laser_wavelengths(
    line_count: int,  # line_count = L (1) - number of laser lines - type int scalar
    complex_workspace: ComplexWorkspace,  # complex_workspace = C_work (mixed units) - COMPLEX_WORKSPACE_* factors, fields, and field phase slopes - type complex128 ndarray, capacity at least (8, L)
    real_workspace: RealWorkspace,  # real_workspace = F_work (mixed units) - REAL_WORKSPACE_* factors, powers, slopes, and RING_RESPONSE_* response blocks - type float64 ndarray, capacity at least (27, L)
    round_trip_delay_row_s: Float64Vector,  # round_trip_delay_row_s = T_rt (s) - round-trip group delay - type float64 ndarray, length at least L
    power_energy_response: RingResponseBlock,  # power_energy_response = R_opt (mixed units) - RING_RESPONSE_* power fractions (1), energies (J/W), and loss slope (1/rad) - type float64 ndarray, capacity at least (8, L)
) -> (
    None  # return = None - write port fractions and stored energies per input watt into power_energy_response - type None
):
    _validation_ring_workspace_buffers(
        line_count,
        complex_workspace,
        real_workspace,
        round_trip_delay_row_s,
        power_energy_response,
    )
    quarter_propagation_row = complex_workspace[COMPLEX_WORKSPACE_ROW_QUARTER_RING_FIELD_PROPAGATION_FACTOR]
    inverse_quarter_propagation_row = complex_workspace[
        COMPLEX_WORKSPACE_ROW_INVERSE_QUARTER_RING_FIELD_PROPAGATION_FACTOR
    ]
    scatterer_reflection_row = complex_workspace[COMPLEX_WORKSPACE_ROW_SCATTERER_FIELD_REFLECTION_COEFFICIENT]
    cw_field_row = complex_workspace[COMPLEX_WORKSPACE_ROW_CLOCKWISE_FIELD_AMPLITUDE]
    ccw_field_row = complex_workspace[COMPLEX_WORKSPACE_ROW_COUNTERCLOCKWISE_FIELD_AMPLITUDE]
    # each laser wavelength has its own steady-state pair of circulating fields.
    for line_index in range(line_count):
        quarter_propagation = quarter_propagation_row[line_index]
        inverse_quarter_propagation = inverse_quarter_propagation_row[line_index]
        scatterer_reflection = scatterer_reflection_row[line_index]
        through_self_coupling = real_workspace[
            REAL_WORKSPACE_ROW_THROUGH_COUPLER_FIELD_SELF_COUPLING, line_index
        ]
        drop_self_coupling = real_workspace[REAL_WORKSPACE_ROW_DROP_COUPLER_FIELD_SELF_COUPLING, line_index]
        scatterer_reflectance = _helper_squared_magnitude(scatterer_reflection)
        # conservation of scatterer power gives transmission squared as one minus reflectance.
        inverse_scatterer_power_transmission = 1.0 / (1.0 - scatterer_reflectance)
        inverse_through_self_coupling = 1.0 / through_self_coupling
        inverse_drop_self_coupling = 1.0 / drop_self_coupling
        real_workspace[REAL_WORKSPACE_ROW_INVERSE_SCATTERER_FIELD_TRANSMISSION, line_index] = math.sqrt(
            inverse_scatterer_power_transmission
        )
        half_propagation = quarter_propagation * quarter_propagation
        inverse_half_propagation = inverse_quarter_propagation * inverse_quarter_propagation
        # combine the clockwise and counterclockwise half-turn paths at the drop coupler.
        half_path_sum = (
            drop_self_coupling * half_propagation + inverse_drop_self_coupling * inverse_half_propagation
        )
        loop_matrix_11 = 1.0 - through_self_coupling * inverse_scatterer_power_transmission * (
            drop_self_coupling * half_propagation * half_propagation
            + inverse_drop_self_coupling * scatterer_reflectance
        )
        loop_matrix_22 = 1.0 - inverse_through_self_coupling * inverse_scatterer_power_transmission * (
            drop_self_coupling * scatterer_reflectance
            + inverse_drop_self_coupling * inverse_half_propagation * inverse_half_propagation
        )
        cw_drive_over_determinant = complex(
            0.0, -real_workspace[REAL_WORKSPACE_ROW_THROUGH_COUPLER_FIELD_CROSS_COUPLING, line_index]
        ) * _helper_complex_reciprocal(
            loop_matrix_11 * loop_matrix_22
            - scatterer_reflectance
            * inverse_scatterer_power_transmission
            * inverse_scatterer_power_transmission
            * half_path_sum
            * half_path_sum
        )
        cw_field_row[line_index] = loop_matrix_22 * cw_drive_over_determinant  # CW at 0+
        ccw_field_row[line_index] = (
            -inverse_through_self_coupling
            * inverse_scatterer_power_transmission
            * half_path_sum
            * scatterer_reflection
            * cw_drive_over_determinant
        )  # CCW at 0+
    for line_index in range(line_count):  # 0 -> L/2, drop coupler
        quarter_propagation = quarter_propagation_row[line_index]
        inverse_quarter_propagation = inverse_quarter_propagation_row[line_index]
        scatterer_reflection = scatterer_reflection_row[line_index]
        scatterer_reflection_conj = scatterer_reflection.conjugate()
        inverse_scatterer_field_transmission = real_workspace[
            REAL_WORKSPACE_ROW_INVERSE_SCATTERER_FIELD_TRANSMISSION, line_index
        ]
        cw_field = cw_field_row[line_index]
        # recover both circulating fields at the beginning of the segment.
        ccw_field = ccw_field_row[line_index]
        through_cross_coupling = real_workspace[
            REAL_WORKSPACE_ROW_THROUGH_COUPLER_FIELD_CROSS_COUPLING, line_index
        ]
        drop_cross_coupling = real_workspace[REAL_WORKSPACE_ROW_DROP_COUPLER_FIELD_CROSS_COUPLING, line_index]
        drop_self_coupling = real_workspace[REAL_WORKSPACE_ROW_DROP_COUPLER_FIELD_SELF_COUPLING, line_index]
        power_energy_response[RING_RESPONSE_ROW_REFLECTED_POWER_FRACTION, line_index] = (
            through_cross_coupling * through_cross_coupling * _helper_squared_magnitude(ccw_field)
        )
        cw_segment_power_sum = _helper_squared_magnitude(cw_field)
        # advance the forward field to the first scatterer.
        cw_field = quarter_propagation * cw_field
        ccw_field = ccw_field * inverse_quarter_propagation
        ccw_segment_power_sum = _helper_squared_magnitude(ccw_field)
        cw_field, ccw_field = (
            (cw_field - scatterer_reflection_conj * ccw_field) * inverse_scatterer_field_transmission,
            (ccw_field - scatterer_reflection * cw_field) * inverse_scatterer_field_transmission,
        )
        cw_segment_power_sum += _helper_squared_magnitude(cw_field)
        cw_field = quarter_propagation * cw_field
        # transfer the backward wave across the same segment with the reciprocal factor.
        ccw_field = ccw_field * inverse_quarter_propagation
        ccw_segment_power_sum += _helper_squared_magnitude(ccw_field)
        power_energy_response[RING_RESPONSE_ROW_CLOCKWISE_DROP_POWER_FRACTION, line_index] = (
            drop_cross_coupling * drop_cross_coupling * _helper_squared_magnitude(cw_field)
        )
        cw_field = drop_self_coupling * cw_field
        ccw_field = ccw_field / drop_self_coupling
        power_energy_response[RING_RESPONSE_ROW_COUNTERCLOCKWISE_ADD_PORT_POWER_FRACTION, line_index] = (
            drop_cross_coupling * drop_cross_coupling * _helper_squared_magnitude(ccw_field)
        )
        # retain the fields at this boundary for the next segment pass.
        cw_field_row[line_index] = cw_field
        ccw_field_row[line_index] = ccw_field
        real_workspace[REAL_WORKSPACE_ROW_CLOCKWISE_SEGMENT_INPUT_POWER_SUM, line_index] = (
            cw_segment_power_sum
        )
        real_workspace[REAL_WORKSPACE_ROW_COUNTERCLOCKWISE_SEGMENT_INPUT_POWER_SUM, line_index] = (
            ccw_segment_power_sum
        )
    for line_index in range(line_count):  # L/2 -> L, input coupler
        quarter_propagation = quarter_propagation_row[line_index]
        inverse_quarter_propagation = inverse_quarter_propagation_row[line_index]
        scatterer_reflection = scatterer_reflection_row[line_index]
        scatterer_reflection_conj = scatterer_reflection.conjugate()
        inverse_scatterer_field_transmission = real_workspace[
            REAL_WORKSPACE_ROW_INVERSE_SCATTERER_FIELD_TRANSMISSION, line_index
        ]
        cw_field = cw_field_row[line_index]
        # recover the backward wave as well as the forward wave for the remaining segments.
        ccw_field = ccw_field_row[line_index]
        cw_segment_power_sum = real_workspace[
            REAL_WORKSPACE_ROW_CLOCKWISE_SEGMENT_INPUT_POWER_SUM, line_index
        ] + _helper_squared_magnitude(cw_field)
        cw_field = quarter_propagation * cw_field
        ccw_field = ccw_field * inverse_quarter_propagation
        ccw_segment_power_sum = real_workspace[
            REAL_WORKSPACE_ROW_COUNTERCLOCKWISE_SEGMENT_INPUT_POWER_SUM, line_index
        ] + _helper_squared_magnitude(ccw_field)
        cw_field, ccw_field = (
            (cw_field - scatterer_reflection_conj * ccw_field) * inverse_scatterer_field_transmission,
            (ccw_field - scatterer_reflection * cw_field) * inverse_scatterer_field_transmission,
        )
        # each segment entrance contributes its wave power to the ring energy integral.
        cw_segment_power_sum += _helper_squared_magnitude(cw_field)
        cw_field = quarter_propagation * cw_field
        ccw_field = ccw_field * inverse_quarter_propagation
        ccw_segment_power_sum += _helper_squared_magnitude(ccw_field)
        power_energy_response[RING_RESPONSE_ROW_THROUGH_POWER_FRACTION, line_index] = _helper_squared_magnitude(
            real_workspace[REAL_WORKSPACE_ROW_THROUGH_COUPLER_FIELD_SELF_COUPLING, line_index]
            - 1j
            * real_workspace[REAL_WORKSPACE_ROW_THROUGH_COUPLER_FIELD_CROSS_COUPLING, line_index]
            * cw_field
        )
        quarter_ring_energy_per_power, quarter_ring_loss_fraction = physics_quarter_ring_energy_per_power_and_loss_fraction(
            real_workspace[REAL_WORKSPACE_ROW_ROUND_TRIP_FIELD_LOSS_EXPONENT, line_index],
            round_trip_delay_row_s[line_index],
        )
        # scale the segment sums by travel time to obtain stored energy per watt of input.
        power_energy_response[RING_RESPONSE_ROW_CLOCKWISE_STORED_ENERGY_PER_INPUT_POWER, line_index] = (
            cw_segment_power_sum * quarter_ring_energy_per_power
        )
        power_energy_response[
            RING_RESPONSE_ROW_COUNTERCLOCKWISE_STORED_ENERGY_PER_INPUT_POWER, line_index
        ] = (ccw_segment_power_sum * quarter_ring_energy_per_power)
        power_energy_response[RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION, line_index] = (
            cw_segment_power_sum + ccw_segment_power_sum
        ) * quarter_ring_loss_fraction
        power_energy_response[
            RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION_ROUND_TRIP_PHASE_DERIVATIVE, line_index
        ] = 0.0

# solve the fields and differentiate intrinsic loss with respect to round-trip phase.
# apply the quotient rule to the field solution, then differentiate each propagation step.
# hold couplings and round-trip loss fixed during this derivative.
# also doing similar things to the stuff above.
# x
# find the unit-input ring response and how much its intrinsic loss changes per radian at each wavelength.
# axes - L = laser lines.
@njit(cache=True, error_model="numpy", _nrt=False)
def solver_ring_fields_and_loss_phase_derivative_at_all_laser_wavelengths(
    line_count: int,  # line_count = L (1) - number of laser lines - type int scalar
    complex_workspace: ComplexWorkspace,  # complex_workspace = C_work (mixed units) - COMPLEX_WORKSPACE_* factors, fields, and field phase slopes - type complex128 ndarray, capacity at least (8, L)
    real_workspace: RealWorkspace,  # real_workspace = F_work (mixed units) - REAL_WORKSPACE_* factors, powers, slopes, and RING_RESPONSE_* response blocks - type float64 ndarray, capacity at least (27, L)
    round_trip_delay_row_s: Float64Vector,  # round_trip_delay_row_s = T_rt (s) - round-trip group delay - type float64 ndarray, length at least L
    power_energy_response: RingResponseBlock,  # power_energy_response = R_opt (mixed units) - RING_RESPONSE_* power fractions (1), energies (J/W), and loss slope (1/rad) - type float64 ndarray, capacity at least (8, L)
) -> (
    None  # return = None - write the ring response and loss slope per radian into power_energy_response - type None
):
    _validation_ring_workspace_buffers(
        line_count,
        complex_workspace,
        real_workspace,
        round_trip_delay_row_s,
        power_energy_response,
    )
    quarter_propagation_row = complex_workspace[COMPLEX_WORKSPACE_ROW_QUARTER_RING_FIELD_PROPAGATION_FACTOR]
    inverse_quarter_propagation_row = complex_workspace[
        COMPLEX_WORKSPACE_ROW_INVERSE_QUARTER_RING_FIELD_PROPAGATION_FACTOR
    ]
    scatterer_reflection_row = complex_workspace[COMPLEX_WORKSPACE_ROW_SCATTERER_FIELD_REFLECTION_COEFFICIENT]
    d_scatterer_reflection_dphi_row = complex_workspace[
        COMPLEX_WORKSPACE_ROW_SCATTERER_FIELD_REFLECTION_ROUND_TRIP_PHASE_DERIVATIVE
    ]
    cw_field_row = complex_workspace[COMPLEX_WORKSPACE_ROW_CLOCKWISE_FIELD_AMPLITUDE]
    # retain a distinct field row for each circulation direction.
    ccw_field_row = complex_workspace[COMPLEX_WORKSPACE_ROW_COUNTERCLOCKWISE_FIELD_AMPLITUDE]
    d_cw_field_dphi_row = complex_workspace[
        COMPLEX_WORKSPACE_ROW_CLOCKWISE_FIELD_AMPLITUDE_ROUND_TRIP_PHASE_DERIVATIVE
    ]
    d_ccw_field_dphi_row = complex_workspace[
        COMPLEX_WORKSPACE_ROW_COUNTERCLOCKWISE_FIELD_AMPLITUDE_ROUND_TRIP_PHASE_DERIVATIVE
    ]
    # build the loop equations separately at each wavelength.
    for line_index in range(line_count):
        quarter_propagation = quarter_propagation_row[line_index]
        inverse_quarter_propagation = inverse_quarter_propagation_row[line_index]
        scatterer_reflection = scatterer_reflection_row[line_index]
        d_scatterer_reflection_dphi = d_scatterer_reflection_dphi_row[line_index]
        scatterer_reflection_conj = scatterer_reflection.conjugate()
        through_self_coupling = real_workspace[
            REAL_WORKSPACE_ROW_THROUGH_COUPLER_FIELD_SELF_COUPLING, line_index
        ]
        # the drop coupler sets how much field stays in each circulating path.
        drop_self_coupling = real_workspace[REAL_WORKSPACE_ROW_DROP_COUPLER_FIELD_SELF_COUPLING, line_index]
        scatterer_reflectance = _helper_squared_magnitude(scatterer_reflection)
        d_scatterer_reflectance_dphi = 2.0 * (scatterer_reflection_conj * d_scatterer_reflection_dphi).real
        inverse_scatterer_power_transmission = 1.0 / (1.0 - scatterer_reflectance)
        d_inverse_scatterer_power_transmission_dphi = (
            inverse_scatterer_power_transmission
            * inverse_scatterer_power_transmission
            * d_scatterer_reflectance_dphi
        )
        inverse_scatterer_field_transmission = math.sqrt(inverse_scatterer_power_transmission)
        # save the scatterer transmission factor for the later field propagation pass.
        real_workspace[REAL_WORKSPACE_ROW_INVERSE_SCATTERER_FIELD_TRANSMISSION, line_index] = (
            inverse_scatterer_field_transmission
        )
        real_workspace[
            REAL_WORKSPACE_ROW_INVERSE_SCATTERER_FIELD_TRANSMISSION_ROUND_TRIP_PHASE_DERIVATIVE, line_index
        ] = (0.5 * d_inverse_scatterer_power_transmission_dphi / inverse_scatterer_field_transmission)
        inverse_through_self_coupling = 1.0 / through_self_coupling
        inverse_drop_self_coupling = 1.0 / drop_self_coupling
        half_propagation = quarter_propagation * quarter_propagation
        inverse_half_propagation = inverse_quarter_propagation * inverse_quarter_propagation
        # combine opposite propagation directions and differentiate the same path sum.
        half_path_sum = (
            drop_self_coupling * half_propagation + inverse_drop_self_coupling * inverse_half_propagation
        )
        d_half_path_sum_dphi = (
            -0.5j * drop_self_coupling * half_propagation
            + 0.5j * inverse_drop_self_coupling * inverse_half_propagation
        )
        cw_internal_transfer_numerator = (
            drop_self_coupling * half_propagation * half_propagation
            + inverse_drop_self_coupling * scatterer_reflectance
        )
        d_cw_transfer_numerator_dphi = (
            -1j * drop_self_coupling * half_propagation * half_propagation
            + inverse_drop_self_coupling * d_scatterer_reflectance_dphi
        )
        ccw_internal_transfer_numerator = (
            drop_self_coupling * scatterer_reflectance
            + inverse_drop_self_coupling * inverse_half_propagation * inverse_half_propagation
        )
        d_ccw_transfer_numerator_dphi = (
            drop_self_coupling * d_scatterer_reflectance_dphi
            + 1j * inverse_drop_self_coupling * inverse_half_propagation * inverse_half_propagation
        )
        # impose closure after one round trip to determine both circulating fields.
        loop_matrix_11 = (
            1.0
            - through_self_coupling * inverse_scatterer_power_transmission * cw_internal_transfer_numerator
        )
        d_loop_matrix_11_dphi = -through_self_coupling * (
            d_inverse_scatterer_power_transmission_dphi * cw_internal_transfer_numerator
            + inverse_scatterer_power_transmission * d_cw_transfer_numerator_dphi
        )
        loop_matrix_22 = (
            1.0
            - inverse_through_self_coupling
            * inverse_scatterer_power_transmission
            * ccw_internal_transfer_numerator
        )
        d_loop_matrix_22_dphi = -inverse_through_self_coupling * (
            d_inverse_scatterer_power_transmission_dphi * ccw_internal_transfer_numerator
            + inverse_scatterer_power_transmission * d_ccw_transfer_numerator_dphi
        )
        off_diagonal_product = (
            scatterer_reflectance
            * inverse_scatterer_power_transmission
            * inverse_scatterer_power_transmission
            * half_path_sum
            * half_path_sum
        )
        d_off_diagonal_product_dphi = (
            (
                d_scatterer_reflectance_dphi * inverse_scatterer_power_transmission
                + 2.0 * scatterer_reflectance * d_inverse_scatterer_power_transmission_dphi
            )
            * inverse_scatterer_power_transmission
            * half_path_sum
            * half_path_sum
            + 2.0
            * scatterer_reflectance
            * inverse_scatterer_power_transmission
            * inverse_scatterer_power_transmission
            * half_path_sum
            * d_half_path_sum_dphi
        )
        # the two-by-two determinant is the common denominator in the field solution.
        inverse_loop_determinant = _helper_complex_reciprocal(loop_matrix_11 * loop_matrix_22 - off_diagonal_product)
        d_loop_determinant_dphi = (
            d_loop_matrix_11_dphi * loop_matrix_22
            + loop_matrix_11 * d_loop_matrix_22_dphi
            - d_off_diagonal_product_dphi
        )
        cw_drive_over_determinant = (
            complex(0.0, -real_workspace[REAL_WORKSPACE_ROW_THROUGH_COUPLER_FIELD_CROSS_COUPLING, line_index])
            * inverse_loop_determinant
        )
        cw_field = loop_matrix_22 * cw_drive_over_determinant
        ccw_loop_coupling = (
            -inverse_through_self_coupling
            * inverse_scatterer_power_transmission
            * half_path_sum
            * scatterer_reflection
        )
        ccw_field = ccw_loop_coupling * cw_drive_over_determinant
        # save the solved fields and slopes for the segment energy calculation.
        cw_field_row[line_index] = cw_field
        ccw_field_row[line_index] = ccw_field
        d_cw_field_dphi_row[line_index] = (
            d_loop_matrix_22_dphi * cw_drive_over_determinant
            - cw_field * d_loop_determinant_dphi * inverse_loop_determinant
        )
        d_ccw_field_dphi_row[line_index] = (
            -inverse_through_self_coupling
            * (
                (
                    d_inverse_scatterer_power_transmission_dphi * half_path_sum
                    + inverse_scatterer_power_transmission * d_half_path_sum_dphi
                )
                * scatterer_reflection
                + inverse_scatterer_power_transmission * half_path_sum * d_scatterer_reflection_dphi
            )
            * cw_drive_over_determinant
            - ccw_field * d_loop_determinant_dphi * inverse_loop_determinant
        )
    # start from the closed-loop field at each wavelength and trace it to the drop coupler.
    for line_index in range(line_count):
        quarter_propagation = quarter_propagation_row[line_index]
        inverse_quarter_propagation = inverse_quarter_propagation_row[line_index]
        # each quarter turn contributes one quarter of the round-trip phase to the field derivative.
        d_quarter_propagation_dphi = -0.25j * quarter_propagation
        d_inverse_quarter_propagation_dphi = 0.25j * inverse_quarter_propagation
        scatterer_reflection = scatterer_reflection_row[line_index]
        d_scatterer_reflection_dphi = d_scatterer_reflection_dphi_row[line_index]
        # the reverse scattering path uses the conjugate reflection amplitude.
        scatterer_reflection_conj = scatterer_reflection.conjugate()
        d_scatterer_reflection_conj_dphi = d_scatterer_reflection_dphi.conjugate()
        inverse_scatterer_field_transmission = real_workspace[
            REAL_WORKSPACE_ROW_INVERSE_SCATTERER_FIELD_TRANSMISSION, line_index
        ]
        d_inverse_scatterer_transmission_dphi = real_workspace[
            REAL_WORKSPACE_ROW_INVERSE_SCATTERER_FIELD_TRANSMISSION_ROUND_TRIP_PHASE_DERIVATIVE, line_index
        ]
        cw_field = cw_field_row[line_index]
        ccw_field = ccw_field_row[line_index]
        # propagate the derivatives from the same starting boundary as the fields.
        d_cw_field_dphi = d_cw_field_dphi_row[line_index]
        d_ccw_field_dphi = d_ccw_field_dphi_row[line_index]
        through_cross_coupling = real_workspace[
            REAL_WORKSPACE_ROW_THROUGH_COUPLER_FIELD_CROSS_COUPLING, line_index
        ]
        drop_cross_coupling = real_workspace[REAL_WORKSPACE_ROW_DROP_COUPLER_FIELD_CROSS_COUPLING, line_index]
        drop_self_coupling = real_workspace[REAL_WORKSPACE_ROW_DROP_COUPLER_FIELD_SELF_COUPLING, line_index]
        power_energy_response[RING_RESPONSE_ROW_REFLECTED_POWER_FRACTION, line_index] = (
            through_cross_coupling * through_cross_coupling * _helper_squared_magnitude(ccw_field)
        )
        # start the energy sum with the squared amplitude at the segment entrance.
        cw_segment_power_sum = _helper_squared_magnitude(cw_field)
        d_cw_segment_power_sum_dphi = _helper_squared_magnitude_derivative(cw_field, d_cw_field_dphi)
        d_cw_field_dphi = d_quarter_propagation_dphi * cw_field + quarter_propagation * d_cw_field_dphi
        cw_field = quarter_propagation * cw_field
        d_ccw_field_dphi = (
            d_ccw_field_dphi * inverse_quarter_propagation + ccw_field * d_inverse_quarter_propagation_dphi
        )
        ccw_field = ccw_field * inverse_quarter_propagation
        # accumulate the reverse-wave contribution at its own entrance plane.
        ccw_segment_power_sum = _helper_squared_magnitude(ccw_field)
        d_ccw_segment_power_sum_dphi = _helper_squared_magnitude_derivative(ccw_field, d_ccw_field_dphi)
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
            (
                d_ccw_field_dphi
                - d_scatterer_reflection_dphi * cw_field
                - scatterer_reflection * d_cw_field_dphi
            )
            * inverse_scatterer_field_transmission
            + ccw_scatter_numerator * d_inverse_scatterer_transmission_dphi,
        )
        cw_field = cw_scatter_numerator * inverse_scatterer_field_transmission
        # transmission normalizes the fields on opposite sides of the scatterer.
        ccw_field = ccw_scatter_numerator * inverse_scatterer_field_transmission
        cw_segment_power_sum += _helper_squared_magnitude(cw_field)
        d_cw_segment_power_sum_dphi += _helper_squared_magnitude_derivative(cw_field, d_cw_field_dphi)
        d_cw_field_dphi = d_quarter_propagation_dphi * cw_field + quarter_propagation * d_cw_field_dphi
        cw_field = quarter_propagation * cw_field
        d_ccw_field_dphi = (
            d_ccw_field_dphi * inverse_quarter_propagation + ccw_field * d_inverse_quarter_propagation_dphi
        )
        # the inverse propagation factor transfers the backward wave toward the next boundary.
        ccw_field = ccw_field * inverse_quarter_propagation
        ccw_segment_power_sum += _helper_squared_magnitude(ccw_field)
        d_ccw_segment_power_sum_dphi += _helper_squared_magnitude_derivative(ccw_field, d_ccw_field_dphi)
        power_energy_response[RING_RESPONSE_ROW_CLOCKWISE_DROP_POWER_FRACTION, line_index] = (
            drop_cross_coupling * drop_cross_coupling * _helper_squared_magnitude(cw_field)
        )
        d_cw_field_dphi = drop_self_coupling * d_cw_field_dphi
        cw_field = drop_self_coupling * cw_field
        # differentiate the drop-coupler relation at fixed coupling strength.
        d_ccw_field_dphi = d_ccw_field_dphi / drop_self_coupling
        ccw_field = ccw_field / drop_self_coupling
        power_energy_response[RING_RESPONSE_ROW_COUNTERCLOCKWISE_ADD_PORT_POWER_FRACTION, line_index] = (
            drop_cross_coupling * drop_cross_coupling * _helper_squared_magnitude(ccw_field)
        )
        cw_field_row[line_index] = cw_field
        ccw_field_row[line_index] = ccw_field
        d_cw_field_dphi_row[line_index] = d_cw_field_dphi
        # retain the boundary slopes so the final pass continues from the same optical state.
        d_ccw_field_dphi_row[line_index] = d_ccw_field_dphi
        real_workspace[REAL_WORKSPACE_ROW_CLOCKWISE_SEGMENT_INPUT_POWER_SUM, line_index] = (
            cw_segment_power_sum
        )
        real_workspace[REAL_WORKSPACE_ROW_COUNTERCLOCKWISE_SEGMENT_INPUT_POWER_SUM, line_index] = (
            ccw_segment_power_sum
        )
        real_workspace[
            REAL_WORKSPACE_ROW_CLOCKWISE_SEGMENT_INPUT_POWER_SUM_ROUND_TRIP_PHASE_DERIVATIVE, line_index
        ] = d_cw_segment_power_sum_dphi
        real_workspace[
            REAL_WORKSPACE_ROW_COUNTERCLOCKWISE_SEGMENT_INPUT_POWER_SUM_ROUND_TRIP_PHASE_DERIVATIVE,
            line_index,
        ] = d_ccw_segment_power_sum_dphi
    # trace the remaining half ring and convert its segment powers to energy and loss.
    for line_index in range(line_count):
        quarter_propagation = quarter_propagation_row[line_index]
        inverse_quarter_propagation = inverse_quarter_propagation_row[line_index]
        # differentiate the final two segments using the same quarter-turn phase factor.
        d_quarter_propagation_dphi = -0.25j * quarter_propagation
        d_inverse_quarter_propagation_dphi = 0.25j * inverse_quarter_propagation
        scatterer_reflection = scatterer_reflection_row[line_index]
        d_scatterer_reflection_dphi = d_scatterer_reflection_dphi_row[line_index]
        # reverse scattering contributes the complex conjugate of the forward reflection.
        scatterer_reflection_conj = scatterer_reflection.conjugate()
        d_scatterer_reflection_conj_dphi = d_scatterer_reflection_dphi.conjugate()
        inverse_scatterer_field_transmission = real_workspace[
            REAL_WORKSPACE_ROW_INVERSE_SCATTERER_FIELD_TRANSMISSION, line_index
        ]
        d_inverse_scatterer_transmission_dphi = real_workspace[
            REAL_WORKSPACE_ROW_INVERSE_SCATTERER_FIELD_TRANSMISSION_ROUND_TRIP_PHASE_DERIVATIVE, line_index
        ]
        cw_field = cw_field_row[line_index]
        ccw_field = ccw_field_row[line_index]
        # keep the backward field slope aligned with its boundary field.
        d_cw_field_dphi = d_cw_field_dphi_row[line_index]
        d_ccw_field_dphi = d_ccw_field_dphi_row[line_index]
        cw_segment_power_sum = real_workspace[
            REAL_WORKSPACE_ROW_CLOCKWISE_SEGMENT_INPUT_POWER_SUM, line_index
        ] + _helper_squared_magnitude(cw_field)
        d_cw_segment_power_sum_dphi = real_workspace[
            REAL_WORKSPACE_ROW_CLOCKWISE_SEGMENT_INPUT_POWER_SUM_ROUND_TRIP_PHASE_DERIVATIVE, line_index
        ] + _helper_squared_magnitude_derivative(cw_field, d_cw_field_dphi)
        d_cw_field_dphi = d_quarter_propagation_dphi * cw_field + quarter_propagation * d_cw_field_dphi
        cw_field = quarter_propagation * cw_field
        # use the product rule for both the propagation factor and the incident field.
        d_ccw_field_dphi = (
            d_ccw_field_dphi * inverse_quarter_propagation + ccw_field * d_inverse_quarter_propagation_dphi
        )
        ccw_field = ccw_field * inverse_quarter_propagation
        ccw_segment_power_sum = real_workspace[
            REAL_WORKSPACE_ROW_COUNTERCLOCKWISE_SEGMENT_INPUT_POWER_SUM, line_index
        ] + _helper_squared_magnitude(ccw_field)
        d_ccw_segment_power_sum_dphi = real_workspace[
            REAL_WORKSPACE_ROW_COUNTERCLOCKWISE_SEGMENT_INPUT_POWER_SUM_ROUND_TRIP_PHASE_DERIVATIVE,
            line_index,
        ] + _helper_squared_magnitude_derivative(ccw_field, d_ccw_field_dphi)
        cw_scatter_numerator = cw_field - scatterer_reflection_conj * ccw_field
        ccw_scatter_numerator = ccw_field - scatterer_reflection * cw_field
        # scattering mixes the two incident slopes as well as the two field amplitudes.
        d_cw_field_dphi, d_ccw_field_dphi = (
            (
                d_cw_field_dphi
                - d_scatterer_reflection_conj_dphi * ccw_field
                - scatterer_reflection_conj * d_ccw_field_dphi
            )
            * inverse_scatterer_field_transmission
            + cw_scatter_numerator * d_inverse_scatterer_transmission_dphi,
            (
                d_ccw_field_dphi
                - d_scatterer_reflection_dphi * cw_field
                - scatterer_reflection * d_cw_field_dphi
            )
            * inverse_scatterer_field_transmission
            + ccw_scatter_numerator * d_inverse_scatterer_transmission_dphi,
        )
        cw_field = cw_scatter_numerator * inverse_scatterer_field_transmission
        ccw_field = ccw_scatter_numerator * inverse_scatterer_field_transmission
        cw_segment_power_sum += _helper_squared_magnitude(cw_field)
        d_cw_segment_power_sum_dphi += _helper_squared_magnitude_derivative(cw_field, d_cw_field_dphi)
        d_ccw_field_dphi = (
            d_ccw_field_dphi * inverse_quarter_propagation + ccw_field * d_inverse_quarter_propagation_dphi
        )
        # advance the field to the last segment boundary before completing the energy sum.
        cw_field = quarter_propagation * cw_field
        ccw_field = ccw_field * inverse_quarter_propagation
        ccw_segment_power_sum += _helper_squared_magnitude(ccw_field)
        d_ccw_segment_power_sum_dphi += _helper_squared_magnitude_derivative(ccw_field, d_ccw_field_dphi)
        power_energy_response[RING_RESPONSE_ROW_THROUGH_POWER_FRACTION, line_index] = _helper_squared_magnitude(
            real_workspace[REAL_WORKSPACE_ROW_THROUGH_COUPLER_FIELD_SELF_COUPLING, line_index]
            - 1j
            * real_workspace[REAL_WORKSPACE_ROW_THROUGH_COUPLER_FIELD_CROSS_COUPLING, line_index]
            * cw_field
        )
        quarter_ring_energy_per_power, quarter_ring_loss_fraction = physics_quarter_ring_energy_per_power_and_loss_fraction(
            real_workspace[REAL_WORKSPACE_ROW_ROUND_TRIP_FIELD_LOSS_EXPONENT, line_index],
            round_trip_delay_row_s[line_index],
        )
        # convert the separate clockwise and counterclockwise sums to energy per input watt.
        power_energy_response[RING_RESPONSE_ROW_CLOCKWISE_STORED_ENERGY_PER_INPUT_POWER, line_index] = (
            cw_segment_power_sum * quarter_ring_energy_per_power
        )
        power_energy_response[
            RING_RESPONSE_ROW_COUNTERCLOCKWISE_STORED_ENERGY_PER_INPUT_POWER, line_index
        ] = (ccw_segment_power_sum * quarter_ring_energy_per_power)
        power_energy_response[RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION, line_index] = (
            cw_segment_power_sum + ccw_segment_power_sum
        ) * quarter_ring_loss_fraction
        power_energy_response[
            RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION_ROUND_TRIP_PHASE_DERIVATIVE, line_index
        ] = (d_cw_segment_power_sum_dphi + d_ccw_segment_power_sum_dphi) * quarter_ring_loss_fraction
