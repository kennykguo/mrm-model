# Calculate power absorbed at a trial temperature and pass accepted power downstream.
from __future__ import annotations

from numba import njit

from mrm.plant.optical.bounds import (
    physics_bound_ring_absorbed_power_and_phase_curvature,
    physics_bound_ring_absorbed_power_phase_derivative,
)
from mrm.plant.optical.bus_power import (
    physics_write_bus_output_and_returned_reflection_powers,
    physics_write_bus_output_powers,
)
from mrm.plant.optical.heat_views import (
    packing_view_self_heating_optical_inputs,
    packing_view_self_heating_optical_outputs,
)
from mrm.plant.optical.layout import (
    LASER_LINE_OUTPUT_ROW_COUNT,
    LAST_EVALUATION_CACHE_FIELD_COUNT,
    LAST_EVALUATION_METADATA_FIELD_RING_INDEX,
    LAST_EVALUATION_METADATA_FIELD_TEMPERATURE,
    RING_LINE_OUTPUT_ROW_COUNT,
    SELF_HEATING_HEADER_FIXED_FIELD_COUNT,
    SELF_HEATING_HEADER_INDEX_BUS_INPUT_POWER_OFFSET,
    SELF_HEATING_HEADER_INDEX_BUS_OUTPUT_SEGMENT_TRANSMISSION_OFFSET,
    SELF_HEATING_HEADER_INDEX_COMMIT_OPTICAL_DERIVATIVES_FLAG,
    SELF_HEATING_HEADER_INDEX_CURRENT_RING_INPUT_POWER_OFFSET,
    SELF_HEATING_HEADER_INDEX_LASER_LINE_COUNT,
    SELF_HEATING_HEADER_INDEX_LASER_LINE_OUTPUTS_OFFSET,
    SELF_HEATING_HEADER_INDEX_LAST_EVALUATION_CACHE_OFFSET,
    SELF_HEATING_HEADER_INDEX_RESERVED_MODE_ORDER_COUNT,
    SELF_HEATING_HEADER_INDEX_RESERVED_MODEL_FLAG,
    SELF_HEATING_HEADER_INDEX_RING_COUNT,
    SELF_HEATING_HEADER_INDEX_RING_LINE_OUTPUTS_OFFSET,
    SELF_HEATING_HEADER_INDEX_RING_PARAMETER_BLOCK_OFFSET,
    SELF_HEATING_HEADER_INDEX_TWO_DATA_LEVELS_FLAG,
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
    SELF_HEATING_RING_ROW_PROBABILITY_OF_ONE,
    SELF_HEATING_RING_ROW_REFERENCE_TEMPERATURE,
    SELF_HEATING_RING_ROW_REFERENCE_THERMAL_TUNING_SLOPE,
    SELF_HEATING_RING_ROW_RELATIVE_THERMAL_TUNING_CURVATURE,
    Float64Matrix,
    Float64Tensor,
    Float64Vector,
    PackedOpticalIndices,
    PackedOpticalValues,
    _as_unsigned_array_index,
)
from mrm.plant.optical.response import (
    physics_evaluate_ring_absorbed_power_and_resonance_wavelength_derivative,
    physics_evaluate_ring_optical_outputs,
)


# set a ring's optical phase for a trial temperature and return its tuning slope.
# with temperature change dT from the reference, shift resonance by s0*(dT + beta*dT**2/2).
# convert that shift into phase at each fixed laser wavelength.
# if this is the first ring in bus order, also initialize its input power after the first bus segment.
# units - K, m, rad.
# x
# axes - N = physical rings, L = laser lines.
@njit(cache=True, _nrt=False)
def _physics_set_trial_temperature_phase(
    trial_temperature_k: float,  # trial_temperature_k = T (K) - trial or accepted ring temperature - type float scalar
    ring_index: int,  # ring_index = k (1) - physical ring index - type int scalar
    bus_position: int,  # bus_position = j (1) - position in the forward bus traversal - type int scalar
    p_in: Float64Vector,  # p_in = P_in (W) - bus input power per laser line - type float64 ndarray, shape (L,)
    pcur: Float64Vector,  # pcur = P_current (W) - input power of the ring currently being solved - type float64 ndarray, shape (L,)
    ring_rows: Float64Matrix,  # ring_rows = R_ring (mixed units) - SELF_HEATING_RING_ROW_* ring parameters - type float64 ndarray, shape (5, N)
    line_rows: Float64Tensor,  # line_rows = R_line (mixed units) - SELF_HEATING_RING_LINE_ROW_* optical parameters and phase work arrays - type float64 ndarray, shape (13, N, L)
) -> (
    float  # return = dlambda_r/dT (m/K) - tuning slope at the trial temperature - type float scalar
):
    # measure temperature relative to the ring's thermal tuning reference.
    temperature_change_k = (
        trial_temperature_k - ring_rows[SELF_HEATING_RING_ROW_REFERENCE_TEMPERATURE, ring_index]
    )
    reference_tuning_slope_m_per_k = ring_rows[
        SELF_HEATING_RING_ROW_REFERENCE_THERMAL_TUNING_SLOPE, ring_index
    ]
    tuning_curvature_per_k = ring_rows[SELF_HEATING_RING_ROW_RELATIVE_THERMAL_TUNING_CURVATURE, ring_index]
    # integrate the local tuning slope over the temperature change, including the quadratic curvature term.
    resonance_shift_m = reference_tuning_slope_m_per_k * (
        temperature_change_k + 0.5 * tuning_curvature_per_k * temperature_change_k * temperature_change_k
    )
    # update the trial phase at each wavelength using the ring's thermal phase sensitivity.
    for line_index in range(line_rows.shape[2]):
        d_phase_d_resonance_wavelength = line_rows[
            SELF_HEATING_RING_LINE_ROW_PHASE_RESONANCE_WAVELENGTH_DERIVATIVE, ring_index, line_index
        ]
        # add the thermo-optic phase shift to each data level's reference phase.
        line_rows[SELF_HEATING_RING_LINE_ROW_LEVEL_ZERO_CURRENT_ROUND_TRIP_PHASE, ring_index, line_index] = (
            line_rows[
                SELF_HEATING_RING_LINE_ROW_LEVEL_ZERO_REFERENCE_ROUND_TRIP_PHASE, ring_index, line_index
            ]
            + d_phase_d_resonance_wavelength * resonance_shift_m
        )
        # shift level one's reference phase by its phase sensitivity times the resonance displacement.
        line_rows[SELF_HEATING_RING_LINE_ROW_LEVEL_ONE_CURRENT_ROUND_TRIP_PHASE, ring_index, line_index] = (
            line_rows[SELF_HEATING_RING_LINE_ROW_LEVEL_ONE_REFERENCE_ROUND_TRIP_PHASE, ring_index, line_index]
            + d_phase_d_resonance_wavelength * resonance_shift_m
        )
    if bus_position == 0:  # the walk (re)starts at the first ring in bus order
        bus_segment_power_transmission = ring_rows[
            SELF_HEATING_RING_ROW_BUS_SEGMENT_POWER_TRANSMISSION, ring_index
        ]
        # initialize the power incident on the first ring after bus attenuation.
        for line_index in range(pcur.shape[0]):
            # attenuate the incident spectrum before it reaches the first ring.
            pcur[line_index] = p_in[line_index] * bus_segment_power_transmission
    # differentiate the quadratic wavelength tuning law at the trial temperature.
    return reference_tuning_slope_m_per_k * (1.0 + tuning_curvature_per_k * temperature_change_k)

# evaluate optical heating at a trial temperature without advancing time.
# include every laser line and both data levels when enabled.
# use input power from the already-solved upstream rings.
# use the same two-direction field calculation for zero and nonzero backscatter.
# the thermal solver accepts or rejects this trial temperature.
# x
@njit(cache=True, _nrt=False)
def physics_absorbed_power_at_trial_temperature(
    t: float,  # t = T (K) - trial ring temperature - type float scalar
    k: int,  # k = k (1) - ring index - type int scalar
    packed_f: PackedOpticalValues,  # packed_f = optics_state (mixed units) - SELF_HEATING_HEADER_* blocks with SELF_HEATING_RING_ROW_* and SELF_HEATING_RING_LINE_ROW_* field units - type float64 ndarray, shape (packed_value_count,)
    packed_i: PackedOpticalIndices,  # packed_i = offsets (1) - integer counts, indices, and block positions - type int64 ndarray, shape (packed_index_count,)
) -> tuple[
    float,  # return[0] = P_abs(T) (W) - total absorbed power - type float scalar
    float,  # return[1] = dP_abs/dT (W/K) - temperature derivative - type float scalar
]:
    p_in, current_ring_input_power_w, ring_rows, line_rows, rb, complex_workspace, real_workspace = packing_view_self_heating_optical_inputs(
        packed_f, packed_i
    )
    ring_count = packed_i[SELF_HEATING_HEADER_INDEX_RING_COUNT]
    # set the trial phase and obtain the local wavelength-per-kelvin slope for the chain rule.
    tuning_slope_m_per_k = _physics_set_trial_temperature_phase(
        t,
        k,
        packed_i[SELF_HEATING_HEADER_FIXED_FIELD_COUNT + ring_count + k],
        p_in,
        current_ring_input_power_w,
        ring_rows,
        line_rows,
    )
    absorbed_power_w, d_absorbed_power_d_resonance_wavelength = physics_evaluate_ring_absorbed_power_and_resonance_wavelength_derivative(
        k,
        current_ring_input_power_w,
        ring_rows[SELF_HEATING_RING_ROW_PROBABILITY_OF_ONE, k],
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
        rb,
        line_rows[SELF_HEATING_RING_LINE_ROW_PHASE_RESONANCE_WAVELENGTH_DERIVATIVE],
        packed_i[SELF_HEATING_HEADER_INDEX_TWO_DATA_LEVELS_FLAG] != 0,
        packed_i[SELF_HEATING_HEADER_INDEX_RESERVED_MODEL_FLAG] != 0,
        packed_i[SELF_HEATING_HEADER_INDEX_RESERVED_MODE_ORDER_COUNT],
        complex_workspace,
        real_workspace,
    )
    # At fixed incident power, coupler strengths and loss, temperature moves the resonance wavelength lambda.
    # The chain rule gives dP/dT (W/K) = dP/dlambda (W/m) times dlambda/dT (m/K).
    return (
        absorbed_power_w,
        d_absorbed_power_d_resonance_wavelength * tuning_slope_m_per_k,
    )

# save optical outputs after the thermal solver accepts a ring temperature.
# write ring outputs, pass through power to the next ring, and finalize bus outputs after the last ring.
# starting at the first ring resets the forward pass, so repeated outer sweeps need no separate reset.
# x
# evaluate the accepted ring temperature and pass its transmitted light downstream.
@njit(cache=True, _nrt=False)
def physics_commit_optics_at_solved_temperature(
    t: float,  # t = T (K) - trial or accepted ring temperature - type float scalar
    k: int,  # k = k (1) - physical ring index - type int scalar
    packed_f: PackedOpticalValues,  # packed_f = optics_state (mixed units) - SELF_HEATING_HEADER_* blocks with SELF_HEATING_RING_ROW_*, SELF_HEATING_RING_LINE_ROW_*, and cache field units - type float64 ndarray, shape (packed_value_count,)
    packed_i: PackedOpticalIndices,  # packed_i = offsets (1) - SELF_HEATING_HEADER_* counts, flags, and packed-array positions - type int64 ndarray, shape (packed_index_count,)
) -> (
    None  # return = None - commit optical outputs at the accepted temperature into packed_f - type None
):
    p_in, current_ring_input_power_w, ring_rows, line_rows, rb, complex_workspace, real_workspace = packing_view_self_heating_optical_inputs(
        packed_f, packed_i
    )
    out_rl, out_r, out_l = packing_view_self_heating_optical_outputs(packed_f, packed_i)
    ring_count = packed_i[SELF_HEATING_HEADER_INDEX_RING_COUNT]
    # use the inverse bus-order map to locate this physical ring along the optical path.
    bus_position = packed_i[SELF_HEATING_HEADER_FIXED_FIELD_COUNT + ring_count + k]
    _physics_set_trial_temperature_phase(t, k, bus_position, p_in, current_ring_input_power_w, ring_rows, line_rows)
    physics_evaluate_ring_optical_outputs(
        k,
        current_ring_input_power_w,
        ring_rows[SELF_HEATING_RING_ROW_PROBABILITY_OF_ONE, k],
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
        rb,
        line_rows[SELF_HEATING_RING_LINE_ROW_PHASE_RESONANCE_WAVELENGTH_DERIVATIVE],
        packed_i[SELF_HEATING_HEADER_INDEX_TWO_DATA_LEVELS_FLAG] != 0,
        packed_i[SELF_HEATING_HEADER_INDEX_RESERVED_MODEL_FLAG] != 0,
        packed_i[SELF_HEATING_HEADER_INDEX_RESERVED_MODE_ORDER_COUNT],
        packed_i[SELF_HEATING_HEADER_INDEX_COMMIT_OPTICAL_DERIVATIVES_FLAG] != 0,
        out_rl,
        out_r,
        current_ring_input_power_w,
        complex_workspace,
        real_workspace,
    )
    # propagate through the next bus segment only when another ring follows.
    if bus_position + 1 < ring_count:
        # apply the segment loss before illuminating the next ring.
        next_segment_transmission = ring_rows[
            SELF_HEATING_RING_ROW_BUS_SEGMENT_POWER_TRANSMISSION,
            packed_i[SELF_HEATING_HEADER_FIXED_FIELD_COUNT + bus_position + 1],
        ]
        # update the incident spectrum one wavelength at a time.
        for line_index in range(current_ring_input_power_w.shape[0]):
            # multiply the transmitted watts by the power fraction surviving the next segment.
            current_ring_input_power_w[line_index] *= next_segment_transmission
    else:
        # the final ring instead sends its transmitted light to the bank's output segment.
        output_transmission_offset = packed_i[
            SELF_HEATING_HEADER_INDEX_BUS_OUTPUT_SEGMENT_TRANSMISSION_OFFSET
        ]
        # combine terminal bus power with the reflection returned toward the laser.
        physics_write_bus_output_and_returned_reflection_powers(
            p_in,
            packed_i[
                SELF_HEATING_HEADER_FIXED_FIELD_COUNT : SELF_HEATING_HEADER_FIXED_FIELD_COUNT + ring_count
            ],
            ring_rows[SELF_HEATING_RING_ROW_BUS_SEGMENT_POWER_TRANSMISSION],
            packed_f[output_transmission_offset],
            out_rl,
            out_l,
        )

# fill conservative limits for absorbed power and its temperature derivatives, for each ring.
# p_max is in W, dpdt_max in W/K, and d2p_max in W/K².
# upstream rings can only reduce input power.
# convert phase derivative bounds using the tuning law over |dT| <= dt_max_k.
# backscatter bounds require |rb| <= MAX_ROUND_TRIP_BACKSCATTER_FOR_VERIFIED_POWER_BOUNDS.
# use the forward-pass buffer as scratch between substeps.
# caching step
# x
# axes - N = physical rings.
@njit(cache=True, _nrt=False)
def physics_bound_absorbed_power_temperature_response(
    packed_f: PackedOpticalValues,  # packed_f = optics_state (mixed units) - SELF_HEATING_HEADER_* blocks with SELF_HEATING_RING_ROW_*, SELF_HEATING_RING_LINE_ROW_*, and cache field units - type float64 ndarray, shape (packed_value_count,)
    packed_i: PackedOpticalIndices,  # packed_i = offsets (1) - SELF_HEATING_HEADER_* counts, flags, and packed-array positions - type int64 ndarray, shape (packed_index_count,)
    dt_max_k: float,  # dt_max_k = Delta_T_max (K) - bound on the temperature excursion from the reference - type float scalar
    p_max: Float64Vector,  # p_max = P_max (W) - per-ring absorbed-power upper bounds - type float64 ndarray, shape (N,)
    d2p_max: Float64Vector,  # d2p_max = B_TT (W/K^2) - upper bounds on |d^2P_abs/dT^2| - type float64 ndarray, shape (N,)
    dpdt_max: Float64Vector,  # dpdt_max = B_T (W/K) - upper bounds on |dP_abs/dT| - type float64 ndarray, shape (N,)
) -> (
    None  # return = None - write bounds for absorbed watts, curvature and slope to p_max, d2p_max and dpdt_max - type None
):
    physics_bound_absorbed_power_temperature_response_from_ring_parameters(packed_f, packed_i, dt_max_k, p_max, d2p_max, dpdt_max)

# calculate thermal-solver bounds through the separate power and slope kernels.
# use the general ring response to calculate each power and derivative bound.
# the public bounds wrapper and sh_bounds alias both call this implementation.
# outputs are p_max in W, d2p_max in W/K², and dpdt_max in W/K.
# use the forward-pass buffer as scratch between substeps.
# x
# bound the heat a ring can absorb and how sharply that heat can change over the trial temperature range.
# axes - N = physical rings.
@njit(cache=True, _nrt=False)
def physics_bound_absorbed_power_temperature_response_from_ring_parameters(
    packed_f: PackedOpticalValues,  # packed_f = optics_state (mixed units) - SELF_HEATING_HEADER_* blocks with SELF_HEATING_RING_ROW_*, SELF_HEATING_RING_LINE_ROW_*, and cache field units - type float64 ndarray, shape (packed_value_count,)
    packed_i: PackedOpticalIndices,  # packed_i = offsets (1) - SELF_HEATING_HEADER_* counts, flags, and packed-array positions - type int64 ndarray, shape (packed_index_count,)
    dt_max_k: float,  # dt_max_k = Delta_T_max (K) - bound on the temperature excursion from the reference - type float scalar
    p_max: Float64Vector,  # p_max = P_max (W) - per-ring absorbed-power upper bounds - type float64 ndarray, shape (N,)
    d2p_max: Float64Vector,  # d2p_max = B_TT (W/K^2) - upper bounds on |d^2P_abs/dT^2| - type float64 ndarray, shape (N,)
    dpdt_max: Float64Vector,  # dpdt_max = B_T (W/K) - upper bounds on |dP_abs/dT| - type float64 ndarray, shape (N,)
) -> (
    None  # return = None - write bounds for absorbed watts, curvature and slope to p_max, d2p_max and dpdt_max - type None
):
    p_in, current_ring_input_power_w, ring_rows, line_rows, rb, complex_workspace, real_workspace = packing_view_self_heating_optical_inputs(
        packed_f, packed_i
    )
    ring_count = packed_i[SELF_HEATING_HEADER_INDEX_RING_COUNT]
    use_two_data_levels = packed_i[SELF_HEATING_HEADER_INDEX_TWO_DATA_LEVELS_FLAG] != 0
    # initialize the incident spectrum before computing bounds down the bank.
    for line_index in range(current_ring_input_power_w.shape[0]):
        current_ring_input_power_w[line_index] = p_in[line_index]
    # follow bus order because upstream losses set the power available downstream.
    for bus_position in range(ring_count):
        # bus order maps the traversal position to the ring's physical parameter row.
        ring_index = packed_i[SELF_HEATING_HEADER_FIXED_FIELD_COUNT + bus_position]
        bus_segment_transmission = ring_rows[SELF_HEATING_RING_ROW_BUS_SEGMENT_POWER_TRANSMISSION, ring_index]
        # transfer segment attenuation to the power used for this ring's bound.
        for line_index in range(current_ring_input_power_w.shape[0]):
            # attenuate each incident line by the bus transmission used for the power bound.
            current_ring_input_power_w[line_index] *= bus_segment_transmission
        absorbed_power_bound_w, absorbed_power_phase_curvature_bound = physics_bound_ring_absorbed_power_and_phase_curvature(
            ring_index,
            current_ring_input_power_w,
            ring_rows[SELF_HEATING_RING_ROW_PROBABILITY_OF_ONE, ring_index],
            line_rows[SELF_HEATING_RING_LINE_ROW_LEVEL_ZERO_ROUND_TRIP_FIELD_TRANSMISSION],
            line_rows[SELF_HEATING_RING_LINE_ROW_LEVEL_ONE_ROUND_TRIP_FIELD_TRANSMISSION],
            line_rows[SELF_HEATING_RING_LINE_ROW_LEVEL_ZERO_ABSORBED_SHARE_OF_INTRINSIC_LOSS],
            line_rows[SELF_HEATING_RING_LINE_ROW_LEVEL_ONE_ABSORBED_SHARE_OF_INTRINSIC_LOSS],
            line_rows[SELF_HEATING_RING_LINE_ROW_THROUGH_COUPLER_POWER_COUPLING],
            line_rows[SELF_HEATING_RING_LINE_ROW_DROP_COUPLER_POWER_COUPLING],
            use_two_data_levels,
        )
        absorbed_power_phase_derivative_bound = physics_bound_ring_absorbed_power_phase_derivative(
            ring_index,
            current_ring_input_power_w,
            ring_rows[SELF_HEATING_RING_ROW_PROBABILITY_OF_ONE, ring_index],
            line_rows[SELF_HEATING_RING_LINE_ROW_LEVEL_ZERO_ROUND_TRIP_FIELD_TRANSMISSION],
            line_rows[SELF_HEATING_RING_LINE_ROW_LEVEL_ONE_ROUND_TRIP_FIELD_TRANSMISSION],
            line_rows[SELF_HEATING_RING_LINE_ROW_LEVEL_ZERO_ABSORBED_SHARE_OF_INTRINSIC_LOSS],
            line_rows[SELF_HEATING_RING_LINE_ROW_LEVEL_ONE_ABSORBED_SHARE_OF_INTRINSIC_LOSS],
            line_rows[SELF_HEATING_RING_LINE_ROW_THROUGH_COUPLER_POWER_COUPLING],
            line_rows[SELF_HEATING_RING_LINE_ROW_DROP_COUPLER_POWER_COUPLING],
            use_two_data_levels,
        )
        phase_resonance_wavelength_derivative_bound = 0.0
        # account for each wavelength in the temperature-response bound.
        for line_index in range(current_ring_input_power_w.shape[0]):
            # a single conservative slope must cover the most phase-sensitive incident wavelength.
            phase_resonance_wavelength_derivative_bound = max(
                phase_resonance_wavelength_derivative_bound,
                abs(
                    line_rows[
                        SELF_HEATING_RING_LINE_ROW_PHASE_RESONANCE_WAVELENGTH_DERIVATIVE,
                        ring_index,
                        line_index,
                    ]
                ),
            )
        reference_tuning_slope_m_per_k = ring_rows[
            SELF_HEATING_RING_ROW_REFERENCE_THERMAL_TUNING_SLOPE, ring_index
        ]
        tuning_curvature_per_k = ring_rows[
            SELF_HEATING_RING_ROW_RELATIVE_THERMAL_TUNING_CURVATURE, ring_index
        ]
        # use the largest thermal tuning slope in the allowed temperature interval.
        max_tuning_slope_m_per_k = abs(reference_tuning_slope_m_per_k) * (
            1.0 + abs(tuning_curvature_per_k) * dt_max_k
        )
        p_max[ring_index] = absorbed_power_bound_w
        # chain rule through phase phi and wavelength lambda - watts per radian times radians per metre times metres per kelvin.
        dpdt_max[ring_index] = (
            absorbed_power_phase_derivative_bound
            * phase_resonance_wavelength_derivative_bound
            * max_tuning_slope_m_per_k
        )
        # a second temperature derivative contains two factors of the phase sensitivity.
        # second-order chain rule - add optical curvature times squared phase slope and optical slope times phase curvature.
        d2p_max[ring_index] = absorbed_power_phase_curvature_bound * (
            phase_resonance_wavelength_derivative_bound * max_tuning_slope_m_per_k
        ) ** 2 + absorbed_power_phase_derivative_bound * phase_resonance_wavelength_derivative_bound * abs(
            reference_tuning_slope_m_per_k * tuning_curvature_per_k
        )

# send the solved ring's through power to the next ring, including bus-segment loss.
# after the last ring, finalize the bus.
# full=False writes the bus powers needed inside a simulation block.
# full=True also writes returned reflection and the forward-power error bound.
# once ring temp is accepted, apply that segment power transmission to the next ring
# attenuate this ring's transmitted power over the next bus segment or write the final readout at the end of the bank.
@njit(cache=True, _nrt=False)
def physics_pass_through_power_to_next_ring(
    k: int,  # k = k (1) - physical ring index - type int scalar
    packed_f: PackedOpticalValues,  # packed_f = optics_state (mixed units) - SELF_HEATING_HEADER_* blocks with SELF_HEATING_RING_ROW_*, SELF_HEATING_RING_LINE_ROW_*, and cache field units - type float64 ndarray, shape (packed_value_count,)
    packed_i: PackedOpticalIndices,  # packed_i = offsets (1) - SELF_HEATING_HEADER_* counts, flags, and packed-array positions - type int64 ndarray, shape (packed_index_count,)
    full: bool = True,  # full = full_output (1) - write every output instead of the per-tick subset - type bool scalar
) -> (
    None  # return = None - update the downstream spectrum or terminal bus readout in packed_f - type None
):
    ring_count = packed_i[SELF_HEATING_HEADER_INDEX_RING_COUNT]
    line_count = packed_i[SELF_HEATING_HEADER_INDEX_LASER_LINE_COUNT]
    # locate the ring in propagation order to determine its downstream boundary.
    bus_position = packed_i[SELF_HEATING_HEADER_FIXED_FIELD_COUNT + ring_count + k]
    current_input_offset = packed_i[SELF_HEATING_HEADER_INDEX_CURRENT_RING_INPUT_POWER_OFFSET]
    # select the next bus segment when there is a downstream ring.
    if bus_position + 1 < ring_count:
        # retrieve the next segment's transmission from the packed ring parameters.
        next_segment_transmission = packed_f[
            _as_unsigned_array_index(
                packed_i[SELF_HEATING_HEADER_INDEX_RING_PARAMETER_BLOCK_OFFSET]
                + SELF_HEATING_RING_ROW_BUS_SEGMENT_POWER_TRANSMISSION * ring_count
                + packed_i[SELF_HEATING_HEADER_FIXED_FIELD_COUNT + bus_position + 1]
            )
        ]
        # pass the transmitted spectrum to the downstream boundary.
        for line_index in range(line_count):
            # each wavelength loses the same bus-segment fraction on its way to the next ring.
            packed_f[_as_unsigned_array_index(current_input_offset + line_index)] *= next_segment_transmission
    else:
        # build only the views needed to finalize bus outputs
        block_offset = packed_i[SELF_HEATING_HEADER_INDEX_BUS_INPUT_POWER_OFFSET]
        p_in = packed_f[block_offset : block_offset + line_count]
        # locate the segment-transmission row after the fixed header and preceding ring-parameter rows.
        block_offset = (
            packed_i[SELF_HEATING_HEADER_INDEX_RING_PARAMETER_BLOCK_OFFSET]
            + SELF_HEATING_RING_ROW_BUS_SEGMENT_POWER_TRANSMISSION * ring_count
        )
        bus_segment_transmission = packed_f[block_offset : block_offset + ring_count]
        block_offset = packed_i[SELF_HEATING_HEADER_INDEX_RING_LINE_OUTPUTS_OFFSET]
        out_rl = packed_f[
            block_offset : block_offset + RING_LINE_OUTPUT_ROW_COUNT * ring_count * line_count
        ].reshape((RING_LINE_OUTPUT_ROW_COUNT, ring_count, line_count))
        # locate the bank-level output rows in the shared optical state.
        block_offset = packed_i[SELF_HEATING_HEADER_INDEX_LASER_LINE_OUTPUTS_OFFSET]
        out_l = packed_f[block_offset : block_offset + LASER_LINE_OUTPUT_ROW_COUNT * line_count].reshape(
            (LASER_LINE_OUTPUT_ROW_COUNT, line_count)
        )
        # a full output request also needs the returned reflection and its error bound.
        if full:
            # full readout includes power returning toward the laser and the forward-error estimate.
            physics_write_bus_output_and_returned_reflection_powers(
                p_in,
                packed_i[
                    SELF_HEATING_HEADER_FIXED_FIELD_COUNT : SELF_HEATING_HEADER_FIXED_FIELD_COUNT + ring_count
                ],
                bus_segment_transmission,
                packed_f[packed_i[SELF_HEATING_HEADER_INDEX_BUS_OUTPUT_SEGMENT_TRANSMISSION_OFFSET]],
                out_rl,
                out_l,
            )
        else:
            # the reduced readout writes the forward bus powers alone.
            physics_write_bus_output_powers(
                p_in,
                packed_i[
                    SELF_HEATING_HEADER_FIXED_FIELD_COUNT : SELF_HEATING_HEADER_FIXED_FIELD_COUNT + ring_count
                ],
                bus_segment_transmission,
                packed_f[packed_i[SELF_HEATING_HEADER_INDEX_BUS_OUTPUT_SEGMENT_TRANSMISSION_OFFSET]],
                out_rl,
                out_l,
            )

# check whether the last cached optical evaluation used ring k at temperature t.
# x
@njit(cache=True, _nrt=False)
def cache_matches_last_optical_evaluation(
    k: int,  # k = k (1) - physical ring index - type int scalar
    t: float,  # t = T (K) - trial or accepted ring temperature - type float scalar
    packed_f: PackedOpticalValues,  # packed_f = optics_state (mixed units) - SELF_HEATING_HEADER_* blocks with SELF_HEATING_RING_ROW_*, SELF_HEATING_RING_LINE_ROW_*, and cache field units - type float64 ndarray, shape (packed_value_count,)
    packed_i: PackedOpticalIndices,  # packed_i = offsets (1) - SELF_HEATING_HEADER_* counts, flags, and packed-array positions - type int64 ndarray, shape (packed_index_count,)
) -> (
    bool  # return = same_evaluation (1) - true when ring index and temperature match the cache - type bool scalar
):
    # the cache metadata follows the two data-level response tables.
    last_evaluation_header_offset = (
        packed_i[SELF_HEATING_HEADER_INDEX_LAST_EVALUATION_CACHE_OFFSET]
        + 2 * packed_i[SELF_HEATING_HEADER_INDEX_LASER_LINE_COUNT] * LAST_EVALUATION_CACHE_FIELD_COUNT
    )
    return (
        packed_f[last_evaluation_header_offset + LAST_EVALUATION_METADATA_FIELD_RING_INDEX] == k
        and packed_f[last_evaluation_header_offset + LAST_EVALUATION_METADATA_FIELD_TEMPERATURE] == t
    )

# invalidate the last optical evaluation so the next commit must evaluate again.
# x
@njit(cache=True, _nrt=False)
def cache_clear_last_optical_evaluation(
    packed_f: PackedOpticalValues,  # packed_f = optics_state (mixed units) - SELF_HEATING_HEADER_* blocks with SELF_HEATING_RING_ROW_*, SELF_HEATING_RING_LINE_ROW_*, and cache field units - type float64 ndarray, shape (packed_value_count,)
    packed_i: PackedOpticalIndices,  # packed_i = offsets (1) - SELF_HEATING_HEADER_* counts, flags, and packed-array positions - type int64 ndarray, shape (packed_index_count,)
) -> (
    None  # return = None - invalidate the cached ring identifier in packed_f - type None
):
    # invalidate the saved ring index so a later solve cannot reuse stale fields.
    packed_f[
        packed_i[SELF_HEATING_HEADER_INDEX_LAST_EVALUATION_CACHE_OFFSET]
        + 2 * packed_i[SELF_HEATING_HEADER_INDEX_LASER_LINE_COUNT] * LAST_EVALUATION_CACHE_FIELD_COUNT
        + LAST_EVALUATION_METADATA_FIELD_RING_INDEX
    ] = -1.0
