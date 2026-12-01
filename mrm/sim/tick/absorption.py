# Evaluate absorbed power and commit the optical state after a temperature solve.
from __future__ import annotations

import numpy as np
from numba import njit
from numpy.typing import NDArray

from mrm.plant import optics
from mrm.sim.tick.optical_state import (
    E_THRU,
    _packing_extension_offset,
)


# return absorbed power (W) and dP_abs/dT (W/K) for one ring at t (K).
# optics.physics_evaluate_ring_optical_outputs supplies the response and slope.
# save ring k and temperature t so `physics_commit_optical_power_for_tick` can reuse this evaluation.
@njit(cache=True, _nrt=False)
def physics_trial_absorption_for_tick(
    t: float,  # t = T (K) - trial or accepted ring temperature - type float
    k: int,  # k = k (1) - physical ring index - type int
    packed_f: NDArray[np.float64],  # packed_f = f (mixed units) - mutable optical fields and through-power cache - type float64 ndarray, variable length
    packed_i: NDArray[np.int64],  # packed_i = i (1) - optical dimensions, bus order and block offsets - type int64 ndarray, variable length
) -> tuple[
    float,  # return[0] = P_abs (W) - expected absorbed power over both data levels and all laser lines - type float
    float,  # return[1] = dP_abs/dT (W/K) - absorption slope at fixed incident powers and drive levels - type float
]:
    p_in, pcur, ring_rows, line_rows, rbk, cw, fw = optics.packing_view_self_heating_optical_inputs(packed_f, packed_i)
    orl, orr, ol = optics.packing_view_self_heating_optical_outputs(packed_f, packed_i)
    # n is the ring count used to locate the inverse bus-order map.
    n = packed_i[optics.SELF_HEATING_HEADER_INDEX_RING_COUNT]
    o_thru = _packing_extension_offset(packed_i, E_THRU)
    nl = p_in.shape[0]
    # the inverse bus map gives the ring’s incident spectrum for this trial temperature.
    d_resonance_wavelength_dtemp = optics._physics_set_trial_temperature_phase(
        t, k, packed_i[optics.SELF_HEATING_HEADER_FIXED_FIELD_COUNT + n + k], p_in, pcur, ring_rows, line_rows
    )
    two = packed_i[optics.SELF_HEATING_HEADER_INDEX_TWO_DATA_LEVELS_FLAG] != 0
    # retain the through power of this trial so an accepted temperature can reuse the spectrum.
    pth = packed_f[o_thru : o_thru + nl]
    optics.physics_evaluate_ring_optical_outputs(
        k,
        pcur,
        ring_rows[optics.SELF_HEATING_RING_ROW_PROBABILITY_OF_ONE, k],
        line_rows[optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ZERO_CURRENT_ROUND_TRIP_PHASE],
        line_rows[optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ONE_CURRENT_ROUND_TRIP_PHASE],
        line_rows[optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ZERO_ROUND_TRIP_FIELD_TRANSMISSION],
        line_rows[optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ONE_ROUND_TRIP_FIELD_TRANSMISSION],
        line_rows[optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ZERO_ABSORBED_SHARE_OF_INTRINSIC_LOSS],
        line_rows[optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ONE_ABSORBED_SHARE_OF_INTRINSIC_LOSS],
        line_rows[optics.SELF_HEATING_RING_LINE_ROW_COUPLER_PHASE],
        line_rows[optics.SELF_HEATING_RING_LINE_ROW_THROUGH_COUPLER_POWER_COUPLING],
        line_rows[optics.SELF_HEATING_RING_LINE_ROW_DROP_COUPLER_POWER_COUPLING],
        line_rows[optics.SELF_HEATING_RING_LINE_ROW_ROUND_TRIP_GROUP_DELAY],
        rbk,
        line_rows[optics.SELF_HEATING_RING_LINE_ROW_PHASE_RESONANCE_WAVELENGTH_DERIVATIVE],
        two,
        True,
        orl,
        orr,
        pth,
        cw,
        fw,
    )
    # select the intrinsic loss and its phase derivative for a transmitted zero.
    res0 = fw[
        optics.REAL_WORKSPACE_LEVEL_ZERO_RESPONSE_START_ROW : optics.REAL_WORKSPACE_LEVEL_ZERO_RESPONSE_START_ROW
        + optics.RING_RESPONSE_ROW_COUNT
    ]
    # select the corresponding response at the one-level junction voltage.
    res1 = fw[
        optics.REAL_WORKSPACE_LEVEL_ONE_RESPONSE_START_ROW : optics.REAL_WORKSPACE_LEVEL_ONE_RESPONSE_START_ROW
        + optics.RING_RESPONSE_ROW_COUNT
    ]
    # the single-level mode assigns all data probability to the zero-level response.
    q1 = ring_rows[optics.SELF_HEATING_RING_ROW_PROBABILITY_OF_ONE, k] if two else 0.0
    # zero and one exhaust the possible data levels, so their probabilities sum to one.
    q0 = 1.0 - q1
    level0_absorbed_share_of_loss = line_rows[
        optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ZERO_ABSORBED_SHARE_OF_INTRINSIC_LOSS
    ]
    level1_absorbed_share_of_loss = line_rows[
        optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ONE_ABSORBED_SHARE_OF_INTRINSIC_LOSS
    ]
    d_phase_d_resonance_wavelength = line_rows[
        optics.SELF_HEATING_RING_LINE_ROW_PHASE_RESONANCE_WAVELENGTH_DERIVATIVE
    ]
    # sum independent laser powers and their wavelength slopes across the incident spectrum.
    absorbed_power_w = 0.0
    d_absorbed_power_d_resonance_wavelength = 0.0
    # l is the laser-line index, with independent optical power for each wavelength.
    for l in range(nl):
        # weight intrinsic loss by the fraction absorbed by the ring and the probability of a zero.
        absorbed_power_fraction = (
            q0
            * level0_absorbed_share_of_loss[k, l]
            * res0[optics.RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION, l]
        )
        # at fixed data probabilities and loss shares, the phase derivative acts on the intrinsic loss fraction.
        d_absorbed_fraction_dphi = (
            q0
            * level0_absorbed_share_of_loss[k, l]
            * res0[optics.RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION_ROUND_TRIP_PHASE_DERIVATIVE, l]
        )
        # include the one-level optical response only when the simulation resolves both drive voltages.
        if two:
            # weight the one-level absorbed fraction by its data probability.
            absorbed_power_fraction += (
                q1
                * level1_absorbed_share_of_loss[k, l]
                * res1[optics.RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION, l]
            )
            # the one-level phase slope contributes with the same probability and absorbed loss share.
            d_absorbed_fraction_dphi += (
                q1
                * level1_absorbed_share_of_loss[k, l]
                * res1[optics.RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION_ROUND_TRIP_PHASE_DERIVATIVE, l]
            )
        # incident watts times absorbed fraction gives the power dissipated by this laser line.
        absorbed_power_w += pcur[l] * absorbed_power_fraction
        # chain rule through round-trip phase - dP/dlambda_r = P_in * d(fraction)/dphi * dphi/dlambda_r.
        d_absorbed_power_d_resonance_wavelength += (
            pcur[l] * d_absorbed_fraction_dphi * d_phase_d_resonance_wavelength[k, l]
        )
    # the ring and temperature cache keys follow the per-line response fields for the two levels.
    o_last = (
        packed_i[optics.SELF_HEATING_HEADER_INDEX_LAST_EVALUATION_CACHE_OFFSET]
        + 2 * nl * optics.LAST_EVALUATION_CACHE_FIELD_COUNT
    )
    packed_f[o_last] = k
    # the second cache key records the temperature used for this ring’s optical response.
    packed_f[o_last + 1] = t
    return (
        absorbed_power_w,
        # chain rule through resonance wavelength - (W/m) times the tuning slope (m/K) gives W/K.
        d_absorbed_power_d_resonance_wavelength * d_resonance_wavelength_dtemp,
    )


# write ring k's outputs at t (K) and pass its through power to the next ring on the bus.
# reuse the last evaluation when it was for ring k at t.
# full only controls final reflection diagnostics; optical ring outputs are always available.
# the last step of each block uses full = True because Plant.io_snapshot_physical_state and parity checks read every output after the block.
# mrm.plant.optics.physics_commit_optics_at_solved_temperature defines the reference behavior.
@njit(cache=True, _nrt=False)
def physics_commit_optical_power_for_tick(
    t: float,  # t = T (K) - trial or accepted ring temperature - type float
    k: int,  # k = k (1) - physical ring index - type int
    packed_f: NDArray[np.float64],  # packed_f = f (mixed units) - mutable optical fields and through-power cache - type float64 ndarray, variable length
    packed_i: NDArray[np.int64],  # packed_i = i (1) - optical dimensions, bus order and block offsets - type int64 ndarray, variable length
    full: bool,  # full = full (1) - whether to include final reflection diagnostics in cached commit - type bool
) -> None:  # return = None (1) - commits accepted ring optics and updates power along the bus - type None
    # an identical ring and temperature already have a solved optical field and a saved through spectrum.
    if optics.cache_matches_last_optical_evaluation(k, t, packed_f, packed_i):
        o_thru = _packing_extension_offset(packed_i, E_THRU)
        o_pcur = packed_i[optics.SELF_HEATING_HEADER_INDEX_CURRENT_RING_INPUT_POWER_OFFSET]
        # copy each wavelength’s cached through power into the bus propagation workspace.
        for l in range(packed_i[optics.SELF_HEATING_HEADER_INDEX_LASER_LINE_COUNT]):
            # the same laser index addresses corresponding input and through slots.
            packed_f[o_pcur + l] = packed_f[o_thru + l]
        optics.physics_pass_through_power_to_next_ring(k, packed_f, packed_i, full)
    else:
        # a different ring or temperature requires a fresh optical solve at the accepted state.
        optics.physics_commit_optics_at_solved_temperature(t, k, packed_f, packed_i)
    # the incident spectrum may change after a commit, so discard the previous trial’s cache key.
    optics.cache_clear_last_optical_evaluation(packed_f, packed_i)
