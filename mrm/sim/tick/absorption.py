# Evaluate absorbed power and commit the optical state after a temperature solve.
from __future__ import annotations

from numba import njit

from mrm.plant import optics
from mrm.sim.tick.optical_state import (
    E_THRU,
    _ext_offset,
)


# return absorbed power (W) and dP_abs/dT (W/K) for a backscatter ring at t (K).
# optics.physics_evaluate_ring_optical_outputs supplies the response and slope.
# save ring k and temperature t so `eng_commit` can reuse this evaluation.
@njit(cache=True, _nrt=False)
def _eng_pabs_general(t, k, packed_f, packed_i):
    p_in, pcur, ring_rows, line_rows, rbk, cw, fw = optics.packing_view_self_heating_optical_inputs(packed_f, packed_i)
    orl, orr, ol = optics.packing_view_self_heating_optical_outputs(packed_f, packed_i)
    n = packed_i[optics.SELF_HEATING_HEADER_INDEX_RING_COUNT]
    o_thru = _ext_offset(packed_i, E_THRU)
    nl = p_in.shape[0]
    d_resonance_wavelength_dtemp = optics._physics_set_trial_temperature_phase(
        t, k, packed_i[optics.SELF_HEATING_HEADER_FIXED_FIELD_COUNT + n + k], p_in, pcur, ring_rows, line_rows
    )
    two = packed_i[optics.SELF_HEATING_HEADER_INDEX_TWO_DATA_LEVELS_FLAG] != 0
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
    res0 = fw[
        optics.REAL_WORKSPACE_LEVEL_ZERO_RESPONSE_START_ROW : optics.REAL_WORKSPACE_LEVEL_ZERO_RESPONSE_START_ROW
        + optics.RING_RESPONSE_ROW_COUNT
    ]
    res1 = fw[
        optics.REAL_WORKSPACE_LEVEL_ONE_RESPONSE_START_ROW : optics.REAL_WORKSPACE_LEVEL_ONE_RESPONSE_START_ROW
        + optics.RING_RESPONSE_ROW_COUNT
    ]
    q1 = ring_rows[optics.SELF_HEATING_RING_ROW_PROBABILITY_OF_ONE, k] if two else 0.0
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
    absorbed_power_w = 0.0
    d_absorbed_power_d_resonance_wavelength = 0.0
    for l in range(nl):
        absorbed_power_fraction = (
            q0
            * level0_absorbed_share_of_loss[k, l]
            * res0[optics.RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION, l]
        )
        d_absorbed_fraction_dphi = (
            q0
            * level0_absorbed_share_of_loss[k, l]
            * res0[optics.RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION_ROUND_TRIP_PHASE_DERIVATIVE, l]
        )
        if two:
            absorbed_power_fraction += (
                q1
                * level1_absorbed_share_of_loss[k, l]
                * res1[optics.RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION, l]
            )
            d_absorbed_fraction_dphi += (
                q1
                * level1_absorbed_share_of_loss[k, l]
                * res1[optics.RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION_ROUND_TRIP_PHASE_DERIVATIVE, l]
            )
        absorbed_power_w += pcur[l] * absorbed_power_fraction
        d_absorbed_power_d_resonance_wavelength += (
            pcur[l] * d_absorbed_fraction_dphi * d_phase_d_resonance_wavelength[k, l]
        )
    o_last = (
        packed_i[optics.SELF_HEATING_HEADER_INDEX_LAST_EVALUATION_CACHE_OFFSET]
        + 2 * nl * optics.LAST_EVALUATION_CACHE_FIELD_COUNT
    )
    packed_f[o_last] = k
    packed_f[o_last + 1] = t
    return absorbed_power_w, d_absorbed_power_d_resonance_wavelength * d_resonance_wavelength_dtemp


# return ring k's absorbed power (W) and slope dP_abs/dT (W/K) at temperature t (K).
# keep the last evaluation for `eng_commit`.
# this adapter preserves the results of mrm.plant.optics.physics_absorbed_power_at_trial_temperature.
@njit(cache=True, _nrt=False, inline="always")
def eng_pabs(t, k, packed_f, packed_i):
    return _eng_pabs_general(t, k, packed_f, packed_i)


# write ring k's outputs at t (K) and pass its through power to the next ring on the bus.
# reuse the last evaluation when it was for ring k at t.
# full only controls final reflection diagnostics; optical ring outputs are always available.
# the last step of each block uses full = True because Plant.io_snapshot_physical_state and parity checks read every output after the block.
# mrm.plant.optics.physics_commit_optics_at_solved_temperature defines the reference behavior.
@njit(cache=True, _nrt=False)
def eng_commit(t, k, packed_f, packed_i, full):
    if optics.cache_matches_last_optical_evaluation(k, t, packed_f, packed_i):
        o_thru = _ext_offset(packed_i, E_THRU)
        o_pcur = packed_i[optics.SELF_HEATING_HEADER_INDEX_CURRENT_RING_INPUT_POWER_OFFSET]
        for l in range(packed_i[optics.SELF_HEATING_HEADER_INDEX_LASER_LINE_COUNT]):
            packed_f[o_pcur + l] = packed_f[o_thru + l]
        optics.physics_pass_through_power_to_next_ring(k, packed_f, packed_i, full)
    else:
        optics.physics_commit_optics_at_solved_temperature(t, k, packed_f, packed_i)
    optics.cache_clear_last_optical_evaluation(packed_f, packed_i)
