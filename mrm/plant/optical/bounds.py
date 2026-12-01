# Bound the optical-power derivatives used to bracket the thermal solve.
from __future__ import annotations

import math

from numba import njit

from mrm.plant.optical.layout import (
    Float64Matrix,
    Float64Vector,
)


# bound a ring's absorbed power and phase curvature at fixed input power.
# return (peak power in W, maximum absolute phase curvature in W/rad²).
# the thermal solver uses these bounds to keep Newton steps inside intervals that can contain a root.
# sum laser-line contributions and average binary data levels with p1.
# without backscatter, loss fraction = C/den(phi), where r = t1*t2*a, C = k2_th*(1-a)*(1+t2**2*a), and den(phi) = 1-2*r*cos(phi)+r**2.
# the peak is C/(1-r)**2.
# maximum absolute curvature is 2*r*C/(1-r)**4.
# backscatter splits a peak into two half-weight Lorentzians of the same width.
# this reduces peak and curvature in TCMT.
# the exact ring has O(1/finesse²) corrections.
# allow margins of 5 % for power and 25 % for curvature.
# cap each line's loss fraction at one to preserve the energy-conservation limit.
# test_optics.py checks random rings.
# see docs/research/03_mrm_compact_models.md, section 2.5, for the split-mode response.
# the backscatter bound is verified only for |rb| <= MAX_ROUND_TRIP_BACKSCATTER_FOR_VERIFIED_POWER_BOUNDS = 1 at every order.
# larger values reshape the response and can exceed the curvature bound.
# test_optics.py includes |rb| = 1.6 as a counterexample.
# multiply phase curvature by (dphi/dT)**2 for temperature curvature.
# the adapter also includes the tuning law's d²phi/dT² term.
# (todo) 5% should be a hyperparameter in a dedicated file same with 25%
# (todo) honestly seems like this function belong to another file like selfheat.py?
# (todo) why are we not using backscatter for this again?
# (todo) seems like backscatter being off could be a major update, since it could lead to better accuracy. would have to change the simulation a lot.
    # - enabling backscatter models an additional physical effect.
    # - setting its strength too high or too low can make predictions less accurate.
    # - leaving it off can also make predictions less accurate if the real device has appreciable backscatter.
# x
# calculate upper limits on optical heat and its curvature so the thermal solve can bound a trial step.
# axes - N = physical rings, L = laser lines.
@njit(cache=True, error_model="numpy", _nrt=False)
def physics_bound_ring_absorbed_power_and_phase_curvature(
    k: int,  # k = k (1) - physical ring index - type int scalar
    pin: Float64Vector,  # pin = P_in,k (W) - power delivered to this ring per laser line - type float64 ndarray, shape (L,)
    p1: float,  # p1 = p_1 (1) - probability of data level one - type float scalar
    a0: Float64Matrix,  # a0 = a_0 (1) - retained round-trip field amplitude at data level zero - type float64 ndarray, shape (N, L)
    a1: Float64Matrix,  # a1 = a_1 (1) - retained round-trip field amplitude at data level one - type float64 ndarray, shape (N, L)
    eta0: Float64Matrix,  # eta0 = eta_0 (1) - absorbed share of intrinsic loss at data level zero - type float64 ndarray, shape (N, L)
    eta1: Float64Matrix,  # eta1 = eta_1 (1) - absorbed share of intrinsic loss at data level one - type float64 ndarray, shape (N, L)
    k2_th: Float64Matrix,  # k2_th = K_th^2 (1) - through-coupler power fraction - type float64 ndarray, shape (N, L)
    k2_dr: Float64Matrix,  # k2_dr = K_dr^2 (1) - drop-coupler power fraction - type float64 ndarray, shape (N, L)
    two_level: bool,  # two_level = nrz_enabled (1) - evaluate and average both binary data levels - type bool scalar
) -> tuple[
    float,  # absorbed_power_bound_w = B_P (W) - upper bound on absorbed power - type float scalar
    float,  # return[1] = B_phiphi (W/rad^2) - upper bound on |d^2P_abs/dphi^2| - type float scalar
]:
    line_count = pin.shape[0]
    # a static ring occupies level zero with probability one.
    one_probability = p1 if two_level else 0.0
    absorbed_power_bound_w = 0.0
    absorbed_power_phase_curvature_bound = 0.0
    # bound each data level separately before weighting its contribution.
    for data_level in range(2):
        # a bound from a binary level contributes in proportion to that level's probability.
        level_weight = (1.0 - one_probability) if data_level == 0 else one_probability
        # a level with zero probability contributes nothing to the bound.
        if level_weight == 0.0:
            continue
        # add the worst allowed absorption contribution of each incident laser line.
        for line_index in range(line_count):
            # use the retained field amplitude for the data level whose heat contribution is being bounded.
            round_trip_field_transmission = a0[k, line_index] if data_level == 0 else a1[k, line_index]
            # use that same level's conversion from intrinsic loss to heat.
            absorbed_share_of_loss = eta0[k, line_index] if data_level == 0 else eta1[k, line_index]
            # convert power coupling to retained field amplitude before bounding the loop response.
            through_self_coupling = math.sqrt(1.0 - k2_th[k, line_index])
            # the retained drop-coupler field is the square root of the power fraction left in the ring.
            drop_self_coupling = math.sqrt(1.0 - k2_dr[k, line_index])
            # one lap retains the product of both coupler field factors and the propagation factor.
            loop_field_retention = through_self_coupling * drop_self_coupling * round_trip_field_transmission
            # one minus the retained loop field gives the minimum resonant field denominator.
            loop_retention_gap = 1.0 - loop_field_retention
            # the loss numerator accounts for coupling into the ring and intrinsic energy loss.
            loss_numerator = (
                k2_th[k, line_index]
                * (1.0 - round_trip_field_transmission)
                * (1.0 + drop_self_coupling * drop_self_coupling * round_trip_field_transmission)
            )
            # cap the loss fraction at unity before scaling by the incident watts, absorption share and level probability.
            absorbed_power_bound_w += (
                level_weight
                * pin[line_index]
                * absorbed_share_of_loss
                * min(1.05 * loss_numerator / (loop_retention_gap * loop_retention_gap), 1.0)
            )
            # the resonant phase curvature uses the loss numerator times twice the retention over the fourth power of the gap.
            absorbed_power_phase_curvature_bound += (
                level_weight
                * pin[line_index]
                * absorbed_share_of_loss
                * 2.0
                * loop_field_retention
                * loss_numerator
                / (loop_retention_gap * loop_retention_gap * loop_retention_gap * loop_retention_gap)
            )
    # add a 25 percent margin to the curvature bound. the power bound uses its calculated value.
    return (
        absorbed_power_bound_w,
        1.25 * absorbed_power_phase_curvature_bound,
    )

# bound the absolute absorbed-power phase slope at fixed input power, in W/rad.
# multiply by |dphi/dT| for a W/K bound.
# the thermal model uses this to check that optical heating through other rings remains weak.
# sum lines and average binary levels with p1.
# use the Airy loss C/den(phi) defined in physics_bound_ring_absorbed_power_and_phase_curvature().
# with A = 1+r**2,
# |d(loss)/dphi| = 2*r*C*|sin(phi)|/den(phi)**2.
# its maximum occurs at cos(phi) = (sqrt(A**2+32*r**2)-A)/(4*r), the root of 2*r*cos(phi)**2+A*cos(phi)-4*r = 0.
# in the Lorentzian limit this is (3*sqrt(3)/8)*peak/HWHM, where HWHM is half-width at half-maximum in rad.
# splitting into two half-weight Lorentzians cannot increase the maximum summed slope.
# allow a 10 % margin for exact-ring corrections.
# test_optics.py verifies this for |rb| <= MAX_ROUND_TRIP_BACKSCATTER_FOR_VERIFIED_POWER_BOUNDS at every order.
# x
# axes - N = physical rings, L = laser lines.
@njit(cache=True, error_model="numpy", _nrt=False)
def physics_bound_ring_absorbed_power_phase_derivative(
    k: int,  # k = k (1) - physical ring index - type int scalar
    pin: Float64Vector,  # pin = P_in,k (W) - power delivered to this ring per laser line - type float64 ndarray, shape (L,)
    p1: float,  # p1 = p_1 (1) - probability of data level one - type float scalar
    a0: Float64Matrix,  # a0 = a_0 (1) - retained round-trip field amplitude at data level zero - type float64 ndarray, shape (N, L)
    a1: Float64Matrix,  # a1 = a_1 (1) - retained round-trip field amplitude at data level one - type float64 ndarray, shape (N, L)
    eta0: Float64Matrix,  # eta0 = eta_0 (1) - absorbed share of intrinsic loss at data level zero - type float64 ndarray, shape (N, L)
    eta1: Float64Matrix,  # eta1 = eta_1 (1) - absorbed share of intrinsic loss at data level one - type float64 ndarray, shape (N, L)
    k2_th: Float64Matrix,  # k2_th = K_th^2 (1) - through-coupler power fraction - type float64 ndarray, shape (N, L)
    k2_dr: Float64Matrix,  # k2_dr = K_dr^2 (1) - drop-coupler power fraction - type float64 ndarray, shape (N, L)
    two_level: bool,  # two_level = nrz_enabled (1) - evaluate and average both binary data levels - type bool scalar
) -> (
    float  # return = B_phi (W/rad) - upper bound on |dP_abs/dphi| - type float scalar
):
    line_count = pin.shape[0]
    # a static ring contributes only its level-zero absorption slope.
    one_probability = p1 if two_level else 0.0
    absorbed_power_phase_derivative_bound = 0.0
    # sum the probability-weighted derivative bounds from both data levels.
    for data_level in range(2):
        # weight each bound by the occupation probability of its data level.
        level_weight = (1.0 - one_probability) if data_level == 0 else one_probability
        # a data level with zero probability contributes no slope.
        if level_weight == 0.0:
            continue
        # calculate a separate bound for each line incident on this ring.
        for line_index in range(line_count):
            # select the round-trip attenuation at the data level whose slope is being bounded.
            round_trip_field_transmission = a0[k, line_index] if data_level == 0 else a1[k, line_index]
            # weight that level's optical loss slope by the share converted to heat.
            absorbed_share_of_loss = eta0[k, line_index] if data_level == 0 else eta1[k, line_index]
            # the resonant denominator depends on field retention at both couplers.
            through_self_coupling = math.sqrt(1.0 - k2_th[k, line_index])
            # the retained drop-coupler field is the square root of the power fraction left in the ring.
            drop_self_coupling = math.sqrt(1.0 - k2_dr[k, line_index])
            # one lap retains the product of both coupler field factors and the propagation factor.
            loop_field_retention = through_self_coupling * drop_self_coupling * round_trip_field_transmission
            # zero loop retention removes the resonant phase dependence.
            if loop_field_retention <= 0.0:
                continue
            # the dissipated fraction sets the numerator of the optical loss response.
            loss_numerator = (
                k2_th[k, line_index]
                * (1.0 - round_trip_field_transmission)
                * (1.0 + drop_self_coupling * drop_self_coupling * round_trip_field_transmission)
            )
            # one plus squared retention is the phase-independent part of the squared field denominator.
            denominator_constant = 1.0 + loop_field_retention * loop_field_retention
            # solve for the cosine of the phase where the absorption slope has its largest magnitude.
            peak_slope_cos = (
                math.sqrt(
                    denominator_constant * denominator_constant
                    + 32.0 * loop_field_retention * loop_field_retention
                )
                - denominator_constant
            ) / (4.0 * loop_field_retention)
            # take the positive sine magnitude from one minus the squared peak-slope cosine.
            peak_slope_sin = math.sqrt(max(1.0 - peak_slope_cos * peak_slope_cos, 0.0))
            # evaluate the resonant power denominator at that same phase.
            peak_slope_denominator = denominator_constant - 2.0 * loop_field_retention * peak_slope_cos
            # sum each level and line's weighted peak slope in watts per radian.
            absorbed_power_phase_derivative_bound += (
                level_weight
                * pin[line_index]
                * absorbed_share_of_loss
                * 2.0
                * loop_field_retention
                * loss_numerator
                * peak_slope_sin
                / (peak_slope_denominator * peak_slope_denominator)
            )
    # allow a ten percent margin on the calculated slope bound.
    return 1.10 * absorbed_power_phase_derivative_bound
