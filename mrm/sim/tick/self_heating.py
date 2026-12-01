# Find the temperature at which absorbed light and temperature-dependent absorption agree.
from __future__ import annotations

import math

import numpy as np
from numba import njit
from numpy.typing import NDArray

from mrm.plant.selfheat import (
    STATUS_BOUND,
    STATUS_CONVERGED,
    STATUS_MAX_ITER,
    STATUS_NAN_GAIN,
)
from mrm.sim.tick.absorption import (
    physics_trial_absorption_for_tick,
)


# solve T = T_other + g*P_abs(T) for a single ring with the compiled tick's optical workspace.
# with fixed incident light, temperature sets absorption, which changes the ring temperature during this interval.
# continue from the previous temperature to follow its thermal branch even near a fold.
# axes - F = packed floating fields, I = packed integer fields.
@njit(cache=True, _nrt=False)
def _solver_ring_temperature_for_tick(
    k: int,  # k = k (1) - physical ring index - type int scalar
    packed_f: NDArray[np.float64],  # packed_f = theta_opt (mixed units) - floating optical parameters and engine optical workspace - type float64 ndarray, shape (F,)
    packed_i: NDArray[np.int64],  # packed_i = i_opt (1) - integer optical dimensions and offsets - type int64 ndarray, shape (I,)
    t_other: float,  # t_other = T_other (K) - temperature before adding new same-ring optical heating - type float scalar
    g: float,  # g = g (K/W) - same-ring thermal gain during this substep - type float scalar
    t_start: float,  # t_start = T_prev (K) - starting temperature, with NaN selecting T_other and infinities selecting bracket ends - type float scalar
    p_max: float,  # p_max = P_max (W) - upper bound on absorbed power - type float scalar
    d2p_max: float,  # d2p_max = K_2P (W/K^2) - upper bound on absolute absorption curvature with temperature - type float scalar
    max_iter: int,  # max_iter = n_max (1) - maximum iterations per ring solve - type int scalar
    tol_k: float,  # tol_k = epsilon_T (K) - residual or bracket tolerance - type float scalar
) -> tuple[
    float,  # return[0] = T_next (K) - ring temperature selected by the solver - type float scalar
    float,  # return[1] = P_abs (W) - absorption evaluated at the returned temperature - type float scalar
    float,  # return[2] = dP_abs/dT (W/K) - local slope at the returned temperature - type float scalar
    int,  # return[3] = n_iter (1) - number of iterations used - type int scalar
    int,  # return[4] = status (1) - convergence or failure code - type int scalar
]:
    # zero gain makes the optical temperature rise zero this step, so t_other already solves the equation.
    if g == 0.0:
        # the caller still needs the absorbed power and its slope at the solved temperature.
        absorbed_power_w, d_absorbed_power_dtemp_w_per_k = physics_trial_absorption_for_tick(t_other, k, packed_f, packed_i)
        # the optical evaluation supplies power and slope even when the thermal solve takes no iterations.
        return (
            t_other,
            absorbed_power_w,
            d_absorbed_power_dtemp_w_per_k,
            0,
            STATUS_CONVERGED,
        )
    # a NaN gain gives no temperature bounds. report failure and evaluate the optical outputs at t_other.
    if g != g:
        absorbed_power_w, d_absorbed_power_dtemp_w_per_k = physics_trial_absorption_for_tick(t_other, k, packed_f, packed_i)
        # return the known temperature as a fallback and flag the undefined gain for the caller.
        return (
            t_other,
            absorbed_power_w,
            d_absorbed_power_dtemp_w_per_k,
            0,
            STATUS_NAN_GAIN,
        )
    # zero and peak absorption give the two extreme end temperatures. sort them for either sign of g.
    lower_temp_bound_k = min(t_other, t_other + g * p_max)
    upper_temp_bound_k = max(t_other, t_other + g * p_max)
    start_temp_k = t_start
    if start_temp_k != start_temp_k:  # NaN starts at t_other - infinities select bracket ends below
        start_temp_k = t_other
    # a cold start below the feasible interval begins at its cold endpoint.
    if start_temp_k < lower_temp_bound_k:
        start_temp_k = lower_temp_bound_k
    # a hot start above the feasible interval begins at its hot endpoint.
    if start_temp_k > upper_temp_bound_k:
        start_temp_k = upper_temp_bound_k
    start_power_w, d_start_power_dtemp_w_per_k = physics_trial_absorption_for_tick(start_temp_k, k, packed_f, packed_i)
    # the residual is the trial temperature minus the end temperature predicted by its absorption.
    start_residual_k = start_temp_k - t_other - g * start_power_w
    # an initial residual within tolerance already satisfies the temperature equation.
    if abs(start_residual_k) <= tol_k:
        return (
            start_temp_k,
            start_power_w,
            d_start_power_dtemp_w_per_k,
            0,
            STATUS_CONVERGED,
        )
    # a negative residual means the trial is too cold, so search warmer. a positive residual points cooler.
    search_direction = 1.0 if start_residual_k < 0.0 else -1.0
    # near - the last point on the start side of the root - far - the nearest point known beyond it (or the bracket end)
    near_temp_k, near_residual_k, near_absorbed_power_w, d_near_power_dtemp_w_per_k = (
        start_temp_k,
        start_residual_k,
        start_power_w,
        d_start_power_dtemp_w_per_k,
    )
    # the opposite endpoint bounds the search on the side toward which the residual closes.
    far_temp_k = upper_temp_bound_k if search_direction > 0.0 else lower_temp_bound_k
    far_residual_k, far_absorbed_power_w, d_far_power_dtemp_w_per_k = 0.0, 0.0, 0.0
    far_point_evaluated = False
    # only absorption bends the residual curve. F'' = -g*P_abs'', so K2 = abs(g)*d2p_max bounds abs(F'').
    residual_curvature_bound_per_k = abs(g) * d2p_max if d2p_max > 0.0 else 0.0
    iterations_used = 0
    # move from the previous temperature toward the first reachable root within the evaluation budget.
    for iteration in range(1, max_iter + 1):
        # a bracket narrower than the temperature tolerance needs no further trial.
        if (far_temp_k - near_temp_k) * search_direction <= tol_k:
            break
        iterations_used = iteration
        # At fixed incident light, known heat and gain, a warmer ring changes the residual directly
        # by 1 K/K and through absorption by -g (K/W) times dP_abs/dT (W/K).
        d_residual_dtemp = (
            1.0 - g * d_near_power_dtemp_w_per_k
        )
        abs_residual_k = abs(near_residual_k)
        candidate_temp_k = math.nan  # the next temperature to evaluate
        if residual_curvature_bound_per_k > 0.0 and math.isfinite(d_residual_dtemp):
            # over a distance d in the search direction, the gap can close by at most F'*d + K2*d**2/2.
            # set this equal to abs(F). its positive root is the earliest possible crossing under the bound.
            temperature_step_k = (
                2.0
                * abs_residual_k
                / (
                    d_residual_dtemp
                    + math.sqrt(
                        d_residual_dtemp * d_residual_dtemp
                        + 2.0 * residual_curvature_bound_per_k * abs_residual_k
                    )
                )
            )
            trial_temp_k = near_temp_k + search_direction * temperature_step_k
            # stay inside the bracket so the trial cannot skip past the enclosed root.
            if (far_temp_k - trial_temp_k) * search_direction > 0.0:
                candidate_temp_k = trial_temp_k
            # an unsampled endpoint can establish the residual on the opposite side.
            elif not far_point_evaluated:
                candidate_temp_k = far_temp_k  # the power bound supplies the bracket end's residual sign
            # else - the step reached a sign change already found (inexact dP/dT or d2p_max) - secant below
        elif math.isfinite(d_residual_dtemp) and d_residual_dtemp > 0.0:
            # Newton follows the local tangent to zero at T - F/F'. a positive slope puts it in the search direction.
            trial_temp_k = near_temp_k + search_direction * abs_residual_k / d_residual_dtemp
            # reject a Newton trial that fails to advance or crosses the far endpoint.
            if (trial_temp_k - near_temp_k) * search_direction > 0.0 and (
                far_temp_k - trial_temp_k
            ) * search_direction > 0.0:
                candidate_temp_k = trial_temp_k
        # a rejected step still leaves a bracket that can be narrowed without using the derivative.
        if math.isnan(candidate_temp_k):
            # keep the secant before the midpoint. it uses how far each endpoint is from heat balance
            # to pick the next trial. this saves optical evaluations when the supplied slope is inaccurate.
            if far_point_evaluated and far_residual_k != near_residual_k:
                # interpolate the temperature at which the line between the measured residuals crosses zero.
                trial_temp_k = near_temp_k - near_residual_k * (far_temp_k - near_temp_k) / (
                    far_residual_k - near_residual_k
                )
                # the secant must make progress without leaving the bracket.
                if (trial_temp_k - near_temp_k) * search_direction > 0.0 and (
                    far_temp_k - trial_temp_k
                ) * search_direction > 0.0:
                    candidate_temp_k = trial_temp_k
            # bisection still halves the uncertainty when neither derivative nor secant gives a usable step.
            if math.isnan(candidate_temp_k):
                # the midpoint divides the remaining temperature interval into equal halves.
                candidate_temp_k = 0.5 * (near_temp_k + far_temp_k)
        # evaluate the optical model again to check what power this trial temperature actually absorbs.
        candidate_power_w, d_candidate_power_dtemp_w_per_k = physics_trial_absorption_for_tick(candidate_temp_k, k, packed_f, packed_i)
        # compare the actual optical rise at the candidate with the rise needed to reach it.
        candidate_residual_k = candidate_temp_k - t_other - g * candidate_power_w
        # agreement within the heat-balance tolerance accepts this temperature and its optical response.
        if abs(candidate_residual_k) <= tol_k:
            return (
                candidate_temp_k,
                candidate_power_w,
                d_candidate_power_dtemp_w_per_k,
                iteration,
                STATUS_CONVERGED,
            )
        # matching signs advance the near endpoint but can hide a crossed pair of roots without a curvature bound.
        if candidate_residual_k * near_residual_k > 0.0:
            near_temp_k, near_residual_k, near_absorbed_power_w, d_near_power_dtemp_w_per_k = (
                candidate_temp_k,
                candidate_residual_k,
                candidate_power_w,
                d_candidate_power_dtemp_w_per_k,
            )
        else:
            # a sign reversal puts the candidate across the crossing and tightens the far endpoint.
            far_temp_k, far_residual_k, far_absorbed_power_w, d_far_power_dtemp_w_per_k = (
                candidate_temp_k,
                candidate_residual_k,
                candidate_power_w,
                d_candidate_power_dtemp_w_per_k,
            )
            far_point_evaluated = True
    # a sufficiently narrow interval permits a temperature-based convergence test.
    if (far_temp_k - near_temp_k) * search_direction <= tol_k:
        # only a measured far endpoint can provide an optical response at that temperature.
        if far_point_evaluated:
            # choose the endpoint whose absorbed power agrees more closely with the temperature balance.
            if abs(far_residual_k) < abs(near_residual_k):
                return (
                    far_temp_k,
                    far_absorbed_power_w,
                    d_far_power_dtemp_w_per_k,
                    iterations_used,
                    STATUS_CONVERGED,
                )
            # the near endpoint has the smaller or equal measured imbalance.
            return (
                near_temp_k,
                near_absorbed_power_w,
                d_near_power_dtemp_w_per_k,
                iterations_used,
                STATUS_CONVERGED,
            )
        # if the end of the power-bounded interval still has the starting sign, the assumed power bound failed.
        return (
            near_temp_k,
            near_absorbed_power_w,
            d_near_power_dtemp_w_per_k,
            iterations_used,
            STATUS_BOUND,
        )
    return (
        near_temp_k,
        near_absorbed_power_w,
        d_near_power_dtemp_w_per_k,
        iterations_used,
        STATUS_MAX_ITER,
    )
