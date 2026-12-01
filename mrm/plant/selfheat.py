# solve each ring temperature with optical absorption evaluated at that temperature.
# solver_ring_temperature follows one ring's previous thermal state.
# solver_coupled_temperatures_for_world advances one world in bus order, and solver_coupled_temperatures batches worlds.
# commit_fn updates downstream optical input after each ring solve.
# for a substep, solve F(T) = T - T_other - g*P_abs(T) = 0.
# T_other (K) includes non-optical heat and decayed heat from earlier absorption.
# g (K/W) is this substep's response to absorbed power, not the DC thermal resistance.
# for optical lag j, g = sum((1-exp(-h/tau_j))*r_j_opt), with r_j_opt in K/W.
# for one thermal state, C*dT/dt = P_heater + P_abs(T) - (T-T_ambient)/R.
# the graph of P_abs(T) and (T-T_ambient)/R-P_heater uses temperature as its horizontal axis.
# their vertical gap equals C*dT/dt - a positive gap warms the ring, and a negative gap cools it.
# intersections are equilibria - two attracting intersections around a repelling one give bistability.
# a stable branch ends at a fold, so the temperature moves to the remaining stable branch.
# the finite-substep residual F differs from that equilibrium heat budget until the steady limit.
# start from the previous temperature and search along -sign(F) to retain thermal history.
# valid power and curvature bounds prevent the search from skipping its first root.
# a failed numerical solve does not establish physical lock.
# branch_low starts at -infinity, branch_high at +infinity, and laser_ramp increases laser power.
# mrm.sim.kernel contains direct-call copies for numba inlining and caching.
# keep _solver_ring_temperature_for_tick and _solver_coupled_temperatures_for_tick aligned with this module.
# tests/verification/test_kernel_parity.py checks their agreement.
# physics_lorentzian_absorption_and_temperature_slope is a study model - engine optics sums all lines, orders, and directions.
# SelfHeatWork provides Python state and scratch arrays, and kernels also run without numba.
from __future__ import annotations

from collections.abc import Callable
import math
from numpy.typing import ArrayLike, NDArray

import numpy as np
from numba import njit

from mrm.plant.lorentzian import (
    BISTABILITY_FACTOR,
    LORENTZ_MAX_SLOPE,
    helper_broadcast_ring_line_values,
    helper_broadcast_ring_values,
    packing_lorentzian_absorption_parameters,
    physics_lorentzian_absorption_and_temperature_slope,
    physics_lorentzian_absorption_bounds,
    physics_lorentzian_bistability_ratio,
    solver_lorentzian_equilibrium_detunings,
    solver_lorentzian_fold_detunings,
)
from mrm.plant.thermal import (LAG_EXOGENOUS, LAG_OPT_CROSS_RING, LAG_OPT_SELF, ThermalSystem,
                               helper_shared_or_world_row_index)

__all__ = ['solver_ring_temperature', 'solver_coupled_temperatures_for_world', 'solver_coupled_temperatures',
 'solver_temperature_history_for_world', 'physics_lorentzian_absorption_and_temperature_slope',
 'packing_lorentzian_absorption_parameters', 'physics_lorentzian_absorption_bounds',
 'LORENTZ_MAX_SLOPE', 'BISTABILITY_FACTOR', 'solver_lorentzian_fold_detunings',
 'solver_lorentzian_equilibrium_detunings', 'physics_lorentzian_bistability_ratio', 'SelfHeatWork',
 'STATUS_CONVERGED', 'STATUS_MAX_ITER', 'STATUS_BOUND', 'STATUS_NAN_GAIN',
 'helper_broadcast_ring_line_values', 'helper_broadcast_ring_values']

# allow slow progress near a fold. ordinary roots exit as soon as they meet tolerance.
DEFAULT_MAX_ITER = 1024

# status of solver_ring_temperature
STATUS_CONVERGED = 0     # |F| <= tol_k (or the bracket closed to tol_k)
STATUS_MAX_ITER = 1      # max_iter reached - the point returned lies before the root
STATUS_BOUND = 2         # the search reached the end of the bracket without a sign change - p_max does not bound P_abs
STATUS_NAN_GAIN = 3      # g is NaN (broken thermal coefficients) - no solve, T = t_other is returned

# find one ring's end temperature. every trial refers to the same instant.
# start from the previous temperature and seek the first root of F(T) = T - (t_other + g*P_abs(T)).
# t_start=-infinity selects the cold endpoint, and +infinity selects the hot endpoint.
# at most max_iter+1 optical evaluations include the starting point.
# status 0 converges, 1 reaches max_iter, 2 violates the power bound, and 3 reports NaN gain.
# the power bound limits the whole search. the curvature bound limits each move inside it.
# near a fold, a Newton trial can pass two roots and see the original sign again.
# axes - F = packed floating fields, I = packed integer fields.
@njit
def solver_ring_temperature(
    pabs_fn: Callable,  # pabs_fn = P_abs (W, W/K) - callback for absorption and its temperature derivative at a trial temperature - type callable
    k: int,  # k = k (1) - physical ring index - type int scalar
    packed_f: NDArray[np.float64],  # packed_f = theta_opt (mixed units) - floating optical parameters and callback workspace - type float64 ndarray, shape (F,)
    packed_i: NDArray[np.int64],  # packed_i = i_opt (1) - integer optical dimensions and offsets - type int64 ndarray, shape (I,)
    t_other: float,  # t_other = T_other (K) - temperature before adding new same-ring optical heating - type float scalar
    g: float,  # g = g (K/W) - same-ring thermal gain during this substep - type float scalar
    t_start: float,  # t_start = T_prev (K) - previous branch temperature or an infinite endpoint selector - type float scalar
    p_max: float,  # p_max = P_max (W) - upper bound on absorbed power - type float scalar
    d2p_max: float,  # d2p_max = K_2P (W/K^2) - upper bound on absolute absorption curvature with temperature - type float scalar
    max_iter: int,  # max_iter = n_max (1) - maximum iterations per ring solve - type int scalar
    tol_k: float,  # tol_k = epsilon_T (K) - residual or bracket tolerance - type float scalar
) -> tuple[
    float,  # return[0] = T_next (K) - accepted ring temperature - type float scalar
    float,  # return[1] = P_abs (W) - absorption evaluated at the returned temperature - type float scalar
    float,  # return[2] = dP_abs/dT (W/K) - local slope at the returned temperature - type float scalar
    int,  # return[3] = n_iter (1) - number of iterations used - type int scalar
    int,  # return[4] = status (1) - convergence or failure code - type int scalar
]:
    # zero gain makes the optical temperature rise zero this step, so t_other already solves the equation.
    if g == 0.0:
        # the caller still needs the absorbed power and its slope at the solved temperature.
        absorbed_power_w, d_absorbed_power_dtemp_w_per_k = pabs_fn(t_other, k, packed_f, packed_i)
        # the callback supplies optical outputs even when the thermal solve takes no iterations.
        return (
            t_other,
            absorbed_power_w,
            d_absorbed_power_dtemp_w_per_k,
            0,
            STATUS_CONVERGED,
        )
    # a NaN gain gives no temperature bounds. report failure and evaluate the optical outputs at t_other.
    if g != g:
        absorbed_power_w, d_absorbed_power_dtemp_w_per_k = pabs_fn(t_other, k, packed_f, packed_i)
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
    start_power_w, d_start_power_dtemp_w_per_k = pabs_fn(start_temp_k, k, packed_f, packed_i)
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
        candidate_power_w, d_candidate_power_dtemp_w_per_k = pabs_fn(candidate_temp_k, k, packed_f, packed_i)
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

# (todo) remove these alias names eventually


# stop a simulation before it passes an unsolved ring's light to the next ring.
@njit(cache=True)
def validation_require_converged_temperature(
    status: int,  # status = status (1) - result of the ring temperature solve - type int scalar
) -> None:  # return = None - raise on an unsolved ring - type None
    if status == STATUS_CONVERGED:  # the accepted optical power satisfies the thermal balance within tolerance
        return  # the bank can commit this ring
    if status == STATUS_BOUND:  # the search interval ended before a root was found
        raise ValueError("selfheat - absorbed power exceeds the solver bound")  # continuing could select the wrong branch
    if status == STATUS_NAN_GAIN:  # an undefined gain cannot convert optical power to temperature
        raise ValueError("selfheat - thermal gain is NaN")  # no end temperature can be calculated
    raise RuntimeError("selfheat - ring temperature did not converge within the iteration limit")


# advance one world by a thermal substep and solve its optical absorption in bus order.
# the ring temperature sets its absorption, and that same absorption heats the ring during this interval.
# one sweep uses the previous powers for cross-ring heating. additional sweeps replace those powers with the newest estimates.
# Lag inputs - LAG_EXOGENOUS u0/u1 (exact FOH) - LAG_OPT_SELF P_abs,k(T_k) held over the step (implicit) - LAG_OPT_CROSS_RING p_prev (lagged one substep) - LAG_OPT_OTHER (heater resistor, PD, sensors) the new P_abs.
# the ring observer of ring k ends equal to t_ring[k] (to rounding).
# Cost - one pass over all lags, the ring solves, then one pass over the optical lags only.
# on the negative-feedback flank of one thermal pole, let a = exp(-h/tau) and G = residue*abs(dP_abs/dT).
# explicit coupling has multiplier a-(1-a)*G.
# it can alternate and diverge for fast poles — about -1.1 to -5.9 at h=1 us, tau=0.3–0.5 us, and G=1.2–7.
# implicit coupling has multiplier a/(1+(1-a)*G), between zero and a for G>=0.
# it avoids this numerical oscillation.
# these are single-pole estimates when the model has several poles.
# cross-ring optical heat uses the previous substep's power in a single outer sweep.
# realization
# checks its per-step gain and rejects values >=0.05.
# additional outer sweeps make that coupling
# implicit for longer steps.
# this is distinct from the same-ring solve.
# if a ring solve does not converge, the thermal state receives the power consistent with its returned temperature when that power can be recovered.
# the next substep continues from this numerical result.
# do not interpret iteration error as an additional physical thermal time constant.
# axes - F = packed floating fields, I = packed integer fields, M = thermal lags, N = rings, O = temperature observers, Q = optical lag indices, S = heat sources.
# one world has 8 rings. solve the ring temperatures for all of them, one by one, left to right
# x
@njit
def solver_coupled_temperatures_for_world(
    x: NDArray[np.float64],  # x = x (K) - temperature rise stored in each thermal lag, updated in place - type float64 ndarray, shape (M,)
    a: NDArray[np.float64],  # a = a (1) - fraction of the previous lag state retained over the step - type float64 ndarray, shape (M,)
    c0: NDArray[np.float64],  # c0 = c_0 (K/W) - lag gain applied to the initial source power - type float64 ndarray, shape (M,)
    c1: NDArray[np.float64],  # c1 = c_1 (K/W) - lag gain applied to the final source power - type float64 ndarray, shape (M,)
    lag_src: NDArray[np.int64],  # lag_src = s_m (1) - source index for each lag - type int64 ndarray, shape (M,)
    lag_obs: NDArray[np.int64],  # lag_obs = o_m (1) - observer index for each lag - type int64 ndarray, shape (M,)
    lag_kind: np.ndarray,  # lag_kind = kind_m (1) - forcing type for each thermal lag - type integer ndarray, shape (M,)
    opt_lags: NDArray[np.int64],  # opt_lags = i_opt (1) - indices of lags driven by the newly accepted optical power - type int64 ndarray, shape (Q,)
    obs_ptr: NDArray[np.int64],  # obs_ptr = p_o (1) - offsets delimiting each observer’s contiguous lag rows - type int64 ndarray, shape (O+1,)
    src_ring: NDArray[np.int64],  # src_ring = k_s (1) - physical ring index associated with each optical source - type int64 ndarray, shape (S,)
    ring_obs: NDArray[np.int64],  # ring_obs = o_k (1) - waveguide-temperature observer index for each ring - type int64 ndarray, shape (N,)
    bus_order: NDArray[np.int64],  # bus_order = k_bus (1) - ring indices in forward optical propagation order - type int64 ndarray, shape (N,)
    u0: NDArray[np.float64],  # u0 = u_0 (W) - prescribed source power at the start of the step - type float64 ndarray, shape (S,)
    u1: NDArray[np.float64],  # u1 = u_1 (W) - prescribed source power at the end of the step - type float64 ndarray, shape (S,)
    src_scale: NDArray[np.float64],  # src_scale = s_u (1) - simulation multiplier for each source's thermal gain - normally 1, varied for robustness studies - type float64 ndarray, shape (S,)
    t_base: float,  # t_base = T_base (K) - base temperature at the end of the substep - type float scalar
    p_prev: NDArray[np.float64],  # p_prev = P_prev (W) - previously accepted absorbed power used for cross-ring heating - type float64 ndarray, shape (N,)
    t_prev: NDArray[np.float64],  # t_prev = T_prev (K) - previous ring temperature used to continue its branch - type float64 ndarray, shape (N,)
    pabs_fn: Callable,  # pabs_fn = P_abs (W, W/K) - callback for absorption and its temperature derivative at a trial temperature - type callable
    commit_fn: Callable,  # commit_fn = commit (mixed units) - callback that propagates optical inputs after accepting a ring temperature - type callable
    packed_f: NDArray[np.float64],  # packed_f = theta_opt (mixed units) - floating optical parameters and callback workspace - type float64 ndarray, shape (F,)
    packed_i: NDArray[np.int64],  # packed_i = i_opt (1) - integer optical dimensions and offsets - type int64 ndarray, shape (I,)
    p_max: NDArray[np.float64],  # p_max = P_max (W) - upper bound on absorbed power - type float64 ndarray, shape (N,)
    d2p_max: NDArray[np.float64],  # d2p_max = K_2P (W/K^2) - upper bound on absolute absorption curvature with temperature - type float64 ndarray, shape (N,)
    max_iter: int,  # max_iter = n_max (1) - maximum iterations per ring solve - type int scalar
    tol_k: float,  # tol_k = epsilon_T (K) - residual or bracket tolerance - type float scalar
    n_outer: int,  # n_outer = n_sweep (1) - requested number of optical crosstalk sweeps within one step - type int scalar
    g_work: NDArray[np.float64],  # g_work = g_o (K/W) - scratch space for the local absorbed-power gain at each observer - type float64 ndarray, shape (O,)
    t_obs: NDArray[np.float64],  # t_obs = T_obs (K) - updated absolute temperature at each observer - type float64 ndarray, shape (O,)
    p_new: NDArray[np.float64],  # p_new = P_next (W) - absorbed power supplied to the thermal update - type float64 ndarray, shape (N,)
    t_ring: NDArray[np.float64],  # t_ring = T_next (K) - ring temperatures returned by the optical heating solve - type float64 ndarray, shape (N,)
    n_iter: NDArray[np.int64],  # n_iter = n_iter (1) - total solver iterations accumulated per ring - type int64 ndarray, shape (N,)
) -> (
    int  # return = n_fail (1) - zero on success - a failed solve raises - type int scalar
):
    ring_count = ring_obs.shape[0]
    # the optical bus must visit each physical ring exactly once.
    if bus_order.shape[0] != ring_count:
        raise ValueError("solver_coupled_temperatures: bus_order must list every ring once")
    # reuse the iteration counters as temporary visit flags before the first solve.
    for ring_index in range(ring_count):
        n_iter[ring_index] = 0
    for bus_position in range(ring_count):  # bus_order must be a permutation of 0..N-1 (n_iter as the marker)
        ring_index = bus_order[bus_position]
        # a repeated or out-of-range ring would propagate the wrong optical input downstream.
        if ring_index < 0 or ring_index >= ring_count or n_iter[ring_index] != 0:
            raise ValueError("solver_coupled_temperatures: bus_order must be a permutation of the ring indices")
        # each ring needs an observer temperature for its absorption callback.
        if ring_obs[ring_index] < 0:
            raise ValueError("solver_coupled_temperatures needs the ring_mode_weighted observer of every ring")
        n_iter[ring_index] = 1
    # the final pointer marks the end of the last observer’s lag interval.
    n_obs = obs_ptr.shape[0] - 1
    # advance every lag with its known input, then sum each observer.
    # Two passes give the same values and, per observer, the same summation order as one pass over the observers - the lag update without the sums is ~20 % faster.
    # LAG_OPT_SELF lags only decay here - their input is the unknown P_abs, and g_work collects their gain.
    for lag_index in range(lag_kind.shape[0]):
        source_index = lag_src[lag_index]
        lag_type = lag_kind[lag_index]
        # decay the previous contribution before adding heat delivered during this step.
        lag_temperature_rise_k = a[lag_index] * x[lag_index]
        # prescribed sources have known powers at both ends of the substep.
        if lag_type == LAG_EXOGENOUS:
            # the two endpoint weights integrate a linearly changing prescribed source power.
            lag_temperature_rise_k += src_scale[source_index] * (
                c0[lag_index] * u0[source_index] + c1[lag_index] * u1[source_index]
            )
        elif lag_type == LAG_OPT_CROSS_RING:
            # cross-ring optical power initially comes from the preceding accepted step.
            lag_temperature_rise_k += (
                src_scale[source_index] * (c0[lag_index] + c1[lag_index]) * p_prev[src_ring[source_index]]
            )
        x[lag_index] = lag_temperature_rise_k
    # separate each observer’s known temperature from its response to the unknown local absorption.
    for observer_index in range(n_obs):
        known_observer_temp_k = t_base
        self_heating_gain_k_per_w = 0.0
        # consecutive lag rows belong to the same observer through the pointer interval.
        for lag_index in range(obs_ptr[observer_index], obs_ptr[observer_index + 1]):
            # only same-ring absorption contributes to the unknown gain in the scalar equation.
            if lag_kind[lag_index] == LAG_OPT_SELF:
                # held absorption multiplies both endpoint weights so their gains add.
                self_heating_gain_k_per_w += src_scale[lag_src[lag_index]] * (c0[lag_index] + c1[lag_index])
            known_observer_temp_k += x[lag_index]
        t_obs[observer_index] = known_observer_temp_k  # everything except the new optical inputs
        g_work[observer_index] = self_heating_gain_k_per_w
    cross_ring_absorbed_power_w = np.empty(ring_count)  # P_abs currently driving the LAG_OPT_CROSS_RING lags
    # start each ring on its previous temperature branch with its previous absorption driving crosstalk.
    for ring_index in range(ring_count):
        cross_ring_absorbed_power_w[ring_index] = p_prev[ring_index]
        t_ring[ring_index] = t_prev[ring_index]
        n_iter[ring_index] = 0
    # another sweep updates crosstalk without advancing simulation time again.
    for sweep in range(max(n_outer, 1)):
        # upstream through power must reach a ring before its absorption is evaluated.
        for bus_position in range(ring_count):
            ring_index = bus_order[bus_position]
            observer_index = ring_obs[ring_index]
            # a missing observer leaves this ring without a temperature equation.
            if observer_index < 0:
                raise ValueError("solver_coupled_temperatures needs the ring_mode_weighted observer of every ring")
            (
                solved_temp_k,
                solved_absorbed_power_w,
                d_solved_power_dtemp_w_per_k,
                iterations_used,
                solve_status,
            ) = solver_ring_temperature(
                pabs_fn,
                ring_index,
                packed_f,
                packed_i,
                t_obs[observer_index],
                g_work[observer_index],
                t_ring[ring_index],
                p_max[ring_index],
                d2p_max[ring_index],
                max_iter,
                tol_k,
            )
            validation_require_converged_temperature(solve_status)
            t_ring[ring_index] = solved_temp_k
            p_new[ring_index] = solved_absorbed_power_w
            # count iterations across sweeps to expose the total cost for this ring.
            n_iter[ring_index] += iterations_used
            commit_fn(solved_temp_k, ring_index, packed_f, packed_i)
        # the requested sweep count limits how often neighboring rings can exchange updated power.
        if sweep + 1 >= n_outer:
            break
        # Gauss-Seidel - drive the cross-ring lags with the newest P_abs, then sweep again
        max_power_change_w = 0.0
        max_absorbed_power_w = 0.0
        # compare the largest power correction with the largest new absorbed power in the bank.
        for ring_index in range(ring_count):
            # keep the largest discrepancy so convergence covers even the most strongly coupled ring.
            max_power_change_w = max(
                max_power_change_w, abs(p_new[ring_index] - cross_ring_absorbed_power_w[ring_index])
            )
            max_absorbed_power_w = max(max_absorbed_power_w, abs(p_new[ring_index]))
        # another sweep would change cross-ring forcing by at most the relative tolerance.
        if max_power_change_w <= 1e-12 * max_absorbed_power_w:
            break
        # update only the paths between different rings before the next optical sweep.
        for lag_index in range(lag_kind.shape[0]):
            # the prior forcing is already in the lag state so apply only its correction.
            if lag_kind[lag_index] == LAG_OPT_CROSS_RING:
                source_index = lag_src[lag_index]
                source_ring_index = src_ring[source_index]
                # multiply the change in held absorbed power by this path’s gain over the step.
                lag_temperature_change_k = (
                    src_scale[source_index]
                    * (c0[lag_index] + c1[lag_index])
                    * (p_new[source_ring_index] - cross_ring_absorbed_power_w[source_ring_index])
                )
                x[lag_index] += lag_temperature_change_k
                t_obs[lag_obs[lag_index]] += lag_temperature_change_k
        # retain the forcing just applied so the next sweep does not count it twice.
        for ring_index in range(ring_count):
            cross_ring_absorbed_power_w[ring_index] = p_new[ring_index]
    # complete the same-ring and other optical paths once after accepting the final sweep.
    for i in range(opt_lags.shape[0]):
        lag_index = opt_lags[i]
        source_index = lag_src[lag_index]
        # both endpoint weights act on the same held optical power.
        lag_temperature_change_k = (
            src_scale[source_index] * (c0[lag_index] + c1[lag_index]) * p_new[src_ring[source_index]]
        )
        x[lag_index] += lag_temperature_change_k
        t_obs[lag_obs[lag_index]] += lag_temperature_change_k
    return 0  # successful step - retain the caller's zero failure count


# Batched form of solver_coupled_temperatures_for_world - one implicit self-heating step for every world.
# B counts worlds, and B|1 permits one shared row.
# x has shape (B,M), and a, c0, c1 have shape (B|1,M).
# u0, u1, and src_scale have shape (B|1,S), and t_base has shape (B|1,).
# p_prev and t_prev have shape (B,N).
# packed_f and packed_i have shapes (B|1,nf) and (B|1,ni).
# p_max and d2p_max have shape (B|1,N).
# g_work and t_obs have shape (B,O).
# p_new and t_ring are float64 (B,N), and n_iter is int64 (B,N).
# the other arguments and the units are those of `solver_coupled_temperatures_for_world`.
# returns the total number of rings that did not converge.
# axes - B = simulated worlds, F = packed floating fields, I = packed integer fields, M = thermal lags, N = rings, O = temperature observers, Q = optical lag indices, S = heat sources.
@njit
def solver_coupled_temperatures(
    x: NDArray[np.float64],  # x = x (K) - temperature rise stored in each thermal lag, updated in place - type float64 ndarray, shape (B,M)
    a: NDArray[np.float64],  # a = a (1) - fraction of the previous lag state retained over the step - type float64 ndarray, shape (B|1,M)
    c0: NDArray[np.float64],  # c0 = c_0 (K/W) - lag gain applied to the initial source power - type float64 ndarray, shape (B|1,M)
    c1: NDArray[np.float64],  # c1 = c_1 (K/W) - lag gain applied to the final source power - type float64 ndarray, shape (B|1,M)
    lag_src: NDArray[np.int64],  # lag_src = s_m (1) - source index for each lag - type int64 ndarray, shape (M,)
    lag_obs: NDArray[np.int64],  # lag_obs = o_m (1) - observer index for each lag - type int64 ndarray, shape (M,)
    lag_kind: np.ndarray,  # lag_kind = kind_m (1) - forcing type for each thermal lag - type integer ndarray, shape (M,)
    opt_lags: NDArray[np.int64],  # opt_lags = i_opt (1) - indices of lags driven by the newly accepted optical power - type int64 ndarray, shape (Q,)
    obs_ptr: NDArray[np.int64],  # obs_ptr = p_o (1) - offsets delimiting each observer’s contiguous lag rows - type int64 ndarray, shape (O+1,)
    src_ring: NDArray[np.int64],  # src_ring = k_s (1) - physical ring index associated with each optical source - type int64 ndarray, shape (S,)
    ring_obs: NDArray[np.int64],  # ring_obs = o_k (1) - waveguide-temperature observer index for each ring - type int64 ndarray, shape (N,)
    bus_order: NDArray[np.int64],  # bus_order = k_bus (1) - ring indices in forward optical propagation order - type int64 ndarray, shape (N,)
    u0: NDArray[np.float64],  # u0 = u_0 (W) - prescribed source power at the start of the step - type float64 ndarray, shape (B|1,S)
    u1: NDArray[np.float64],  # u1 = u_1 (W) - prescribed source power at the end of the step - type float64 ndarray, shape (B|1,S)
    src_scale: NDArray[np.float64],  # src_scale = s_u (1) - simulation multiplier for each source's thermal gain - normally 1, varied for robustness studies - type float64 ndarray, shape (B|1,S)
    t_base: NDArray[np.float64],  # t_base = T_base (K) - base temperature at the end of the substep - type float64 ndarray, shape (B|1,)
    p_prev: NDArray[np.float64],  # p_prev = P_prev (W) - previously accepted absorbed power used for cross-ring heating - type float64 ndarray, shape (B,N)
    t_prev: NDArray[np.float64],  # t_prev = T_prev (K) - previous ring temperature used to continue its branch - type float64 ndarray, shape (B,N)
    pabs_fn: Callable,  # pabs_fn = P_abs (W, W/K) - callback for absorption and its temperature derivative at a trial temperature - type callable
    commit_fn: Callable,  # commit_fn = commit (mixed units) - callback that propagates optical inputs after accepting a ring temperature - type callable
    packed_f: NDArray[np.float64],  # packed_f = theta_opt (mixed units) - floating optical parameters and callback workspace - type float64 ndarray, shape (B|1,F)
    packed_i: NDArray[np.int64],  # packed_i = i_opt (1) - integer optical dimensions and offsets - type int64 ndarray, shape (B|1,I)
    p_max: NDArray[np.float64],  # p_max = P_max (W) - upper bound on absorbed power - type float64 ndarray, shape (B|1,N)
    d2p_max: NDArray[np.float64],  # d2p_max = K_2P (W/K^2) - upper bound on absolute absorption curvature with temperature - type float64 ndarray, shape (B|1,N)
    max_iter: int,  # max_iter = n_max (1) - maximum iterations per ring solve - type int scalar
    tol_k: float,  # tol_k = epsilon_T (K) - residual or bracket tolerance - type float scalar
    n_outer: int,  # n_outer = n_sweep (1) - requested number of optical crosstalk sweeps within one step - type int scalar
    g_work: NDArray[np.float64],  # g_work = g_o (K/W) - scratch space for the local absorbed-power gain at each observer - type float64 ndarray, shape (B,O)
    t_obs: NDArray[np.float64],  # t_obs = T_obs (K) - updated absolute temperature at each observer - type float64 ndarray, shape (B,O)
    p_new: NDArray[np.float64],  # p_new = P_next (W) - absorbed power supplied to the thermal update - type float64 ndarray, shape (B,N)
    t_ring: NDArray[np.float64],  # t_ring = T_next (K) - ring temperatures returned by the optical heating solve - type float64 ndarray, shape (B,N)
    n_iter: NDArray[np.int64],  # n_iter = n_iter (1) - total solver iterations accumulated per ring - type int64 ndarray, shape (B,N)
) -> (
    int  # return = n_fail (1) - zero on success - a failed solve raises - type int scalar
):
    B = x.shape[0]
    # read-only input rows may be common to all devices or specific to each device.
    for n in (a.shape[0], c0.shape[0], c1.shape[0], u0.shape[0], u1.shape[0], src_scale.shape[0], t_base.shape[0],
              packed_f.shape[0], packed_i.shape[0], p_max.shape[0], d2p_max.shape[0]):
        # other row counts cannot map a coefficient to every world.
        if n != 1 and n != B:
            raise ValueError("solver_coupled_temperatures: every per-world input must have 1 or B rows")
    # the decay and endpoint weights must refer to the same coefficient row.
    if c0.shape[0] != a.shape[0] or c1.shape[0] != a.shape[0]:
        raise ValueError("solver_coupled_temperatures: a, c0, c1 must have the same rows")
    # independent worlds require separate writable state and output rows.
    for n in (p_prev.shape[0], t_prev.shape[0], g_work.shape[0], t_obs.shape[0], p_new.shape[0], t_ring.shape[0],
              n_iter.shape[0]):
        # sharing writable rows would overwrite a previous world’s results.
        if n != B:
            raise ValueError("solver_coupled_temperatures: p_prev, t_prev and the work/output arrays must have B rows")
    n_fail = 0
    # advance each sampled bank using its own thermal state and the applicable coefficient rows.
    for b in range(x.shape[0]):
        ra = helper_shared_or_world_row_index(b, a.shape[0])
        n_fail += solver_coupled_temperatures_for_world(
            x[b], a[ra], c0[ra], c1[ra], lag_src, lag_obs, lag_kind, opt_lags, obs_ptr, src_ring, ring_obs, bus_order,
            u0[helper_shared_or_world_row_index(b, u0.shape[0])], u1[helper_shared_or_world_row_index(b, u1.shape[0])], src_scale[helper_shared_or_world_row_index(b, src_scale.shape[0])],
            t_base[helper_shared_or_world_row_index(b, t_base.shape[0])], p_prev[b], t_prev[b], pabs_fn, commit_fn,
            packed_f[helper_shared_or_world_row_index(b, packed_f.shape[0])], packed_i[helper_shared_or_world_row_index(b, packed_i.shape[0])],
            p_max[helper_shared_or_world_row_index(b, p_max.shape[0])], d2p_max[helper_shared_or_world_row_index(b, d2p_max.shape[0])], max_iter, tol_k, n_outer,
            g_work[b], t_obs[b], p_new[b], t_ring[b], n_iter[b])
    # aggregate failed ring solves across all simulated worlds.
    return n_fail


# run n held-input substeps of one world (open loop) - u_steps (n, S) W, t_base_steps (n,) K.
# Updates x, p_prev, t_prev in place - fills t_ring_hist, p_hist (n, N) and t_obs_hist (n, O) with end-of-step values.
# returns the number of (ring, step) solves that did not converge (status 1, max_iter - 2, P_abs above p_max - or 3, a NaN gain).
# for tests, replicas and quasi-static sweeps.
# axes - F = packed floating fields, H = thermal steps, I = packed integer fields, M = thermal lags, N = rings, O = temperature observers, Q = optical lag indices, S = heat sources.
@njit
def solver_temperature_history_for_world(
    x: NDArray[np.float64],  # x = x (K) - temperature rise stored in each thermal lag, updated in place - type float64 ndarray, shape (M,)
    a: NDArray[np.float64],  # a = a (1) - fraction of the previous lag state retained over the step - type float64 ndarray, shape (M,)
    c0: NDArray[np.float64],  # c0 = c_0 (K/W) - lag gain applied to the initial source power - type float64 ndarray, shape (M,)
    c1: NDArray[np.float64],  # c1 = c_1 (K/W) - lag gain applied to the final source power - type float64 ndarray, shape (M,)
    lag_src: NDArray[np.int64],  # lag_src = s_m (1) - source index for each lag - type int64 ndarray, shape (M,)
    lag_obs: NDArray[np.int64],  # lag_obs = o_m (1) - observer index for each lag - type int64 ndarray, shape (M,)
    lag_kind: np.ndarray,  # lag_kind = kind_m (1) - forcing type for each thermal lag - type integer ndarray, shape (M,)
    opt_lags: NDArray[np.int64],  # opt_lags = i_opt (1) - indices of lags driven by the newly accepted optical power - type int64 ndarray, shape (Q,)
    obs_ptr: NDArray[np.int64],  # obs_ptr = p_o (1) - offsets delimiting each observer’s contiguous lag rows - type int64 ndarray, shape (O+1,)
    src_ring: NDArray[np.int64],  # src_ring = k_s (1) - physical ring index associated with each optical source - type int64 ndarray, shape (S,)
    ring_obs: NDArray[np.int64],  # ring_obs = o_k (1) - waveguide-temperature observer index for each ring - type int64 ndarray, shape (N,)
    bus_order: NDArray[np.int64],  # bus_order = k_bus (1) - ring indices in forward optical propagation order - type int64 ndarray, shape (N,)
    u_steps: NDArray[np.float64],  # u_steps = u (W) - held source powers for each substep - type float64 ndarray, shape (H,S)
    t_base_steps: NDArray[np.float64],  # t_base_steps = T_base (K) - base temperature at the end of each substep - type float64 ndarray, shape (H,)
    src_scale: NDArray[np.float64],  # src_scale = s_u (1) - simulation multiplier for each source's thermal gain - normally 1, varied for robustness studies - type float64 ndarray, shape (S,)
    p_prev: NDArray[np.float64],  # p_prev = P_prev (W) - previously accepted absorbed power used for cross-ring heating - type float64 ndarray, shape (N,)
    t_prev: NDArray[np.float64],  # t_prev = T_prev (K) - previous ring temperature used to continue its branch - type float64 ndarray, shape (N,)
    pabs_fn: Callable,  # pabs_fn = P_abs (W, W/K) - callback for absorption and its temperature derivative at a trial temperature - type callable
    commit_fn: Callable,  # commit_fn = commit (mixed units) - callback that propagates optical inputs after accepting a ring temperature - type callable
    packed_f: NDArray[np.float64],  # packed_f = theta_opt (mixed units) - floating optical parameters and callback workspace - type float64 ndarray, shape (F,)
    packed_i: NDArray[np.int64],  # packed_i = i_opt (1) - integer optical dimensions and offsets - type int64 ndarray, shape (I,)
    p_max: NDArray[np.float64],  # p_max = P_max (W) - upper bound on absorbed power - type float64 ndarray, shape (N,)
    d2p_max: NDArray[np.float64],  # d2p_max = K_2P (W/K^2) - upper bound on absolute absorption curvature with temperature - type float64 ndarray, shape (N,)
    max_iter: int,  # max_iter = n_max (1) - maximum iterations per ring solve - type int scalar
    tol_k: float,  # tol_k = epsilon_T (K) - residual or bracket tolerance - type float scalar
    n_outer: int,  # n_outer = n_sweep (1) - requested number of optical crosstalk sweeps within one step - type int scalar
    t_ring_hist: NDArray[np.float64],  # t_ring_hist = T_ring (K) - output ring temperatures at each step endpoint - type float64 ndarray, shape (H,N)
    p_hist: NDArray[np.float64],  # p_hist = P_abs (W) - output absorption history at each step endpoint - type float64 ndarray, shape (H,N)
    t_obs_hist: NDArray[np.float64],  # t_obs_hist = T_obs (K) - output temperature history for all observers - type float64 ndarray, shape (H,O)
) -> (
    int  # return = n_fail (1) - zero on success - a failed solve raises - type int scalar
):
    n_steps = u_steps.shape[0]
    # the last pointer is a sentinel so there is one fewer observer than pointers.
    n_obs = obs_ptr.shape[0] - 1
    n_rings = ring_obs.shape[0]
    g_work = np.zeros(n_obs)
    p_new = np.zeros(n_rings)
    t_ring = np.zeros(n_rings)
    # iteration counters and optical work arrays are reused over the full history.
    n_iter = np.zeros(n_rings, np.int64)
    failure_count = 0
    # using the same power at both endpoints makes this history a sequence of constant inputs.
    for i in range(n_steps):
        failure_count += solver_coupled_temperatures_for_world(x, a, c0, c1, lag_src, lag_obs, lag_kind, opt_lags, obs_ptr, src_ring,
            ring_obs,
                                 bus_order, u_steps[i], u_steps[i], src_scale, t_base_steps[i], p_prev, t_prev,
                                 pabs_fn, commit_fn, packed_f, packed_i, p_max, d2p_max, max_iter, tol_k, n_outer,
                                 g_work, t_obs_hist[i], p_new, t_ring, n_iter)
        # carry the accepted branch and absorbed power into the next substep.
        for k in range(n_rings):
            p_prev[k] = p_new[k]
            t_prev[k] = t_ring[k]
            t_ring_hist[i, k] = t_ring[k]
            p_hist[i, k] = p_new[k]
    return failure_count


# hold thermal state and reusable scratch arrays for Python self-heating studies.
# x stores (B, M) thermal lag states.
# p_prev and t_prev store (B, N) absorbed powers and temperatures.
# Each accepted step retains the temperature used to select the branch on the next step.
class SelfHeatWork:

    # retain accepted temperatures and powers for branch continuation.
    # axes - B = simulated worlds, N = rings.
    def __init__(
        self: SelfHeatWork,  # self = work (mixed units) - persistent lag states and last accepted ring temperatures - type SelfHeatWork
        system: ThermalSystem,  # system = thermal (mixed units) - thermal lag system and source-to-observer indexing - type ThermalSystem
        batch: int | None = None,  # batch = B (1) - optional number of simulated devices - type int | None
        t_init_k: ArrayLike = None,  # t_init_k = T_init (K) - initial temperatures for selecting the starting branch - type array-like, broadcast to (B,N)
    ) -> (
        None  # return = None - allocate lag and optical history buffers - type None
    ):
        # use the thermal model’s device count unless a study requests an explicit batch.
        B = system.helper_world_count if batch is None else int(batch)
        self.system = system
        self.x = system.helper_zero_state(B)
        n, O = system.n_rings, system.helper_observer_count
        self.p_prev = np.zeros((B, n))
        # supplied temperatures select the initial branch independently for each ring.
        self.t_prev = np.zeros((B, n)) if t_init_k is None else np.broadcast_to(
            np.asarray(t_init_k, np.float64), (B, n)).copy()
        # separate observer work buffers from the per-ring optical results.
        self.g_work = np.zeros((B, O))
        self.t_obs = np.zeros((B, O))
        self.p_new = np.zeros((B, n))
        self.t_ring = np.zeros((B, n))
        self.n_iter = np.zeros((B, n), np.int64)
        self._h = None


    # advance one thermal substep. an unsolved ring stops the run.
    # cache thermal coefficients for the current step length.
    # u0 and u1 are source powers in W at the substep endpoints.
    # t_base_k is the end-of-step base temperature in K.
    # use the previous returned temperatures to continue the branch.
    # commit_fn updates optical input for downstream rings.
    # axes - B = simulated worlds, F = packed floating fields, I = packed integer fields, N = rings, S = heat sources.
    def solver_coupled_temperature_step(
        self: SelfHeatWork,  # self = work (mixed units) - persistent lag states and last accepted ring temperatures - type SelfHeatWork
        h_s: float,  # h_s = h (s) - thermal substep duration - type float scalar
        u0: ArrayLike,  # u0 = u_0 (W) - prescribed source power at the start of the step - type array-like, broadcast to (B|1,S)
        u1: ArrayLike,  # u1 = u_1 (W) - prescribed source power at the end of the step - type array-like, broadcast to (B|1,S)
        t_base_k: ArrayLike,  # t_base_k = T_base (K) - base temperature at the end of the substep - type array-like, broadcast to (B|1,)
        pabs_fn: Callable,  # pabs_fn = P_abs (W, W/K) - callback for absorption and its temperature derivative at a trial temperature - type callable
        packed_f: ArrayLike,  # packed_f = theta_opt (mixed units) - floating optical parameters and callback workspace - type array-like, broadcast to (B|1,F)
        packed_i: ArrayLike,  # packed_i = i_opt (1) - integer optical dimensions and offsets - type array-like, broadcast to (B|1,I)
        p_max: ArrayLike,  # p_max = P_max (W) - upper bound on absorbed power - type array-like, broadcast to (B|1,N)
        d2p_max: ArrayLike,  # d2p_max = K_2P (W/K^2) - upper bound on absolute absorption curvature with temperature - type array-like, broadcast to (B|1,N)
        *,
        commit_fn: Callable,  # commit_fn = commit (mixed units) - callback that propagates optical inputs after accepting a ring temperature - type callable
        bus_order: ArrayLike = None,  # bus_order = k_bus (1) - ring indices in forward optical propagation order or physical index order by default - type array-like, broadcast to (N,)
        src_scale: ArrayLike = None,  # src_scale = s_u (1) - simulation multiplier for each source's thermal gain - normally 1, varied for robustness studies - type array-like, broadcast to (B|1,S)
        max_iter: int = DEFAULT_MAX_ITER,  # max_iter = n_max (1) - maximum iterations per ring solve - type int scalar
        tol_k: float = 1e-9,  # tol_k = epsilon_T (K) - residual or bracket tolerance - type float scalar
        n_outer: int = 1,  # n_outer = n_sweep (1) - requested number of optical crosstalk sweeps within one step - type int scalar
    ) -> (
        int  # return = n_fail (1) - zero on success - a failed solve raises - type int scalar
    ):
        thermal_system = self.system
        # a changed step length changes the lag decay and both endpoint gains.
        if self._h != h_s:
            self._coef = thermal_system.physics_linear_hold_coefficients(h_s)
            self._h = h_s
        a, c0, c1 = self._coef
        # the default optical path visits the rings in physical index order.
        ring_bus_order = np.arange(thermal_system.n_rings,
            dtype=np.int64) if bus_order is None else np.asarray(bus_order, np.int64)
        # unit source scales preserve the fitted thermal gains.
        source_scales = (
            np.ones((1, thermal_system.helper_source_count)) if src_scale is None
            else np.atleast_2d(np.asarray(src_scale, np.float64))
        )
        failure_count = solver_coupled_temperatures(self.x, a, c0, c1, thermal_system.lag_src, thermal_system.lag_obs,
            thermal_system.lag_kind, thermal_system.opt_lags, thermal_system.obs_ptr, thermal_system.src_ring,
                           thermal_system.ring_obs, ring_bus_order,
                           np.atleast_2d(u0), np.atleast_2d(u1), source_scales, np.atleast_1d(np.asarray(t_base_k,
                               np.float64)),
                           self.p_prev, self.t_prev, pabs_fn, commit_fn, np.atleast_2d(packed_f),
                           np.atleast_2d(packed_i), np.atleast_2d(p_max), np.atleast_2d(d2p_max), max_iter, tol_k,
                           n_outer, self.g_work, self.t_obs, self.p_new, self.t_ring, self.n_iter)
        # retain the accepted heat and temperature to continue the same history.
        self.p_prev[:] = self.p_new
        self.t_prev[:] = self.t_ring
        return int(failure_count)
