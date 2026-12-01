# Advance thermal lags over a simulation step and read temperatures at the observer sites.
from __future__ import annotations

from numpy.typing import ArrayLike
import math
from numba import njit
import numpy as np
from mrm.plant.heat.constants import (
    Float64Array, Int64Array, _FOH_SERIES_Y,
)


# section 1 - one lag over one step

# in the full picture - the simulator moves time forward in steps of duration h (s).
# this function answers one question for one lag - after one step, how much old warmth is left, and how much new warmth arrived?
# a lag is one temperature contribution x (K) that one heat source adds at one place where temperature is read.
# with a constant source power P (W), x settles at r*P. r (K/W) is the gain of the lag and tau (s) is how long the settling takes.
# this function does not use r. it returns three pure numbers that depend only on y = h/tau.
# a (1) is the fraction of the old x that is still there after the step.
# b_start (1) and b_end (1) say how much of the settled rise r*P develops during the step.
# the power can change during the step, so b_start weights the power at the start and b_end weights the power at the end.
# example - tau = h = 10 us gives a = 0.368, b_start = 0.264, and b_end = 0.368.
# b_end is larger because heat that arrives late in the step has had less time to leak away.
# a caller multiplies b_start and b_end by r to get the temperature rise per watt in K/W.
# integrate one thermal lag with linearly varying source power.
# for tau*dx/dt=-x+r*P, the update is x_next=a*x+r*(b_start*P_start+b_end*P_end).
# at time t within the step, P(t) = (1-t/h)*P_start + (t/h)*P_end.
# integrate each power weight against exp(-(h-t)/tau)/tau from t=0 to t=h.
# with y=h/tau, a=exp(-y), b_end=1-(1-a)/y, and b_start=(1-a)/y-a.
# use the Taylor forms at small y to avoid cancellation.
# a nonpositive step leaves the state unchanged.
@njit(cache=True)
def physics_linear_hold_lag_weights(
    tau: float,  # tau = tau (s) - thermal lag time constant - type float scalar
    h: float,  # h = h (s) - thermal step duration - type float scalar
) -> tuple[
    float,  # return[0] = a (1) - retained state fraction - type float scalar
    float,  # return[1] = b_start (1) - weight on starting source power - type float scalar
    float,  # return[2] = b_end (1) - weight on ending source power - type float scalar
]:
    # treat a nonpositive duration as a zero-length step so the stored rise survives and neither endpoint adds heat.
    if h <= 0.0:
        return (
            1.0,
            0.0,
            0.0,
        )
    # y = h/tau measures the step in units of one thermal time constant.
    step_over_time_constant = h / tau
    # a = exp(-y) is the fraction of the initial temperature contribution that remains.
    state_retention = math.exp(-step_over_time_constant)
    # for tiny y, both weights start near y/2 because the power ramps have equal area.
    # use their series directly because subtracting nearly equal terms loses precision.
    if step_over_time_constant < _FOH_SERIES_Y:
        # reuse powers of the dimensionless step h/tau in both Taylor expansions.
        step_ratio_squared = step_over_time_constant * step_over_time_constant
        # build the cubic power of step length divided by the thermal time constant.
        step_ratio_cubed = step_ratio_squared * step_over_time_constant
        # the fourth power supplies the next term of the short-step expansion.
        step_ratio_fourth = step_ratio_cubed * step_over_time_constant
        # the fifth power supplies its final retained order.
        step_ratio_fifth = step_ratio_fourth * step_over_time_constant
        # expand b_end = 1 - mean_retention through y^5.
        end_power_weight = (
            step_over_time_constant / 2.0
            - step_ratio_squared / 6.0
            + step_ratio_cubed / 24.0
            - step_ratio_fourth / 120.0
            + step_ratio_fifth / 720.0
        )
        # expand b_start = mean_retention - a through y^5.
        start_power_weight = (
            step_over_time_constant / 2.0
            - step_ratio_squared / 3.0
            + step_ratio_cubed / 8.0
            - step_ratio_fourth / 30.0
            + step_ratio_fifth / 144.0
        )
        # the series already gives both weights without subtracting nearly equal numbers.
        return (
            state_retention,
            start_power_weight,
            end_power_weight,
        )
    # mean_retention = (1 - exp(-y))/y is the average of the exponential over the step.
    # expm1 computes the numerator accurately when y is small.
    mean_state_retention = -math.expm1(-step_over_time_constant) / step_over_time_constant
    # the two power weights sum to 1-a, the fraction developed under constant power.
    return (
        state_retention,
        mean_state_retention - state_retention,
        1.0 - mean_state_retention,
    )


# in the full picture - this function runs once when the step duration h (s) is chosen, not on every step.
# it gives every lag the three numbers that each later step reuses.
# a lag is one temperature contribution x (K) from one heat source. tau (s) is its warmup time and r (K/W) is its settled rise per watt.
# a (1) is the fraction of x that survives one step.
# c_start (K/W) and c_end (K/W) are the rise that one watt adds during one step, for the power at the start and at the end of the step.
# one step is then x_next = a*x + c_start*P_start + c_end*P_end, with x in K and P in W.
# this is the array form of physics_linear_hold_lag_weights, with r multiplied in.
# ThermalSystem.physics_linear_hold_coefficients calls it with the tau and r of every lag.
# calculate exact thermal update coefficients for linearly varying source power.
# x_next=a*x+c_start*P_start+c_end*P_end.
# multiply each scalar hold weight by its thermal residue in K/W.
# a zero-duration step retains every state.
# calculate how much temperature remains and how much the start and end powers add over one thermal time step.
def physics_linear_hold_coefficients(
    taus_s: ArrayLike,  # taus_s = tau (s) - thermal time constants - type array-like, broadcast input shape
    res_k_per_w: ArrayLike,  # res_k_per_w = r (K/W) - thermal residues - type array-like, broadcast input shape
    h_s: float,  # h_s = h (s) - thermal step duration - type float scalar
) -> tuple[
    Float64Array,  # return[0] = a (1) - retained state fractions - type float64 ndarray, shape broadcast shape of time constants and residues
    Float64Array,  # return[1] = c_start (K/W) - starting-power coefficients - type float64 ndarray, shape broadcast shape of time constants and residues
    Float64Array,  # return[2] = c_end (K/W) - ending-power coefficients - type float64 ndarray, shape broadcast shape of time constants and residues
]:
    time_constants_s = np.asarray(taus_s, dtype=np.float64)
    thermal_residues_k_per_w = np.asarray(res_k_per_w, dtype=np.float64)
    step_duration_s = float(h_s)
    # a negative duration would integrate cooling backward in time.
    if step_duration_s < 0.0:
        raise ValueError(f"step h_s must be >= 0, got {h_s}")
    # each decaying thermal mode needs a positive time constant.
    if np.any(~(time_constants_s > 0.0)):
        raise ValueError("every tau must be > 0")
    if step_duration_s == 0.0:
        # a = 1 and both power coefficients are zero because no time elapses.
        coefficient_shape = np.broadcast(time_constants_s, thermal_residues_k_per_w).shape
        state_retention = np.ones(coefficient_shape)
        # zero duration leaves each mode at its starting temperature.
        return (
            state_retention,
            np.zeros_like(state_retention),
            np.zeros_like(state_retention),
        )
    # compute the scalar lag formulas for each time constant tau.
    step_over_time_constant = step_duration_s / time_constants_s
    # a lag with time constant tau retains exp(-h/tau) of its previous rise after h seconds.
    state_retention = np.exp(-step_over_time_constant)
    # mean_retention = (1 - exp(-y))/y, with y = h/tau.
    mean_state_retention = -np.expm1(-step_over_time_constant) / step_over_time_constant
    # the late ramp gets b_end = 1 - mean_retention.
    # subtract b_end from 1-a to get b_start = mean_retention - a.
    end_power_weight = 1.0 - mean_state_retention
    # subtract endpoint retention from mean retention to get the starting-power weight.
    start_power_weight = mean_state_retention - state_retention
    # replace the cancellation-prone weights with their fifth-order Taylor series for small y.
    use_small_step_series = step_over_time_constant < _FOH_SERIES_Y
    # replace cancellation-prone differences only for the modes with a tiny step relative to tau.
    if np.any(use_small_step_series):
        small_step_ratios = step_over_time_constant[use_small_step_series]
        # the small-step series recovers the weight on heat applied at the end of the interval.
        end_power_weight[use_small_step_series] = (
            small_step_ratios / 2.0
            - small_step_ratios**2 / 6.0
            + small_step_ratios**3 / 24.0
            - small_step_ratios**4 / 120.0
            + small_step_ratios**5 / 720.0
        )
        # expand the starting weight in powers of h/tau to avoid cancellation for short steps.
        start_power_weight[use_small_step_series] = (
            small_step_ratios / 2.0
            - small_step_ratios**2 / 3.0
            + small_step_ratios**3 / 8.0
            - small_step_ratios**4 / 30.0
            + small_step_ratios**5 / 144.0
        )
    # align the weight arrays before scaling each endpoint weight by its residue to get c = r*b (K/W).
    state_retention, start_power_weight, end_power_weight = np.broadcast_arrays(
        state_retention, start_power_weight, end_power_weight
    )
    # multiply each endpoint weight by the thermal residue to convert applied watts into kelvin.
    return (
        state_retention.copy(),
        start_power_weight * thermal_residues_k_per_w,
        end_power_weight * thermal_residues_k_per_w,
    )


# in the full picture - this is the same preparation as physics_linear_hold_coefficients for a power that stays constant across the step.
# a (1) is the fraction of a lag's temperature contribution x (K) that survives one step of duration h (s).
# c (K/W) is the rise that one watt, held for the whole step, adds by the end of the step.
# calculate exact thermal update coefficients for constant source power.
# x_next=a*x+c*P, with c=r*(1-a).
# x_next is x at h
# (todo) why are there so many wrapper functions? get to the core of things. remove this in the future
def physics_constant_hold_coefficients(
    taus_s: ArrayLike,  # taus_s = tau (s) - thermal time constants - type array-like, broadcast input shape
    res_k_per_w: ArrayLike,  # res_k_per_w = r (K/W) - thermal residues - type array-like, broadcast input shape
    h_s: float,  # h_s = h (s) - thermal step duration - type float scalar
) -> tuple[
    Float64Array,  # return[0] = a (1) - retained state fractions - type float64 ndarray, shape broadcast input shape
    Float64Array,  # return[1] = c (K/W) - constant-power coefficients - type float64 ndarray, shape broadcast input shape
]:
    state_retention, start_power_gain_k_per_w, end_power_gain_k_per_w = physics_linear_hold_coefficients(
        taus_s, res_k_per_w, h_s
    )
    # P_start = P_end = P, so the two power terms combine to (c_start+c_end)*P.
    return (
        state_retention,
        start_power_gain_k_per_w + end_power_gain_k_per_w,
    )


# section 2 - advance and read the lags
# every function in this section applies one of two equations.
# update - x_next = a*x + s_source*(c_start*P_start + c_end*P_end).
# readout - T_observer = T_base + sum of x over that observer's lags.
# the *_for_world functions hold the equations for one world.
# the plural functions check shapes and loop the same equations over B worlds.
# function                                             | equations          | weights
# physics_advance_thermal_state_for_world                      | update             | prepared a, c_start, c_end
# physics_advance_thermal_state_for_world_with_step_size       | update             | computed from tau and h per lag
# physics_write_observer_temperatures_for_world                | readout            | none
# physics_advance_thermal_state_and_temperatures_for_world     | update and readout | prepared a, c_start, c_end
# physics_separate_known_heat_and_source_gain_for_observer     | update and readout | prepared, with one source power left unknown

# in the full picture - this is the thermal update of one simulated chip (one world) for one time step.
# the thermal state is a list of M lags. lag m is one temperature contribution x[m] (K) from one heat source.
# in one step, every lag keeps part of its old value and gains new warmth from the power of its own source.
# x_next[m] = a[m]*x[m] + s*(c_start[m]*P_start + c_end[m]*P_end).
# P_start and P_end (W) are the power of the source that drives lag m, at the start and at the end of the step.
# a (1), c_start (K/W), and c_end (K/W) come from physics_linear_hold_coefficients for this step duration.
# lag_source_indices[m] names the source that drives lag m. several lags can share one source.
# s (1) multiplies the new warmth from one source. it is 1 unless a caller rescales that source's gain.
# example - a = 0.9, x = 2 K, c_start = c_end = 50 K/W, and 1 mW at both ends give 0.9*2 + 100*0.001 = 1.9 K.
# this function does not produce temperatures. physics_write_observer_temperatures_for_world sums the lags into temperatures.
# advance one world's lag states with weights prepared for this step duration.
# the variants below reuse this update to handle other execution paths.
# axes - S = heat sources, M = thermal lags.
@njit(cache=True)
def physics_advance_thermal_state_for_world(
    state_rise_k: Float64Array,  # state_rise_k = x (K) - lag-state temperature rises updated in place - type float64 ndarray, shape (M,)
    state_retention: Float64Array,  # state_retention = a (1) - retained thermal state fractions - type float64 ndarray, shape (M,)
    start_power_gain_k_per_w: Float64Array,  # start_power_gain_k_per_w = c0 (K/W) - starting-power gain - type float64 ndarray, shape (M,)
    end_power_gain_k_per_w: Float64Array,  # end_power_gain_k_per_w = c1 (K/W) - ending-power gain - type float64 ndarray, shape (M,)
    lag_source_indices: Int64Array,  # lag_source_indices = s_m (1) - source index driving each lag - type int64 ndarray, shape (M,)
    start_source_power_w: Float64Array,  # start_source_power_w = P_start (W) - source powers at the step boundary - type float64 ndarray, shape (S,)
    end_source_power_w: Float64Array,  # end_source_power_w = P_end (W) - source powers at the step boundary - type float64 ndarray, shape (S,)
    source_residue_scale: Float64Array,  # source_residue_scale = s_source (1) - per-source residue multipliers - type float64 ndarray, shape (S,)
) -> (
    None  # return = None - update state_rise_k in kelvin - type None
):
    for lag_index in range(state_rise_k.shape[0]):
        # find the heat source that drives this lag.
        source_index = lag_source_indices[lag_index]
        # old warmth that survives the step - a*x (K).
        retained_rise_k = state_retention[lag_index] * state_rise_k[lag_index]
        # new warmth from this step's power - K/W times W gives K.
        added_rise_k = source_residue_scale[source_index] * (
            start_power_gain_k_per_w[lag_index] * start_source_power_w[source_index]
            + end_power_gain_k_per_w[lag_index] * end_source_power_w[source_index]
        )
        # add the surviving old rise and this step's driven rise to obtain the new lag state.
        state_rise_k[lag_index] = retained_rise_k + added_rise_k


# in the full picture - this is the same one-world, one-step update as physics_advance_thermal_state_for_world.
# use it when no weights were prepared for the step duration h (s). verification code calls it.
# each lag is one temperature contribution x (K) with warmup time tau (s) and settled rise per watt r (K/W).
# the weights a, b_start, and b_end (1) come from physics_linear_hold_lag_weights inside the loop.
# use the same lag update when the caller supplies a step duration.
# calculate the weights inside the loop, once for each lag's time constant.
# axes - S = heat sources, M = thermal lags.
@njit(cache=True)
def physics_advance_thermal_state_for_world_with_step_size(
    state_rise_k: Float64Array,  # state_rise_k = x (K) - lag-state temperature rises updated in place - type float64 ndarray, shape (M,)
    time_constants_s: Float64Array,  # time_constants_s = tau (s) - thermal time constants - type float64 ndarray, shape (M,)
    thermal_residues_k_per_w: Float64Array,  # thermal_residues_k_per_w = r (K/W) - thermal residues - type float64 ndarray, shape (M,)
    lag_source_indices: Int64Array,  # lag_source_indices = s_m (1) - source index driving each lag - type int64 ndarray, shape (M,)
    start_source_power_w: Float64Array,  # start_source_power_w = P_start (W) - source powers at the step boundary - type float64 ndarray, shape (S,)
    end_source_power_w: Float64Array,  # end_source_power_w = P_end (W) - source powers at the step boundary - type float64 ndarray, shape (S,)
    source_residue_scale: Float64Array,  # source_residue_scale = s_source (1) - per-source residue multipliers - type float64 ndarray, shape (S,)
    step_duration_s: float,  # step_duration_s = h (s) - thermal step duration - type float scalar
) -> (
    None  # return = None - update state_rise_k in kelvin - type None
):
    # update each lag with the power of its own driving source.
    for lag_index in range(state_rise_k.shape[0]):
        source_index = lag_source_indices[lag_index]
        state_retention, start_power_weight, end_power_weight = physics_linear_hold_lag_weights(
            time_constants_s[lag_index], step_duration_s
        )
        # old warmth that survives the step - a*x (K).
        retained_rise_k = state_retention * state_rise_k[lag_index]
        # settled rise per watt of this lag, with the caller's source multiplier - s*r (K/W).
        scaled_gain_k_per_w = source_residue_scale[source_index] * thermal_residues_k_per_w[lag_index]
        # new warmth - K/W times the weighted power in W gives K.
        added_rise_k = scaled_gain_k_per_w * (
            start_power_weight * start_source_power_w[source_index]
            + end_power_weight * end_source_power_w[source_index]
        )
        # add the surviving old rise and this step's driven rise to obtain the new lag state.
        state_rise_k[lag_index] = retained_rise_k + added_rise_k


# in the full picture - this turns the lag states into the temperatures that the rest of the simulator uses.
# an observer is a place where temperature is read - a ring waveguide, a heater, a photodiode, or a sensor.
# a lag is one temperature contribution x (K) that one heat source adds at one observer.
# T_observer (K) = T_base (K) + the sum of every lag x[m] (K) that ends at that observer.
# T_base is the temperature of the chip with every heat source off.
# the lags are stored sorted by observer, so each observer owns one unbroken run of the lag array.
# observer o owns lags boundaries[o] up to boundaries[o+1]-1.
# example - boundaries = [0, 2, 3] means that observer 0 sums lags 0 and 1, and observer 1 reads lag 2.
# sum one world's thermal states into absolute observer temperatures.
# each observer reads the contiguous lag range in observer_lag_boundaries.
# axes - O = temperature observers, M = thermal lags.
@njit(cache=True)
def physics_write_observer_temperatures_for_world(
    state_rise_k: Float64Array,  # state_rise_k = x (K) - lag-state temperature rises updated in place - type float64 ndarray, shape (M,)
    observer_lag_boundaries: Int64Array,  # observer_lag_boundaries = p_observer (1) - lag-array boundaries of each observer - type int64 ndarray, shape (O+1,)
    base_temperature_k: float,  # base_temperature_k = T_base (K) - base temperature - type float scalar
    out_observer_temperature_k: Float64Array,  # out_observer_temperature_k = T_observer (K) - absolute observer temperatures written in place - type float64 ndarray, shape (O,)
) -> (
    None  # return = None - update out_observer_temperature_k in kelvin - type None
):
    for observer_index in range(out_observer_temperature_k.shape[0]):
        # T_observer = T_base + sum(x_m) over the lags that reach this observer.
        temperature_k = base_temperature_k
        # an observer reads the sum of the temperature rises assigned to its contiguous lag range.
        for lag_index in range(observer_lag_boundaries[observer_index], observer_lag_boundaries[observer_index + 1]):
            # sum the lag rises assigned to this thermometer.
            temperature_k += state_rise_k[lag_index]
        out_observer_temperature_k[observer_index] = temperature_k


# row of world b in an array with n rows - b, or 0 when the row is shared by every world (n = 1).
# (todo) many functions are just replicating or updating state, might as well move core functions to diff folder
@njit(cache=True)
def helper_shared_or_world_row_index(
    world_index: int,  # world_index = b (1) - world index - type int scalar
    row_count: int,  # row_count = row_count (1) - number of shared or per-world rows - type int scalar
) -> (
    int  # return = row (1) - world row or shared row zero - type int scalar
):
    # use row zero for a parameter shared across the batch and the chip's own row for a per-world parameter.
    return world_index if row_count > 1 else 0


# validate state, coefficient, source, and batch dimensions before array access.
# a shared coefficient or power row has one row instead of B.
# the compiled kernels require these checks because bounds checking is disabled.
# (todo) just a validation func, could probably move to diff folder
# axes - B = simulated worlds, S = heat sources, M = thermal lags.
@njit(cache=True)
def validation_thermal_step_array_shapes(
    state_rise_k: Float64Array,  # state_rise_k = x (K) - lag-state temperature rises whose dimensions set the expected batch and lag counts - type float64 ndarray, shape (B, M)
    state_retention: Float64Array,  # state_retention = a (1) - retained thermal state fractions - type float64 ndarray, shape (1 or B, M)
    start_power_gain_k_per_w: Float64Array,  # start_power_gain_k_per_w = c0 (K/W) - starting-power gain - type float64 ndarray, shape (1 or B, M)
    end_power_gain_k_per_w: Float64Array,  # end_power_gain_k_per_w = c1 (K/W) - ending-power gain - type float64 ndarray, shape (1 or B, M)
    lag_source_indices: Int64Array,  # lag_source_indices = s_m (1) - source index driving each lag - type int64 ndarray, shape (M,)
    start_source_power_w: Float64Array,  # start_source_power_w = P_start (W) - source powers at the step boundary - type float64 ndarray, shape (1 or B, S)
    end_source_power_w: Float64Array,  # end_source_power_w = P_end (W) - source powers at the step boundary - type float64 ndarray, shape (1 or B, S)
    source_residue_scale: Float64Array,  # source_residue_scale = s_source (1) - per-source residue multipliers - type float64 ndarray, shape (1 or B, S)
) -> (
    None  # return = None - raise ValueError if world, source or lag axes disagree - type None
):
    world_count = state_rise_k.shape[0]
    lag_count = state_rise_k.shape[1]

    # the three weight arrays share one row count - 1 for shared weights, or B.
    coefficient_row_count = state_retention.shape[0]
    weight_rows_differ = (
        start_power_gain_k_per_w.shape[0] != coefficient_row_count
        or end_power_gain_k_per_w.shape[0] != coefficient_row_count
    )
    weight_rows_fit_no_batch = coefficient_row_count != 1 and coefficient_row_count != world_count
    # all three weights must refer to the same world or share one row across worlds.
    if weight_rows_differ or weight_rows_fit_no_batch:
        raise ValueError("thermal kernel: a, c0, c1 must all have 1 or B rows")

    # every per-lag array has one column per lag.
    lag_columns_differ = (
        state_retention.shape[1] != lag_count
        or start_power_gain_k_per_w.shape[1] != lag_count
        or end_power_gain_k_per_w.shape[1] != lag_count
        or lag_source_indices.shape[0] != lag_count
    )
    # each temperature state needs one source index and one set of integration weights.
    if lag_columns_differ:
        raise ValueError("thermal kernel: a, c0, c1, lag_src must have M (= x.shape[1]) lags")

    # each per-source array has 1 shared row, or B rows.
    source_row_counts = (
        start_source_power_w.shape[0],
        end_source_power_w.shape[0],
        source_residue_scale.shape[0],
    )
    # check the start power, end power and source scale against the batch.
    for row_count in source_row_counts:
        # one row is shared. any larger array needs a row for every world.
        if row_count != 1 and row_count != world_count:
            raise ValueError("thermal kernel: u0, u1, src_scale must have 1 or B rows")


# advance every world's lag states using shared or per-world coefficient rows.
# wrapper function, prob move out/reorg
# axes - B = simulated worlds, S = heat sources, M = thermal lags.
@njit(cache=True)
def physics_advance_thermal_states(
    state_rise_k: Float64Array,  # state_rise_k = x (K) - lag-state temperature rises updated in place - type float64 ndarray, shape (B, M)
    state_retention: Float64Array,  # state_retention = a (1) - retained thermal state fractions - type float64 ndarray, shape (1 or B, M)
    start_power_gain_k_per_w: Float64Array,  # start_power_gain_k_per_w = c0 (K/W) - starting-power gain - type float64 ndarray, shape (1 or B, M)
    end_power_gain_k_per_w: Float64Array,  # end_power_gain_k_per_w = c1 (K/W) - ending-power gain - type float64 ndarray, shape (1 or B, M)
    lag_source_indices: Int64Array,  # lag_source_indices = s_m (1) - source index driving each lag - type int64 ndarray, shape (M,)
    start_source_power_w: Float64Array,  # start_source_power_w = P_start (W) - source powers at the step boundary - type float64 ndarray, shape (1 or B, S)
    end_source_power_w: Float64Array,  # end_source_power_w = P_end (W) - source powers at the step boundary - type float64 ndarray, shape (1 or B, S)
    source_residue_scale: Float64Array,  # source_residue_scale = s_source (1) - per-source residue multipliers - type float64 ndarray, shape (1 or B, S)
) -> (
    None  # return = None - update state_rise_k in kelvin - type None
):
    validation_thermal_step_array_shapes(
        state_rise_k,
        state_retention,
        start_power_gain_k_per_w,
        end_power_gain_k_per_w,
        lag_source_indices,
        start_source_power_w,
        end_source_power_w,
        source_residue_scale,
    )
    for world_index in range(state_rise_k.shape[0]):
        # pick this world's row from each input. an input with one row is shared by every world.
        coefficient_row = helper_shared_or_world_row_index(world_index, state_retention.shape[0])
        start_power_row = helper_shared_or_world_row_index(world_index, start_source_power_w.shape[0])
        end_power_row = helper_shared_or_world_row_index(world_index, end_source_power_w.shape[0])
        source_scale_row = helper_shared_or_world_row_index(world_index, source_residue_scale.shape[0])
        physics_advance_thermal_state_for_world(
            state_rise_k[world_index],
            state_retention[coefficient_row],
            start_power_gain_k_per_w[coefficient_row],
            end_power_gain_k_per_w[coefficient_row],
            lag_source_indices,
            start_source_power_w[start_power_row],
            end_source_power_w[end_power_row],
            source_residue_scale[source_scale_row],
        )


# write all absolute observer temperatures from the current lag states and base temperatures.
# axes - B = simulated worlds, O = temperature observers, M = thermal lags.
@njit(cache=True)
def physics_write_observer_temperatures(
    state_rise_k: Float64Array,  # state_rise_k = x (K) - lag-state temperature rises updated in place - type float64 ndarray, shape (B, M)
    observer_lag_boundaries: Int64Array,  # observer_lag_boundaries = p_observer (1) - lag-array boundaries of each observer - type int64 ndarray, shape (O+1,)
    base_temperature_k: ArrayLike,  # base_temperature_k = T_base (K) - base temperature of each world - type array-like, scalar or shape (1 or B,)
    out_observer_temperature_k: Float64Array,  # out_observer_temperature_k = T_observer (K) - absolute observer temperatures written in place - type float64 ndarray, shape (B, O)
) -> (
    None  # return = None - update out_observer_temperature_k in kelvin - type None
):
    world_count = state_rise_k.shape[0]
    base_temperature_count = base_temperature_k.shape[0]
    output_rows_differ = out_observer_temperature_k.shape[0] != world_count
    base_fits_no_batch = base_temperature_count != 1 and base_temperature_count != world_count
    # each world needs output space and either a shared or a private base temperature.
    if output_rows_differ or base_fits_no_batch:
        raise ValueError("thermal_outputs: out must have B rows and t_base 1 or B entries")
    # every adjacent pair of boundaries describes exactly one observer.
    if out_observer_temperature_k.shape[1] + 1 != observer_lag_boundaries.shape[0]:
        raise ValueError("thermal_outputs: out must have O = len(obs_ptr) - 1 columns")
    # sum each world's lag contributions into its own output row.
    for world_index in range(world_count):
        base_row = helper_shared_or_world_row_index(world_index, base_temperature_count)
        physics_write_observer_temperatures_for_world(
            state_rise_k[world_index],
            observer_lag_boundaries,
            base_temperature_k[base_row],
            out_observer_temperature_k[world_index],
        )


# in the full picture - the compiled engine calls this once per step for each simulated chip when self-heating is off.
# it does two jobs in one loop and gives the same numbers as doing them one after the other.
# job 1 - advance each lag. a lag is one temperature contribution x (K) from one heat source.
# x_next = a*x + s*(c_start*P_start + c_end*P_end), with a (1), c (K/W), P (W), and source multiplier s (1).
# job 2 - read each observer. T_observer (K) = T_base (K) + the sum of the lags that end at that observer.
# observer o owns lags boundaries[o] up to boundaries[o+1]-1.
# update each lag and add it to its observer in one pass.
# the state-only update above uses the same equation.
# axes - S = heat sources, O = temperature observers, M = thermal lags.
@njit(cache=True, _nrt=False)
def physics_advance_thermal_state_and_temperatures_for_world(
    state_rise_k: Float64Array,  # state_rise_k = x (K) - lag-state temperature rises updated in place - type float64 ndarray, shape (M,)
    state_retention: Float64Array,  # state_retention = a (1) - retained thermal state fractions - type float64 ndarray, shape (M,)
    start_power_gain_k_per_w: Float64Array,  # start_power_gain_k_per_w = c0 (K/W) - starting-power gain - type float64 ndarray, shape (M,)
    end_power_gain_k_per_w: Float64Array,  # end_power_gain_k_per_w = c1 (K/W) - ending-power gain - type float64 ndarray, shape (M,)
    lag_source_indices: Int64Array,  # lag_source_indices = s_m (1) - source index driving each lag - type int64 ndarray, shape (M,)
    observer_lag_boundaries: Int64Array,  # observer_lag_boundaries = p_observer (1) - lag-array boundaries of each observer - type int64 ndarray, shape (O+1,)
    start_source_power_w: Float64Array,  # start_source_power_w = P_start (W) - source powers at the step boundary - type float64 ndarray, shape (S,)
    end_source_power_w: Float64Array,  # end_source_power_w = P_end (W) - source powers at the step boundary - type float64 ndarray, shape (S,)
    source_residue_scale: Float64Array,  # source_residue_scale = s_source (1) - per-source residue multipliers - type float64 ndarray, shape (S,)
    base_temperature_k: float,  # base_temperature_k = T_base (K) - base temperature - type float scalar
    out_observer_temperature_k: Float64Array,  # out_observer_temperature_k = T_observer (K) - absolute observer temperatures written in place - type float64 ndarray, shape (O,)
) -> (
    None  # return = None - update state_rise_k and out_observer_temperature_k in kelvin - type None
):
    # apply the lag update, then add each updated rise to its observer's base temperature.
    for observer_index in range(out_observer_temperature_k.shape[0]):
        temperature_k = base_temperature_k
        # advance the lags that contribute to this observer before summing its temperature.
        for lag_index in range(observer_lag_boundaries[observer_index], observer_lag_boundaries[observer_index + 1]):
            source_index = lag_source_indices[lag_index]
            # only this fraction of the lag's previous temperature rise survives the step.
            retained_rise_k = state_retention[lag_index] * state_rise_k[lag_index]
            # weight both source powers by their endpoint gains and scale the path response.
            added_rise_k = source_residue_scale[source_index] * (
                start_power_gain_k_per_w[lag_index] * start_source_power_w[source_index]
                + end_power_gain_k_per_w[lag_index] * end_source_power_w[source_index]
            )
            # the lag endpoint is the retained rise plus the newly driven rise.
            next_rise_k = retained_rise_k + added_rise_k
            state_rise_k[lag_index] = next_rise_k
            # sum the updated lag into the observer's absolute temperature.
            temperature_k += next_rise_k
        out_observer_temperature_k[observer_index] = temperature_k


# advance all worlds and write their end-of-step observer temperatures.
# validate the batch dimensions before selecting shared rows.
# axes - B = simulated worlds, S = heat sources, O = temperature observers, M = thermal lags.
@njit(cache=True)
def physics_advance_thermal_states_and_temperatures(
    state_rise_k: Float64Array,  # state_rise_k = x (K) - lag-state temperature rises updated in place - type float64 ndarray, shape (B, M)
    state_retention: Float64Array,  # state_retention = a (1) - retained thermal state fractions - type float64 ndarray, shape (1 or B, M)
    start_power_gain_k_per_w: Float64Array,  # start_power_gain_k_per_w = c0 (K/W) - starting-power gain - type float64 ndarray, shape (1 or B, M)
    end_power_gain_k_per_w: Float64Array,  # end_power_gain_k_per_w = c1 (K/W) - ending-power gain - type float64 ndarray, shape (1 or B, M)
    lag_source_indices: Int64Array,  # lag_source_indices = s_m (1) - source index driving each lag - type int64 ndarray, shape (M,)
    observer_lag_boundaries: Int64Array,  # observer_lag_boundaries = p_observer (1) - lag-array boundaries of each observer - type int64 ndarray, shape (O+1,)
    start_source_power_w: Float64Array,  # start_source_power_w = P_start (W) - source powers at the step boundary - type float64 ndarray, shape (1 or B, S)
    end_source_power_w: Float64Array,  # end_source_power_w = P_end (W) - source powers at the step boundary - type float64 ndarray, shape (1 or B, S)
    source_residue_scale: Float64Array,  # source_residue_scale = s_source (1) - per-source residue multipliers - type float64 ndarray, shape (1 or B, S)
    base_temperature_k: ArrayLike,  # base_temperature_k = T_base (K) - base temperature of each world - type array-like, scalar or shape (1 or B,)
    out_observer_temperature_k: Float64Array,  # out_observer_temperature_k = T_observer (K) - absolute observer temperatures written in place - type float64 ndarray, shape (B, O)
) -> (
    None  # return = None - update state_rise_k and out_observer_temperature_k in kelvin - type None
):
    validation_thermal_step_array_shapes(
        state_rise_k,
        state_retention,
        start_power_gain_k_per_w,
        end_power_gain_k_per_w,
        lag_source_indices,
        start_source_power_w,
        end_source_power_w,
        source_residue_scale,
    )
    world_count = state_rise_k.shape[0]
    base_temperature_count = base_temperature_k.shape[0]
    output_rows_differ = out_observer_temperature_k.shape[0] != world_count
    base_fits_no_batch = base_temperature_count != 1 and base_temperature_count != world_count
    # each simulated world needs an output row and access to a base temperature.
    if output_rows_differ or base_fits_no_batch:
        raise ValueError("thermal_advance: out must have B rows and t_base 1 or B entries")
    # the last boundary marks the end of the final observer's lag range.
    if out_observer_temperature_k.shape[1] + 1 != observer_lag_boundaries.shape[0]:
        raise ValueError("thermal_advance: out must have O = len(obs_ptr) - 1 columns")
    for world_index in range(world_count):
        # pick this world's row from each input. an input with one row is shared by every world.
        coefficient_row = helper_shared_or_world_row_index(world_index, state_retention.shape[0])
        start_power_row = helper_shared_or_world_row_index(world_index, start_source_power_w.shape[0])
        end_power_row = helper_shared_or_world_row_index(world_index, end_source_power_w.shape[0])
        source_scale_row = helper_shared_or_world_row_index(world_index, source_residue_scale.shape[0])
        base_row = helper_shared_or_world_row_index(world_index, base_temperature_count)
        physics_advance_thermal_state_and_temperatures_for_world(
            state_rise_k[world_index],
            state_retention[coefficient_row],
            start_power_gain_k_per_w[coefficient_row],
            end_power_gain_k_per_w[coefficient_row],
            lag_source_indices,
            observer_lag_boundaries,
            start_source_power_w[start_power_row],
            end_source_power_w[end_power_row],
            source_residue_scale[source_scale_row],
            base_temperature_k[base_row],
            out_observer_temperature_k[world_index],
        )


# in the full picture - one source's power for this step is not known yet, because it depends on the temperature it produces.
# example - heater power is V^2/R, and the heater resistance R depends on the heater temperature at the end of the step.
# this function prepares that solve for one observer. it splits the observer's end-of-step rise into two parts.
# T_end - T_base = T_known + g_self*P_self.
# T_known (K) is everything that does not depend on the unknown power.
# it is the old warmth that survives the step, plus the new warmth from every other source.
# g_self (K/W) is how much one watt of the unknown source, held for the whole step, warms this observer by the end of the step.
# P_self (W) is the unknown power. the caller solves its own equation for it and then runs the normal update.
# a lag is one temperature contribution x (K). a (1), c_start (K/W), and c_end (K/W) are its prepared one-step weights.
# observer o owns lags boundaries[o] up to boundaries[o+1]-1.
# T_end-T_base=T_known+g_self*P_self, with P_self constant over the step.
# include stored heat and every other source in T_known.
# use the same other-source powers in the subsequent state update.
# the heater resistance solve uses this split for its temperature feedback.
# doing calculation for known temp and gain
# axes - S = heat sources, O = temperature observers, M = thermal lags.
@njit(cache=True)
def physics_separate_known_heat_and_source_gain_for_observer(
    state_rise_k: Float64Array,  # state_rise_k = x (K) - lag-state temperature rises updated in place - type float64 ndarray, shape (M,)
    state_retention: Float64Array,  # state_retention = a (1) - retained thermal state fractions - type float64 ndarray, shape (M,)
    start_power_gain_k_per_w: Float64Array,  # start_power_gain_k_per_w = c0 (K/W) - starting-power gain - type float64 ndarray, shape (M,)
    end_power_gain_k_per_w: Float64Array,  # end_power_gain_k_per_w = c1 (K/W) - ending-power gain - type float64 ndarray, shape (M,)
    lag_source_indices: Int64Array,  # lag_source_indices = s_m (1) - source index driving each lag - type int64 ndarray, shape (M,)
    observer_lag_boundaries: Int64Array,  # observer_lag_boundaries = p_observer (1) - lag-array boundaries of each observer - type int64 ndarray, shape (O+1,)
    observer_index: int,  # observer_index = o (1) - observer index - type int scalar
    unknown_source_index: int,  # unknown_source_index = s_self (1) - unknown heat-source index - type int scalar
    start_source_power_w: Float64Array,  # start_source_power_w = P_start (W) - source powers at the step boundary - type float64 ndarray, shape (S,)
    end_source_power_w: Float64Array,  # end_source_power_w = P_end (W) - source powers at the step boundary - type float64 ndarray, shape (S,)
    source_residue_scale: Float64Array,  # source_residue_scale = s_source (1) - per-source residue multipliers - type float64 ndarray, shape (S,)
) -> tuple[
    float,  # return[0] = T_known (K) - temperature rise from stored heat and known sources - type float scalar
    float,  # return[1] = g_self (K/W) - gain from the unknown source held over the step - type float scalar
]:
    known_rise_k = 0.0
    self_gain_k_per_w = 0.0
    # split each lag contribution into known heat and the part proportional to the unknown source power.
    for lag_index in range(observer_lag_boundaries[observer_index], observer_lag_boundaries[observer_index + 1]):
        source_index = lag_source_indices[lag_index]
        # old warmth that survives the step is known whatever this step's power turns out to be.
        retained_rise_k = state_retention[lag_index] * state_rise_k[lag_index]
        # retain the old rise from this path even when its new power is unknown.
        known_rise_k += retained_rise_k

        start_gain = start_power_gain_k_per_w[lag_index]
        end_gain = end_power_gain_k_per_w[lag_index]
        source_scale = source_residue_scale[source_index]
        if source_index == unknown_source_index:
            # held power uses the same unknown at both ends of the step.
            self_gain_k_per_w += source_scale * (start_gain + end_gain)
        else:
            # every other source has a known power, so its new warmth (K) is known too.
            added_rise_k = source_scale * (
                start_gain * start_source_power_w[source_index] + end_gain * end_source_power_w[source_index]
            )
            # add the known source's driven temperature rise to the observer sum.
            known_rise_k += added_rise_k
    return (
        known_rise_k,
        self_gain_k_per_w,
    )
