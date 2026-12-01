# Calculate response curves, steady gains and thermal reciprocity for independent checks.
from __future__ import annotations

from numpy.typing import ArrayLike
from typing import Callable
from typing import Sequence
import numpy as np
from functools import partial
from mrm.plant.heat.constants import (
    Complex128Array, Float64Array, Int64Array, LAG_OPT_CROSS_RING, LAG_OPT_SELF, NumericArray, RealValue,
)
from mrm.plant.heat.ramps import physics_integrated_unit_step
from mrm.plant.heat.steps import (
    physics_advance_thermal_states, physics_write_observer_temperatures,
)
from mrm.plant.heat.system import (
    ThermalSystem,
)


# section 8 - known power histories

# simulate observer temperatures for supplied source-power samples.
# zoh holds the starting power constant within each interval.
# foh interpolates linearly between the two endpoint powers.
# the lag update is exact for that power hold.
# nonlinear optical feedback is solved separately by the self-heating module.
# simulation
# (todo) foh and zoh are ambigious names
# (todo) why not one fixed option instead of foh and zoh?
# integrate the thermal lag equations over the supplied power history and sample the temperature at each observer.
# axes - B = simulated worlds, S = heat sources, O = temperature observers, M = thermal lags, T = time samples.
def physics_simulate_temperature_history(
    system: ThermalSystem,  # system = system (mixed units) - assembled thermal states, source maps, and observer maps - type ThermalSystem record
    u_samples_w: ArrayLike,  # u_samples_w = P_samples (W) - source powers at sample boundaries - type array-like, shape (T, S) or (T, B, S)
    h_s: float,  # h_s = h (s) - thermal step duration - type float scalar
    *,
    hold: str = "zoh",  # hold = hold (1) - constant zoh or linear foh power interpolation - type str
    x0: ArrayLike | None = None,  # x0 = x_0 (K) - initial thermal lag-state temperature rises - type array-like, shape (B, M), or None
    t_base_k: ArrayLike = 0.0,  # t_base_k = T_base (K) - base temperature of each world - type array-like, scalar or shape (1 or B,)
    src_scale: ArrayLike | None = None,  # src_scale = s_source (1) - simulation multiplier for each source's thermal gain - normally 1, varied for robustness studies - type array-like, shape (S,) or (1 or B, S), or None
) -> (
    Float64Array  # return = T_observer (K) - observer temperatures at every sample boundary - type float64 ndarray, shape (T, B, O)
):
    # source_power_w[k] holds every source's power at sample boundary k - shape (T, B or 1, S).
    source_power_w = np.asarray(u_samples_w, dtype=np.float64)
    # a two-dimensional history supplies a single shared series of source powers.
    if source_power_w.ndim == 2:
        source_power_w = source_power_w[:, None, :]
    # the input power is either constant or linear between samples.
    if hold not in ("zoh", "foh"):
        raise ValueError("hold must be 'zoh' or 'foh'")
    # each sample needs one input column per thermal source.
    if source_power_w.ndim != 3 or source_power_w.shape[2] != system.helper_source_count:
        raise ValueError(f"u_samples_w must be (n+1, B|1, S={system.helper_source_count}), got {source_power_w.shape}")
    sample_count = source_power_w.shape[0]
    # use the larger world count when thermal parameters or source histories share a row.
    world_count = max(system.helper_world_count, source_power_w.shape[1])
    # each world needs its own input history or access to one shared history.
    if system.helper_world_count not in (1, world_count) or source_power_w.shape[1] not in (1, world_count):
        raise ValueError(f"batch mismatch: system has {system.helper_world_count} worlds, u has {source_power_w.shape[1]}")

    # the step duration is fixed, so the weights a, c_start, and c_end are computed once.
    state_retention, start_power_gain_k_per_w, end_power_gain_k_per_w = system.physics_linear_hold_coefficients(h_s)
    # absent an initial state, start each lag at zero temperature rise.
    if x0 is None:
        state_rise_k = np.zeros((world_count, system.helper_lag_count))
    else:
        # copy a supplied initial rise so time integration leaves the caller's initial state intact.
        state_rise_k = np.array(x0, dtype=np.float64, copy=True)
    base_temperature_k = np.atleast_1d(np.asarray(t_base_k, np.float64))
    # a robustness study can set a source's scale to 1.1 for 10% more temperature rise per watt from that source.
    if src_scale is None:
        source_scales = np.ones((1, system.helper_source_count))
    else:
        # normalize the supplied source gains to a world-by-source table.
        source_scales = np.atleast_2d(np.asarray(src_scale, np.float64))

    observer_temperature_k = np.zeros((sample_count, world_count, system.helper_observer_count))
    physics_write_observer_temperatures(state_rise_k, system.obs_ptr, base_temperature_k, observer_temperature_k[0])
    # integrate each interval using the powers at its sample boundaries.
    for sample_index in range(sample_count - 1):
        start_power_w = source_power_w[sample_index]
        # zoh holds the starting power to the end of the step. foh ramps to the next sample.
        end_power_w = start_power_w if hold == "zoh" else source_power_w[sample_index + 1]
        physics_advance_thermal_states(
            state_rise_k,
            state_retention,
            start_power_gain_k_per_w,
            end_power_gain_k_per_w,
            system.lag_src,
            np.ascontiguousarray(start_power_w),
            np.ascontiguousarray(end_power_w),
            source_scales,
        )
        physics_write_observer_temperatures(
            state_rise_k, system.obs_ptr, base_temperature_k, observer_temperature_k[sample_index + 1]
        )
    return observer_temperature_k


# section 9 - response queries and checks
# each query reads r and tau straight from the assembled lags. none advances a state.
# helper_select_thermal_response_lags and physics_sum_selected_thermal_responses pick the lags and sum them per path.
# the queries after them supply the formula for one lag.

# return selected observer/source indices, their lag indices, and local pair indices.
# axes - O_selected = selected observers, S_selected = selected sources, M_selected = selected lags.
def helper_select_thermal_response_lags(
    system: ThermalSystem,  # system = system (mixed units) - assembled thermal states, source maps, and observer maps - type ThermalSystem record
    obs: ArrayLike | None,  # obs = observer_indices (1) - selected observers, or all observers when None - type integer scalar, index vector of shape (selection_count,), or None
    src: ArrayLike | None,  # src = source_indices (1) - selected sources, or all sources when None - type integer scalar, index vector of shape (selection_count,), or None
) -> tuple[
    Int64Array,  # return[0] = o_selected (1) - selected observer indices - type int64 ndarray, shape (O_selected,)
    Int64Array,  # return[1] = s_selected (1) - selected source indices - type int64 ndarray, shape (S_selected,)
    Int64Array,  # return[2] = m_selected (1) - selected lag indices - type int64 ndarray, shape (M_selected,)
    Int64Array,  # return[3] = o_local (1) - local observer index of each selected lag - type int64 ndarray, shape (M_selected,)
    Int64Array,  # return[4] = s_local (1) - local source index of each selected lag - type int64 ndarray, shape (M_selected,)
]:
    # use every temperature readout by default and preserve a requested selection's order.
    selected_observers = np.arange(system.helper_observer_count) if obs is None else np.atleast_1d(np.asarray(obs, np.int64))
    # select heat inputs independently so a query can request a subset of source-observer pairs.
    selected_sources = np.arange(system.helper_source_count) if src is None else np.atleast_1d(np.asarray(src, np.int64))
    observer_map = np.full(system.helper_observer_count, -1, np.int64)
    observer_map[selected_observers] = np.arange(selected_observers.size)
    source_map = np.full(system.helper_source_count, -1, np.int64)
    source_map[selected_sources] = np.arange(selected_sources.size)
    # map physical source and observer indices into the requested output axes.
    local_observer, local_source = observer_map[system.lag_obs], source_map[system.lag_src]
    selected_lags = np.flatnonzero((local_observer >= 0) & (local_source >= 0))
    return (
        selected_observers,
        selected_sources,
        selected_lags,
        local_observer[selected_lags],
        local_source[selected_lags],
    )


# sum per-lag kernel contributions into (B, selected observers, selected sources, samples).
# axes - B = simulated worlds, O_selected = selected observers, S_selected = selected sources, M_selected = selected lags.
def physics_sum_selected_thermal_responses(
    system: ThermalSystem,  # system = system (mixed units) - assembled thermal states, source maps, and observer maps - type ThermalSystem record
    obs: ArrayLike | None,  # obs = observer_indices (1) - selected observers, or all observers when None - type integer scalar, index vector of shape (selection_count,), or None
    src: ArrayLike | None,  # src = source_indices (1) - selected sources, or all sources when None - type integer scalar, index vector of shape (selection_count,), or None
    kernel: Callable[[Float64Array, Float64Array], NumericArray],  # kernel = kernel (response units) - per-lag response function of time constants and thermal residues - type callable returning a numeric ndarray, maps shape (B, M_selected) to (B, M_selected, samples)
) -> (
    NumericArray  # return = response (kernel response units) - selected per-lag contributions summed by source and observer - type numeric ndarray, shape (B, O_selected, S_selected, samples)
):
    selected_observers, selected_sources, selected_lags, local_observer, local_source = helper_select_thermal_response_lags(system, obs, src)
    # evaluate only the lags whose heat source and temperature observer are both selected.
    contributions = kernel(system.taus_s[:, selected_lags], system.res_k_per_w[:, selected_lags])
    out = np.zeros((system.helper_world_count, selected_observers.size, selected_sources.size, contributions.shape[-1]),
        dtype=contributions.dtype)
    # add every lag to its observer and source cell, even when several lags share that cell.
    np.add.at(out, (slice(None), local_observer, local_source, slice(None)), contributions)
    return out


# calculate the amplitude and phase of each lag's temperature response to sinusoidal power.
# axes - B = simulated worlds, M = selected lags, F = frequencies.
def _physics_lag_frequency_gain(
    angular_frequency_rad_per_s: Float64Array,  # angular_frequency_rad_per_s = omega (rad/s) - source modulation frequencies - type float64 ndarray, shape (F,)
    time_constants_s: Float64Array,  # time_constants_s = tau (s) - time for each lag to develop - type float64 ndarray, shape (B, M)
    gains_k_per_w: Float64Array,  # gains_k_per_w = r (K/W) - settled temperature rise per watt for each lag - type float64 ndarray, shape (B, M)
) -> (
    Complex128Array  # return = Z (K/W) - complex temperature rise per watt at each frequency - type complex128 ndarray, shape (B, M, F)
):
    # for tau*dx/dt + x = r*P, a sinusoidal drive gives x/P = r/(1 + j*omega*tau).
    return gains_k_per_w[..., None] / (1.0 + 1j * angular_frequency_rad_per_s[None, None, :] * time_constants_s[..., None])


# calculate how each thermal lag responds when the source power increases at a constant rate.
# axes - B = simulated worlds, M = selected lags, T = time samples.
def _physics_lag_ramp_gain(
    times_s: Float64Array,  # times_s = t (s) - elapsed time since the ramp began - type float64 ndarray, shape (T,)
    time_constants_s: Float64Array,  # time_constants_s = tau (s) - time for each lag to develop - type float64 ndarray, shape (B, M)
    gains_k_per_w: Float64Array,  # gains_k_per_w = r (K/W) - settled temperature rise per watt for each lag - type float64 ndarray, shape (B, M)
) -> (
    Float64Array  # return = Z_ramp (K*s/W) - rise per unit power ramp rate - type float64 ndarray, shape (B, M, T)
):
    # integrating the step response r*(1-exp(-t/tau)) gives the rise per watt per second of ramp rate.
    time = times_s[None, None, :]
    tau = time_constants_s[..., None]
    # integrate the lag step response from zero to t to obtain the response per unit power ramp rate.
    return gains_k_per_w[..., None] * physics_integrated_unit_step(time, tau)


# report each lag's steady temperature rise per watt after a constant power step settles.
# axes - B = simulated worlds, M = selected lags.
def _physics_lag_settled_gain(
    time_constants_s: Float64Array,  # time_constants_s = tau (s) - time for each lag to develop - type float64 ndarray, shape (B, M)
    gains_k_per_w: Float64Array,  # gains_k_per_w = r (K/W) - settled temperature rise per watt for each lag - type float64 ndarray, shape (B, M)
) -> (
    Float64Array  # return = Z_dc (K/W) - settled rise per watt with one response sample - type float64 ndarray, shape (B, M, 1)
):
    # at steady state dx/dt is zero, so tau drops out of tau*dx/dt + x = r*P and x/P equals r.
    return gains_k_per_w[..., None]


# complex transfer impedances Z(j 2 pi f) = sum_k r_k/(1 + j 2 pi f tau_k), shape (B, O', S', F), K/W.
# obs, src - index arrays selecting observers/sources (default - all).
# f_hz in Hz (cycles per second).
# transfer function from p phasor to x phasor (x phasor / p phasor)
# axes - B = simulated worlds, F = frequencies, O_selected = selected observers, S_selected = selected sources.
def physics_thermal_frequency_response(
    system: ThermalSystem,  # system = system (mixed units) - assembled thermal states, source maps, and observer maps - type ThermalSystem record
    f_hz: ArrayLike,  # f_hz = f (Hz) - frequencies at which to evaluate thermal response - type array-like, scalar or shape (F,)
    obs: ArrayLike | None = None,  # obs = observer_indices (1) - selected observers, or all observers when None - type integer scalar, index vector of shape (selection_count,), or None
    src: ArrayLike | None = None,  # src = source_indices (1) - selected sources, or all sources when None - type integer scalar, index vector of shape (selection_count,), or None
) -> (
    Complex128Array  # return = Z (K/W) - complex source-to-observer thermal impedances - type complex128 ndarray, shape (B, O_selected, S_selected, F)
):
    # convert cycles per second to angular frequency for the pole response 1/(1+j*omega*tau).
    # w is omega, the source angular frequency in radians per second.
    w = 2.0 * np.pi * np.atleast_1d(np.asarray(f_hz, np.float64))
    # for a sinusoid, replace d/dt by j*omega in the lag ODE to get x/P = r/(1+j*omega*tau).
    # when omega*tau = 1, a positive-gain lag has gain r/sqrt(2) and a 45 degree phase lag.
    return physics_sum_selected_thermal_responses(system, obs, src, partial(_physics_lag_frequency_gain, w))


# calculate the temperature rise per watt after a constant power step for each lag and time.
# axes - B = simulated worlds, T = time samples, M_selected = selected lags.
def _physics_lag_step_gain(
    times_s: Float64Array,  # times_s = t (s) - evaluation times - shape (T,) - type float64 ndarray
    time_constants_s: Float64Array,  # time_constants_s = tau (s) - one time constant per world and selected lag - type float64 ndarray, shape (B, M_selected)
    gains_k_per_w: Float64Array,  # gains_k_per_w = r (K/W) - settled gain per world and selected lag - type float64 ndarray, shape (B, M_selected)
) -> (
    Float64Array  # return = Z_step (K/W) - gain per world, selected lag, and evaluation time - type float64 ndarray, shape (B, M_selected, T)
):
    # append a time axis and evaluate 1-exp(-t/tau) accurately near t = 0.
    fraction_developed = -np.expm1(-times_s[None, None, :] / time_constants_s[..., None])
    # multiply each settled gain by its developed fraction for the temperature rise per watt.
    return gains_k_per_w[..., None] * fraction_developed


# how much does the observer warm after a step in source power?
# each lag contributes r_k*(1-exp(-t/tau_k)) in K/W, where r_k sets the final gain and tau_k sets the rise time.
# sum the lag gains at each time and multiply by the source power step (W) to get the temperature rise (K).
# axes - B = simulated worlds, T = time samples, O_selected = selected observers, S_selected = selected sources.
def physics_thermal_step_response(
    system: ThermalSystem,  # system = system (mixed units) - assembled thermal states, source maps, and observer maps - type ThermalSystem record
    t_s: ArrayLike,  # t_s = t (s) - times at which to evaluate thermal response - type array-like, scalar or shape (T,)
    obs: ArrayLike | None = None,  # obs = observer_indices (1) - selected observers, or all observers when None - type integer scalar, index vector of shape (selection_count,), or None
    src: ArrayLike | None = None,  # src = source_indices (1) - selected sources, or all sources when None - type integer scalar, index vector of shape (selection_count,), or None
) -> (
    Float64Array  # return = Z_step (K/W) - temperature rise per unit source-power step - type float64 ndarray, shape (B, O_selected, S_selected, T)
):
    times_s = np.atleast_1d(np.asarray(t_s, np.float64))


    return physics_sum_selected_thermal_responses(system, obs, src, partial(_physics_lag_step_gain, times_s))


# return the response kernel to a power ramp, with shape (B, O', S', T) in K*s/W.
# sum r_k*[t-tau_k*(1-exp(-t/tau_k))].
# multiply by ramp slope in W/s to obtain K.
# t_s uses s.
# evalulates the integral, from dp = ads change
# axes - B = simulated worlds, T = time samples, O_selected = selected observers, S_selected = selected sources.
def physics_thermal_ramp_response(
    system: ThermalSystem,  # system = system (mixed units) - assembled thermal states, source maps, and observer maps - type ThermalSystem record
    t_s: ArrayLike,  # t_s = t (s) - times at which to evaluate thermal response - type array-like, scalar or shape (T,)
    obs: ArrayLike | None = None,  # obs = observer_indices (1) - selected observers, or all observers when None - type integer scalar, index vector of shape (selection_count,), or None
    src: ArrayLike | None = None,  # src = source_indices (1) - selected sources, or all sources when None - type integer scalar, index vector of shape (selection_count,), or None
) -> (
    Float64Array  # return = Z_ramp (K*s/W) - temperature response per unit source-power ramp rate - type float64 ndarray, shape (B, O_selected, S_selected, T)
):
    # t is the elapsed time in seconds since the source ramp began.
    t = np.atleast_1d(np.asarray(t_s, np.float64))
    # a power ramp is a stream of small power steps, so integrate the step gain from 0 to t.
    # integrating r*(1-exp(-t/tau)) gives r*[t-tau*(1-exp(-t/tau))].
    return physics_sum_selected_thermal_responses(system, obs, src, partial(_physics_lag_ramp_gain, t))


# static transfer resistances Z(0) = sum_k r_k, shape (B, O', S') in K/W.
# final temperature gain
# axes - B = simulated worlds, O_selected = selected observers, S_selected = selected sources.
def physics_thermal_dc_gain(
    system: ThermalSystem,  # system = system (mixed units) - assembled thermal states, source maps, and observer maps - type ThermalSystem record
    obs: ArrayLike | None = None,  # obs = observer_indices (1) - selected observers, or all observers when None - type integer scalar, index vector of shape (selection_count,), or None
    src: ArrayLike | None = None,  # src = source_indices (1) - selected sources, or all sources when None - type integer scalar, index vector of shape (selection_count,), or None
) -> (
    Float64Array  # return = Z_DC (K/W) - steady thermal resistance of each source-to-observer path - type float64 ndarray, shape (B, O_selected, S_selected)
):
    # as t tends to infinity, each lag's step fraction tends to 1 and only r remains.
    return physics_sum_selected_thermal_responses(system, obs, src, _physics_lag_settled_gain)[..., 0]


# construct continuous state-space matrices for selected thermal sources and observers.
# each selected lag obeys tau_m*dx_m/dt=-x_m+r_m*P_source.
# A=diag(-1/tau), B[m,s]=r_m/tau_m, C[o,m]=1, and D=0.
# the outputs are temperature rises above the base temperature.
# x matrix control system of slow and fast
# axes - O_selected = selected observers, S_selected = selected sources, M_selected = selected lags.
def physics_thermal_state_space(
    system: ThermalSystem,  # system = system (mixed units) - assembled thermal states, source maps, and observer maps - type ThermalSystem record
    b: int = 0,  # b = b (1) - world index - type int scalar
    obs: ArrayLike | None = None,  # obs = observer_indices (1) - selected observers, or all observers when None - type integer scalar, index vector of shape (selection_count,), or None
    src: ArrayLike | None = None,  # src = source_indices (1) - selected sources, or all sources when None - type integer scalar, index vector of shape (selection_count,), or None
) -> tuple[
    Float64Array,  # return[0] = A (1/s) - continuous thermal state matrix - type float64 ndarray, shape (M_selected, M_selected)
    Float64Array,  # return[1] = B (K/(W*s)) - source-to-state drive matrix - type float64 ndarray, shape (M_selected, S_selected)
    Float64Array,  # return[2] = C (1) - state-to-observer summation matrix - type float64 ndarray, shape (O_selected, M_selected)
    Float64Array,  # return[3] = D (K/W) - zero direct feedthrough matrix - type float64 ndarray, shape (O_selected, S_selected)
]:
    selected_observers, selected_sources, selected_lags, lag_observer_rows, lag_source_columns = (
        helper_select_thermal_response_lags(system, obs, src)
    )
    lag_count = selected_lags.size
    lag_rows = np.arange(lag_count)
    tau = system.taus_s[b, selected_lags]
    # r is the vector of selected thermal residues in kelvin per watt.
    r = system.res_k_per_w[b, selected_lags]
    # divide the lag ODE by tau to get the decay -1/tau and source drive r/tau.
    state_matrix = np.diag(-1.0 / tau)
    # each lag has one source, so each row of B has one nonzero entry.
    input_matrix = np.zeros((lag_count, selected_sources.size))
    # in the state equation dx/dt = -x/tau + (r/tau)*P, r/tau maps source watts to kelvin per second.
    input_matrix[lag_rows, lag_source_columns] = r / tau
    # C[o,m] = 1 routes lag m to observer o. D = 0 because power must act through the lag states.
    output_matrix = np.zeros((selected_observers.size, lag_count))
    output_matrix[lag_observer_rows, lag_rows] = 1.0
    feedthrough_matrix = np.zeros((selected_observers.size, selected_sources.size))
    return (
        state_matrix,
        input_matrix,
        output_matrix,
        feedthrough_matrix,
    )


# measure the largest relative difference between reciprocal heat paths.
# compare heater-to-heater, optical-to-ring, and heater-to-ring reciprocal pairs.
# ignore source or observer kinds that are absent from the assembled system.
# axes - F = frequencies.
def physics_reciprocity_error(
    system: ThermalSystem,  # system = system (mixed units) - assembled thermal states, source maps, and observer maps - type ThermalSystem record
    f_hz: ArrayLike = (0.0, 1e3, 1e4, 1e5, 1e6),  # f_hz = f (Hz) - frequencies at which to evaluate thermal response - type array-like, scalar or shape (F,)
    b: int | None = None,  # b = b (1) - optional world index, or all worlds - type int or None
) -> (
    float  # return = error (1) - largest relative thermal reciprocity error - type float scalar
):
    impedance_k_per_w = physics_thermal_frequency_response(system, f_hz)
    # restrict the comparison to one chip when a world index is supplied.
    if b is not None:
        # retain the batch axis when selecting a single chip's response.
        impedance_k_per_w = impedance_k_per_w[b:b + 1]
    ring_count = system.n_rings
    largest_mismatch = 0.0
    largest_magnitude = 0.0
    # each row pairs a path with its reciprocal - swap where heat enters and where temperature is read.
    # forward source     | forward observer  | reverse source     | reverse observer
    reciprocal_pairs = (
        (system.heater_src, system.heater_obs, system.heater_src, system.heater_obs),
        (system.wg_src,     system.ring_obs,   system.wg_src,     system.ring_obs),
        (system.heater_src, system.ring_obs,   system.wg_src,     system.heater_obs),
    )
    for forward_src, forward_obs, reverse_src, reverse_obs in reciprocal_pairs:
        # the forward path runs from ring j to ring i. the reverse path runs from ring i to ring j.
        for i in range(ring_count):
            for j in range(ring_count):
                # index -1 marks a source or observer that is absent from the system.
                if min(forward_src[j], forward_obs[i], reverse_src[i], reverse_obs[j]) < 0:
                    continue
                forward_impedance = impedance_k_per_w[:, forward_obs[i], forward_src[j]]
                reverse_impedance = impedance_k_per_w[:, reverse_obs[j], reverse_src[i]]
                # track the largest path mismatch for normalization against the peak response.
                largest_mismatch = max(
                    largest_mismatch, float(np.max(np.abs(forward_impedance - reverse_impedance)))
                )
                # normalize reciprocity errors against the largest absolute impedance in either direction.
                largest_magnitude = max(
                    largest_magnitude,
                    float(np.max(np.abs(forward_impedance))),
                    float(np.max(np.abs(reverse_impedance))),
                )
    # divide the largest absolute mismatch by the largest magnitude among the compared responses.
    return largest_mismatch / largest_magnitude if largest_magnitude > 0 else 0.0


# DC optical self-heating resistance Z_opt->ring,i(0) of each ring, (B, N) K/W (sum of LAG_OPT_SELF residues).
# axes - B = simulated worlds, N = physical rings.
def physics_self_heating_dc_gain_k_per_w(
    system: ThermalSystem,  # system = system (mixed units) - assembled thermal states, source maps, and observer maps - type ThermalSystem record
) -> (
    Float64Array  # return = Z_optical_self (K/W) - optical self-heating resistance of each ring - type float64 ndarray, shape (B, N)
):
    out = np.zeros((system.helper_world_count, system.n_rings))
    # m is the set of lag indices driven by the ring's own absorbed light.
    m = np.flatnonzero(system.lag_kind == LAG_OPT_SELF)
    # sum the same-ring absorption gains by ring to get eventual warming per absorbed watt.
    np.add.at(out, (slice(None), system.src_ring[system.lag_src[m]]), system.res_k_per_w[:, m])
    return out


# bound the optical feedback gain introduced by using previous-step cross-ring absorbed power.
# g_i sums |c_start+c_end|*max|dP_abs,j/dT_j| over cross-ring lags into ring i.
# a small gain limits the effect of that one-step delay.
# bounds for calculating multiple effects together
# axes - B = simulated worlds, N = physical rings.
def physics_cross_optical_lag_gain(
    system: ThermalSystem,  # system = system (mixed units) - assembled thermal states, source maps, and observer maps - type ThermalSystem record
    h_s: float,  # h_s = h (s) - thermal step duration - type float scalar
    dpabs_dt_max_w_per_k: ArrayLike,  # dpabs_dt_max_w_per_k = B_dP_dT (W/K) - bounds on absorbed-power temperature derivatives - type array-like, shape (N,) or (B, N)
) -> (
    Float64Array  # return = g_cross (1) - lagged cross-ring optical feedback gain - type float64 ndarray, shape (B, N)
):
    power_slope_bounds = np.atleast_2d(np.asarray(dpabs_dt_max_w_per_k, np.float64))
    # a is the per-lag temperature retention, while c0 and c1 weight the two source powers.
    a, c0, c1 = system.physics_linear_hold_coefficients(h_s)
    cross_lags = np.flatnonzero(system.lag_kind == LAG_OPT_CROSS_RING)
    # allocate a gain bound per ring for every world represented in either input.
    out = np.zeros((max(system.helper_world_count, power_slope_bounds.shape[0]), system.n_rings))
    # without cross-ring optical lags the feedback gain is zero.
    if cross_lags.size == 0:
        return out
    source_rings = system.src_ring[system.lag_src[cross_lags]]
    # identify the receiving ring for each cross-ring feedback path.
    observer_rings = system.obs_ring[system.lag_obs[cross_lags]]
    # K/W from one thermal step times W/K from the source ring gives K/K at the observer ring.
    # take absolute contributions before summing so opposite signs cannot hide a large gain.
    gain_contributions = np.abs(c0[:, cross_lags] + c1[:, cross_lags]) * np.broadcast_to(power_slope_bounds,
        (out.shape[0], power_slope_bounds.shape[1]))[:, source_rings]
    np.add.at(out, (slice(None), observer_rings), gain_contributions)
    return out


# raise ValueError if the lagged cross-ring optical gain reaches `limit` (default 0.05).
# returns its max.
# axes - N = physical rings.
def validation_assert_cross_lag_gain(
    system: ThermalSystem,  # system = system (mixed units) - assembled thermal states, source maps, and observer maps - type ThermalSystem record
    h_s: float,  # h_s = h (s) - thermal step duration - type float scalar
    dpabs_dt_max_w_per_k: ArrayLike,  # dpabs_dt_max_w_per_k = B_dP_dT (W/K) - bounds on absorbed-power temperature derivatives - type array-like, shape (N,) or (B, N)
    limit: float = 0.05,  # limit = g_max (1) - maximum accepted lagged cross-ring optical gain - type float scalar
) -> (
    float  # return = g_cross_max (1) - largest cross-ring optical feedback gain below the limit - type float scalar
):
    g = physics_cross_optical_lag_gain(system, h_s, dpabs_dt_max_w_per_k)
    # an empty gain table contributes zero to the maximum feedback gain.
    gmax = float(np.max(g)) if g.size else 0.0
    # the largest loop gain determines whether the specified limit is exceeded.
    if gmax >= limit:
        b, i = np.unravel_index(int(np.argmax(g)), g.shape)
        # report the world and ring responsible for the excessive feedback.
        raise ValueError(f"lagged cross-ring optical heating gain {gmax:.3g} >= {limit} at world {b}, ring {i} for a "
                         f"{h_s:g} s substep; reduce the substep or solve the bank jointly")
    return gmax


# calculate the thermal-resistance multiplier from temperature-dependent conductivity.
# sum each material's reference-to-current conductivity ratio using its DC resistance share.
# the three shares describe silicon film, oxide, and silicon substrate.
# apply the result as a source-residue multiplier at a slowly varying temperature.
def physics_conductivity_residue_scale(
    t_k: ArrayLike,  # t_k = T (K) - temperatures for conductivity scaling - type array-like, broadcast input shape
    *,
    film_nm: float = 160.0,  # film_nm = d_film (nm) - silicon-film thickness - type float scalar
    weights: Sequence[float] = (0.15, 0.80, 0.05),  # weights = w (1) - film, oxide, and substrate resistance shares - type sequence of three floats
    t_ref_k: float = 300.0,  # t_ref_k = T_ref (K) - reference temperature for conductivity scaling - type float scalar
) -> (
    RealValue  # return = R(T)/R(T_ref) (1) - conductivity-based thermal-residue multiplier - type real scalar or float64 ndarray, shape input temperature shape
):
    from mrm import materials   # Python-level only (never inside a kernel)
    # t is the material temperature in kelvin at which to evaluate conductivity.
    t = np.asarray(t_k, dtype=np.float64)
    # w is the vector of material weights used in the residue scaling law.
    w = np.asarray(weights, dtype=np.float64)
    # the three material weights partition the effective thermal resistance.
    if w.shape != (3,) or np.any(w < 0) or abs(w.sum() - 1.0) > 1e-9:
        raise ValueError("weights must be three non-negative shares (film, oxide, substrate) summing to 1")
    # compare each material's conductivity at the operating temperature with its reference value.
    film_conductivity_ratio = np.asarray(materials.physics_silicon_film_conductivity(t,
        film_nm)) / float(materials.physics_silicon_film_conductivity(t_ref_k, film_nm))
    # divide oxide conductivity at the trial temperature by its reference-temperature value.
    oxide_conductivity_ratio = np.asarray(materials.physics_oxide_conductivity(t)) / float(materials.physics_oxide_conductivity(t_ref_k))
    # scale the substrate contribution using its temperature-dependent conductivity.
    substrate_conductivity_ratio = (np.asarray(materials.physics_bulk_silicon_conductivity(t))
                                    / float(materials.physics_bulk_silicon_conductivity(t_ref_k)))
    # a material's resistance is proportional to 1/k. sum w_i*k_i(T_ref)/k_i(T) over the three materials.
    return w[0] / film_conductivity_ratio + w[1] / oxide_conductivity_ratio + w[2] / substrate_conductivity_ratio
