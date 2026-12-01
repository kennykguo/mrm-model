# Map heater power at the knots to the temperature seen at each sample time.
from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np

from ..component_inputs import validation_scenario_index
from .response import FosterResponse, helper_thermal_response


# Check the time span and integer grid counts used by both the operator and the heater fit.
def validation_fit_grid(
    duration_s: float,  # duration_s = duration (s) - physical interval covered by the heater fit - type float scalar
    n_knots: int,  # n_knots = knots (1) - number of unknown heater power levels along the interval - type int scalar
    oversample: int,  # oversample = density (1) - number of thermal observations per heater power knot - type int scalar
) -> tuple[
    int,  # return[0] = knots (1) - exact positive count of power unknowns - type int scalar
    int,  # return[1] = density (1) - exact positive count of fit samples per knot - type int scalar
]:
    count = validation_scenario_index(n_knots, "power knot count")
    per_knot = validation_scenario_index(oversample, "fit samples per power knot")
    # Positive time and grid counts locate samples at distinct physical times with a defined knot spacing.
    if count < 1 or per_knot < 1 or not math.isfinite(duration_s) or duration_s <= 0:
        # An empty grid or nonpositive duration cannot map power to temperature over a physical interval.
        raise ValueError("thermal response needs positive grid counts and a positive finite duration")
    return (
        count,
        per_knot,
    )


# A causal ramp contributes zero before the power starts, and uses its integrated table at positive indices.
def helper_causal_ramp_sample(
    ramp_tab: np.ndarray,  # ramp_tab = R (K s/W) - integrated step samples of shape (samples,) where samples counts grid times beginning at zero - type np.ndarray
    idx: np.ndarray,  # idx = index (1) - integer grid indices of any shape, including negative times before onset - type np.ndarray
) -> (
    np.ndarray  # return = values (K s/W) - integrated response samples with the same shape as the requested indices - type np.ndarray
):
    # Before the heater acts, R(t) = 0. Index the stored positive-time integral only within its allocated samples.
    return np.where(idx > 0, ramp_tab[np.clip(idx, 0, ramp_tab.size - 1)], 0.0)


# Combine three delayed ramp responses to obtain the response to a unit triangular power pulse.
def physics_sampled_triangle_response(
    ramp_tab: np.ndarray,  # ramp_tab = R (K s/W) - integrated step samples of shape (samples,) where samples counts grid times beginning at zero - type np.ndarray
    indices: np.ndarray,  # indices = centers (1) - evaluation indices of shape (samples,) where samples counts requested time lags - type np.ndarray
    samples_per_knot: int,  # samples_per_knot = density (1) - integer number of thermal observation intervals per power knot - type int scalar
    spacing_s: float,  # spacing_s = D (s) - time separating neighboring heater power knots - type float scalar
) -> (
    np.ndarray  # return = rise_per_watt (K/W) - response to one triangular power knot at every supplied lag, with the input index shape - type np.ndarray
):
    # The triangular pulse starts one knot spacing before its center, so the first ramp uses R(t + D).
    first = helper_causal_ramp_sample(ramp_tab, indices + samples_per_knot)
    middle = helper_causal_ramp_sample(ramp_tab, indices)
    # Its trailing edge cancels the remaining slope one knot spacing after the center using R(t - D).
    last = helper_causal_ramp_sample(ramp_tab, indices - samples_per_knot)
    # The triangular gain is [R(t+D) - 2R(t) + R(t-D)] / D in K/W for ramp integral R in K s/W.
    return (first - 2.0 * middle + last) / spacing_s


# nodes and weights of n-point Gauss-Legendre quadrature on [0, 1].
def helper_unit_interval_quadrature(
    n: int = 8,  # n = nodes (1) - order of the Gauss-Legendre integration rule - type int scalar
) -> tuple[
    np.ndarray,  # return[0] = nodes (1) - shape (nodes,) where nodes counts abscissas on the unit interval - type np.ndarray
    np.ndarray,  # return[1] = weights (1) - shape (nodes,) where nodes counts corresponding integration weights - type np.ndarray
]:
    x, w = np.polynomial.legendre.leggauss(n)
    # Changing the quadrature interval from [-1,1] to [0,1] shifts each node and halves each integration weight.
    return (
        0.5 * (x + 1.0),
        0.5 * w,
    )


# integrate a callable step response on a uniform time grid.
# The grid stores the time integral of the step response from zero through its final sample.
# use eight-point Gauss-Legendre quadrature on each interval.
# subdivide the first interval geometrically near zero to capture thermal poles faster than the grid.
def solver_integrated_step_grid(
    step: Callable,  # step = step (K/W) - callable returning temperature per applied watt at its input times in seconds - type Callable
    delta: float,  # delta = interval (s) - spacing between successive numerical ramp integrals - type float scalar
    m_max: int,  # m_max = last (1) - final grid index to integrate, starting at zero - type int scalar
) -> (
    np.ndarray  # return = ramp (K s/W) - shape (samples,) where samples counts successive grid times from zero through m_max - type np.ndarray
):
    nodes, weights = helper_unit_interval_quadrature(8)
    # Interval m begins at m times the grid spacing in seconds and supplies one integral increment.
    interval_starts_s = np.arange(m_max, dtype=np.float64)[:, None] * delta
    sample_times_s = interval_starts_s + nodes[None, :] * delta
    step_values = np.asarray(step(sample_times_s.ravel()), dtype=np.float64).reshape(sample_times_s.shape)
    interval_integrals = delta * (step_values @ weights)
    # refine the first interval toward zero with geometric subintervals.
    edges = delta * np.concatenate([[0.0], 2.0 ** -np.arange(40, -1, -1)])
    first = 0.0
    # Smaller time panels near zero resolve a thermal response that develops before the first uniform sample.
    for lo, hi in zip(edges[:-1], edges[1:]):
        # Move the unit-interval quadrature nodes into this short panel between lo and hi seconds.
        graded_times_s = lo + nodes * (hi - lo)
        first += (hi - lo) * float(np.asarray(step(graded_times_s), dtype=np.float64) @ weights)
    # A grid with at least one interval has a first coarse integral to replace by the refined estimate.
    if m_max > 0:
        interval_integrals[0] = first
    return np.concatenate([[0.0], np.cumsum(interval_integrals)])


# return the thermal response to one triangular power basis function in K/W.
# x is time from the knot center and D is knot spacing in seconds.
# For integrated step response R and knot spacing D the result is (R(x+D) - 2R(x) + R(x-D)) / D.
# after the triangle ends, use a closed-form exponential tail to avoid subtracting large ramp responses.
def physics_triangular_power_response(
    resp: FosterResponse,  # resp = response (K/W) - thermal step response of the selected source and observer - type FosterResponse
    x: np.ndarray,  # x = lag (s) - times from the triangular power peak of shape (samples,) where samples counts requested time lags - type np.ndarray
    D: float,  # D = D (s) - duration of one rising or falling edge of the triangular power basis - type float scalar
) -> (
    np.ndarray  # return = gain (K/W) - triangular power basis response with the input lag shape - type np.ndarray
):
    x = np.asarray(x, dtype=np.float64)
    # tau is the relaxation time in seconds of each exponential thermal mode.
    tau = resp.taus_s
    # r is the steady temperature gain in K/W of each mode from heater to observer.
    r = resp.res_k_per_w
    out = np.zeros_like(x)
    after_hat = x >= D
    # After the power triangle ends, each pole's remaining heat decays exponentially.
    if np.any(after_hat):
        tail_times_s = x[after_hat][:, None]
        # q is the fraction 1-exp(-D/tau) of a step reached during one edge of duration D in seconds.
        q = -np.expm1(-D / tau)                                   # 1 - exp(-D/tau)
        # Each mode contributes (r*tau/D)*q²*exp(-(t-D)/tau) K/W after the triangle. Sum these contributions over modes.
        out[after_hat] = np.sum(r * tau * np.exp(-(tail_times_s - D) / tau) * q * q, axis=1) / D
    # During the two edges, the rising and falling power ramps are still contributing heat.
    during_hat = ~after_hat
    # Before the pulse has completely elapsed, use integrated step responses at the three slope changes.
    if np.any(during_hat):
        active_times_s = x[during_hat]
        # Their second difference, divided by the knot spacing D in seconds, is the temperature per watt of this triangular basis.
        out[during_hat] = (resp.physics_integrated_step(active_times_s + D) - 2.0 * resp.physics_integrated_step(active_times_s) + resp.physics_integrated_step(active_times_s - D)) / D
    return out


# map periodic knot powers in W to steady-state temperature rise in K.
# return matrix A and response-truncation metadata.
# a has one column per knot and `n_knots*oversample` rows at the fit times.
# every column is a shifted response to a triangular basis function.
# Foster poles sum all previous periods as an exact geometric series.
# a callable response uses numerical ramp integration and a finite history based on its settling time.
# warn when that history reaches the 5000-period limit.
def assembly_periodic_response_matrix(
    resp: object,  # resp = path (K/W) - thermal poles or callable giving temperature per watt at each requested time - type object
    period_s: float,  # period_s = period (s) - elapsed time before the power waveform repeats - type float scalar
    n_knots: int,  # n_knots = knots (1) - number of unknown heater power levels along the interval - type int scalar
    oversample: int = 4,  # oversample = density (1) - number of thermal observations per heater power knot - type int scalar
    *,
    settle_s: float | None = None,  # settle_s = history (s) - optional time to include when summing a callable thermal response over earlier cycles - type float | None
) -> tuple[
    np.ndarray,  # return[0] = matrix (K/W) - shape (samples, knots) where samples counts temperature evaluations and knots counts heater powers - type np.ndarray
    dict,  # return[1] = history (mixed units) - exact periodic sum or a description of the finite callable response history - type dict
]:
    resp = helper_thermal_response(resp)
    period = float(period_s)
    knot_count, samples_per_knot = validation_fit_grid(period, n_knots, oversample)
    knot_spacing_s = period / knot_count                                                     # knot spacing, s
    sample_count = knot_count * samples_per_knot                                                 # collocation points per period
    phase_times_s = np.arange(sample_count) * (knot_spacing_s / samples_per_knot)                                # grid of (s - t_j) mod P
    info: dict[str, Any] = {}
    # For an exponential pole the contribution from each older period is a fixed fraction of the previous contribution.
    if isinstance(resp, FosterResponse):
        tau = resp.taus_s
        r = resp.res_k_per_w
        # The fraction of pole response developed in one knot interval enters once for each edge of the triangle.
        q = -np.expm1(-knot_spacing_s / tau)
        # sum the response tails of all earlier periods as a geometric series.
        past_sum = np.sum(r * tau * q * q * np.exp(-(phase_times_s[:,
            None] + period - knot_spacing_s) / tau) / (-np.expm1(-period / tau)),
                          axis=1) / knot_spacing_s
        hat_response = physics_triangular_power_response(resp, phase_times_s, knot_spacing_s) + past_sum
        wrap = phase_times_s > period - knot_spacing_s                                          # the next period's hat has already started
        hat_response[wrap] += resp.physics_integrated_step(phase_times_s[wrap] - period + knot_spacing_s) / knot_spacing_s
        info["truncation"] = "exact (closed-form geometric sum)"
    else:
        # A measured step available only by evaluation has no known pole sum, so integrate and add its time history.
        step = resp
        # Estimate the length of the history when the response does not provide a settling time.
        if settle_s is None:
            settle_s = helper_step_settling_time(step, period)
        # The retained history is an elapsed physical time.
        if not math.isfinite(settle_s) or settle_s < 0:
            # A nonfinite or negative history cannot determine how much heat from earlier cycles remains.
            raise ValueError("settling time must be finite and nonnegative")
        past_periods = int(math.ceil(settle_s / period)) + 1                      # number of past periods to sum
        # Very long callable histories hit the finite summation limit. Report any truncation with the fitted response.
        if past_periods > 5000:
            warnings.warn(f"response settles after {settle_s:.3g} s = {past_periods} periods; truncated at 5000",
                          RuntimeWarning, stacklevel=2)
            past_periods = 5000
        ramp_tab = solver_integrated_step_grid(step, knot_spacing_s / samples_per_knot,
            (past_periods + 2) * sample_count + 2 * samples_per_knot)   # one extra period for the tail estimate

        grid = np.arange(sample_count)
        hat_response = np.zeros(sample_count)
        # Include the current triangular input and each retained contribution from an earlier period.
        for p in range(past_periods + 1):
            # Adding one period in sample indices increases the age of the contributing power triangle by one cycle.
            k = grid + p * sample_count
            hat_response += physics_sampled_triangle_response(ramp_tab, k, samples_per_knot, knot_spacing_s)
        # Near the cycle end the rising edge of the following triangular basis already contributes heat.
        wrap = grid > sample_count - samples_per_knot
        k = grid[wrap] - sample_count + samples_per_knot
        # Add that partial ramp so a constant periodic power has the correct steady response through the seam.
        hat_response[wrap] += helper_causal_ramp_sample(ramp_tab, k) / knot_spacing_s
        tail = physics_sampled_triangle_response(ramp_tab, grid + (past_periods + 1) * sample_count,
                                                 samples_per_knot, knot_spacing_s)
        info["truncation"] = f"{past_periods + 1} periods (settle {settle_s:.3g} s); last term max {np.max(np.abs(tail)):.3g} K/W"
    # each knot contributes the same periodic response shifted to its knot time.
    rows = np.arange(sample_count)[:, None]
    cols = np.arange(knot_count)[None, :]
    response_matrix = hat_response[(rows - cols * samples_per_knot) % sample_count]
    return (
        response_matrix,
        info,
    )


# map one-shot knot powers in W to temperature rise in K from rest.
# start at zero power.
# place knots at D through n*D, where D is horizon/n.
# evaluate at `n_knots*oversample` positive fit times.
# use exact Foster basis responses or numerically integrated callable responses.
def assembly_transient_response_matrix(
    resp: object,  # resp = path (K/W) - thermal poles or callable giving temperature per watt at each requested time - type object
    horizon_s: float,  # horizon_s = duration (s) - length of the single heating experiment from rest - type float scalar
    n_knots: int,  # n_knots = knots (1) - number of unknown heater power levels along the interval - type int scalar
    oversample: int = 4,  # oversample = density (1) - number of thermal observations per heater power knot - type int scalar
) -> (
    np.ndarray  # return = matrix (K/W) - shape (samples, knots) where samples counts observations and knots counts powers after the initial zero - type np.ndarray
):
    resp = helper_thermal_response(resp)
    knot_count, samples_per_knot = validation_fit_grid(horizon_s, n_knots, oversample)
    knot_spacing_s = float(horizon_s) / knot_count                                      # knot spacing, s
    sample_count = knot_count * samples_per_knot
    lag = np.arange(-knot_count * samples_per_knot,
        sample_count + 1)                            # (i - j*n_sub) in grid steps
    # Poles permit an analytic temperature response to a single triangular power basis.
    if isinstance(resp, FosterResponse):
        # Convert integer time lags to seconds by multiplying by the interval between thermal observations.
        hat_response = physics_triangular_power_response(resp, lag * (knot_spacing_s / samples_per_knot), knot_spacing_s)
    else:
        # For a callable path, integrate the step on the same grid and include the neighboring knots required by the triangular basis.
        ramp_tab = solver_integrated_step_grid(resp, knot_spacing_s / samples_per_knot, sample_count + 2 * samples_per_knot)
        hat_response = physics_sampled_triangle_response(ramp_tab, lag, samples_per_knot, knot_spacing_s)
    # The first observation occurs one sample after the zero-power start. Each column corresponds to one unknown power knot.
    rows = np.arange(1, sample_count + 1)[:, None]
    cols = np.arange(1, knot_count + 1)[None, :]
    return hat_response[rows - cols * samples_per_knot + knot_count * samples_per_knot]


# time (s) after which the step response g changes by <= 1e-9 of its largest value between t and 2 t.
def helper_step_settling_time(
    step: Callable,  # step = step (K/W) - callable returning temperature per applied watt at its input times in seconds - type Callable
    period: float,  # period = period (s) - cycle duration setting the first settling-time observation - type float scalar
) -> (
    float  # return = time (s) - first sampled time after the last appreciable change, or the end of the search range - type float scalar
):
    # Probe at successively doubled numbers of periods to cover both fast and slow thermal responses.
    t = period * 2.0 ** np.arange(0, 40)
    g = np.asarray(step(t), dtype=np.float64)
    # One finite response value must correspond to every requested settling time.
    if g.shape != t.shape or not np.isfinite(g).all():
        # A missing response would make a plateau or its size ambiguous.
        raise ValueError("a thermal step response must return a finite K/W reading at every sampled time")
    # Scale the change threshold to the largest observed response, with a tiny floor for an identically zero path.
    scale = max(float(np.max(np.abs(g))), 1e-300)
    changing = np.flatnonzero(np.abs(np.diff(g)) > 1e-9 * scale)
    # If no sample pair changes appreciably, one period is sufficient on the observed grid.
    if not changing.size:
        # Use the earliest sampled time when the whole probe sequence is constant within that threshold.
        return float(t[0])
    # The interval after the last appreciable change is the first possible settled interval. An early flat segment can precede delayed heating.
    last_change = int(changing[-1]) + 1
    # A later sampled interval must still be present to observe settling after the last change.
    if last_change < t.size - 1:
        # Return its starting time as the settling estimate within this sampled history.
        return float(t[last_change])
    warnings.warn("step response did not settle within 2**39 periods", RuntimeWarning, stacklevel=3)
    return float(t[-1])


# build the difference matrix used to penalize rough knot powers.
# order zero penalizes power itself.
# higher orders penalize successive finite differences.
# wrap differences around the endpoints for a periodic target.
def assembly_difference_penalty(
    n: int,  # n = knots (1) - number of fitted powers to which finite differences apply - type int scalar
    order: int,  # order = order (1) - power difference order penalized by the smoothness term - type int scalar
    periodic: bool,  # periodic = repeat (1) - include differences across the cycle boundary - type bool scalar
) -> (
    np.ndarray  # return = matrix (1) - shape (differences, knots) where differences counts penalty rows and knots counts fitted heater powers - type np.ndarray
):
    order = validation_scenario_index(order, "heater smoothness difference order")
    # Difference order counts the number of successive differences of the knot powers.
    if order < 0:
        # A negative order has no finite-difference penalty in this model.
        raise ValueError("heater smoothness order must be nonnegative")
    # A nonrepeating difference loses one sample per order at the boundary.
    if not periodic and order >= n:
        # At that order no data remain to constrain the one-shot waveform.
        raise ValueError("one-shot heater smoothness order must be smaller than the number of knots")
    op = np.eye(n)
    # Repeated application to the identity gives the desired linear map from powers to their differences.
    for _ in range(order):
        # Repeating power includes a difference across the final and initial knots.
        if periodic:
            # Subtract each row from its cyclic successor to penalize variation across every adjacent pair.
            op = np.roll(op, -1, axis=0) - op
        else:
            # For a single event take adjacent row differences only over the physically existing time interval.
            op = np.diff(op, axis=0)
    return op
