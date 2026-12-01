# Choose nonnegative heater power that reproduces the target as closely as the thermal path allows.
from __future__ import annotations

import hashlib
import warnings
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import lsq_linear

from .matrices import assembly_difference_penalty, assembly_periodic_response_matrix, assembly_transient_response_matrix, validation_fit_grid
from .response import FosterResponse, helper_thermal_response
from mrm.params.device_relations.tuning_curve import physics_shift_from_ring_rise
from .result import CalibratedWaveform
from .target import AggressorTarget


# `v` as (nb,) floats — a scalar is repeated for every world, an array must have one value per world.
def packing_world_coefficients(
    v: ArrayLike,  # v = coefficient (field units) - shared value or per-device vector of shape (worlds,) where worlds counts devices - type ArrayLike
    nb: int,  # nb = worlds (1) - number of simulated thermal paths - type int scalar
    name: str,  # name = field (1) - input setting to identify in a shape or value error - type str scalar
) -> (
    np.ndarray  # return = values (field units) - shape (worlds,) where worlds counts physical devices in the fit - type np.ndarray
):
    values = np.atleast_1d(np.asarray(v, dtype=np.float64))
    # Each simulated device receives one finite coefficient for this setting.
    if values.ndim != 1 or not np.isfinite(values).all():
        # A matrix or missing value cannot identify a unique physical coefficient for each world.
        raise ValueError(f"{name} must be a scalar or a finite vector with one entry per world")
    # A single coefficient describes a shared device assumption.
    if values.size == 1:
        # Repeat the shared value across all device rows before fitting each path.
        return np.full(nb, float(values[0]))
    # A vector must have a known coefficient for every simulated device.
    if values.size != nb:
        # A mismatched vector would attach the wrong coefficient to some worlds.
        raise ValueError(f"{name} has {values.size} values but there are {nb} worlds")
    return values


# Fit the time-varying power of one heater, with an optional separate adjustment to the base temperature.
def solver_world_heater_power(
    response_matrix: np.ndarray,  # response_matrix = A (K/W) - shape (samples, knots) where samples counts temperature observations and knots counts powers to fit - type np.ndarray
    target_rise_k: np.ndarray,  # target_rise_k = rise (K) - shape (samples,) where samples counts temperature observations - type np.ndarray
    diff_op: np.ndarray,  # diff_op = penalty (1) - shape (differences, knots) where differences counts smoothness residuals and knots counts heater powers - type np.ndarray
    reg: float,  # reg = weight (1) - strength of the power smoothness penalty relative to the matrix norm - type float scalar
    p_max_w: float | None,  # p_max_w = ceiling (W) - maximum allowed heater power, or None for no upper bound - type float | None
    fit_offset: bool,  # fit_offset = adjust (1) - fit a separate constant baseline temperature adjustment - type bool scalar
    world: int,  # world = index (1) - simulated device reported in diagnostics - type int scalar
) -> tuple[
    np.ndarray,  # return[0] = power (W) - shape (knots,) where knots counts fitted power levels - type np.ndarray
    float,  # return[1] = offset (K) - fitted adjustment to the starting temperature or zero when held fixed - type float scalar
]:
    knot_count = response_matrix.shape[1]
    # A zero power ceiling fixes every knot at zero, leaving only a possible constant temperature adjustment.
    if p_max_w == 0.0:
        # The least-squares constant for a trace is its mean. A fixed base temperature has zero adjustment.
        offset_k = float(np.mean(target_rise_k)) if fit_offset else 0.0
        # No numerical solve is needed when the power is fixed at all knots.
        return (
            np.zeros(knot_count),
            offset_k,
        )
    # Scale the smoothing term by the largest gain of the response matrix so its weight is relative to the temperature fit.
    regularization_scale = float(reg) * float(np.linalg.norm(response_matrix, 2))
    fit_matrix = response_matrix
    penalty_matrix = diff_op
    lower_bounds = np.zeros(knot_count)
    # A specified physical supply limits each knot. Without a supply limit, only nonnegative heater power is required.
    upper_bounds = np.full(knot_count, np.inf if p_max_w is None else float(p_max_w))
    # A constant base shift contributes equally to every temperature sample and receives no power smoothing penalty.
    if fit_offset:
        fit_matrix = np.hstack([response_matrix, np.ones((response_matrix.shape[0], 1))])
        penalty_matrix = np.hstack([diff_op, np.zeros((diff_op.shape[0], 1))])
        lower_bounds = np.append(lower_bounds, -np.inf)
        upper_bounds = np.append(upper_bounds, np.inf)
    # Stacking the two matrices makes least squares minimize both the temperature error and the weighted power differences.
    lsq_matrix = np.vstack([fit_matrix, regularization_scale * penalty_matrix])
    target_vector = np.concatenate([target_rise_k, np.zeros(penalty_matrix.shape[0])])
    solution = lsq_linear(lsq_matrix, target_vector, bounds=(lower_bounds, upper_bounds), method="bvls",
        lsq_solver="exact", max_iter=50 * knot_count)
    # An unfinished bounded solve can still provide a diagnostic residual, but its fitted powers may be suboptimal.
    if not solution.success:
        warnings.warn(f"aggressor calibration, world {world}: BVLS stopped before convergence ({solution.message}); "
                      f"the residual reported below is that of the unconverged power", RuntimeWarning,
                      stacklevel=2)
    # Project any residual negative roundoff to zero before computing the power actually delivered to the plant.
    power = np.maximum(0.0, solution.x[:knot_count])
    # The last unknown represents the independent constant temperature shift only when that shift was requested.
    offset_k = float(solution.x[knot_count]) if fit_offset else 0.0
    return (
        power,
        offset_k,
    )


# fit nonnegative piecewise-linear power for one target across worlds.
# `response` is one thermal step response in K/W or a sequence, one per world.
# accept Foster parameters or a callable response.
# periodic targets fit steady state.
# one-shot targets start from rest over the stated horizon.
# resonance targets need the model sensitivity s0, beta, and reference temperature.
# these may be scalars or per-world vectors.
# `ring_t0_k` gives the aggressor-off ring temperature and defaults to the target base.
# `n_knots` sets power resolution.
# `oversample` sets fit points per knot.
# `reg` scales a Tikhonov penalty by the response matrix norm.
# `reg_order` selects which power difference is penalized.
# minimize the sum of squared fit residuals and squared weighted differences under `0 <= power <= p_max_w`.
# `fit_offset` adds an unbounded constant temperature shift.
# it represents a base-temperature change, not extra heater power.
# `settle_s` controls callable response history.
# `response_info` supplies optional provenance records.
# return knot powers, residuals, and all model assumptions.
def solver_aggressor_power(
    response: object,  # response = response (K/W) - shared thermal path or sequence with one measured or modeled path per world - type object
    target: AggressorTarget,  # target = target (mixed units) - measured temperature profile and its wavelength or thermometer interpretation - type AggressorTarget
    *,
    s0_m_per_k: ArrayLike | None = None,  # s0_m_per_k = s0 (m/K) - wavelength sensitivity of each ring at the reference temperature shared or specified per world - type ArrayLike | None
    beta_per_k: ArrayLike = 0.0,  # beta_per_k = beta (1/K) - per-kelvin change of the sensitivity, shared or specified per world - type ArrayLike
    t_ref_k: ArrayLike | None = None,  # t_ref_k = reference (K) - temperature at which each sensitivity applies shared or specified per world - type ArrayLike | None
    ring_t0_k: ArrayLike | None = None,  # ring_t0_k = baseline (K) - ring temperature before the heater disturbance shared or specified per world - type ArrayLike | None
    n_knots: int = 256,  # n_knots = knots (1) - number of unknown heater power levels along the interval - type int scalar
    oversample: int = 4,  # oversample = density (1) - number of thermal observations per heater power knot - type int scalar
    reg: float = 0.0001,  # reg = weight (1) - strength of the power smoothness penalty relative to the matrix norm - type float scalar
    reg_order: int = 1,  # reg_order = order (1) - order of the finite power differences in the smoothness penalty - type int scalar
    p_max_w: float | None = None,  # p_max_w = ceiling (W) - maximum allowed heater power, or None for no upper bound - type float | None
    fit_offset: bool = False,  # fit_offset = adjust (1) - fit a separate constant baseline temperature adjustment - type bool scalar
    settle_s: float | None = None,  # settle_s = history (s) - optional time to include when summing a callable thermal response over earlier cycles - type float | None
    response_info: Sequence[Mapping] | Mapping | None = None,  # response_info = source (1) - optional common or per-world thermal response provenance saved with the fit - type Sequence[Mapping] | Mapping | None
) -> (
    CalibratedWaveform  # return = waveform (mixed units) - fitted watts at the knots, achieved errors per world and the assumptions used - type CalibratedWaveform
):
    # Each member of a response sequence describes the heat path in one physical world.
    responses = list(response) if isinstance(response, (list, tuple)) else [response]
    responses = [helper_thermal_response(r) for r in responses]
    n_worlds = len(responses)
    # At least one measured or modeled path must connect the heater to the chosen observer.
    if not n_worlds:
        # Without that path there is no relationship between power in watts and temperature rise in kelvin.
        raise ValueError("a heater fit needs a thermal response for at least one world")
    # The smoothing weight sets the relative size of a penalty and has to be finite and nonnegative.
    if not np.isfinite(reg) or reg < 0:
        # An invalid weight leaves the fit’s objective unspecified.
        raise ValueError("the heater smoothing weight must be finite and nonnegative")
    # Heater power is nonnegative, so a supplied ceiling must also be finite and nonnegative.
    if p_max_w is not None and (not np.isfinite(p_max_w) or p_max_w < 0):
        # A negative ceiling leaves no feasible applied power.
        raise ValueError("the heater power ceiling must be finite and nonnegative")
    # Keep source labels beside the physical response actually used for each world.
    if response_info is None:
        source_notes = [{} for _ in responses]
    # One shared source may describe the same measurement for every world.
    elif isinstance(response_info, Mapping):
        source_notes = [dict(response_info) for _ in responses]
    else:
        # A sequence supplies the individual provenance notes in device order.
        source_notes = list(response_info)
    response_records = []
    # knots (power) and collocation times (where the fit is checked), s
    periodic = target.period_s is not None
    # Preserve the correspondence between each fitted power and the heat path used to obtain it.
    if len(source_notes) != n_worlds:
        # An unmatched source record would leave at least one fitted world ambiguous.
        raise ValueError("one thermal provenance record is required per world")
    # A periodic experiment covers one cycle. A one-shot fit covers its specified observation horizon.
    duration_s = target.period_s if periodic else target.horizon_s
    knot_count, samples_per_knot = validation_fit_grid(duration_s, n_knots, oversample)
    # The fitting protocol represents the physical drive with at least four independently adjustable knot powers.
    if knot_count < 4:
        # A smaller grid cannot run this fitting protocol.
        raise ValueError("the fit needs at least four heater power knots")
    if periodic:                                                  # knots at 0, D, ..., (n-1) D over one period
        period_s = float(target.period_s)
        knot_spacing_s = period_s / knot_count
        fit_times_s = np.arange(knot_count * samples_per_knot) * (knot_spacing_s / samples_per_knot)
        knot_times_s = np.arange(knot_count) * knot_spacing_s
    else:                                                         # knots at D, ..., n D - the power is 0 at t = 0
        horizon = float(target.horizon_s)
        knot_spacing_s = horizon / knot_count
        fit_times_s = np.arange(1, knot_count * samples_per_knot + 1) * (knot_spacing_s / samples_per_knot)
        knot_times_s = np.arange(1, knot_count + 1) * knot_spacing_s
    # the model's dlambda/dT and the ring temperature with the aggressor off, one value per world
    s0 = None if s0_m_per_k is None else packing_world_coefficients(s0_m_per_k, n_worlds, "s0_m_per_k")
    beta = packing_world_coefficients(beta_per_k, n_worlds, "beta_per_k")
    # Omit the reference when the sensitivity is defined at the initial temperature of each particular device.
    reference_k = None if t_ref_k is None else packing_world_coefficients(t_ref_k, n_worlds, "t_ref_k")
    # A known starting ring temperature includes its pre-existing heating. Otherwise use the published baseline.
    starting_temp_k = packing_world_coefficients(target.t_base_k if ring_t0_k is None else ring_t0_k, n_worlds, "ring_t0_k")
    # A wavelength target can determine temperature only through the selected device's thermo-optic response.
    if target.units == "resonance" and s0 is None:
        # Missing wavelength sensitivity prevents inversion of the measured shift.
        raise ValueError("a resonance target needs the model's s0_m_per_k (its dlambda/dT is applied once, to the "
                         "target)")
    diff_op = assembly_difference_penalty(knot_count, reg_order, periodic)
    # outputs, one row or value per world
    powers = np.zeros((n_worlds, knot_count))
    res_rms = np.zeros(n_worlds)
    res_max = np.zeros(n_worlds)
    target_rms = np.zeros(n_worlds)
    # A wavelength residual is meaningful only when the measured target specifies resonance motion.
    res_rms_m = np.zeros(n_worlds) if target.units == "resonance" else None
    # In that case keep its worst absolute miss as well as its RMS value.
    res_max_m = np.zeros(n_worlds) if target.units == "resonance" else None
    # Track a separate baseline adjustment only when the fit permits it to vary.
    offsets = np.zeros(n_worlds) if fit_offset else None
    zero_power_fraction = np.zeros(n_worlds)
    cache: dict[int, tuple[np.ndarray, dict]] = {}                             # response matrix per distinct response object
    # Device-specific thermal or optical coefficients can require different heater powers for the same measured target.
    for b, resp in enumerate(responses):
        key = id(resp)
        # Identical thermal response objects can reuse the same linear map from power to temperature.
        if key not in cache:
            # Periodic steady state includes heat stored during earlier cycles.
            if periodic:
                response_matrix, integration = assembly_periodic_response_matrix(resp, period_s, knot_count, samples_per_knot,
                    settle_s=settle_s)
            else:
                # A single event instead starts from the unheated initial condition.
                response_matrix = assembly_transient_response_matrix(resp, horizon, knot_count, samples_per_knot)
                integration = {"initial_condition": "zero temperature rise and power"}
            # Pole times and gains fully describe an exponential path in physical units.
            if isinstance(resp, FosterResponse):
                evidence = resp.packing_response_record()
            else:
                # A callable's memory address varies between runs. Identify its actual sampled numerical response instead.
                matrix_bytes = np.ascontiguousarray(response_matrix, dtype="<f8").tobytes()
                evidence = {"form": "callable step response", "matrix_shape": list(response_matrix.shape),
                            "matrix_sha256": hashlib.sha256(matrix_bytes).hexdigest(), **integration}
            cache[key] = (response_matrix, evidence)
        response_matrix, evidence = cache[key]
        response_records.append({**source_notes[b], **evidence})
        target_rise = target.solver_target_ring_rise(fit_times_s, s0_m_per_k=None if s0 is None else s0[b],
                                         beta_per_k=float(beta[b]),
                                             t_ref_k=None if reference_k is None else float(reference_k[b]),
                                         ring_t0_k=float(starting_temp_k[b]))                       # K at t_coll
        power, offset_k = solver_world_heater_power(response_matrix, target_rise, diff_op, reg, p_max_w, fit_offset, b)
        powers[b] = power
        fitted_rise_k = response_matrix @ power + offset_k
        residual_k = fitted_rise_k - target_rise
        res_rms[b] = float(np.sqrt(np.mean(residual_k ** 2)))
        # Report the largest temperature miss so a good average cannot conceal a brief disagreement.
        res_max[b] = float(np.max(np.abs(residual_k)))
        target_rms[b] = float(np.sqrt(np.mean(target_rise ** 2)))
        zero_power_fraction[b] = float(np.mean(power <= 1e-12 * max(float(np.max(power)), 1e-300)))
        # Save the estimated baseline offset separately from the heater waveform that enters the plant.
        if fit_offset:
            offsets[b] = offset_k
        # A resonance-referenced fit also needs a residual in the original wavelength units.
        if target.units == "resonance":
            # Use the same starting temperature and sensitivity for the forward prediction as for inversion of the target.
            fitted_shift_m = physics_shift_from_ring_rise(fitted_rise_k, s0_m_per_k=s0[b], beta_per_k=float(beta[b]),
                                      t_ref_k=None if reference_k is None else float(reference_k[b]),
                                          t_base_k=float(starting_temp_k[b]))
            target_shift_m = target.physics_target_resonance_shift(fit_times_s)
            # Compute wavelength RMS error across the physical sample times, excluding the numerical smoothing penalty.
            res_rms_m[b] = float(np.sqrt(np.mean((fitted_shift_m - target_shift_m) ** 2)))
            res_max_m[b] = float(np.max(np.abs(fitted_shift_m - target_shift_m)))
    # Record the per-world conversion used so the achieved temperature and wavelength can be traced to their coefficients.
    model = {"s0_m_per_k": None if s0 is None else s0.tolist(), "beta_per_k": beta.tolist(),
             "t_ref_k": None if reference_k is None else reference_k.tolist(), "ring_t0_k": starting_temp_k.tolist(),
             "dlambda_dt_applied": "once, in the target (resonance referencing)" if target.units == "resonance"
             else "not applied to the target (temperature referencing)"}
    return CalibratedWaveform(t_knots_s=knot_times_s, power_w=powers, period_s=target.period_s,
                              residual_rms_k=res_rms, residual_max_k=res_max, target_rms_k=target_rms,
                              residual_rms_m=res_rms_m, residual_max_m=res_max_m, offset_k=offsets,
                              lower_bound_fraction=zero_power_fraction, units=target.units, reg=float(reg),
                              reg_order=int(reg_order), oversample=samples_per_knot, response_info=tuple(response_records),
                              target_info=target.packing_target_record(), model_info=model)
