"""Fit one physical hypothesis from several starting points and compare competing fits."""
from __future__ import annotations

import dataclasses
import math
import time
from collections.abc import Mapping, Sequence
from operator import attrgetter, itemgetter
from typing import Any

import numpy as np
from scipy import optimize

from mrm.validation.targets_io import validation_score_prediction
from .fit_problem import Param, Problem, assembly_conditional_problem
from .likelihood import (INTERVAL_WALL_FRAC, helper_gaussian_point_count, io_calibration_targets,
                         validation_target_residuals)

DCHI2_95 = 3.841458820694124  # 95th percentile of chi-squared with one degree of freedom
_DISTINCT_MINIMUM_DU = 0.02  # minimum separation along a normalized parameter axis

__all__ = ["Param", "Problem", "FitResult", "Profile", "HypothesisResult", "io_calibration_targets",
           "validation_target_residuals", "helper_gaussian_point_count", "solver_fit_parameters",
           "assembly_conditional_problem", "validation_compare_hypotheses", "INTERVAL_WALL_FRAC",
           "DCHI2_95", "packing_fit_value"]


# plain JSON types (numpy scalars and arrays, tuples, dataclasses, non-finite floats as None).
def packing_fit_value(
    x: Any,  # x = value (mixed units) - value or nested result to serialize in the fit record - type Any
) -> (
    Any  # return = record (mixed units) - nested JSON-compatible values and null for missing or infinite estimates - type Any
):
    # A fit or profile dataclass carries its physical estimates and diagnostics as named fields.
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        # Convert those fields recursively so arrays and missing estimates keep their normal record representation.
        return packing_fit_value(dataclasses.asdict(x))
    # Fit records index measurements and hypotheses by name.
    if isinstance(x, Mapping):
        # Use JSON object keys and convert every nested result.
        return {str(k): packing_fit_value(v) for k, v in x.items()}
    # Parameter ranges and profile grids retain their order in the saved record.
    if isinstance(x, (list, tuple)):
        # Represent both sequence types with JSON arrays.
        return [packing_fit_value(v) for v in x]
    # The optimizer returns NumPy arrays of parameter estimates and residuals.
    if isinstance(x, np.ndarray):
        # Convert their elements with the same missing-value rule as scalar estimates.
        return packing_fit_value(x.tolist())
    # Fit results may contain native floats or NumPy floating-point scalars.
    if isinstance(x, (np.floating, float)):
        f = float(x)
        # A finite estimate is a JSON number. A missing or infinite value has no finite numerical estimate.
        return f if math.isfinite(f) else None
    # Counters and indices often come from NumPy integer arrays.
    if isinstance(x, (np.integer,)):
        # Preserve the exact integer without converting it through floating point.
        return int(x)
    # NumPy logical values also require conversion to write a standard JSON boolean.
    if isinstance(x, (np.bool_,)):
        # Preserve an acceptance decision as true or false.
        return bool(x)
    return x


# best values, fit quality, and local minima for one hypothesis.
# chi2 includes target and constraint residuals.
# `residuals` stores target residuals only.
# dof counts Gaussian data minus free parameters, with a floor
# of one.
# birge2 = max(1, chi2 / dof), including constraint contributions.
# field names are saved record keys.
@dataclasses.dataclass
class FitResult:

    group: str
    hypothesis: str
    theta: dict[str, float]
    chi2: float
    dof: int
    birge2: float
    residuals: list[float]
    targets: dict[str, dict]
    minima: list[dict]
    n_evals: int
    runtime_s: float
    fixed: dict[str, Any]
    derived: dict[str, Any] = dataclasses.field(default_factory=dict)
    profiles: dict[str, "Profile"] = dataclasses.field(default_factory=dict)


# Translate SciPy's shifted coordinates back to native parameter values for the replica.
def _validation_shifted_residuals(
    z: np.ndarray,  # z = shifted (1) - optimizer coordinates on the interval from one to two, shape (free parameters,) - type np.ndarray
    prob: Problem,  # prob = hypothesis (mixed units) - physical parameters, measurement targets and their replica predictions - type Problem
    fixed_u: Mapping[int, float] | None,  # fixed_u = held (1) - parameter indices with their fixed normalized coordinates in a conditional fit - type Mapping[int, float] | None
) -> (
    np.ndarray  # return = residuals (1) - joint objective evaluated at the shifted trial coordinates, shape (residuals,) - type np.ndarray
):
    # Subtract the optimizer's unit offset before converting each free coordinate to its physical value.
    return prob.validation_fit_residuals(prob.packing_fit_parameters(z - 1.0, fixed_u))


# one local least-squares fit from the normalized start `u0` (the free parameters only).
# returns (u, chi2).
# the optimizer works on z = u + 1 in [1, 2] rather than on u in [0, 1] — the relative options (the finite-difference step diff_step, the step tolerance xtol) then act as absolute ones of about the same size over the whole range.
# An invalid measurement or solver input must identify the failed fit before a preset can use it.
def solver_local_fit(
    prob: Problem,  # prob = hypothesis (mixed units) - physical parameters, measurement targets and their replica predictions - type Problem
    u0: np.ndarray,  # u0 = initial (1) - normalized starting coordinates for the free parameters, shape (free parameters,) - type np.ndarray
    fixed_u: Mapping[int, float] | None = None,  # fixed_u = held (1) - parameter indices with their fixed normalized coordinates in a conditional fit - type Mapping[int, float] | None
    max_nfev: int = 200,  # max_nfev = budget (evaluations) - maximum solver evaluations for each local fit - type int scalar
) -> tuple[
    np.ndarray,  # return[0] = coordinates (1) - normalized values of the free parameters at the minimum, shape (free parameters,) - type np.ndarray
    float,  # return[1] = score (1) - sum of squared standardized residuals for this hypothesis - type float scalar
]:
    free = [i for i in range(len(prob.params)) if not fixed_u or i not in fixed_u]
    # With every parameter held by a profile or conditional comparison there is nothing to optimize.
    if not free:
        theta = prob.packing_fit_parameters([], fixed_u)
        # Return the directly evaluated score and an empty vector of free coordinates.
        return (
            np.array([]),
            prob.validation_chi_squared(theta),
        )

    # The solver takes relative numerical steps. Shifting the bounded coordinates into [1, 2] also gives a step at the lower bound.
    z0 = np.clip(np.asarray(u0, dtype=float), 0.0, 1.0) + 1.0
    result = optimize.least_squares(_validation_shifted_residuals, z0, args=(prob, fixed_u),
                                    bounds=(np.ones(len(free)), 2.0 * np.ones(len(free))),
                                    method="trf", diff_step=2e-3, x_scale=1.0, max_nfev=max_nfev,
                                    xtol=1e-6, ftol=1e-8, gtol=1e-8)
    u = result.x - 1.0
    return (
        u,
        prob.validation_chi_squared(prob.packing_fit_parameters(u, fixed_u)),
    )


# least-squares fit of one hypothesis.
# it starts from every start in `prob.starts` (default — each parameter's `start`), plus `extra_starts` Latin-hypercube starts.
# Distinct local minima (normalized distance > `_DISTINCT_MINIMUM_DU`) are kept in `minima`, best first.
# `max_nfev` — the budget of residual evaluations of each local fit.
def solver_fit_parameters(
    prob: Problem,  # prob = hypothesis (mixed units) - physical parameters, measurement targets and their replica predictions - type Problem
    *,
    max_nfev: int = 200,  # max_nfev = budget (evaluations) - maximum solver evaluations for each local fit - type int scalar
    extra_starts: int = 0,  # extra_starts = count (starts) - number of additional Latin-hypercube initial conditions - type int scalar
    seed: int = 0,  # seed = seed (1) - random seed defining the additional Latin-hypercube starts - type int scalar
) -> (
    FitResult  # return = fit (mixed units) - best estimate, distinct minima and residuals with target-level tolerance checks - type FitResult
):
    started = time.time()
    n_params = len(prob.params)
    starts = [np.array([p.helper_fit_coordinate(s.get(p.name, p.start)) for p in prob.params]) for s in prob.starts] or \
        [np.array([p.helper_fit_coordinate(p.start) for p in prob.params])]
    # Multiple initial points describe the identical evaluation when all physical parameters are held.
    if not n_params:
        starts = [np.empty(0, dtype=float)]
    # Extra Latin-hypercube starts explore different portions of the normalized prior range.
    elif extra_starts:
        from scipy.stats import qmc
        starts += list(qmc.LatinHypercube(d=n_params, seed=seed).random(extra_starts))
    found: list[tuple[float, np.ndarray]] = []          # (chi2, u) of each distinct local minimum
    # Each start can reach a different local minimum in the physical likelihood.
    for u0 in starts:
        u, c = solver_local_fit(prob, u0, max_nfev=max_nfev)
        # Compare the maximum displacement along any parameter axis in normalized prior coordinates.
        if not any(np.max(np.abs(u - v)) < _DISTINCT_MINIMUM_DU for _, v in found):
            found.append((c, u))
        else:
            # A nearby solution belongs to a previously visited minimum.
            j = next(k for k, (_, v) in enumerate(found) if np.max(np.abs(u - v)) < _DISTINCT_MINIMUM_DU)
            # Keep the more accurate of the two numerical fits at that minimum.
            if c < found[j][0]:
                found[j] = (c, u)
    found.sort(key=itemgetter(0))
    c_best, u_best = found[0]
    theta = prob.packing_fit_parameters(u_best)
    predictions = prob.cache_fit_predictions(theta)
    # Report the target residuals separately from constraints included in the optimizer objective.
    residuals = prob.validation_fit_residuals(theta, with_constraint=False)
    # Subtract free parameters from the number of Gaussian readings. A floor of one defines the dispersion scale for an underdetermined fit.
    dof = max(helper_gaussian_point_count(prob.targets) - n_params, 1)
    target_summaries = {}
    # Retain enough information to trace each contribution back to its measured target.
    for t in prob.targets:
        r = validation_target_residuals(t, predictions[t.id], common_sigma=prob.common_sigma.get(t.id))
        z = validation_target_residuals(t, predictions[t.id])          # each point against its own sigma (the reported z)
        evaluation = validation_score_prediction(t, predictions[t.id])
        target_summaries[t.id] = {"prediction": packing_fit_value(predictions[t.id]), "chi2": float(r @ r),
                                  "z_max": float(np.max(np.abs(z))), "max_abs_residual": evaluation.max_abs_residual,
                                  "tolerance_level": evaluation.level, "within_tolerance": evaluation.passed}
    minima = [{"chi2": c, "theta": prob.packing_fit_parameters(u)} for c, u in found]
    # Some hypotheses provide derived physical values in addition to the fitted parameters.
    derived = prob.derived(dict(theta)) if prob.derived is not None else {}
    # Scale the confidence threshold by the residual variance only when the fit is worse than the stated measurement errors.
    return FitResult(group=prob.group, hypothesis=prob.hypothesis, theta=theta, chi2=float(c_best), dof=int(dof),
                     birge2=max(1.0, float(c_best) / dof), residuals=residuals.tolist(), targets=target_summaries,
                     minima=minima, n_evals=prob.n_evals, runtime_s=time.time() - started, fixed=dict(prob.fixed),
                     derived=derived)


# profile likelihood of one parameter, and its half-prior verdict.
# the field names are keys of the fit record.
# grid — the parameter values (its unit).
# chi2 — the profile chi2 at each grid value.
# chi2_min — the lowest chi2.
# threshold — chi2_min + 3.84 x Birge ratio.
# interval — the 95 % interval at that threshold.
# interval_raw — the interval at chi2_min + 3.84 (no Birge widening).
# open_lo, open_hi — the interval reaches that prior bound.
# n_components — connected pieces below the threshold.
# prior — [lo, hi].
# log — log coordinates.
# width_frac — `helper_prior_width_fraction` of the interval.
# half_prior_ok —
# width_frac <= 0.5.
# unique — one closed interval and no second local minimum below the threshold.
# best — the best-fit value.
@dataclasses.dataclass
class Profile:

    name: str
    path: str | None
    grid: list[float]
    chi2: list[float]
    chi2_min: float
    threshold: float
    interval: list[float | None]
    interval_raw: list[float | None]
    open_lo: bool
    open_hi: bool
    n_components: int
    prior: list[float]
    log: bool
    width_frac: float
    half_prior_ok: bool
    unique: bool
    best: float


# Hypotheses
# comparison of the hypotheses of one group — the best chi2 of each hypothesis, the likelihood ratios against the best one (raw, and with the best hypothesis' Birge ratio), and the AIC differences.
# the field names are keys of the fit record.
@dataclasses.dataclass
class HypothesisResult:

    group: str
    best: str
    rows: list[dict]
    note: str


# one row per fit, best chi2 first — delta chi2 to the best, LR = exp(-delta / 2), the Birge-scaled
# LR = exp(-delta / (2 s^2)) with s^2 the best fit's Birge ratio, and AIC = 2 k + chi2 (k free parameters).
def validation_compare_hypotheses(
    group: str,  # group = group (1) - name of the family of physical hypotheses that used the same observations - type str scalar
    fits: Sequence[FitResult],  # fits = fits (mixed units) - parameter estimates and residual sums of squares for the competing hypotheses - type Sequence[FitResult]
    note: str = '',  # note = note (1) - optional context about the measurements or competing fits - type str scalar
) -> (
    HypothesisResult  # return = comparison (1) - likelihood ratios and information-criterion differences among fits of the same data - type HypothesisResult
):
    # The best hypothesis and its relative likelihood are defined only for a nonempty comparison.
    if not fits:
        # Identify the group whose fits are missing.
        raise ValueError(f"{group}: no fitted hypotheses to compare")
    # The smallest sum of squared residuals anchors the relative likelihoods.
    best = min(fits, key=attrgetter("chi2"))
    # The information criterion also counts estimated parameters, so its minimum may belong to a different fit.
    best_aic = min(2 * len(f.theta) + f.chi2 for f in fits)
    birge2_best = best.birge2
    rows = []
    # Present hypotheses in likelihood order while retaining a separate information-criterion comparison.
    for f in sorted(fits, key=attrgetter("chi2")):
        # The excess residual cost gives a likelihood ratio of exp(-delta_chi_squared / 2) under the common Gaussian model.
        delta_chi2 = f.chi2 - best.chi2
        n_params = len(f.theta)
        aic = 2 * n_params + f.chi2
        rows.append({"hypothesis": f.hypothesis, "chi2": f.chi2, "dof": f.dof, "n_params": n_params,
                     "delta_chi2": delta_chi2, "likelihood_ratio": math.exp(-0.5 * delta_chi2),
                     "likelihood_ratio_birge": math.exp(-0.5 * delta_chi2 / birge2_best), "aic": aic,
                     "delta_aic": aic - best_aic})
    # Preserve the group and hypothesis identities alongside both comparisons.
    return HypothesisResult(group=group, best=best.hypothesis, rows=rows, note=note)
