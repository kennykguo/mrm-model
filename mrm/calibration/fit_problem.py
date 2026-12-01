"""Describe one fixed physical hypothesis and convert optimizer coordinates to physical inputs."""
from __future__ import annotations

import dataclasses
from functools import partial
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from mrm.validation.targets_io import Target
from .likelihood import validation_target_residuals

_CACHE_MAX_ENTRIES = 20_000


# Parameters
# one free fit parameter and its prior information.
# `name` identifies it in the fit.
# `path` names a preset leaf, or is None for a nuisance.
# lo, hi, and start use the leaf's own unit.
# `log` selects log coordinates for fitting and interval widths.
# `declared_prior=False` means bounds were invented for fitting, so their width cannot justify a calibrated label.
# `declared_range` retains a narrower original range when fit bounds were widened.
# `role` separates written leaves from nuisances fitted only to describe the measurement.
@dataclasses.dataclass(frozen=True)
class Param:

    name: str
    path: str | None
    lo: float
    hi: float
    start: float
    unit: str = ""
    log: bool = False
    role: str = "leaf"
    prior_source: str = ""
    declared_prior: bool = True
    declared_range: tuple[float, float] | None = None

    # Verify that the prior can be used as a finite parameter coordinate before fitting any measurements.
    def __post_init__(
        self: Param,  # self = parameter (parameter units) - prior limits, starting value and physical or nuisance role - type Param
    ) -> (
        None  # return = none (1) - validates the prior, starting value and parameter role - type None
    ):
        # A normalized optimizer axis requires two finite, ordered physical endpoints.
        if not (math.isfinite(self.lo) and math.isfinite(self.hi) and self.hi > self.lo):
            # A zero or reversed span cannot map input values into coordinates.
            raise ValueError(f"{self.name}: prior range must have hi > lo")
        # A stated device range is retained separately when fitting uses a wider search interval.
        if self.declared_range is not None and not (all(map(math.isfinite, self.declared_range)) and self.declared_range[1] > self.declared_range[0]):
            # An invalid declared span would give a misleading fraction of prior width.
            raise ValueError(f"{self.name}: declared range must have hi > lo")
        # Every free axis must supply a usable starting coordinate.
        if not math.isfinite(self.start):
            # Name the parameter whose start cannot be evaluated.
            raise ValueError(f"{self.name}: the starting value must be finite")
        # Positive scale parameters use logarithms of the start and all applicable endpoints.
        if self.log and min(self.lo, self.start, *(self.declared_range or ())) <= 0:
            # A nonpositive value has no finite natural logarithm for the fit.
            raise ValueError(f"{self.name}: a log parameter needs a positive range")
        # A fitted device leaf may be written to a preset. A nuisance parameter only describes the measurement.
        if self.role not in ("leaf", "nuisance"):
            # Reject unknown roles before deciding which estimates to carry into the device.
            raise ValueError(f"{self.name}: role must be leaf or nuisance")

    # normalized coordinate in [0, 1] of the prior range (log coordinates for a log parameter).
    def helper_fit_coordinate(
        self: Param,  # self = parameter (parameter units) - prior limits, starting value and physical or nuisance role - type Param
        x: float,  # x = value (parameter units) - physical parameter value to express relative to its prior - type float scalar
    ) -> (
        float  # return = coordinate (1) - physical value relative to the linear or logarithmic prior - type float scalar
    ):
        # Equal intervals of a log coordinate represent equal ratios of the physical value.
        if self.log:
            # Divide the log displacement above the lower endpoint by the full log span.
            return (math.log(x) - math.log(self.lo)) / (math.log(self.hi) - math.log(self.lo))
        # A linear coordinate is the fraction of the physical interval above its lower bound.
        return (x - self.lo) / (self.hi - self.lo)

    # the parameter value (its own unit) at normalized coordinate u, clipped to the prior range.
    def helper_parameter_value(
        self: Param,  # self = parameter (parameter units) - prior limits, starting value and physical or nuisance role - type Param
        u: float,  # u = coordinate (1) - normalized position between the lower and upper prior bounds - type float scalar
    ) -> (
        float  # return = value (parameter units) - physical value at the bounded optimizer coordinate - type float scalar
    ):
        u = min(max(float(u), 0.0), 1.0)
        # Positive scale parameters need the inverse of the logarithmic prior transform.
        if self.log:
            # Interpolate the endpoint logarithms and exponentiate back into physical units.
            x = math.exp(math.log(self.lo) + u * (math.log(self.hi) - math.log(self.lo)))
        else:
            # A linear parameter uses ordinary interpolation in its native units.
            x = self.lo + u * (self.hi - self.lo)
        return float(min(max(x, self.lo), self.hi))


# Problem, fit and profile
# one hypothesis with parameters, targets, and a prediction function.
# `predict` maps parameter names to target predictions.
# `constraint` adds penalty or prior residuals.
# `derived` records other quantities at the fit.
# `starts` lists initial values, with missing entries taken from Param.start.
# `common_sigma` specifies a shared error for each affected curve target.
# `fixed` records assumptions.
# n_evals counts prediction cache misses.
@dataclasses.dataclass
class Problem:

    group: str
    hypothesis: str
    params: list[Param]
    targets: list[Target]
    predict: Callable[[dict[str, float]], dict[str, Any]]
    fixed: dict[str, Any] = dataclasses.field(default_factory=dict)
    starts: list[dict[str, float]] = dataclasses.field(default_factory=list)
    constraint: Callable[[dict[str, float]], np.ndarray] | None = None
    derived: Callable[[dict[str, float]], dict[str, Any]] | None = None
    common_sigma: dict[str, float] = dataclasses.field(default_factory=dict)
    n_evals: int = 0
    _cache: dict = dataclasses.field(default_factory=dict, repr=False)

    # {param name — value} from normalized coordinates.
    # with `fixed_u` ({param index — u}), `u` holds only the other parameters, in order (a profile holds one parameter fixed).
    def packing_fit_parameters(
        self: Problem,  # self = hypothesis (mixed units) - physical parameters, measurement targets and their replica predictions - type Problem
        u: Sequence[float],  # u = coordinates (1) - ordered normalized values of the parameters that remain free - type Sequence[float]
        fixed_u: Mapping[int, float] | None = None,  # fixed_u = held (1) - parameter indices with their fixed normalized coordinates in a conditional fit - type Mapping[int, float] | None
    ) -> (
        dict[str, float]  # return = parameters (parameter units) - complete named parameter values including any held coordinates - type dict[str, float]
    ):
        u = list(u)
        held = set(fixed_u or ())
        # Every axis must appear exactly once as either free or held in this parameter ordering.
        if not held.issubset(range(len(self.params))) or len(u) + len(held) != len(self.params):
            # Reject partial vectors so a measurement is never evaluated with a silently omitted physical input.
            raise ValueError("supply one normalized value for each free parameter and valid indices for held parameters")
        # A conditional problem must reinsert held values before evaluating the full physical model.
        if fixed_u:
            full, k = [], 0
            # Traverse the original order that the replica associates with the named parameters.
            for i in range(len(self.params)):
                # A profile holds this coordinate fixed while fitting the remaining axes.
                if i in fixed_u:
                    full.append(fixed_u[i])
                else:
                    # Consume a free coordinate only when an axis has not been held fixed.
                    full.append(u[k])
                    k += 1
            u = full
        return {p.name: p.helper_parameter_value(ui) for p, ui in zip(self.params, u)}

    # Reuse a replica only for identical physical inputs, including small values expressed in SI units.
    def cache_fit_predictions(
        self: Problem,  # self = hypothesis (mixed units) - physical parameters, measurement targets and their replica predictions - type Problem
        theta: Mapping[str, float],  # theta = parameters (parameter units) - physical values supplied to this hypothesis by parameter name - type Mapping[str, float]
    ) -> (
        dict[str, Any]  # return = predictions (target units) - replica output by target ID at these exact physical values - type dict[str, Any]
    ):
        key = tuple(sorted((name, float(value)) for name, value in theta.items()))
        # A matched tuple represents the same physical inputs, including small inputs in SI units.
        if key in self._cache:
            # Reuse the measured replica result without a new numerical evaluation.
            return self._cache[key]
        self.n_evals += 1
        prediction = self.predict(dict(theta))
        # Bound memory when many distinct parameter combinations have been visited.
        if len(self._cache) >= _CACHE_MAX_ENTRIES:
            self._cache.clear()
        self._cache[key] = prediction
        # Return the result of this evaluation even when it started a new cache.
        return prediction

    # the stacked residuals of every target (and of the constraint, unless `with_constraint` is False).
    def validation_fit_residuals(
        self: Problem,  # self = hypothesis (mixed units) - physical parameters, measurement targets and their replica predictions - type Problem
        theta: Mapping[str, float],  # theta = parameters (parameter units) - physical values supplied to this hypothesis by parameter name - type Mapping[str, float]
        *,
        with_constraint: bool = True,  # with_constraint = include (1) - whether to include nuisance priors and physical constraints in the objective - type bool scalar
    ) -> (
        np.ndarray  # return = residuals (1) - concatenated measurement and optional constraint residuals, shape (residuals,) - type np.ndarray
    ):
        pred = self.cache_fit_predictions(theta)
        r = [validation_target_residuals(t, pred[t.id], common_sigma=self.common_sigma.get(t.id)) for t in self.targets]
        # A nuisance prior or other physical constraint contributes only when the caller requests the full objective.
        if with_constraint and self.constraint is not None:
            r.append(np.atleast_1d(np.asarray(self.constraint(dict(theta)), dtype=float)))
        return np.concatenate(r)

    # sum of squares of every residual, the constraint residuals included.
    def validation_chi_squared(
        self: Problem,  # self = hypothesis (mixed units) - physical parameters, measurement targets and their replica predictions - type Problem
        theta: Mapping[str, float],  # theta = parameters (parameter units) - physical values supplied to this hypothesis by parameter name - type Mapping[str, float]
    ) -> (
        float  # return = score (1) - sum of squared standardized residuals for this hypothesis - type float scalar
    ):
        r = self.validation_fit_residuals(theta)
        # Squaring and summing the standardized residuals gives the chi-squared objective.
        return float(r @ r)


# Apply the original replica, constraint or derived measurement with the chosen parameters held constant.
def _helper_conditional_response(
    function: Callable,  # function = replica (mixed units) - original prediction, constraint or derived calculation of the full hypothesis - type Callable
    fixed: Mapping[str, float],  # fixed = held (parameter units) - parameter values fixed during the conditional evaluation - type Mapping[str, float]
    free: Mapping[str, float],  # free = estimated (parameter units) - remaining values supplied by the current fit - type Mapping[str, float]
) -> (
    Any  # return = prediction (output units) - original calculation evaluated at the matched free and held physical values - type Any
):
    # Insert held values last so a caller cannot change them through the free-parameter mapping.
    return function({**free, **fixed})


# the same likelihood with some parameters held at given values (a conditional fit).
# Example — one alternative's own leaf refitted with every other leaf at the nominal fit, as the calibrated preset composes its worlds.
def assembly_conditional_problem(
    prob: Problem,  # prob = hypothesis (mixed units) - physical parameters, measurement targets and their replica predictions - type Problem
    fixed: Mapping[str, float],  # fixed = held (parameter units) - parameter values fixed during the conditional evaluation - type Mapping[str, float]
    *,
    hypothesis: str | None = None,  # hypothesis = label (1) - optional name for the conditional fit in the saved record - type str | None
) -> (
    Problem  # return = conditional (mixed units) - same likelihood with selected physical parameter values fixed - type Problem
):
    fixed = {k: float(v) for k, v in fixed.items()}
    params = [p for p in prob.params if p.name not in fixed]

    predict = partial(_helper_conditional_response, prob.predict, fixed)
    # A restricted problem inherits any constraint evaluated with the same held quantities.
    constraint = None if prob.constraint is None else partial(_helper_conditional_response, prob.constraint, fixed)
    # Derived physical outputs must use the same fixed values as the measurement replica.
    derived = None if prob.derived is None else partial(_helper_conditional_response, prob.derived, fixed)
    return Problem(group=prob.group, hypothesis=hypothesis or f"{prob.hypothesis} | held {sorted(fixed)}",
                   params=params, targets=prob.targets, predict=predict, fixed={**prob.fixed, **fixed},
                   starts=[{k: v for k, v in s.items() if k not in fixed} for s in prob.starts],
                   constraint=constraint, derived=derived, common_sigma=dict(prob.common_sigma))
