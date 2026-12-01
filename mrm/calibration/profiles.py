"""Determine which physical parameter values remain consistent with a calibration fit."""
from __future__ import annotations

import math
from collections.abc import Sequence
from functools import partial
import numpy as np

from .core import DCHI2_95, FitResult, Profile, solver_local_fit
from .fit_problem import Param, Problem


# Interpolate the crossing between a point outside the accepted region and its neighbor inside.
def _helper_profile_crossing(
    grid: np.ndarray,  # grid = values (parameter units) - ordered values of the scanned physical parameter, shape (samples,) - type np.ndarray
    chi2: np.ndarray,  # chi2 = scores (1) - minimized residual sum of squares along the parameter scan, shape (samples,) - type np.ndarray
    threshold: float,  # threshold = threshold (1) - largest chi-squared included in the confidence region - type float scalar
    outside: int,  # outside = outer (index) - adjacent sample outside the accepted confidence region - type int scalar
    inside: int,  # inside = inner (index) - neighboring sample inside the confidence region - type int scalar
) -> (
    float  # return = boundary (parameter units) - interpolated value of the scanned parameter at the requested score - type float scalar
):
    # Subtract the cutoff from the outer score and the inner score from the cutoff to bracket the crossing.
    excess = chi2[outside] - threshold
    deficit = threshold - chi2[inside]
    # Flat or nonfinite scores cannot give an interpolation slope.
    if not (np.isfinite(excess) and np.isfinite(deficit)) or excess + deficit == 0:
        # Use the observed point inside the confidence region when interpolation is undefined.
        return float(grid[inside])
    # Interpolate along the parameter grid in proportion to the outer excess over the full score change.
    return float(grid[outside] + (grid[inside] - grid[outside]) * excess / (excess + deficit))


# Find each distinct range of physical parameter values allowed by the sampled likelihood.
def helper_profile_regions(
    grid: np.ndarray,  # grid = values (parameter units) - ordered physical parameter values, shape (samples,) - type np.ndarray
    chi2: np.ndarray,  # chi2 = scores (1) - minimized sum of squared residuals at those values, shape (samples,) - type np.ndarray
    threshold: float,  # threshold = cutoff (1) - greatest score included in the parameter's confidence region - type float scalar
) -> list[list[float]]:  # return = regions (parameter units) - lower and upper crossing for each connected accepted interval - type list[list[float]]
    # Each stretch of consecutive accepted samples belongs to a single observed interval.
    indices = np.flatnonzero(np.isfinite(chi2) & (chi2 <= threshold))
    # An empty confidence set cannot justify a tightly identified parameter value.
    if not indices.size:
        return []
    # A gap in the accepted indices marks a measured rejection between two intervals.
    splits = np.flatnonzero(np.diff(indices) > 1) + 1
    regions = []
    # Interpolate an endpoint only when another sampled score brackets the threshold.
    for segment in np.split(indices, splits):
        first, last = int(segment[0]), int(segment[-1])
        # The first sample bounds an interval that extends to the low edge of the scan.
        low = float(grid[0]) if first == 0 else _helper_profile_crossing(grid, chi2, threshold, first - 1, first)
        # The last sample bounds an interval that extends to the high edge of the scan.
        high = float(grid[-1]) if last == len(grid) - 1 else _helper_profile_crossing(grid, chi2, threshold, last + 1, last)
        regions.append([low, high])
    return regions


# Retain the best conditional fit seen at one fixed coordinate, including its nuisance-parameter starting point.
def _cache_profile_point(
    prob: Problem,  # prob = hypothesis (mixed units) - physical parameters, measurement targets and their replica predictions - type Problem
    index: int,  # index = index (1) - location of the held physical parameter in the fit ordering - type int scalar
    points: dict[float, tuple[float, np.ndarray]],  # points = samples (1) - best score and normalized nuisance parameters already found at each fixed coordinate, nuisance arrays of shape (free parameters,) - type dict[float, tuple[float, np.ndarray]]
    max_nfev: int,  # max_nfev = budget (evaluations) - maximum solver evaluations for each local fit - type int scalar
    coordinate: float,  # coordinate = coordinate (1) - normalized value held fixed for this conditional minimization - type float scalar
    start: np.ndarray,  # start = initial (1) - normalized starting values of the remaining parameters, shape (free parameters,) - type np.ndarray
) -> tuple[
    float,  # return[0] = score (1) - sum of squared standardized residuals for this hypothesis - type float scalar
    np.ndarray,  # return[1] = coordinates (1) - normalized values of the free parameters at the minimum, shape (free parameters,) - type np.ndarray
]:
    key = float(coordinate)
    nuisance, score = solver_local_fit(prob, start, fixed_u={index: key}, max_nfev=max_nfev)
    # Several initial nuisance values may converge to different scores at this same fixed coordinate.
    if key not in points or score < points[key][0]:
        points[key] = (score, nuisance.copy())
    return points[key]


# profile likelihood of parameter `name` over its whole prior range (see the module comments).
# `fr` is the best fit of `prob`.
# the coarse grid (`n_grid` points) is walked outwards from the best fit, so the warm starts follow the valley.
# every grid point is also solved once from the second and third local minima (each started at that minimum, without warm starts).
# then each threshold crossing is located by up to `refine` bisection steps.
# each step is a re-optimization of the other parameters (`max_nfev` evaluations each).
def solver_parameter_profile(
    prob: Problem,  # prob = hypothesis (mixed units) - physical parameters, measurement targets and their replica predictions - type Problem
    fr: FitResult,  # fr = fit (mixed units) - unconstrained best fit and alternative local minima for this hypothesis - type FitResult
    name: str,  # name = name (1) - physical parameter to hold fixed during the scan - type str scalar
    *,
    n_grid: int = 13,  # n_grid = count (points) - number of equally spaced normalized values in the initial prior scan - type int scalar
    max_nfev: int = 60,  # max_nfev = budget (evaluations) - maximum solver evaluations for each local fit - type int scalar
    refine: int = 6,  # refine = iterations (1) - maximum bisection rounds per likelihood threshold - type int scalar
) -> (
    Profile  # return = profile (mixed units) - optimized score curve, confidence limits and information about open or disconnected intervals - type Profile
):
    # The scan needs both prior endpoints and a valid number of refinement rounds.
    if n_grid < 2 or refine < 0:
        # A one-point scan cannot show whether either end of a confidence interval is open.
        raise ValueError("a parameter profile needs both prior endpoints and a nonnegative refinement count")
    i = [parameter.name for parameter in prob.params].index(name)
    parameter = prob.params[i]
    u_best = np.array([p.helper_fit_coordinate(fr.theta[p.name]) for p in prob.params])
    others = [k for k in range(len(prob.params)) if k != i]
    points: dict[float, tuple[float, np.ndarray]] = {}        # u_i -> (chi2, u of the other parameters)

    sample_at = partial(_cache_profile_point, prob, i, points, max_nfev)
    # the best fit itself is a point of the profile, so the interval can never collapse below it when a re-optimization with the smaller inner budget stops short of it
    points[float(u_best[i])] = (float(fr.chi2), u_best[others].copy())
    grid_u = np.unique(np.concatenate([np.linspace(0.0, 1.0, n_grid), [u_best[i]]]))
    j0 = int(np.argmin(np.abs(grid_u - u_best[i])))
    # Walk outwards from the best fit in both directions, carrying along the fitted nuisance values.
    for order in (range(j0, grid_u.size), range(j0, -1, -1)):
        u_prev = u_best[others].copy()
        # Each next grid point uses the closest previously solved point on that side as its initial condition.
        for j in order:
            _, u = sample_at(grid_u[j], u_prev)
            # Only free nuisance parameters need a starting vector for the neighboring fit.
            if u.size:
                u_prev = u
    # Repeat the scan from other distinct minima to detect a competing fit branch.
    for m in fr.minima[1:3]:
        um = np.array([p.helper_fit_coordinate(m["theta"][p.name]) for p in prob.params])
        # Compare that starting point at each physical setting on the initial grid.
        for j in range(grid_u.size):
            sample_at(grid_u[j], um[others])
    chi_min = min(min(c for c, _ in points.values()), fr.chi2)
    # Add the one-parameter chi-squared increment to the lowest measured score. The Birge ratio widens a poorly fitting model's interval.
    threshold = chi_min + DCHI2_95 * fr.birge2
    threshold_raw = chi_min + DCHI2_95
    # bisect every crossing of either threshold between neighbouring grid points
    for level in (threshold, threshold_raw):
        # Each round can halve the remaining gap across a threshold crossing.
        for _ in range(refine):
            us = sorted(points)
            cs = [points[u][0] for u in us]
            midpoints = []
            # Adjacent ordered samples bracket any crossing visible at this resolution.
            for a, b in zip(range(len(us) - 1), range(1, len(us))):
                # Refine a pair that straddles the cutoff and still spans more than the normalized coordinate tolerance.
                if (cs[a] <= level) != (cs[b] <= level) and us[b] - us[a] > 1e-4:
                    # The accepted side supplies a physical nuisance starting point for the midpoint fit.
                    inside = a if cs[a] <= level else b
                    # Bisect normalized parameter distance so that a log prior is sampled by ratios.
                    midpoints.append((0.5 * (us[a] + us[b]), points[us[inside]][1]))
            # With no bracket left to refine, further rounds would add no evidence about the interval.
            if not midpoints:
                # The remaining measured brackets already meet the requested resolution.
                break
            # Each new midpoint requires a conditional fit of all the unscanned parameters.
            for um, ustart in midpoints:
                # Retain the unconstrained initial values when there is no fitted nuisance vector to reuse.
                sample_at(um, ustart if ustart.size else u_best[others])
    us = np.array(sorted(points))
    chi = np.array([points[u][0] for u in us])
    grid = np.array([parameter.helper_parameter_value(u) for u in us])
    regions = helper_profile_regions(grid, chi, threshold)
    raw_regions = helper_profile_regions(grid, chi, threshold_raw)
    # Both likelihood cutoffs include the best fit. Missing it leaves no usable uncertainty estimate.
    if not regions or not raw_regions:
        raise ValueError(f"{name}: no finite profile score reached the confidence threshold")
    interval = [regions[0][0], regions[-1][1]]
    interval_raw = [raw_regions[0][0], raw_regions[-1][1]]
    # An accepted sample on a prior boundary means the measurement never closed that end of the interval.
    open_lo, open_hi = bool(chi[0] <= threshold), bool(chi[-1] <= threshold)
    n_components = len(regions)
    # Compare interval width with the declared prior after recovering its endpoints in physical units.
    width_fraction = helper_prior_width_fraction(parameter, interval)
    second_minima = [m for m in fr.minima[1:] if m["chi2"] <= threshold]
    unique = n_components == 1 and not open_lo and not open_hi and not second_minima
    return Profile(name=name, path=parameter.path, grid=grid.tolist(), chi2=chi.tolist(), chi2_min=chi_min,
                   threshold=threshold, interval=interval, interval_raw=interval_raw, open_lo=open_lo,
                   open_hi=open_hi, n_components=n_components, prior=[parameter.lo, parameter.hi], log=parameter.log,
                   width_frac=width_fraction, half_prior_ok=width_fraction <= 0.5, unique=unique, best=fr.theta[name])


# width of `interval` as a fraction of the prior range of `par` (log coordinates for a log parameter).
# when the fit prior is wider than the leaf's declared range (`par.declared_range`), the fraction of the narrower, declared width is returned if it is larger.
# so the widening never makes the rule easier to meet.
def helper_prior_width_fraction(
    par: Param,  # par = parameter (parameter units) - prior limits, physical unit and choice of linear or logarithmic scale - type Param
    interval: Sequence[float],  # interval = interval (parameter units) - lower and upper endpoints of the accepted physical range - type Sequence[float]
) -> (
    float  # return = fraction (1) - accepted width divided by the more restrictive applicable prior width - type float scalar
):
    lo, hi = float(interval[0]), float(interval[1])
    # When bounds were widened for numerical fitting, also compare with the original declared prior.
    ranges = [(par.lo, par.hi)] + ([tuple(par.declared_range)] if par.declared_range is not None else [])
    fractions = []
    # Evaluate the accepted width on every applicable prior scale.
    for a, b in ranges:
        # A log prior measures fractional range by ratios of the physical values.
        if par.log:
            # Divide the log span of the accepted interval by the log span of this prior.
            fractions.append((math.log(max(hi, par.lo)) - math.log(max(lo, par.lo))) / (math.log(b) - math.log(a)))
        else:
            # A linear prior uses the ratio of widths in the parameter's native unit.
            fractions.append((hi - lo) / (b - a))
    return max(fractions)
