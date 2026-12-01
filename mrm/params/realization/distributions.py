# Convert between a world's probability rank and the physical value in its device preset.
from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import truncnorm


# Find the peak of the triangular density in the units of its two endpoints.
def _helper_triangular_peak(
    fields: Mapping,  # fields = entry (field units) - numeric uncertainty declaration - type Mapping
    low: float,  # low = lower (field units) - smallest value in the interval - type float scalar
    high: float,  # high = upper (field units) - largest value in the interval - type float scalar
) -> float:  # return = peak (field units) - value of greatest probability density - type float scalar
    nominal = fields.get("nominal")
    # Without a specified peak the distribution is symmetric about the midpoint.
    return float(nominal) if nominal is not None else 0.5 * (low + high)


# Express the preset's truncation endpoints in standard deviations on the underlying normal axis.
def _helper_normal_limits(
    fields: Mapping,  # fields = entry (field units) - preset with lower and upper truncation limits - type Mapping
    center: float,  # center = center (field units) - normal mean or lognormal median - type float scalar
    sigma: float,  # sigma = spread (native or log units) - positive standard deviation on the normal axis - type float scalar
    lognormal: bool,  # lognormal = multiplicative (1) - whether the physical value is an exponential - type bool scalar
) -> tuple[
    float,  # return[0] = lower (1) - lower limit on the standard normal axis - type float scalar
    float,  # return[1] = upper (1) - upper limit on the standard normal axis - type float scalar
]:
    low, high = fields["truncate"]
    # Inverting x = center * exp(sigma*z) turns a positive endpoint into a normal coordinate z.
    if lognormal:
        # A nonpositive lower limit leaves the whole lower lognormal tail in the distribution.
        lower = (math.log(low) - math.log(center)) / sigma if low > 0 else -math.inf
        upper = (math.log(high) - math.log(center)) / sigma
        # Both limits now use the standard normal scale.
        return (lower,
                upper)
    # For x = center + sigma*z, subtract the center and divide by one standard deviation.
    return ((low - center) / sigma,
            (high - center) / sigma)


# Draw the requested percentile of each numeric uncertainty entry, in its native device units.
# axes - B = number of worlds.
def helper_uncertainty_quantile(
    fields: Mapping,  # fields = entry (field units) - distribution parameters and optional bounds - type Mapping
    kind: str,  # kind = family (1) - interval or dist as declared by the device - type str scalar
    u: np.ndarray,  # u = probability (1) - cumulative probability assigned to each world - type float64 ndarray, shape (B,)
) -> np.ndarray:  # return = values (field units) - one physical draw per world - type float64 ndarray, shape (B,)
    # Bounded intervals specify two endpoints and a probability law between them.
    if kind == "interval":
        low, high = float(fields["low"]), float(fields["high"])
        distribution = fields.get("dist", "uniform")
        # Equal distances on a linear axis have equal probability under a uniform density.
        if distribution == "uniform":
            return low + (high - low) * u
        # A log-uniform distribution has equal probability per logarithmic interval.
        if distribution == "loguniform":
            return np.exp(np.log(low) + (np.log(high) - np.log(low)) * u)
        peak = _helper_triangular_peak(fields, low, high)
        # The area left of the peak is its fraction of the base width. A collapsed interval gives one value.
        threshold = (peak - low) / (high - low) if high > low else 0.5
        # On each side the area under a straight density grows quadratically with distance from its endpoint.
        return np.where(u < threshold, low + np.sqrt(u * (high - low) * (peak - low)),
                        high - np.sqrt((1 - u) * (high - low) * (high - peak)))
    center, sigma = float(fields["mean"]), float(fields["sigma"])
    # Every rank of a zero-width distribution refers to its center.
    if sigma == 0:
        return np.full_like(u, center, dtype=float)
    lognormal = fields.get("dist", "normal") == "lognormal"
    # The truncated-normal quantile conditions on mass inside the bounds, including tiny tails.
    if fields.get("truncate") is not None:
        lower, upper = _helper_normal_limits(fields, center, sigma, lognormal)
        z = truncnorm.ppf(u, lower, upper)
    else:
        # World generators supply interior ranks. Bound an explicit endpoint to give it a finite draw.
        z = ndtri(np.clip(u, 1e-300, 1 - 1e-16))
    # In a lognormal entry the field called mean is the median, and sigma is the spread of log(x).
    if lognormal:
        return center * np.exp(sigma * z)
    # Scaling a standard normal by sigma and shifting it gives the requested normal distribution.
    return center + sigma * z


# Recover the cumulative probability of a physical input for a sensitivity experiment.
def helper_uncertainty_rank(
    fields: Mapping,  # fields = entry (field units) - distribution parameters and optional bounds - type Mapping
    kind: str,  # kind = family (1) - interval or dist as declared by the device - type str scalar
    value: float,  # value = input (field units) - physical value to reproduce with a world draw - type float scalar
) -> float:  # return = probability (1) - cumulative probability or the midpoint rank of a constant - type float scalar
    # Bounded intervals assign a rank only to values between their two endpoints.
    if kind == "interval":
        low, high = float(fields["low"]), float(fields["high"])
        # A sensitivity experiment cannot reproduce an input outside this distribution.
        if not low <= value <= high:
            raise ValueError(f"value {value} outside [{low}, {high}]")
        # All ranks select the same value for a collapsed interval.
        if low == high:
            return 0.5
        distribution = fields.get("dist", "uniform")
        # A uniform rank is the fraction of the full interval below the value.
        if distribution == "uniform":
            return (value - low) / (high - low)
        # For log-uniform data measure the same fraction on a logarithmic axis.
        if distribution == "loguniform":
            return (math.log(value) - math.log(low)) / (math.log(high) - math.log(low))
        peak = _helper_triangular_peak(fields, low, high)
        # Integrating the rising linear density gives the area of a triangle.
        if value < peak:
            return (value - low) ** 2 / ((high - low) * (peak - low))
        # Above the peak subtract the upper triangle. A peak at the upper endpoint has rank one there.
        return 1.0 - (high - value) ** 2 / ((high - low) * (high - peak)) if high > peak else 1.0
    center, sigma = float(fields["mean"]), float(fields["sigma"])
    # A distribution with zero spread has one reachable value and no unique rank for it.
    if sigma == 0:
        # No random seed can move a constant input.
        if value != center:
            raise ValueError(f"value {value} differs from the fixed value {center}")
        # A central rank reproduces the constant in a sensitivity design.
        return 0.5
    lognormal = fields.get("dist", "normal") == "lognormal"
    # A lognormal variable lives on the positive half-axis.
    if lognormal and value <= 0:
        raise ValueError(f"lognormal value {value} must be positive")
    # Undo the shift on a linear or logarithmic axis before evaluating normal probability.
    z = (math.log(value) - math.log(center)) / sigma if lognormal else (value - center) / sigma
    # A truncated world can reach only values inside the physical limits specified by the preset.
    if fields.get("truncate") is not None:
        low, high = fields["truncate"]
        # Endpoints are valid, but a value beyond them cannot be recovered by drawing a different rank.
        if not low <= value <= high:
            raise ValueError(f"value {value} outside [{low}, {high}]")
        lower, upper = _helper_normal_limits(fields, center, sigma, lognormal)
        # The conditional CDF retains precision when both endpoints lie deep in the same normal tail.
        return float(truncnorm.cdf(z, lower, upper))
    # Every standard-normal value is reachable before truncation.
    return float(ndtr(z))
