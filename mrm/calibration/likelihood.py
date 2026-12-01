"""Compare one predicted measurement with its calibration target in the target's own units."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any
import numpy as np

from mrm.validation.targets_io import Target, io_load_calibration_targets

INTERVAL_WALL_FRAC = 0.005
_NONFINITE_RESIDUAL = 1e3


# every calibration target by id.
# the calibration file is the only target file this package reads.
def io_calibration_targets(
) -> (
    dict[str, Target]  # return = targets (target units) - calibration measurements keyed by their stable identifiers - type dict[str, Target]
):
    return {t.id: t for t in io_load_calibration_targets()}


# Residuals of one target
def _packing_measurement_vector(
    x: Any,  # x = readings (target units) - scalar or ordered observations to fit as a one-dimensional vector - type Any
) -> (
    np.ndarray  # return = readings (target units) - scalar or vector represented in measurement order, shape (observations,) - type np.ndarray
):
    values = np.atleast_1d(np.asarray(x, dtype=float))
    # The fitting code associates one residual with each ordered observation.
    if values.ndim != 1 or not values.size:
        # An empty or higher-dimensional array cannot identify the intended sequence of readings.
        raise ValueError(f"a calibration measurement must be a scalar or a nonempty vector, got shape {values.shape}")
    return values


# number of Gaussian data in a likelihood — the residuals that carry a sigma.
# a sigma-less interval target (CAL-1, CAL-11) is a flat constraint — it gives a residual (zero inside) but no degree of freedom.
def helper_gaussian_point_count(
    targets: Sequence[Target],  # targets = measurements (target units) - calibration observations entering this fit - type Sequence[Target]
) -> (
    int  # return = count (observations) - number of Gaussian measurement residuals used to calculate fit degrees of freedom - type int scalar
):
    count = 0
    # Count the Gaussian readings contributed by each measured quantity.
    for target in targets:
        # A target without a stated standard deviation supplies no Gaussian observation count.
        if target.sigma is None:
            # An interval with no sigma can still impose a wall on the fit.
            continue
        # A curve contributes one reading per measured ordinate.
        if target.kind == "curve":
            count += len(target.value["y"])
        # A set of named quantities contributes one reading for each measured field.
        elif target.kind == "set":
            count += len(target.value)
        # An interval with endpoint uncertainties has a measured lower and upper endpoint.
        elif target.kind == "interval":
            count += 2
        else:
            # A scalar contributes one independent reading to the count.
            count += 1
    return count


# Keep a missing model prediction expensive while preserving the covariance of the measurements that are available.
def _validation_gaussian_residuals(
    target: Target,  # target = measurement (target units) - observed value, measurement uncertainty and target identity - type Target
    prediction: Any,  # prediction = replica (target units) - prediction at the observation points requested by the target - type Any
    observed: np.ndarray,  # observed = readings (target units) - measured values in point order, shape (observations,) - type np.ndarray
    sigmas: Any,  # sigmas = uncertainty (target units) - standard deviation shared by all points or one value per observation - type Any
    common_sigma: float,  # common_sigma = common_error (target units) - standard deviation of the read-off error shared by all curve points - type float scalar
    sigma_scale: float,  # sigma_scale = scale (1) - multiplicative change in every measurement standard deviation - type float scalar
) -> (
    np.ndarray  # return = residuals (1) - weighted prediction errors in measurement order, shape (observations,) - type np.ndarray
):
    sigma = np.asarray(sigmas, dtype=float)
    # A single measurement sigma can describe the uncertainty of all observations on a curve.
    if sigma.ndim == 0:
        sigma = np.full(observed.shape, float(sigma))
    # Each point needs its own valid weight before the squared residuals can be added.
    if sigma.shape != observed.shape or not np.all(np.isfinite(sigma) & (sigma > 0)):
        # Report the target whose uncertainties cannot define a Gaussian objective.
        raise ValueError(f"{target.id}: every measurement needs a finite positive sigma")
    # A shared error component cannot be larger than any point's total standard deviation.
    if common_sigma > np.min(sigma):
        # Such a covariance would require negative independent error variance for that point.
        raise ValueError(f"{target.id}: shared read-off error exceeds a point’s total uncertainty")
    # The fit needs an observed value at every point in the target definition.
    if not np.all(np.isfinite(observed)):
        raise ValueError(f"{target.id}: every observed value must be finite")
    predicted = _packing_measurement_vector(prediction)
    # Each finite prediction must correspond to a specific measurement in order.
    if predicted.shape != observed.shape:
        # Some replicas use a single missing value when the entire curve failed to evaluate.
        if predicted.size == 1 and not np.isfinite(predicted[0]):
            # Give every expected observation the missing-result penalty so the residual vector keeps its size.
            return np.full(observed.shape, _NONFINITE_RESIDUAL / sigma_scale)
        # Broadcasting one finite value across a curve would compare invented readings to measurements.
        raise ValueError(f"{target.id}: prediction shape {predicted.shape} does not match measurement {observed.shape}")
    # Subtract like physical quantities before scaling them relative to the measurement errors.
    difference = predicted - observed
    valid = np.isfinite(difference)
    residual = np.full(observed.shape, _NONFINITE_RESIDUAL)
    # If all readings are missing, there is no observed subset to weight by its covariance.
    if not np.any(valid):
        # Return a finite penalty for each absent value on the same residual scale as other targets.
        return residual / sigma_scale
    # Reusing one reference reading creates correlated errors among the observed points of the curve.
    if common_sigma:
        # Off-diagonal covariance equals the variance of the common error. The diagonal is each point's total variance.
        covariance = np.full((np.count_nonzero(valid), np.count_nonzero(valid)), common_sigma ** 2)
        np.fill_diagonal(covariance, sigma[valid] ** 2)
        # Cholesky factorization supplies the scale and mixing of these correlated errors.
        try:
            factor = np.linalg.cholesky(covariance)
        except np.linalg.LinAlgError as error:
            # A singular or indefinite covariance cannot be used for this likelihood.
            raise ValueError(f"{target.id}: shared read-off error gives a singular or indefinite covariance") from error
        # Solve for whitened residuals on the available observations. Their squared norm equals the correlated chi-squared.
        residual[valid] = np.linalg.solve(factor, difference[valid])
    else:
        # Independent readings are measured in units of their own standard deviations.
        residual[valid] = difference[valid] / sigma[valid]
    # Apply the caller's common uncertainty scale equally to measured and unavailable predictions.
    return residual / sigma_scale


# Compare the replica's reading with the physical quantity the target actually measured.
def validation_target_residuals(
    target: Target,  # target = measurement (target units) - observed value, measurement uncertainty and target identity - type Target
    prediction: Any,  # prediction = replica (target units) - prediction at the observation points requested by the target - type Any
    *,
    sigma_scale: float = 1.0,  # sigma_scale = scale (1) - multiplicative change in every measurement standard deviation - type float scalar
    common_sigma: float | None = None,  # common_sigma = common_error (target units) - standard deviation of the read-off error shared by all curve points - type float | None
) -> (
    np.ndarray  # return = residuals (1) - standardized errors or interval penalties for one target, shape (observations,) - type np.ndarray
):
    # An uncertainty multiplier must be finite and positive to give a meaningful relative weight.
    if not math.isfinite(sigma_scale) or sigma_scale <= 0:
        # Identify the target before attempting division by an invalid uncertainty scale.
        raise ValueError(f"{target.id}: sigma_scale must be finite and positive")
    # An omitted shared-error component gives independent point errors.
    common = 0.0 if common_sigma is None else float(common_sigma)
    # The supplied covariance model describes repeated read-offs of points on a single curve.
    if not math.isfinite(common) or common < 0 or (common and target.kind != "curve"):
        # Other target kinds or invalid magnitudes do not define that model.
        raise ValueError(f"{target.id}: a shared read-off error must be nonnegative and applies only to a curve")
    # An interval without a stated sigma assigns equal cost to every physically allowed value inside its limits.
    if target.kind == "interval" and target.sigma is None:
        low, high = map(float, target.value)
        # Set the penalty width in native units to a fixed fraction of the measured interval.
        wall = INTERVAL_WALL_FRAC * (high - low)
        # A finite positive width is necessary to normalize an excursion outside the interval.
        if not math.isfinite(wall) or wall <= 0:
            # Reject the limits before using the flat-interval penalty.
            raise ValueError(f"{target.id}: interval must have finite increasing limits")
        values = _packing_measurement_vector(prediction)
        # Clipping projects each prediction to the nearest allowed value. Their signed difference vanishes inside.
        distance = values - np.clip(values, low, high)
        # A missing reading has no position within the interval. Give it the same penalty as other unavailable predictions.
        return np.where(np.isfinite(values), distance / wall, _NONFINITE_RESIDUAL) / sigma_scale
    # The remaining target kinds use Gaussian weights and need standard deviations.
    if target.sigma is None:
        # An unknown uncertainty cannot justify a numerical weight for this fit.
        raise ValueError(f"{target.id}: a {target.kind} target without sigma cannot be fitted")
    sigma = target.sigma
    # Named measurements must line up by key before numerical comparison.
    if target.kind == "set":
        keys = sorted(target.value)
        # The prediction must supply exactly the physical quantities that this target measured.
        if not isinstance(prediction, Mapping) or set(prediction) != set(keys):
            # Report the expected names so a missing quantity can be traced back to its replica.
            raise ValueError(f"{target.id}: prediction must supply the measured fields {keys}")
        observed = _packing_measurement_vector([target.value[key] for key in keys])
        prediction = [prediction[key] for key in keys]
        # A mapping of standard deviations uses the same key order as the observations.
        if isinstance(sigma, Mapping):
            sigma = [sigma[key] for key in keys]
    # A curve compares only the ordered ordinates. Its abscissas specify the replica's measurement settings.
    elif target.kind == "curve":
        observed = _packing_measurement_vector(target.value["y"])
    # A scalar or two measured interval endpoints can be compared directly in physical units.
    elif target.kind in ("interval", "scalar"):
        observed = _packing_measurement_vector(target.value)
    else:
        # Identify target formats for which no calibration likelihood has been defined.
        raise ValueError(f"{target.id}: kind {target.kind!r} is not fitted here")
    return _validation_gaussian_residuals(target, prediction, observed, sigma, common, sigma_scale)
