# Compare a simulated measurement against the recorded tolerance in its native units.
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from mrm.validation.target_measurements.types import (
    Evaluation,
    Target,
    _validation_is_number,
)


# evaluation
# slide-10 aggressor temperature in degC — T(t) = T_max - dT * |sin(pi * (t - t0) / P)|.
# inputs — `t_s` time (s), `t_max_c` peak temperature (degC), `delta_t_k` swing dT (K), `period_s` P (s), `t0_s` time of a cusp (s).
# Peak |dT/dt| = pi * dT / P and mean |dT/dt| = 2 * dT / P.
# Source — docs/research/01_lightmatter_public.md, item D7 (the 808 degC/s definition), and its 'Verification log', row 5 (a fit to the LM26-S slide-10 trace, 0.34 degC rms).
def physics_rectified_sine(
    t_s: Any,  # t_s = t (s) - sample times of the trajectory - type float or array-like of any shape
    t_max_c: float,  # t_max_c = T_max (degC) - peak aggressor temperature - type float
    delta_t_k: float,  # delta_t_k = dT (K) - temperature swing below the peak - type float
    period_s: float,  # period_s = P (s) - period of the rectified sine - type float
    t0_s: float = 0.0,  # t0_s = t0 (s) - time of a cusp - type float
) -> np.ndarray:  # return = T (degC) - aggressor temperature at each sample time, with the shape of t_s - type float64 ndarray
    # t is the sample time in seconds as a float array.
    t = np.asarray(t_s, dtype=float)
    # T(t) = T_max - dT * |sin(pi * (t - t0) / P)|, so each cusp at t0 + k P is at the peak temperature.
    return t_max_c - delta_t_k * np.abs(np.sin(np.pi * (t - t0_s) / period_s))


# the target value as an array (a curve's y list), or None for a kind that has no single array.
def _helper_target_array(
    target: Target,  # target = entry (target unit) - target whose value is read in its printed unit - type Target
) -> np.ndarray | None:  # return = value (target unit) - target value as floats in the value's shape, or None for a kind without a single array - type float64 ndarray or None
    v = target.value
    # a curve prediction supplies only y values, so the target array is the curve's y list.
    if target.kind == "curve":
        return np.asarray(v["y"], dtype=float)
    # scalar and inequality values are single numbers.
    if target.kind in ("scalar", "inequality"):
        return np.asarray(v, dtype=float)
    # interval and band values are [lo, hi] pairs.
    if target.kind in ("interval", "band"):
        return np.asarray(v, dtype=float)
    return None


# |residual| / sigma for a single numeric sigma.
# None when sigma is absent, non-positive or not a scalar.
def _helper_z_score(
    residual: float | None,  # residual = r (target unit) - size of the miss of the prediction, or None when undefined - type float or None
    sigma: Any,  # sigma = sigma (target unit) - one standard deviation of the target value as a number, list, mapping or None - type Any
) -> float | None:  # return = z (1) - |r| / sigma, or None when sigma is not one positive number - type float or None
    # a z score needs a residual and a single positive standard deviation.
    if residual is None or not _validation_is_number(sigma) or float(sigma) <= 0:
        return None
    # z = |r| / sigma - the miss in standard deviations of the target value.
    return abs(residual) / float(sigma)


# largest |r_i| / sigma_i over the elements, with sigma a scalar, a list matching `resid`, or a mapping matching `keys` (kind `set`).
# None when sigma cannot be aligned with the residuals or is not positive.
def _helper_max_z_score(
    resid: np.ndarray,  # resid = r (target unit) - prediction minus target value for each compared element, any shape - type float64 ndarray
    sigma: Any,  # sigma = sigma (target unit) - standard deviation as a scalar, a list matching resid, or a mapping matching keys - type Any
    keys: Sequence[str] | None = None,  # keys = keys (1) - set keys in the order of resid, or None for kinds other than set - type Sequence[str] or None
) -> float | None:  # return = z_max (1) - largest |r_i| / sigma_i, or None when sigma cannot be aligned or is not positive - type float or None
    # a target without sigma has no z score.
    if sigma is None:
        return None
    # a scalar sigma applies to every element.
    if _validation_is_number(sigma):
        s = np.full(resid.shape, float(sigma))
    elif keys is not None and isinstance(sigma, Mapping) and set(sigma) == set(keys):
        # a set sigma mapping aligns with the residuals through the set keys.
        s = np.array([float(sigma[k]) for k in keys])
    elif isinstance(sigma, (list, tuple)) and len(sigma) == resid.size and all(_validation_is_number(v) for v in sigma):
        # a numeric sigma list aligns element by element with the residuals.
        s = np.asarray(sigma, dtype=float).reshape(resid.shape)
    else:
        # any other sigma cannot be aligned with the residuals.
        return None
    # a zero or negative sigma cannot normalize a residual.
    if np.any(s <= 0):
        return None
    # z_max = max_i |r_i| / sigma_i over the compared elements.
    return float(np.max(np.abs(resid) / s))


# true if every numeric leaf of a prediction (scalar, sequence, ndarray, mapping) is finite.
def _validation_all_finite(
    x: Any,  # x = prediction (target unit) - scalar, sequence, ndarray or nested mapping of predicted values - type Any
) -> bool:  # return = finite (1) - whether every numeric leaf is finite - type bool
    # a mapping prediction is finite when each of its values is.
    if isinstance(x, Mapping):
        return all(_validation_all_finite(v) for v in x.values())
    # a leaf that numpy cannot read as floats is left to the shape checks of the scorer.
    try:
        arr = np.asarray(x, dtype=float)
    except (TypeError, ValueError):
        return True                     # non-numeric leaves are checked by the shape logic of validation_score_prediction()
    return bool(np.all(np.isfinite(arr)))


# build the evaluation of this target, deriving the level from passed and the z score from the scalar sigma by default.
def _assembly_evaluation(
    target: Target,  # target = entry (target unit) - target whose id and sigma the evaluation records - type Target
    scored: bool,  # scored = scored (1) - whether the comparison counts toward the scored result - type bool
    passed: bool,  # passed = passed (1) - whether the prediction meets the tolerance - type bool
    resid: float | None,  # resid = miss (target unit) - size of the miss, zero inside an allowed region, or None - type float or None
    detail: str,  # detail = detail (1) - readable summary of the comparison - type str
    level: str | None = None,  # level = level (1) - explicit pass level, or None to derive pass or fail from passed - type str or None
    z: float | None = None,  # z = z (1) - largest sigma-normalized residual from the caller, or None to use the scalar sigma - type float or None
) -> Evaluation:  # return = evaluation (1) - comparison result for this target - type Evaluation
    # without an explicit level, the pass flag selects pass or fail.
    result_level = level if level is not None else ("pass" if passed else "fail")
    # an aligned z score from the caller takes precedence over the scalar-sigma z score of the miss.
    return Evaluation(target.id, scored, passed, result_level, resid,
                      z if z is not None else _helper_z_score(resid, target.sigma), detail)


# distance of a predicted [min, max] pair outside the widened band, zero inside it.
def _helper_band_excess(
    p0: float,  # p0 = min (target unit) - lower end of the predicted band - type float
    p1: float,  # p1 = max (target unit) - upper end of the predicted band - type float
    lo: float,  # lo = lower limit (target unit) - lower end of the widened band - type float
    hi: float,  # hi = upper limit (target unit) - upper end of the widened band - type float
) -> float:  # return = excess (target unit) - largest distance of either end outside the widened band - type float
    # the larger overshoot of either end sets the miss, and a band inside the limits misses by 0.
    return float(max(lo - p0, p1 - hi, 0.0))


# score one prediction against one target with the tolerance fixed in the target file.
# Prediction shapes by tolerance kind (units are the target's `unit`) —
# `abs`/`rel` — same shape as the value (scalar, the curve's y list, or a mapping for kind `set`).
# pass if |pred - value| <= tol (abs) or <= tol * |value| (rel), element-wise.
# `interval` — a scalar or an array (for example a sampled range).
# pass if every element is in [lo, hi].
# `inequality` — a scalar or array.
# pass if every element satisfies `op value`.
# with `hard_value`, a prediction between value and hard_value is a "soft_fail".
# `band` — [min, max] of the predicted signal (min <= max).
# pass if lo - slack <= min and max <= hi + slack.
# with `either_sign: true` (the source's sign convention is unpublished) the mirrored band [-hi, -lo] is accepted as well.
# `rms_abs` — for kind `parametric` a mapping {"t_s" — times, "y" — predicted degC-equivalent}, with t_s = 0 at a cusp of the rectified sine (t0_s).
# for a curve, the y list.
# Pass if rms(pred - target) <= value.
# `contour_asymmetry` — a mapping {"below_peak_k" — [...], "above_peak_k" — [...]}.
# pass if every offset is within `abs` and every level shows the required asymmetry.
# `none`/`pending` — not scored.
# `max_abs_residual` is the size of the miss in the target's unit — the largest |pred - value| (abs, rel), the distance outside the allowed range (interval, band, inequality. 0 when inside), the rms (rms_abs) or the largest offset error (contour_asymmetry).
# `z` is the largest |residual_i| / sigma_i where sigma aligns with the value (scalar, list or mapping), else None.
# a non-finite prediction (NaN or inf) is a "fail", never a pass.
def validation_score_prediction(
    target: Target,  # target = entry (target unit) - target with its value, sigma, unit and fixed tolerance - type Target
    prediction: Any,  # prediction = y_pred (target unit) - replica prediction for the tolerance kind - type scalar, array-like of the required shape, or mapping
) -> Evaluation:  # return = evaluation (1) - pass level, size of the miss, z score and detail for this target - type Evaluation
    tolerance = target.tolerance
    kind = tolerance.get("kind")
    scored = target.validation_scored
    # none and pending tolerances have no acceptance rule, so the comparison is not scored.
    if kind in ("none", "pending"):
        return Evaluation(target.id, False, None, "not_scored", None, None, f"tolerance {kind}")
    # a non-finite prediction is a fail, never a pass.
    if not _validation_all_finite(prediction):
        return Evaluation(target.id, scored, False, "fail", None, None, "non-finite prediction (replica failed?)")

    if kind in ("abs", "rel"):
        # abs and rel compare each predicted element with the matching target element, and only a set carries keys.
        keys: list[str] | None = None
        if target.kind == "set":
            # a set is compared key by key in the order of its value mapping.
            keys = list(target.value)
            # a prediction with other keys cannot be aligned with the set.
            if not isinstance(prediction, Mapping) or set(prediction) != set(keys):
                raise ValueError(f"{target.id}: prediction must be a mapping with keys {keys}")
            expected = np.array([float(target.value[k]) for k in keys])
            predicted = np.array([float(prediction[k]) for k in keys])
        else:
            # other kinds compare arrays in the shape of the target value.
            expected = _helper_target_array(target)
            # a kind without a single value array cannot use an element-wise tolerance.
            if expected is None:
                raise ValueError(f"{target.id}: kind {target.kind} cannot be scored with {kind}")
            predicted = np.asarray(prediction, dtype=float)
            # an element-wise comparison needs the prediction in the target's shape.
            if predicted.shape != expected.shape:
                raise ValueError(f"{target.id}: prediction shape {predicted.shape} != target shape {expected.shape}")
        # r = pred - value for each element.
        resid = np.atleast_1d(predicted - expected)
        # rel scales the tolerance by |value| for each element, while abs uses the tolerance directly.
        allowed = float(tolerance["value"]) * (np.abs(np.atleast_1d(expected)) if kind == "rel" else 1.0)
        worst = float(np.max(np.abs(resid)))
        passed = bool(np.all(np.abs(resid) <= allowed))
        # the z score aligns sigma with the elements, or with the set keys.
        return _assembly_evaluation(target, scored, passed, worst, f"max |pred - value| = {worst:.4g} {target.unit}",
                                    z=_helper_max_z_score(resid, target.sigma, keys))

    if kind == "interval":
        # an interval prediction may be a scalar or a sampled range, and every element must lie in [lo, hi].
        predicted = np.atleast_1d(np.asarray(prediction, dtype=float))
        # an empty prediction has no element to place in the interval.
        if predicted.size == 0:
            raise ValueError(f"{target.id}: empty prediction")
        lo, hi = float(tolerance["lo"]), float(tolerance["hi"])
        # the miss is the largest distance outside [lo, hi], and it is negative when every element is inside.
        excess = float(np.max(np.maximum(lo - predicted, predicted - hi)))
        passed = bool(np.all((predicted >= lo) & (predicted <= hi)))
        # the residual is zero inside the interval.
        return _assembly_evaluation(target, scored, passed, max(excess, 0.0),
                                    f"prediction range [{predicted.min():.4g}, {predicted.max():.4g}] "
                                    f"against [{lo:.4g}, {hi:.4g}]")

    if kind == "inequality":
        # an inequality prediction may be a scalar or an array, and every element must satisfy op value.
        predicted = np.atleast_1d(np.asarray(prediction, dtype=float))
        # an empty prediction has no element to test against the bound.
        if predicted.size == 0:
            raise ValueError(f"{target.id}: empty prediction")
        op, v = tolerance["op"], float(tolerance["value"])
        # the worst element is the minimum for a lower bound and the maximum for an upper bound.
        worst = float(predicted.min() if op == ">=" else predicted.max())
        # every element satisfies the bound exactly when the worst element does.
        ok = worst >= v if op == ">=" else worst <= v
        # a met bound passes, and a missed bound fails unless a hard limit allows a soft fail.
        level = "pass" if ok else "fail"
        # with hard_value, a prediction between value and hard_value is a soft fail.
        if not ok and "hard_value" in tolerance:
            hard_value = float(tolerance["hard_value"])
            # the worst element on the passing side of hard_value makes the miss a soft fail.
            level = "soft_fail" if (worst >= hard_value if op == ">=" else worst <= hard_value) else "fail"
        # the margin is positive inside the bound and negative when the bound is violated.
        margin = (worst - v) if op == ">=" else (v - worst)          # > 0 - inside, < 0 - violated
        # the residual is the size of the violation, zero when the bound holds, and the detail keeps the signed margin.
        return Evaluation(target.id, scored, ok, level, max(-margin, 0.0), None,
                          f"worst prediction {worst:.4g} {op} {v:.4g} (margin {margin:+.4g} {target.unit})")

    if kind == "band":
        # a band prediction is the [min, max] of the predicted signal.
        predicted = np.asarray(prediction, dtype=float).ravel()
        # the band test needs exactly a minimum and a maximum in order.
        if predicted.size != 2 or predicted[0] > predicted[1]:
            raise ValueError(f"{target.id}: band prediction must be [min, max] with min <= max")
        # the allowed band widens by slack on both sides, lo - slack <= min and max <= hi + slack.
        lo = float(tolerance["lo"]) - float(tolerance["slack"])
        hi = float(tolerance["hi"]) + float(tolerance["slack"])

        excess, mirrored = _helper_band_excess(predicted[0], predicted[1], lo, hi), False
        # with either_sign, the mirrored band [-hi, -lo] is accepted because the source's sign convention is unpublished.
        if excess > 0.0 and tolerance.get("either_sign", False):
            mirrored_excess = _helper_band_excess(-predicted[1], -predicted[0], lo, hi)
            # the mirrored band is used when it misses by less.
            if mirrored_excess < excess:
                excess, mirrored = mirrored_excess, True
        passed = excess == 0.0
        # the detail marks a match of the mirrored band.
        return _assembly_evaluation(target, scored, passed, excess,
                       f"predicted band [{predicted[0]:.4g}, {predicted[1]:.4g}]{' (mirrored)' if mirrored else ''} "
                       f"within [{lo:.4g}, {hi:.4g}]")

    if kind == "rms_abs":
        # rms_abs compares a whole trajectory, and a parametric target is the rectified sine at the prediction's own times.
        if target.kind == "parametric":
            # the prediction must supply both its times and its values.
            if not isinstance(prediction, Mapping) or not {"t_s", "y"} <= set(prediction):
                raise ValueError(f"{target.id}: parametric prediction must be a mapping with t_s and y")
            p = target.value["params"]
            reference = physics_rectified_sine(prediction["t_s"], float(p["t_max_c"]), float(p["delta_t_k"]),
                                 float(p["period_s"]), float(p.get("t0_s", 0.0)))
            predicted = np.asarray(prediction["y"], dtype=float)
        else:
            # a curve target compares its y list with the predicted values.
            reference = _helper_target_array(target)
            predicted = np.asarray(prediction, dtype=float)
        # the rms needs one predicted value per reference value.
        if reference is None or predicted.shape != reference.shape:
            raise ValueError(f"{target.id}: prediction shape does not match the target")
        # rms = sqrt(mean((pred - target)^2)) over the compared samples.
        rms = float(np.sqrt(np.mean((predicted - reference) ** 2)))
        # the prediction passes when the rms residual is within the tolerance value.
        return _assembly_evaluation(target, scored, rms <= float(tolerance["value"]), rms,
                                    f"rms residual {rms:.4g} {target.unit}")

    if kind == "contour_asymmetry":
        # the prediction must give contour offsets below and above the peak.
        if not isinstance(prediction, Mapping) or not {"below_peak_k", "above_peak_k"} <= set(prediction):
            raise ValueError(f"{target.id}: prediction must map below_peak_k and above_peak_k")
        # contour offsets (K) below and above the peak temperature, one per level - target and prediction
        target_below = np.asarray(target.value["below_peak_k"], dtype=float)
        target_above = np.asarray(target.value["above_peak_k"], dtype=float)
        pred_below = np.asarray(prediction["below_peak_k"], dtype=float)
        pred_above = np.asarray(prediction["above_peak_k"], dtype=float)
        # each contour level needs one predicted offset on each side of the peak.
        if pred_below.shape != target_below.shape or pred_above.shape != target_above.shape:
            raise ValueError(f"{target.id}: prediction must have one offset per level")
        # the offset errors of both sides are pooled, and the largest one is the miss.
        resid = np.concatenate([pred_below - target_below, pred_above - target_above])
        worst = float(np.max(np.abs(resid)))
        # cold_side_wider requires larger offsets below the peak at every level, and hot_side_wider requires the reverse.
        sign_ok = (bool(np.all(pred_below > pred_above)) if tolerance["require"] == "cold_side_wider"
                   else bool(np.all(pred_above > pred_below)))
        passed = worst <= float(tolerance["abs"]) and sign_ok
        # the detail reports the largest offset error and whether the asymmetry holds.
        return _assembly_evaluation(target, scored, passed, worst, f"max offset error {worst:.3g} K; asymmetry {'ok' if sign_ok else 'WRONG'}")

    # a tolerance kind outside these scoring rules cannot be evaluated.
    raise ValueError(f"{target.id}: unknown tolerance kind {kind!r}")
