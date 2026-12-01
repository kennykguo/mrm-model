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
    t_s: Any,
    t_max_c: float,
    delta_t_k: float,
    period_s: float,
    t0_s: float = 0.0,
) -> np.ndarray:
    t = np.asarray(t_s, dtype=float)
    return t_max_c - delta_t_k * np.abs(np.sin(np.pi * (t - t0_s) / period_s))


# the target value as an array (a curve's y list), or None for a kind that has no single array.
def _helper_target_array(target: Target) -> np.ndarray | None:
    v = target.value
    if target.kind == "curve":
        return np.asarray(v["y"], dtype=float)
    if target.kind in ("scalar", "inequality"):
        return np.asarray(v, dtype=float)
    if target.kind in ("interval", "band"):
        return np.asarray(v, dtype=float)
    return None


# |residual| / sigma for a single numeric sigma.
# None when sigma is absent, non-positive or not a scalar.
def _helper_z_score(
    residual: float | None,
    sigma: Any,
) -> float | None:
    if residual is None or not _validation_is_number(sigma) or float(sigma) <= 0:
        return None
    return abs(residual) / float(sigma)


# largest |r_i| / sigma_i over the elements, with sigma a scalar, a list matching `resid`, or a mapping matching `keys` (kind `set`).
# None when sigma cannot be aligned with the residuals or is not positive.
def _helper_max_z_score(
    resid: np.ndarray,
    sigma: Any,
    keys: Sequence[str] | None = None,
) -> float | None:
    if sigma is None:
        return None
    if _validation_is_number(sigma):
        s = np.full(resid.shape, float(sigma))
    elif keys is not None and isinstance(sigma, Mapping) and set(sigma) == set(keys):
        s = np.array([float(sigma[k]) for k in keys])
    elif isinstance(sigma, (list, tuple)) and len(sigma) == resid.size and all(_validation_is_number(v) for v in sigma):
        s = np.asarray(sigma, dtype=float).reshape(resid.shape)
    else:
        return None
    if np.any(s <= 0):
        return None
    return float(np.max(np.abs(resid) / s))


# true if every numeric leaf of a prediction (scalar, sequence, ndarray, mapping) is finite.
def _validation_all_finite(x: Any) -> bool:
    if isinstance(x, Mapping):
        return all(_validation_all_finite(v) for v in x.values())
    try:
        arr = np.asarray(x, dtype=float)
    except (TypeError, ValueError):
        return True                     # non-numeric leaves are checked by the shape logic of validation_score_prediction()
    return bool(np.all(np.isfinite(arr)))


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
    target: Target,
    prediction: Any,
) -> Evaluation:
    tolerance = target.tolerance
    kind = tolerance.get("kind")
    scored = target.validation_scored
    if kind in ("none", "pending"):
        return Evaluation(target.id, False, None, "not_scored", None, None, f"tolerance {kind}")
    if not _validation_all_finite(prediction):
        return Evaluation(target.id, scored, False, "fail", None, None, "non-finite prediction (replica failed?)")

    def assembly_evaluation(
        passed: bool,
        resid: float | None,
        detail: str,
        level: str | None = None,
        z: float | None = None,
    ) -> Evaluation:
        result_level = level if level is not None else ("pass" if passed else "fail")
        return Evaluation(target.id, scored, passed, result_level, resid,
                          z if z is not None else _helper_z_score(resid, target.sigma), detail)

    if kind in ("abs", "rel"):
        keys: list[str] | None = None
        if target.kind == "set":
            keys = list(target.value)
            if not isinstance(prediction, Mapping) or set(prediction) != set(keys):
                raise ValueError(f"{target.id}: prediction must be a mapping with keys {keys}")
            expected = np.array([float(target.value[k]) for k in keys])
            predicted = np.array([float(prediction[k]) for k in keys])
        else:
            expected = _helper_target_array(target)
            if expected is None:
                raise ValueError(f"{target.id}: kind {target.kind} cannot be scored with {kind}")
            predicted = np.asarray(prediction, dtype=float)
            if predicted.shape != expected.shape:
                raise ValueError(f"{target.id}: prediction shape {predicted.shape} != target shape {expected.shape}")
        resid = np.atleast_1d(predicted - expected)
        allowed = float(tolerance["value"]) * (np.abs(np.atleast_1d(expected)) if kind == "rel" else 1.0)
        worst = float(np.max(np.abs(resid)))
        passed = bool(np.all(np.abs(resid) <= allowed))
        return assembly_evaluation(passed, worst, f"max |pred - value| = {worst:.4g} {target.unit}",
                       z=_helper_max_z_score(resid, target.sigma, keys))

    if kind == "interval":
        predicted = np.atleast_1d(np.asarray(prediction, dtype=float))
        if predicted.size == 0:
            raise ValueError(f"{target.id}: empty prediction")
        lo, hi = float(tolerance["lo"]), float(tolerance["hi"])
        excess = float(np.max(np.maximum(lo - predicted, predicted - hi)))
        passed = bool(np.all((predicted >= lo) & (predicted <= hi)))
        return assembly_evaluation(passed, max(excess, 0.0), f"prediction range [{predicted.min():.4g}, {predicted.max():.4g}] "
                                                 f"against [{lo:.4g}, {hi:.4g}]")

    if kind == "inequality":
        predicted = np.atleast_1d(np.asarray(prediction, dtype=float))
        if predicted.size == 0:
            raise ValueError(f"{target.id}: empty prediction")
        op, v = tolerance["op"], float(tolerance["value"])
        worst = float(predicted.min() if op == ">=" else predicted.max())
        ok = worst >= v if op == ">=" else worst <= v
        level = "pass" if ok else "fail"
        if not ok and "hard_value" in tolerance:
            hard_value = float(tolerance["hard_value"])
            level = "soft_fail" if (worst >= hard_value if op == ">=" else worst <= hard_value) else "fail"
        margin = (worst - v) if op == ">=" else (v - worst)          # > 0 - inside, < 0 - violated
        return Evaluation(target.id, scored, ok, level, max(-margin, 0.0), None,
                          f"worst prediction {worst:.4g} {op} {v:.4g} (margin {margin:+.4g} {target.unit})")

    if kind == "band":
        predicted = np.asarray(prediction, dtype=float).ravel()
        if predicted.size != 2 or predicted[0] > predicted[1]:
            raise ValueError(f"{target.id}: band prediction must be [min, max] with min <= max")
        lo = float(tolerance["lo"]) - float(tolerance["slack"])
        hi = float(tolerance["hi"]) + float(tolerance["slack"])

        def helper_band_excess(
            p0: float,
            p1: float,
        ) -> float:
            return float(max(lo - p0, p1 - hi, 0.0))

        excess, mirrored = helper_band_excess(predicted[0], predicted[1]), False
        if excess > 0.0 and tolerance.get("either_sign", False):
            mirrored_excess = helper_band_excess(-predicted[1], -predicted[0])
            if mirrored_excess < excess:
                excess, mirrored = mirrored_excess, True
        passed = excess == 0.0
        return assembly_evaluation(passed, excess,
                       f"predicted band [{predicted[0]:.4g}, {predicted[1]:.4g}]{' (mirrored)' if mirrored else ''} "
                       f"within [{lo:.4g}, {hi:.4g}]")

    if kind == "rms_abs":
        if target.kind == "parametric":
            if not isinstance(prediction, Mapping) or not {"t_s", "y"} <= set(prediction):
                raise ValueError(f"{target.id}: parametric prediction must be a mapping with t_s and y")
            p = target.value["params"]
            reference = physics_rectified_sine(prediction["t_s"], float(p["t_max_c"]), float(p["delta_t_k"]),
                                 float(p["period_s"]), float(p.get("t0_s", 0.0)))
            predicted = np.asarray(prediction["y"], dtype=float)
        else:
            reference = _helper_target_array(target)
            predicted = np.asarray(prediction, dtype=float)
        if reference is None or predicted.shape != reference.shape:
            raise ValueError(f"{target.id}: prediction shape does not match the target")
        rms = float(np.sqrt(np.mean((predicted - reference) ** 2)))
        return assembly_evaluation(rms <= float(tolerance["value"]), rms, f"rms residual {rms:.4g} {target.unit}")

    if kind == "contour_asymmetry":
        if not isinstance(prediction, Mapping) or not {"below_peak_k", "above_peak_k"} <= set(prediction):
            raise ValueError(f"{target.id}: prediction must map below_peak_k and above_peak_k")
        # contour offsets (K) below and above the peak temperature, one per level - target and prediction
        target_below = np.asarray(target.value["below_peak_k"], dtype=float)
        target_above = np.asarray(target.value["above_peak_k"], dtype=float)
        pred_below = np.asarray(prediction["below_peak_k"], dtype=float)
        pred_above = np.asarray(prediction["above_peak_k"], dtype=float)
        if pred_below.shape != target_below.shape or pred_above.shape != target_above.shape:
            raise ValueError(f"{target.id}: prediction must have one offset per level")
        resid = np.concatenate([pred_below - target_below, pred_above - target_above])
        worst = float(np.max(np.abs(resid)))
        sign_ok = (bool(np.all(pred_below > pred_above)) if tolerance["require"] == "cold_side_wider"
                   else bool(np.all(pred_above > pred_below)))
        passed = worst <= float(tolerance["abs"]) and sign_ok
        return assembly_evaluation(passed, worst, f"max offset error {worst:.3g} K; asymmetry {'ok' if sign_ok else 'WRONG'}")

    raise ValueError(f"{target.id}: unknown tolerance kind {kind!r}")
