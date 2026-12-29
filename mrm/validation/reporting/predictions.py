# Recreate device measurements and evaluate which parameter changes those measurements distinguish.
from __future__ import annotations

import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from mrm.params import Config
from mrm.validation import sensitivity, targets_io
from mrm.validation.measurements.inputs import ReplicaResult
from mrm.validation.target_measurements.types import Target
from mrm.validation.reporting.definitions import (
    CAL_PARAMETERS,
    LIGHTMATTER_2025_DEFAULT,
    SCENARIO_REPLICAS,
)
from mrm.validation.reporting.formatting import (
    _helper_flat_keys,
    _helper_flatten,
    _helper_fmt_num,
    _helper_fmt_value,
)
from mrm.validation.reporting.provenance import (
    _io_corner_alts,
    _io_load_cfg,
    _io_log_to_stderr,
    _helper_named_corners,
    _packing_part_meta,
    io_validation_input_hashes,
)


# computed part - predictions (section 1)
# build the stored nominal prediction for target `t` from its ReplicaResult `res`.
def _packing_prediction_record(
    t: Target,  # t = target (target units) - target whose nominal prediction is stored - type Target
    res: ReplicaResult,  # res = prediction (target units) - replica value, status, variants, notes and conditions - type ReplicaResult
) -> dict:  # return = record (target units) - id, status, prediction, nonfinite flag, variants, notes and artefact fallbacks - type dict
    from mrm.validation.replicas import _validation_nonfinite
    # read artefact fallbacks only when the conditions are a mapping.
    fallbacks = (res.conditions or {}).get("artefact_fallbacks") if isinstance(res.conditions, Mapping) else None
    return {"id": t.id, "replica_status": res.status, "predicted": res.value,
            "predicted_nonfinite": bool(res.status == "ok" and _validation_nonfinite(res.value)),
            "variants": res.variants or {}, "notes": [str(n) for n in (res.notes or [])],
            "artefact_fallbacks": fallbacks}


# return the preset key for a target - "LIGHTMATTER_2025" for a LIGHTMATTER_2025 bench measurement, otherwise "LIGHTMATTER_2026".
def _helper_plant_key(
    t: Target,  # t = target (target units) - target whose device generation selects the preset - type Target
) -> str:  # return = key (1) - 'LIGHTMATTER_2025' or 'LIGHTMATTER_2026' - type str
    from mrm.validation.replicas import helper_preset_for
    # a target measured on the default LIGHTMATTER_2025 bench uses the LIGHTMATTER_2025 preset, and any other target uses LIGHTMATTER_2026.
    return "LIGHTMATTER_2025" if helper_preset_for(t) == LIGHTMATTER_2025_DEFAULT else "LIGHTMATTER_2026"


# compute nominal and corner predictions for calibration, validation and bounds targets.
# `presets` maps LIGHTMATTER_2026 and LIGHTMATTER_2025 to preset names.
# apply each corner's alternatives to those same presets.
# replica failures are stored as blocked or error results with a reason.
def assembly_report_predictions(
    presets: Mapping[str, str],  # presets = devices (1) - preset name for LIGHTMATTER_2026 and LIGHTMATTER_2025 - type Mapping[str, str]
    *,
    corners: Sequence[str] | None = None,  # corners = corner presets (1) - named corners to apply, or None for the default set - type Sequence[str] | None
    log: Callable[[str], None] = _io_log_to_stderr,  # log = progress (1) - callback that receives progress messages - type Callable[[str], None]
) -> dict:  # return = predictions (target units) - meta, corner alternatives, nominal records and corner predictions - type dict
    from mrm.validation import replicas
    t0 = time.perf_counter()
    # use the named corners when none are supplied.
    corners = _helper_named_corners() if corners is None else tuple(corners)
    targets = [t for role in targets_io.TARGET_ROLES for t in targets_io.io_load_targets(role)]
    records = []
    # predict each target on its plant's nominal preset.
    for t in targets:
        t1 = time.perf_counter()
        res = replicas.assembly_target_prediction(t, presets[_helper_plant_key(t)])
        rec = _packing_prediction_record(t, res)
        # record the prediction time in s.
        rec["runtime_s"] = round(time.perf_counter() - t1, 2)
        records.append(rec)
        log(f"  {t.id:8s} {res.status:8s} {rec['runtime_s']:6.1f} s")
    corner_preds: dict[str, dict] = {}            # {corner: {target id: {status, predicted, note}}}
    alts_of: dict[str, dict] = {}
    # apply each corner's alternatives to the same presets.
    for corner in corners:
        alts = _io_corner_alts(corner)
        alts_of[corner] = alts
        t1 = time.perf_counter()
        cfgs: dict[str, Any] = {}                 # {"LIGHTMATTER_2026" | "LIGHTMATTER_2025": Config with the corner's alts, or the error}
        # load each plant's preset with the corner's alternatives.
        for k, name in presets.items():
            # keep a load failure so the targets on that plant can report it.
            try:
                cfgs[k] = replicas.io_load_config(name, alts=alts)
            except Exception as e:                                      # noqa: BLE001
                # store the exception in place of the config.
                cfgs[k] = e
        preds = {}
        # predict each target under this corner.
        for t in targets:
            cfg = cfgs[_helper_plant_key(t)]
            # a plant that failed to load gives an error result with the reason.
            if isinstance(cfg, Exception):
                preds[t.id] = {"status": "error", "predicted": None, "note": f"{cfg.__class__.__name__}: {cfg}"}
                # no replica can run on that plant.
                continue
            res = replicas.assembly_target_prediction(t, cfg)
            # keep the first note as the reason for a result that is not ok.
            preds[t.id] = {"status": res.status, "predicted": res.value,
                           "note": (res.notes or [""])[0] if res.status != "ok" else ""}
        corner_preds[corner] = preds
        # report the corner's wall time in s.
        log(f"  corner {corner}: {time.perf_counter() - t1:.1f} s")
    return {"meta": _packing_part_meta(presets, t0, corners=list(corners), code_sha256=io_validation_input_hashes("predictions")),
            "corner_alts": alts_of, "records": records,
            "corners": corner_preds}


# computed part - identifiability (section 3)
# return one normalization scale per flattened prediction element, in the target units.
# prefer a positive target sigma, supplied per point, per key or for the whole target.
# Otherwise use a quarter of an interval tolerance, half an absolute tolerance, or half a relative tolerance times the largest absolute target value.
# for curves, use y values.
# return NaN where no scale is available so the identifiability calculation can drop that row.
def _helper_residual_scales(
    t: Target,  # t = target (target units) - target with sigma, tolerance and measured value - type Target
    pred: Any,  # pred = prediction (target units) - nominal prediction whose flattened elements need scales - type Any
) -> np.ndarray:  # return = scales (target units) - one positive scale or NaN per flattened prediction element - type float ndarray, length of _helper_flatten(pred)
    n = _helper_flatten(pred).size
    sigma = t.sigma
    # a sigma per key gives each element of that key the same scale.
    if isinstance(sigma, Mapping) and isinstance(pred, Mapping):
        out = []
        # visit keys in the order used by _helper_flatten.
        for k in sorted(pred):
            n_elem = _helper_flatten(pred[k]).size
            s = sigma.get(k)
            # repeat a numeric sigma over the key's elements, or NaN when the key has none.
            out += [float(s) if isinstance(s, (int, float)) else np.nan] * n_elem
        scale = np.asarray(out, float)
    # a sigma per point gives each element its own scale.
    elif isinstance(sigma, (list, tuple)) and len(sigma) == n:
        scale = np.asarray(sigma, float)
    # one numeric sigma applies to every element.
    elif isinstance(sigma, (int, float)) and not isinstance(sigma, bool):
        scale = np.full(n, float(sigma))
    else:
        # without a usable sigma every scale starts as NaN.
        scale = np.full(n, np.nan)
    # Without a published sigma, use an assumed two-sigma half-band for relative weighting in the Jacobian.
    # An interval spans both halves, so its width covers four such scale units.
    if np.any(~np.isfinite(scale) | (scale <= 0)):
        tol = t.tolerance
        k = tol.get("kind")
        # for curves, use y values.
        v = _helper_flatten(t.value["y"] if t.kind == "curve" else t.value)
        if k == "interval":  # use a quarter of an interval tolerance.
            fallback = (float(tol["hi"]) - float(tol["lo"])) / 4.0
        elif k == "abs":  # use half an absolute tolerance.
            fallback = float(tol["value"]) / 2.0
        elif k == "rel":  # use half a relative tolerance times the largest absolute target value.
            fallback = float(tol["value"]) * float(np.nanmax(np.abs(v))) / 2.0
        else:
            # any other tolerance leaves no scale, so the fallback is NaN.
            fallback = np.nan
        # replace only the missing or non-positive scales with the fallback.
        scale = np.where(np.isfinite(scale) & (scale > 0), scale, fallback)
    return scale


# select scored calibration targets for the plant Jacobian.
# Exclude scenario and never-fitted targets.
def _helper_jacobian_targets() -> list:  # return = targets (1) - scored calibration targets that are neither scenario replicas nor marked fit: false - type list
    return [t for t in targets_io.io_load_calibration_targets() if t.validation_scored and t.replica not in SCENARIO_REPLICAS
            and t.raw.get("fit", True) is not False]


# Reproduce each target on its own device and retain the target-file order when a measurement fails.
def _assembly_target_values(
    targets: Sequence[Target],  # targets = measurements (target units) - targets labeling rows of the calibration Jacobian - type Sequence[Target]
    configs: Mapping[str, Config | Exception],  # configs = devices (declared units) - nominal or perturbed device inputs, including a failed load - type Mapping[str, Config | Exception]
    baseline: Sequence | None = None,  # baseline = predictions (target units) - nominal value of each target to reuse for devices absent from configs - type Sequence | None
) -> list:  # return = predictions (target units) - one replica value or None for each target in the same order - type list
    from mrm.validation import replicas

    values = []
    # Each column perturbs one parameter. Measurements on devices that retain their own parameter keep their baseline.
    for index, target in enumerate(targets):
        device = _helper_plant_key(target)
        # Only devices present in configs changed in this evaluation.
        if baseline is not None and device not in configs:
            values.append(baseline[index])
            # Repeating the nominal run would supply the same value on both sides of the finite difference.
            continue
        config = configs[device]
        # A failed device load leaves this target unavailable without shifting the following rows.
        result = None if isinstance(config, Exception) else replicas.assembly_target_prediction(target, config)
        # Only a successful replica has a physical value suitable for a finite difference.
        values.append(result.value if result is not None and result.status == "ok" else None)
    return values


# compute the calibration Jacobian at the preset values and its SVD.
# `params` contains config paths and the target ids each parameter explains.
# Move each parameter x_j to x_j +/- h, where h is `rel_step` times its prior range.
# clip each step to the range, which makes the difference one-sided at a range end.
# Express derivatives in residual sigmas per prior half-width -
# J[i, j] = (y_i(x_j+) - y_i(x_j-)) / (x_j+ - x_j-) * (prior half-width of j) / scale_i
# `sensitivity.validation_identifiability` applies the SVD and half-prior rule.
# Move a leaf on another plant only when its value matches LIGHTMATTER_2026.
# the `kept` record names plants that retain their own value.
def assembly_identifiability_study(
    presets: Mapping[str, str],  # presets = devices (1) - preset name for LIGHTMATTER_2026 and LIGHTMATTER_2025 - type Mapping[str, str]
    *,
    params: Sequence[tuple[str, str]] = CAL_PARAMETERS,  # params = parameters (1) - config path and the calibration ids each parameter may explain - type Sequence[tuple[str, str]]
    rel_step: float = 0.05,  # rel_step = step (1) - step h as a fraction of each prior range - type float scalar
    log: Callable[[str], None] = _io_log_to_stderr,  # log = progress (1) - callback that receives progress messages - type Callable[[str], None]
) -> dict:  # return = study (mixed units) - meta, targets, residual labels, scales, base prediction, Jacobian, parameter records, SVD and base scores - type dict
    t0 = time.perf_counter()
    targets = _helper_jacobian_targets()
    base_cfg = {k: _io_load_cfg(n) for k, n in presets.items()}

    y0 = _assembly_target_values(targets, base_cfg)

    # align each flattened base prediction with its normalization scales and row labels.
    base_rows, scales, labels = [], [], []
    # add the rows, scales and labels of each target.
    for t, p in zip(targets, y0):
        f = _helper_flatten(p)
        base_rows.append(f)
        scales.append(_helper_residual_scales(t, p))
        # label each element of a multi-element prediction by key, and a single value by target id.
        labels += [f"{t.id}[{k}]" if len(f) > 1 else t.id for k in _helper_flat_keys(p)][:f.size]
    # join the rows of every target into one residual vector.
    y0_flat = np.concatenate(base_rows)
    scale = np.concatenate(scales)
    jac_cols, param_info = [], []
    # add one Jacobian column per candidate parameter.
    for path, why in params:
        lightmatter_2026_eight_ring_transmitter = base_cfg["LIGHTMATTER_2026"]
        leaf = lightmatter_2026_eight_ring_transmitter.leaves.get(path)
        info = {"path": path, "identifies": why}
        # a parameter without a prior-range leaf in this preset gets a NaN column.
        if leaf is None or leaf.range is None or leaf.helper_needs_relation:
            info["skipped"] = "not a leaf with a prior range in this preset"
            param_info.append(info)
            jac_cols.append(np.full(y0_flat.size, np.nan))
            # skip the step calculation for this parameter.
            continue
        lo, hi = float(leaf.range[0]), float(leaf.range[1])
        # The 5% default sets the distance for this numerical difference. It is a study setting, independent of measurement precision.
        h = rel_step * (hi - lo)
        info.update(prior=[lo, hi], provenance=leaf.provenance, targets=leaf.targets, residual=leaf.residual,
                    identifiable=leaf.identifiable)
        sides = {}                           # {-1 | +1 - ({plant key: moved value}, predictions)}
        # evaluate both steps, recording any failure as a skipped parameter.
        try:
            lightmatter_2026_value = np.asarray(leaf.value, float).ravel()
            # only a scalar leaf can be moved by one step.
            if lightmatter_2026_value.size != 1:
                raise ValueError(f"{path} is not a scalar leaf in {presets['LIGHTMATTER_2026']}")
            # move the same physical parameter only where its value matches LIGHTMATTER_2026.
            # a plant-specific value, such as the LIGHTMATTER_2025 optical path, stays fixed and gives zero target derivatives.
            # use the LIGHTMATTER_2026 prior range and step for every moved plant.
            moved, kept = ["LIGHTMATTER_2026"], {}
            # compare the leaf on every other plant with the LIGHTMATTER_2026 value.
            for k, name in presets.items():
                # LIGHTMATTER_2026 is already in the moved list.
                if k == "LIGHTMATTER_2026":
                    continue
                other_leaf = base_cfg[k].leaves.get(path)
                # a missing or relation-defined leaf has no value to compare.
                other_value = (None if other_leaf is None or other_leaf.helper_needs_relation
                               else np.asarray(other_leaf.value, float).ravel())
                # move a plant whose scalar value equals the LIGHTMATTER_2026 value.
                if other_value is not None and other_value.size == 1 and float(other_value[0]) == float(lightmatter_2026_value[0]):
                    moved.append(k)
                else:
                    # otherwise record the plant's own value as kept.
                    kept[k] = (f"{name} has {_helper_fmt_value(None if other_leaf is None else other_leaf.value)} "
                               f"(LIGHTMATTER_2026 {_helper_fmt_num(float(lightmatter_2026_value[0]))}): not moved")
            info["moved_on"] = moved
            # record the kept plants only when there are any.
            if kept:
                info["kept"] = kept
            # evaluate the minus and plus steps.
            for sign in (-1, 1):
                # clip each step to the range, which makes the difference one-sided at a range end.
                v = float(np.clip(lightmatter_2026_value[0] + sign * h, lo, hi))
                vals = {k: v for k in moved}
                cfgs = {k: _io_load_cfg(presets[k], overrides={path: v}) for k in moved}
                sides[sign] = (vals, _assembly_target_values(targets, cfgs, y0))
        except Exception as e:                                          # noqa: BLE001
            # a failure while moving the parameter records the error and gives a NaN column.
            info["skipped"] = f"{e.__class__.__name__}: {e}"
            param_info.append(info)
            jac_cols.append(np.full(y0_flat.size, np.nan))
            # skip the derivative for this parameter.
            continue
        dx = sides[1][0]["LIGHTMATTER_2026"] - sides[-1][0]["LIGHTMATTER_2026"]            # actual step (smaller at a range end)
        info["value"] = float(np.asarray(lightmatter_2026_eight_ring_transmitter.leaves[path].value, float).ravel()[0])
        info["step"] = [sides[-1][0]["LIGHTMATTER_2026"], sides[1][0]["LIGHTMATTER_2026"]]
        # mark size-changing predictions as NaN because their elements no longer align with the base rows.
        y_plus = np.concatenate([_helper_flatten(p) if _helper_flatten(p).size == r.size else np.full(r.size, np.nan)
                                 for p, r in zip(sides[1][1], base_rows)])
        # apply the same alignment to the minus step.
        y_minus = np.concatenate([_helper_flatten(p) if _helper_flatten(p).size == r.size else np.full(r.size, np.nan)
                                  for p, r in zip(sides[-1][1], base_rows)])
        # J[i, j] = (y_i(x_j+) - y_i(x_j-)) / (x_j+ - x_j-) * (prior half-width of j) / scale_i
        jac_cols.append((y_plus - y_minus) / dx * (0.5 * (hi - lo)) / scale)
        param_info.append(info)
        log(f"  {path}: {time.perf_counter() - t0:.0f} s")
    J = np.stack(jac_cols, axis=1)
    names = [p for p, _ in params]
    used = [i for i, inf in enumerate(param_info) if "skipped" not in inf]
    # apply the SVD and half-prior rule to the columns that were not skipped, when there are any.
    ident = sensitivity.validation_identifiability(J[:, used], [names[i] for i in used]) if used else None
    target_values = []
    # record each target's measured value and sigma.
    for t in targets:
        target_values.append({"id": t.id, "replica": t.replica, "value": t.value, "sigma": t.sigma})
    base_eval = []
    # score each base prediction.
    for t, p in zip(targets, y0):
        # a failed replica has no prediction to score.
        ev = targets_io.validation_score_prediction(t, p) if p is not None else None
        # an unscored target is reported as blocked with no z.
        base_eval.append({"id": t.id, "level": ev.level if ev else "blocked", "z": ev.z if ev else None})
    # count one base evaluation and two per moved parameter.
    return {"meta": _packing_part_meta(presets, t0, rel_step=rel_step, n_evaluations=1 + 2 * len(used),
                               code_sha256=io_validation_input_hashes("identifiability")),
            "targets": target_values, "residual_labels": labels, "scales": scale, "base_prediction": y0_flat,
            "jacobian": J, "params": param_info, "svd": ident, "base_evaluation": base_eval}
