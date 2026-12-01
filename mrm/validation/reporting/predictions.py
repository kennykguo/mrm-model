# Recreate device measurements and evaluate which parameter changes those measurements distinguish.
from __future__ import annotations

import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from mrm.validation import sensitivity, targets_io
from mrm.validation.reporting.definitions import (
    CAL_PARAMETERS,
    G25_DEFAULT,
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
    t,
    res,
) -> dict:
    from mrm.validation.replicas import _validation_nonfinite
    fallbacks = (res.conditions or {}).get("artefact_fallbacks") if isinstance(res.conditions, Mapping) else None
    return {"id": t.id, "replica_status": res.status, "predicted": res.value,
            "predicted_nonfinite": bool(res.status == "ok" and _validation_nonfinite(res.value)),
            "variants": res.variants or {}, "notes": [str(n) for n in (res.notes or [])],
            "artefact_fallbacks": fallbacks}


# return the preset key for a target - "G25" for a G25 bench measurement, otherwise "G26".
def _helper_plant_key(t) -> str:
    from mrm.validation.replicas import helper_preset_for
    return "G25" if helper_preset_for(t) == G25_DEFAULT else "G26"


# compute nominal and corner predictions for calibration, validation and bounds targets.
# `presets` maps G26 and G25 to preset names.
# apply each corner's alternatives to those same presets.
# replica failures are stored as blocked or error results with a reason.
def assembly_report_predictions(
    presets: Mapping[str, str],
    *,
    corners: Sequence[str] | None = None,
    log: Callable[[str], None] = _io_log_to_stderr,
) -> dict:
    from mrm.validation import replicas
    t0 = time.perf_counter()
    corners = _helper_named_corners() if corners is None else tuple(corners)
    targets = [t for role in targets_io.TARGET_ROLES for t in targets_io.io_load_targets(role)]
    records = []
    for t in targets:
        t1 = time.perf_counter()
        res = replicas.assembly_target_prediction(t, presets[_helper_plant_key(t)])
        rec = _packing_prediction_record(t, res)
        rec["runtime_s"] = round(time.perf_counter() - t1, 2)
        records.append(rec)
        log(f"  {t.id:8s} {res.status:8s} {rec['runtime_s']:6.1f} s")
    corner_preds: dict[str, dict] = {}            # {corner: {target id: {status, predicted, note}}}
    alts_of: dict[str, dict] = {}
    for corner in corners:
        alts = _io_corner_alts(corner)
        alts_of[corner] = alts
        t1 = time.perf_counter()
        cfgs: dict[str, Any] = {}                 # {"G26" | "G25": Config with the corner's alts, or the error}
        for k, name in presets.items():
            try:
                cfgs[k] = replicas.io_load_config(name, alts=alts)
            except Exception as e:                                      # noqa: BLE001
                cfgs[k] = e
        preds = {}
        for t in targets:
            cfg = cfgs[_helper_plant_key(t)]
            if isinstance(cfg, Exception):
                preds[t.id] = {"status": "error", "predicted": None, "note": f"{cfg.__class__.__name__}: {cfg}"}
                continue
            res = replicas.assembly_target_prediction(t, cfg)
            preds[t.id] = {"status": res.status, "predicted": res.value,
                           "note": (res.notes or [""])[0] if res.status != "ok" else ""}
        corner_preds[corner] = preds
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
    t,
    pred: Any,
) -> np.ndarray:
    n = _helper_flatten(pred).size
    sigma = t.sigma
    if isinstance(sigma, Mapping) and isinstance(pred, Mapping):
        out = []
        for k in sorted(pred):
            n_elem = _helper_flatten(pred[k]).size
            s = sigma.get(k)
            out += [float(s) if isinstance(s, (int, float)) else np.nan] * n_elem
        scale = np.asarray(out, float)
    elif isinstance(sigma, (list, tuple)) and len(sigma) == n:
        scale = np.asarray(sigma, float)
    elif isinstance(sigma, (int, float)) and not isinstance(sigma, bool):
        scale = np.full(n, float(sigma))
    else:
        scale = np.full(n, np.nan)
    if np.any(~np.isfinite(scale) | (scale <= 0)):
        tol = t.tolerance
        k = tol.get("kind")
        v = _helper_flatten(t.value["y"] if t.kind == "curve" else t.value)
        if k == "interval":
            fallback = (float(tol["hi"]) - float(tol["lo"])) / 4.0
        elif k == "abs":
            fallback = float(tol["value"]) / 2.0
        elif k == "rel":
            fallback = float(tol["value"]) * float(np.nanmax(np.abs(v))) / 2.0
        else:
            fallback = np.nan
        scale = np.where(np.isfinite(scale) & (scale > 0), scale, fallback)
    return scale


# select scored calibration targets for the plant Jacobian.
# Exclude scenario and never-fitted targets.
def _helper_jacobian_targets() -> list:
    return [t for t in targets_io.io_load_calibration_targets() if t.validation_scored and t.replica not in SCENARIO_REPLICAS
            and t.raw.get("fit", True) is not False]


# compute the calibration Jacobian at the preset values and its SVD.
# `params` contains config paths and the target ids each parameter explains.
# Move each parameter x_j to x_j +/- h, where h is `rel_step` times its prior range.
# clip each step to the range, which makes the difference one-sided at a range end.
# Express derivatives in residual sigmas per prior half-width -
# J[i, j] = (y_i(x_j+) - y_i(x_j-)) / (x_j+ - x_j-) * (prior half-width of j) / scale_i
# `sensitivity.validation_identifiability` applies the SVD and half-prior rule.
# Move a leaf on another plant only when its value matches G26.
# the `kept` record names plants that retain their own value.
def assembly_identifiability_study(
    presets: Mapping[str, str],
    *,
    params: Sequence[tuple[str, str]] = CAL_PARAMETERS,
    rel_step: float = 0.05,
    log: Callable[[str], None] = _io_log_to_stderr,
) -> dict:
    from mrm.validation import replicas
    t0 = time.perf_counter()
    targets = _helper_jacobian_targets()
    base_cfg = {k: _io_load_cfg(n) for k, n in presets.items()}

    # return replica outputs in target order, with None for failed replicas.
    # `cfgs` maps G26 and G25 to configs.
    def physics_predict(cfgs) -> list:
        out = []
        for t in targets:
            cfg = cfgs[_helper_plant_key(t)]
            res = replicas.assembly_target_prediction(t, cfg) if not isinstance(cfg, Exception) else None
            out.append(res.value if res is not None and res.status == "ok" else None)
        return out

    y0 = physics_predict(base_cfg)                   # base predictions, one per target

    # recompute targets on the perturbed plants.
    # keep y0 for targets on other plants.
    def physics_predict_on(
        cfgs,
        perturbed,
    ) -> list:
        out = []
        for t, y in zip(targets, y0):
            k = _helper_plant_key(t)
            if k not in perturbed:
                out.append(y)
                continue
            res = replicas.assembly_target_prediction(t, cfgs[k]) if not isinstance(cfgs[k], Exception) else None
            out.append(res.value if res is not None and res.status == "ok" else None)
        return out

    # align each flattened base prediction with its normalization scales and row labels.
    base_rows, scales, labels = [], [], []
    for t, p in zip(targets, y0):
        f = _helper_flatten(p)
        base_rows.append(f)
        scales.append(_helper_residual_scales(t, p))
        labels += [f"{t.id}[{k}]" if len(f) > 1 else t.id for k in _helper_flat_keys(p)][:f.size]
    y0_flat = np.concatenate(base_rows)
    scale = np.concatenate(scales)
    jac_cols, param_info = [], []
    for path, why in params:
        g26 = base_cfg["G26"]
        leaf = g26.leaves.get(path)
        info = {"path": path, "identifies": why}
        if leaf is None or leaf.range is None or leaf.helper_needs_relation:
            info["skipped"] = "not a leaf with a prior range in this preset"
            param_info.append(info)
            jac_cols.append(np.full(y0_flat.size, np.nan))
            continue
        lo, hi = float(leaf.range[0]), float(leaf.range[1])
        h = rel_step * (hi - lo)
        info.update(prior=[lo, hi], provenance=leaf.provenance, targets=leaf.targets, residual=leaf.residual,
                    identifiable=leaf.identifiable)
        sides = {}                           # {-1 | +1 - ({plant key: moved value}, predictions)}
        try:
            g26_value = np.asarray(leaf.value, float).ravel()
            if g26_value.size != 1:
                raise ValueError(f"{path} is not a scalar leaf in {presets['G26']}")
            # move the same physical parameter only where its value matches G26.
            # a plant-specific value, such as the G25 optical path, stays fixed and gives zero target derivatives.
            # use the G26 prior range and step for every moved plant.
            moved, kept = ["G26"], {}
            for k, name in presets.items():
                if k == "G26":
                    continue
                other_leaf = base_cfg[k].leaves.get(path)
                other_value = (None if other_leaf is None or other_leaf.helper_needs_relation
                               else np.asarray(other_leaf.value, float).ravel())
                if other_value is not None and other_value.size == 1 and float(other_value[0]) == float(g26_value[0]):
                    moved.append(k)
                else:
                    kept[k] = (f"{name} has {_helper_fmt_value(None if other_leaf is None else other_leaf.value)} "
                               f"(G26 {_helper_fmt_num(float(g26_value[0]))}): not moved")
            info["moved_on"] = moved
            if kept:
                info["kept"] = kept
            for sign in (-1, 1):
                v = float(np.clip(g26_value[0] + sign * h, lo, hi))
                vals = {k: v for k in moved}
                cfgs = {k: _io_load_cfg(presets[k], overrides={path: v}) for k in moved}
                sides[sign] = (vals, physics_predict_on(cfgs, moved))
        except Exception as e:                                          # noqa: BLE001
            info["skipped"] = f"{e.__class__.__name__}: {e}"
            param_info.append(info)
            jac_cols.append(np.full(y0_flat.size, np.nan))
            continue
        dx = sides[1][0]["G26"] - sides[-1][0]["G26"]            # actual step (smaller at a range end)
        info["value"] = float(np.asarray(g26.leaves[path].value, float).ravel()[0])
        info["step"] = [sides[-1][0]["G26"], sides[1][0]["G26"]]
        # mark size-changing predictions as NaN because their elements no longer align with the base rows.
        y_plus = np.concatenate([_helper_flatten(p) if _helper_flatten(p).size == r.size else np.full(r.size, np.nan)
                                 for p, r in zip(sides[1][1], base_rows)])
        y_minus = np.concatenate([_helper_flatten(p) if _helper_flatten(p).size == r.size else np.full(r.size, np.nan)
                                  for p, r in zip(sides[-1][1], base_rows)])
        jac_cols.append((y_plus - y_minus) / dx * (0.5 * (hi - lo)) / scale)
        param_info.append(info)
        log(f"  {path}: {time.perf_counter() - t0:.0f} s")
    J = np.stack(jac_cols, axis=1)
    names = [p for p, _ in params]
    used = [i for i, inf in enumerate(param_info) if "skipped" not in inf]
    ident = sensitivity.validation_identifiability(J[:, used], [names[i] for i in used]) if used else None
    target_values = []
    for t in targets:
        target_values.append({"id": t.id, "replica": t.replica, "value": t.value, "sigma": t.sigma})
    base_eval = []
    for t, p in zip(targets, y0):
        ev = targets_io.validation_score_prediction(t, p) if p is not None else None
        base_eval.append({"id": t.id, "level": ev.level if ev else "blocked", "z": ev.z if ev else None})
    return {"meta": _packing_part_meta(presets, t0, rel_step=rel_step, n_evaluations=1 + 2 * len(used),
                               code_sha256=io_validation_input_hashes("identifiability")),
            "targets": target_values, "residual_labels": labels, "scales": scale, "base_prediction": y0_flat,
            "jacobian": J, "params": param_info, "svd": ident, "base_evaluation": base_eval}
