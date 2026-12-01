# Describe each target and compare the hardware value with the simulated measurement.
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Mapping

import numpy as np

from mrm.validation import targets_io
from mrm.validation.reporting.calibration import (
    _validation_calibrated,
)
from mrm.validation.reporting.definitions import (
    CALIBRATED_FLAGS,
    G25_DEFAULT,
    TARGET_FLAGS,
)
from mrm.validation.reporting.formatting import (
    _helper_flatten,
    _helper_fmt_num,
    _helper_fmt_value,
    _helper_md_cell,
)
from mrm.validation.reporting.plots import (
    _io_chart_z,
)
from mrm.validation.reporting.predictions import (
    _helper_plant_key,
)
from mrm.validation.reporting.provenance import (
    helper_chart_link,
)


# section 1 - targets
# format the tolerance column in the target units.
def _helper_tolerance_text(tol: Mapping) -> str:
    k = tol.get("kind")
    if k in ("abs", "rel"):
        return f"{k} {_helper_fmt_num(tol.get('value'))}"
    if k == "interval":
        return f"in [{_helper_fmt_num(tol.get('lo'))}, {_helper_fmt_num(tol.get('hi'))}]"
    if k == "inequality":
        s = f"{tol.get('op')} {_helper_fmt_num(tol.get('value'))}"
        return s + (f" (hard {_helper_fmt_num(tol['hard_value'])})" if tol.get("hard_value") is not None else "")
    if k == "band":
        s = f"band [{_helper_fmt_num(tol.get('lo'))}, {_helper_fmt_num(tol.get('hi'))}] slack {_helper_fmt_num(tol.get('slack', 0))}"
        return s + (" either sign" if tol.get("either_sign") else "")
    if k == "rms_abs":
        return f"rms <= {_helper_fmt_num(tol.get('value'))}"
    if k == "contour_asymmetry":
        return f"offsets abs {_helper_fmt_num(tol.get('abs'))}, {tol.get('require')}"
    return str(k)


# format the measured target value with sigma and units for the measured column.
def _helper_measured_text(t) -> str:
    v = t.value
    if isinstance(v, Mapping) and "y" in v and "x" in v:
        s = f"{_helper_fmt_value(v['y'])} at {v.get('x_name')} {_helper_fmt_value(v['x'])}"
    elif isinstance(v, Mapping) and v.get("form") == "rectified_sine":
        s = f"rectified sine {_helper_fmt_value(v.get('params'))}"
    else:
        s = _helper_fmt_value(v)
    if t.sigma is not None:
        s += f" +- {_helper_fmt_value(t.sigma)}"
    return s + (f" {t.unit}" if t.unit not in ("1", "mixed") else "")


# return the prediction band text and the corner pass count for target `t`.
# include the nominal prediction and successful corner predictions that match the first prediction's size.
# report scalar bounds, a trajectory marker, or the largest element deviation from nominal.
# Without a successful nominal prediction, report the widest element range across corners.
def _helper_corner_band(
    t,
    rec: Mapping,
    corners: Mapping[str, Mapping],
) -> tuple[
    str,
    str,
]:
    vals = []
    if rec.get("replica_status") == "ok":
        vals.append(rec.get("predicted"))
    passes, n = 0, 0
    for corner, preds in corners.items():
        pred = preds.get(t.id) or {}
        if pred.get("status") != "ok":
            continue
        n += 1
        vals.append(pred.get("predicted"))
        if t.validation_scored:
            try:
                if targets_io.validation_score_prediction(t, pred.get("predicted")).level == "pass":
                    passes += 1
            except Exception:                                           # noqa: BLE001
                pass
    if not vals:
        return (
            "-",
            "-",
        )
    flats = [_helper_flatten(v) for v in vals]
    size = flats[0].size
    flats = [f for f in flats if f.size == size]
    flat_vals = np.vstack(flats)                       # one row per world, the nominal first when it ran ok
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        lo, hi = np.nanmin(flat_vals, axis=0), np.nanmax(flat_vals, axis=0)
    if size == 1:
        txt = f"[{_helper_fmt_num(lo[0])}, {_helper_fmt_num(hi[0])}]"
    elif isinstance(vals[0], Mapping) and "t_s" in vals[0]:
        txt = "(trajectory)"
    elif rec.get("replica_status") != "ok":
        txt = f"corners only: element ranges up to {_helper_fmt_num(float(np.nanmax(hi - lo)))} wide"
    else:
        dev = (np.nanmax(np.abs(flat_vals - flat_vals[0]), axis=0) if np.all(np.isfinite(flat_vals[0]))
               else np.full(size, np.nan))
        txt = f"nominal +- up to {_helper_fmt_num(np.nanmax(dev)) if np.any(np.isfinite(dev)) else 'nan'}"
    return (
        txt,
        f"{passes}/{n}" if t.validation_scored and n else "-",
    )


# build section 1 Markdown - role counts, the z chart and one row per target.
def _helper_section_targets(data: Mapping, presets: Mapping[str, str], chart_dir: Path, charts: bool, report_dir: Path) -> list[str]:
    pred_part = data.get("predictions")
    out = ["## 1. Targets: measured, predicted, scored", "", '<a id="targets"></a>', ""]
    if not pred_part:
        return out + ["Not computed yet: run `python -m mrm.validation.report --recompute predictions`.", ""]
    recs = {r["id"]: r for r in pred_part["records"]}
    corners = pred_part.get("corners") or {}
    out += [f"Replica protocols (`mrm.validation.replicas`) on the nominal world (every uncertainty entry at its "
            f"nominal, no device variation): G26 targets on `{presets['G26']}`, G25 bench targets on "
            f"`{presets['G25']}`. Scored with `targets_io.validation_score_prediction` against the frozen tolerances only; sigma enters "
            "only z = max |residual_i| / sigma_i. **Band** = the range of the prediction over the nominal world and "
            f"the {len(corners)} named corners of the uncertainty set (each corner's alternatives applied to the same "
            "presets): a hypothesis range, not a probability interval. **Corners pass** counts the corners whose "
            "prediction passes the tolerance.", ""]
    if presets["G26"] != "g26" and presets["G25"] == G25_DEFAULT:
        out += [f"Warning: no G25 companion of `{presets['G26']}` exists, so the G25 bench targets run on the "
                f"uncalibrated `{G25_DEFAULT}`.", ""]
    unapplied: dict[str, set] = {}                   # {"<corner> on the <plant> plant (...): <note>" - {target ids}}
    target_of = {t.id: t for role in targets_io.TARGET_ROLES for t in targets_io.io_load_targets(role)}
    for corner, preds in corners.items():
        for tid, pred in preds.items():
            if pred.get("status") == "error" and tid in target_of:
                plant = _helper_plant_key(target_of[tid])
                unapplied.setdefault(f"{corner} on the {plant} plant "
                                     f"(`{presets[plant]}`): {pred.get('note', '')[:160]}", set()).add(tid)
    if unapplied:
        out += ["Corners that could not be applied (left out of the band and of the corner count): "
                + "; ".join(f"{k} ({len(v)} targets)" for k, v in sorted(unapplied.items())) + ".", ""]
    calibrated = _validation_calibrated(presets["G26"])
    if presets["G26"] == "g26":
        out += ["The preset is uncalibrated: no parameter was fitted to any target, so the calibration rows are "
                "prior-predictive residuals, not fit residuals.", ""]
    elif calibrated:
        out += [f"Preset `{presets['G26']}` (and its G25 bench `{presets['G25']}`) was fitted to the calibration "
                "targets only (section 3.1): the calibration rows are fit residuals under the replicas' own "
                "protocols, not predictions. The validation and bounds rows are held-out predictions: the "
                "calibration never read them. Where the fit's protocol differs from the replica's, or the fit did "
                "not reach a target, the row is flagged.", ""]
    # score every target and build its table row
    rows, zrows = {}, []                             # rows by role and (id, z, result) chart rows
    counts: dict[str, dict[str, int]] = {}
    for role in targets_io.TARGET_ROLES:
        for t in targets_io.io_load_targets(role):
            rec = recs.get(t.id, {"replica_status": "missing", "predicted": None, "notes": []})
            status = rec.get("replica_status")
            if status == "ok":
                pred = rec.get("predicted")
                ev = targets_io.validation_score_prediction(t, float("nan") if rec.get("predicted_nonfinite") and pred is None else pred)
                lvl = ev.level
                if not t.validation_scored:
                    res = (f"not scored ({t.status}; would be {lvl})" if lvl != "not_scored"
                           else f"not scored ({t.status})")
                else:
                    res = {"soft_fail": "marginal (soft_fail)"}.get(lvl, lvl)
                z = ev.z
            else:
                ev, lvl, z, res = None, status, None, status
                if not t.validation_scored:
                    res = f"not scored ({t.status}); {status}"
            count = counts.setdefault(role, {"scored": 0, "pass": 0, "marginal": 0, "fail": 0, "blocked/error": 0,
                                             "not scored": 0})
            if not t.validation_scored:
                count["not scored"] += 1
            else:
                count["scored"] += 1
                if status != "ok":
                    count["blocked/error"] += 1
                elif lvl == "pass":
                    count["pass"] += 1
                elif lvl == "soft_fail":
                    count["marginal"] += 1
                else:
                    count["fail"] += 1
            band, corners_pass = _helper_corner_band(t, rec, corners)
            flags = [TARGET_FLAGS[t.id]] if t.id in TARGET_FLAGS else []
            if calibrated and t.id in CALIBRATED_FLAGS:
                flags.append(CALIBRATED_FLAGS[t.id])
            if rec.get("predicted_nonfinite"):
                flags.append("prediction not finite")
            if rec.get("artefact_fallbacks"):
                flags.append(f"artefact fallback: {_helper_fmt_value(rec['artefact_fallbacks'])}")
            pred_txt = ("nan" if rec.get("predicted_nonfinite") and rec.get("predicted") is None
                        else _helper_fmt_value(rec.get("predicted")))
            rows.setdefault(role, []).append(
                f"| {t.id} | {t.status} | {_helper_md_cell(t.quantity)} | {_helper_md_cell(_helper_measured_text(t))} | "
                f"{_helper_md_cell(pred_txt)} | {_helper_md_cell(band)} | "
                f"{_helper_fmt_num(z, 3)} | {_helper_md_cell(_helper_tolerance_text(t.tolerance))} | {_helper_md_cell(res)} | {corners_pass} | "
                f"{_helper_md_cell('; '.join(flags))} |")
            if t.validation_scored and status == "ok" and z is not None:
                zrows.append((t.id, z, "pass" if lvl == "pass" else ("marginal" if lvl == "soft_fail" else "fail")))
    out += ["| role | scored | pass | marginal | fail | blocked or error | not scored |",
            "|---|---|---|---|---|---|---|"]
    for role, count in counts.items():
        out.append(f"| {role} | {count['scored']} | {count['pass']} | {count['marginal']} | {count['fail']} | "
                   f"{count['blocked/error']} | {count['not scored']} |")
    out += ["", "VAL-4c is not an independent third pass of the VAL-4 group, and VAL-4c and BND-4 rest on the same "
            "printed spread (target split handoff, request 4).", ""]
    if charts and zrows:
        _io_chart_z(zrows, chart_dir / "targets_z.svg")
    if zrows:
        out += [f"![z-scores of the scored targets]({helper_chart_link(chart_dir / 'targets_z.svg', report_dir)})", ""]
    head = ["| id | status | quantity | measured +- sigma | predicted (nominal) | band (corners) | z | tolerance | "
            "result | corners pass | flags |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for role in targets_io.TARGET_ROLES:
        out += ([f"### 1.{targets_io.TARGET_ROLES.index(role) + 1} {role.capitalize()} targets", ""] + head
                + rows.get(role, []) + [""])
    notes = [(r["id"], n) for r in pred_part["records"] for n in r.get("notes") or []]
    if notes:
        out += ["<details><summary>Replica notes (assumptions and blocked reasons, per target)</summary>", ""]
        for i, n in notes:
            out.append(f"- **{i}**: {_helper_md_cell(n[:400])}{'...' if len(n) > 400 else ''}")
        out += ["", "</details>", ""]
    return out
