# Describe each target and compare the hardware value with the simulated measurement.
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Mapping

import numpy as np

from mrm.validation import targets_io
from mrm.validation.target_measurements.types import Target
from mrm.validation.reporting.calibration import (
    _validation_calibrated,
)
from mrm.validation.reporting.definitions import (
    CALIBRATED_FLAGS,
    LIGHTMATTER_2025_DEFAULT,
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
def _helper_tolerance_text(
    tol: Mapping,  # tol = tolerance (target units) - frozen tolerance record with its kind and limits - type Mapping
) -> str:  # return = text (target units) - tolerance column text - type str
    k = tol.get("kind")
    # an absolute or relative tolerance shows its kind and value.
    if k in ("abs", "rel"):
        return f"{k} {_helper_fmt_num(tol.get('value'))}"
    # an interval shows its bounds.
    if k == "interval":
        return f"in [{_helper_fmt_num(tol.get('lo'))}, {_helper_fmt_num(tol.get('hi'))}]"
    # an inequality shows its operator and value.
    if k == "inequality":
        s = f"{tol.get('op')} {_helper_fmt_num(tol.get('value'))}"
        # add the hard limit when one is set.
        return s + (f" (hard {_helper_fmt_num(tol['hard_value'])})" if tol.get("hard_value") is not None else "")
    # a band shows its bounds and slack.
    if k == "band":
        s = f"band [{_helper_fmt_num(tol.get('lo'))}, {_helper_fmt_num(tol.get('hi'))}] slack {_helper_fmt_num(tol.get('slack', 0))}"
        # mark a band that accepts either sign.
        return s + (" either sign" if tol.get("either_sign") else "")
    # an rms tolerance shows its limit.
    if k == "rms_abs":
        return f"rms <= {_helper_fmt_num(tol.get('value'))}"
    # a contour asymmetry shows its offset tolerance and requirement.
    if k == "contour_asymmetry":
        return f"offsets abs {_helper_fmt_num(tol.get('abs'))}, {tol.get('require')}"
    # any other kind is shown by name.
    return str(k)


# format the measured target value with sigma and units for the measured column.
def _helper_measured_text(
    t: Target,  # t = target (target units) - target with its measured value, sigma and unit - type Target
) -> str:  # return = text (target units) - measured value with sigma and unit - type str
    v = t.value
    # a curve shows its y values at the named x values.
    if isinstance(v, Mapping) and "y" in v and "x" in v:
        s = f"{_helper_fmt_value(v['y'])} at {v.get('x_name')} {_helper_fmt_value(v['x'])}"
    # a rectified sine shows its parameters.
    elif isinstance(v, Mapping) and v.get("form") == "rectified_sine":
        s = f"rectified sine {_helper_fmt_value(v.get('params'))}"
    else:
        # any other value is formatted directly.
        s = _helper_fmt_value(v)
    # append the sigma when the target has one.
    if t.sigma is not None:
        s += f" +- {_helper_fmt_value(t.sigma)}"
    # append the target unit, except the units '1' and 'mixed'.
    return s + (f" {t.unit}" if t.unit not in ("1", "mixed") else "")


# return the prediction band text and the corner pass count for target `t`.
# include the nominal prediction and successful corner predictions that match the first prediction's size.
# report scalar bounds, a trajectory marker, or the largest element deviation from nominal.
# Without a successful nominal prediction, report the widest element range across corners.
def _helper_corner_band(
    t: Target,  # t = target (target units) - target whose corner predictions are combined - type Target
    rec: Mapping,  # rec = record (target units) - nominal prediction record with replica_status and predicted - type Mapping
    corners: Mapping[str, Mapping],  # corners = predictions (target units) - status and predicted value of each target for each corner - type Mapping[str, Mapping]
) -> tuple[
    str,  # return[0] = band (target units) - prediction band text, or '-' without a successful prediction - type str
    str,  # return[1] = passes (1) - passing corners over successful corners, or '-' - type str
]:
    vals = []
    # include the nominal prediction when it succeeded.
    if rec.get("replica_status") == "ok":
        vals.append(rec.get("predicted"))
    passes, n = 0, 0
    # add each successful corner prediction.
    for corner, preds in corners.items():
        pred = preds.get(t.id) or {}
        # a corner without a successful prediction is left out.
        if pred.get("status") != "ok":
            continue
        n += 1
        vals.append(pred.get("predicted"))
        # count the corners whose prediction passes the tolerance.
        if t.validation_scored:
            # score the corner prediction against the frozen tolerance.
            try:
                # count a passing corner.
                if targets_io.validation_score_prediction(t, pred.get("predicted")).level == "pass":
                    passes += 1
            except Exception:                                           # noqa: BLE001
                # a corner prediction that cannot be scored is not counted as a pass.
                pass
    # without any successful prediction there is no band.
    if not vals:
        return (
            "-",
            "-",
        )
    flats = [_helper_flatten(v) for v in vals]
    size = flats[0].size
    # keep the predictions that match the first prediction's size.
    flats = [f for f in flats if f.size == size]
    flat_vals = np.vstack(flats)                       # one row per world, the nominal first when it ran ok
    # silence runtime warnings while taking the element ranges.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        # take the smallest and largest finite value of each element across the predictions.
        lo, hi = np.nanmin(flat_vals, axis=0), np.nanmax(flat_vals, axis=0)
    # report scalar bounds.
    if size == 1:
        txt = f"[{_helper_fmt_num(lo[0])}, {_helper_fmt_num(hi[0])}]"
    # a trajectory is marked rather than bounded.
    elif isinstance(vals[0], Mapping) and "t_s" in vals[0]:
        txt = "(trajectory)"
    # without a successful nominal prediction, report the widest element range across corners.
    elif rec.get("replica_status") != "ok":
        # the widest range is the largest hi - lo over the elements.
        txt =f"corners only: element ranges up to {_helper_fmt_num(float(np.nanmax(hi - lo)))} wide"
    else:
        # report the largest element deviation from a finite nominal prediction, or NaN otherwise.
        dev = (np.nanmax(np.abs(flat_vals - flat_vals[0]), axis=0) if np.all(np.isfinite(flat_vals[0]))
               else np.full(size, np.nan))
        # show nan when no deviation is finite.
        txt = f"nominal +- up to {_helper_fmt_num(np.nanmax(dev)) if np.any(np.isfinite(dev)) else 'nan'}"
    # count passes only for a scored target with successful corners.
    return (
        txt,
        f"{passes}/{n}" if t.validation_scored and n else "-",
    )


# build section 1 Markdown - role counts, the z chart and one row per target.
def _helper_section_targets(
    data: Mapping,  # data = sections (mixed units) - cached report data with the predictions part - type Mapping
    presets: Mapping[str, str],  # presets = devices (1) - preset name for LIGHTMATTER_2026 and LIGHTMATTER_2025 - type Mapping[str, str]
    chart_dir: Path,  # chart_dir = charts (1) - folder for the z chart - type Path
    charts: bool,  # charts = draw (1) - write chart files as well as linking them - type bool scalar
    report_dir: Path,  # report_dir = directory (1) - folder containing the Markdown report - type Path
) -> list[str]:  # return = lines (1) - Markdown lines for section 1 - type list[str]
    pred_part = data.get("predictions")
    out = ["## 1. Targets: measured, predicted, scored", "", '<a id="targets"></a>', ""]
    # an uncomputed predictions part leaves only the recompute instruction.
    if not pred_part:
        return out + ["Not computed yet: run `python -m mrm.validation.report --recompute predictions`.", ""]
    recs = {r["id"]: r for r in pred_part["records"]}
    corners = pred_part.get("corners") or {}
    out += [f"Replica protocols (`mrm.validation.replicas`) on the nominal world (every uncertainty entry at its "
            f"nominal, no device variation): LIGHTMATTER_2026 targets on `{presets['LIGHTMATTER_2026']}`, LIGHTMATTER_2025 bench targets on "
            f"`{presets['LIGHTMATTER_2025']}`. Scored with `targets_io.validation_score_prediction` against the frozen tolerances only; sigma enters "
            "only z = max |residual_i| / sigma_i. **Band** = the range of the prediction over the nominal world and "
            f"the {len(corners)} named corners of the uncertainty set (each corner's alternatives applied to the same "
            "presets): a hypothesis range, not a probability interval. **Corners pass** counts the corners whose "
            "prediction passes the tolerance.", ""]
    # warn when a preset other than lightmatter_2026_eight_ring_transmitter has no LIGHTMATTER_2025 companion.
    if presets["LIGHTMATTER_2026"] != "lightmatter_2026_eight_ring_transmitter" and presets["LIGHTMATTER_2025"] == LIGHTMATTER_2025_DEFAULT:
        out += [f"Warning: no LIGHTMATTER_2025 companion of `{presets['LIGHTMATTER_2026']}` exists, so the LIGHTMATTER_2025 bench targets run on the "
                f"uncalibrated `{LIGHTMATTER_2025_DEFAULT}`.", ""]
    unapplied: dict[str, set] = {}                   # {"<corner> on the <plant> plant (...): <note>" - {target ids}}
    target_of = {t.id: t for role in targets_io.TARGET_ROLES for t in targets_io.io_load_targets(role)}
    # collect the corners that could not be applied.
    for corner, preds in corners.items():
        # group the affected targets by corner, plant and error note.
        for tid, pred in preds.items():
            # list only a corner error for a known target.
            if pred.get("status") == "error" and tid in target_of:
                plant = _helper_plant_key(target_of[tid])
                unapplied.setdefault(f"{corner} on the {plant} plant "
                                     f"(`{presets[plant]}`): {pred.get('note', '')[:160]}", set()).add(tid)
    # name the corners left out of the band and the corner count.
    if unapplied:
        # join each corner note with its number of targets.
        out += ["Corners that could not be applied (left out of the band and of the corner count): "
                + "; ".join(f"{k} ({len(v)} targets)" for k, v in sorted(unapplied.items())) + ".", ""]
    calibrated = _validation_calibrated(presets["LIGHTMATTER_2026"])
    # the uncalibrated lightmatter_2026_eight_ring_transmitter preset has prior-predictive calibration rows.
    if presets["LIGHTMATTER_2026"] == "lightmatter_2026_eight_ring_transmitter":
        out += ["The preset is uncalibrated: no parameter was fitted to any target, so the calibration rows are "
                "prior-predictive residuals, not fit residuals.", ""]
    # a calibrated preset has fit residuals in its calibration rows.
    elif calibrated:
        out += [f"Preset `{presets['LIGHTMATTER_2026']}` (and its LIGHTMATTER_2025 bench `{presets['LIGHTMATTER_2025']}`) was fitted to the calibration "
                "targets only (section 3.1): the calibration rows are fit residuals under the replicas' own "
                "protocols, not predictions. The validation and bounds rows are held-out predictions: the "
                "calibration never read them. Where the fit's protocol differs from the replica's, or the fit did "
                "not reach a target, the row is flagged.", ""]
    # score every target and build its table row
    rows, zrows = {}, []                             # rows by role and (id, z, result) chart rows
    counts: dict[str, dict[str, int]] = {}
    # visit the targets of each role in role order.
    for role in targets_io.TARGET_ROLES:
        # score each target of this role.
        for t in targets_io.io_load_targets(role):
            # a target without a saved record is reported as missing.
            rec = recs.get(t.id, {"replica_status": "missing", "predicted": None, "notes": []})
            status = rec.get("replica_status")
            # score a successful prediction against the frozen tolerance.
            if status == "ok":
                pred = rec.get("predicted")
                # score nan when the saved prediction was non-finite and stored as None.
                ev = targets_io.validation_score_prediction(t, float("nan") if rec.get("predicted_nonfinite") and pred is None else pred)
                lvl = ev.level
                # an unscored target shows the level it would have had.
                if not t.validation_scored:
                    # include the level unless it is not_scored.
                    res = (f"not scored ({t.status}; would be {lvl})" if lvl != "not_scored"
                           else f"not scored ({t.status})")
                else:
                    # a scored target shows its level, with soft_fail named marginal.
                    res = {"soft_fail": "marginal (soft_fail)"}.get(lvl, lvl)
                z = ev.z
            else:
                # A blocked or failed replica supplies no prediction to compare with the measured target.
                ev, lvl, z, res = None, status, None, status
                # an unscored target also names its status.
                if not t.validation_scored:
                    res = f"not scored ({t.status}); {status}"
            # count the result under its role.
            count = counts.setdefault(role, {"scored": 0, "pass": 0, "marginal": 0, "fail": 0, "blocked/error": 0,
                                             "not scored": 0})
            # an unscored target is counted separately.
            if not t.validation_scored:
                count["not scored"] += 1
            else:
                # a scored target adds to the scored count and to one result.
                count["scored"] += 1
                # a failed replica counts as blocked or error.
                if status != "ok":
                    count["blocked/error"] += 1
                # a pass counts as pass.
                elif lvl == "pass":
                    count["pass"] += 1
                # a soft_fail counts as marginal.
                elif lvl == "soft_fail":
                    count["marginal"] += 1
                else:
                    # any other level counts as fail.
                    count["fail"] += 1
            band, corners_pass = _helper_corner_band(t, rec, corners)
            # start with the fixed caveat for this target, when it has one.
            flags = [TARGET_FLAGS[t.id]] if t.id in TARGET_FLAGS else []
            # add the calibrated-preset flag for a calibrated preset.
            if calibrated and t.id in CALIBRATED_FLAGS:
                flags.append(CALIBRATED_FLAGS[t.id])
            # flag a non-finite prediction.
            if rec.get("predicted_nonfinite"):
                flags.append("prediction not finite")
            # flag any artefact fallback used by the replica.
            if rec.get("artefact_fallbacks"):
                flags.append(f"artefact fallback: {_helper_fmt_value(rec['artefact_fallbacks'])}")
            # show nan for a non-finite prediction stored as None.
            pred_txt = ("nan" if rec.get("predicted_nonfinite") and rec.get("predicted") is None
                        else _helper_fmt_value(rec.get("predicted")))
            rows.setdefault(role, []).append(
                f"| {t.id} | {t.status} | {_helper_md_cell(t.quantity)} | {_helper_md_cell(_helper_measured_text(t))} | "
                f"{_helper_md_cell(pred_txt)} | {_helper_md_cell(band)} | "
                f"{_helper_fmt_num(z, 3)} | {_helper_md_cell(_helper_tolerance_text(t.tolerance))} | {_helper_md_cell(res)} | {corners_pass} | "
                f"{_helper_md_cell('; '.join(flags))} |")
            # chart each scored and successful target that has a z value.
            if t.validation_scored and status == "ok" and z is not None:
                # label the bar pass, marginal or fail.
                zrows.append((t.id, z, "pass" if lvl == "pass" else ("marginal" if lvl == "soft_fail" else "fail")))
    out += ["| role | scored | pass | marginal | fail | blocked or error | not scored |",
            "|---|---|---|---|---|---|---|"]
    # add one summary row per role.
    for role, count in counts.items():
        out.append(f"| {role} | {count['scored']} | {count['pass']} | {count['marginal']} | {count['fail']} | "
                   f"{count['blocked/error']} | {count['not scored']} |")
    out += ["", "VAL-4c is not an independent third pass of the VAL-4 group, and VAL-4c and BND-4 rest on the same "
            "printed spread (target split handoff, request 4).", ""]
    # draw the z chart only when charts are requested and a target has a z value.
    if charts and zrows:
        # write the chart as targets_z.svg in the chart folder.
        _io_chart_z(zrows, chart_dir / "targets_z.svg")
    # link the z chart when a target has a z value.
    if zrows:
        # link targets_z.svg relative to the report folder.
        out += [f"![z-scores of the scored targets]({helper_chart_link(chart_dir / 'targets_z.svg', report_dir)})", ""]
    head = ["| id | status | quantity | measured +- sigma | predicted (nominal) | band (corners) | z | tolerance | "
            "result | corners pass | flags |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    # add one table per role.
    for role in targets_io.TARGET_ROLES:
        # number each role's subsection from its position in TARGET_ROLES.
        out += ([f"### 1.{targets_io.TARGET_ROLES.index(role) + 1} {role.capitalize()} targets", ""] + head
                + rows.get(role, []) + [""])
    notes = [(r["id"], n) for r in pred_part["records"] for n in r.get("notes") or []]
    # list the replica notes in a collapsed block.
    if notes:
        out += ["<details><summary>Replica notes (assumptions and blocked reasons, per target)</summary>", ""]
        # add each note under its target id.
        for i, n in notes:
            # shorten each note to 400 characters and mark a longer note with '...'.
            out.append(f"- **{i}**: {_helper_md_cell(n[:400])}{'...' if len(n) > 400 else ''}")
        out += ["", "</details>", ""]
    return out
