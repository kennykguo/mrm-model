# Check the fit record against the hardware generation and calibration-only targets.
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from mrm.validation import targets_io
from mrm.validation.reporting.definitions import (
    C_BLUE,
    C_GREY,
    C_INK,
    FIT_RECORD_PRESETS,
    REPO,
)
from mrm.validation.reporting.formatting import (
    _helper_fmt_num,
    _helper_fmt_value,
    _helper_md_cell,
)
from mrm.validation.reporting.plots import (
    _helper_pyplot,
    _io_save_svg,
)
from mrm.validation.reporting.provenance import (
    helper_chart_link,
)


# section 3 - identifiability and the calibration record
# return True when a non-base preset has a calibration output record.
def _validation_calibrated(preset: str) -> bool:
    return preset != "g26" and bool(_io_calibration_outputs(preset))


# read calibration result records that apply to `preset`.
# scan JSON files under mrm/calibration/ and docs/calibration/.
# Accept schemas that start with `mrm.calibration` and name this preset.
# Records without a preset apply only to `FIT_RECORD_PRESETS`.
# this includes latest_fit.json, which describes the g26 and G25 fit that writes g26_calibrated.
def _io_calibration_outputs(preset: str) -> list[dict]:
    out = []
    for root in (REPO / "mrm" / "calibration", REPO / "docs" / "calibration"):
        if not root.is_dir():
            continue
        for f in sorted(root.rglob("*.json")):
            try:
                d = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            if isinstance(d, dict) and str(d.get("schema", "")).startswith("mrm.calibration") and \
                    (d.get("preset") == preset or (d.get("preset") is None and preset in FIT_RECORD_PRESETS)):
                d["_file"] = f.relative_to(REPO).as_posix()
                out.append(d)
    return out


# list violations of the target split rules for the ids used by a fit.
# validation and bounds ids indicate contamination.
# Excluded ids, unknown ids and calibration ids with `fit: false` also violate the split.
# CAL-6 checks apparent thermal sensitivity and may not be fitted.
# see mrm/validation/targets/README.md.
# return an empty list when all ids may be fitted.
def _validation_fit_target_audit(ids: Sequence[str]) -> list[str]:
    cal_targets = {t.id: t for t in targets_io.io_load_calibration_targets()}
    held_out_ids = {t.id for r in targets_io.HELD_OUT_ROLES for t in targets_io.io_load_targets(r)}
    try:
        excluded_ids = {e.id for e in targets_io.io_load_excluded()}
    except Exception:                                                   # noqa: BLE001
        excluded_ids = set()
    out = []
    held_out = sorted({i for i in ids if i in held_out_ids})
    if held_out:
        out.append(f"CONTAMINATION: fitted to held-out {held_out}")
    excluded = sorted({i for i in ids if i in excluded_ids})
    if excluded:
        out.append(f"fitted to excluded {excluded}")
    unknown = sorted({i for i in ids if i not in cal_targets and i not in held_out_ids and i not in excluded_ids})
    if unknown:
        out.append(f"unknown target ids {unknown}")
    not_fittable = sorted({i for i in ids if i in cal_targets and cal_targets[i].raw.get("fit", True) is False})
    if not_fittable:
        out.append(f"fitted to {not_fittable}, which calibration.yaml marks fit: false")
    return out


# plot profile likelihoods for one calibration group.
# show chi2 - chi2_min against each parameter, with the 95 % threshold dashed and prior ends grey.
def _io_chart_profiles(
    profiles: Mapping[str, Mapping],
    path: Path,
) -> None:
    plt = _helper_pyplot()
    names = [n for n, p in profiles.items() if p.get("grid") and p.get("chi2")]
    if not names:
        return
    ncol = min(4, len(names))
    nrow = int(math.ceil(len(names) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(1.9 * ncol + 0.6, 1.6 * nrow + 0.4), squeeze=False)
    for ax in axes.ravel()[len(names):]:
        ax.set_visible(False)
    for ax, n in zip(axes.ravel(), names):
        p = profiles[n]
        x = np.asarray([np.nan if v is None else v for v in p["grid"]], float)
        y = np.asarray([np.nan if v is None else v for v in p["chi2"]], float) - float(p.get("chi2_min") or 0.0)
        ax.plot(x, y, color=C_BLUE, lw=1.0, marker="o", ms=2)
        threshold = p.get("threshold")
        if threshold is not None:
            ax.axhline(float(threshold) - float(p.get("chi2_min") or 0.0), color=C_INK, lw=0.6, ls="--")
        prior = p.get("prior") or []
        for v in prior[:2]:
            if v is not None:
                ax.axvline(float(v), color=C_GREY, lw=0.6)
        if p.get("log"):
            ax.set_xscale("log")
        ax.set_title(str(n).split(".")[-1], fontsize=7)
        ax.tick_params(labelsize=6)
    axes[0][0].set_ylabel("chi2 - min", fontsize=7)
    fig.tight_layout()
    _io_save_svg(fig, path)


# build section 3.1 from a `mrm.calibration.fit/1` record.
# for each group, show the target audit, hypothesis comparison, leaf decisions and profile chart.
def _helper_section_calibration_fit(record: Mapping, chart_dir: Path, charts: bool, report_dir: Path) -> list[str]:
    groups = record.get("groups") or {}
    sha, _, suffix = str(record.get("git_commit") or "").partition("-")          # "<sha>[-dirty]"
    out = [f"From `{record['_file']}` (schema `{record.get('schema')}`, created {record.get('created_utc')}, commit "
           f"`{sha[:12]}`{' with uncommitted changes' if suffix == 'dirty' else ''}). Every target id the fit used "
           "(group targets, per-hypothesis residual targets, leaf decisions) is checked against the frozen split.", ""]
    for group, grp in groups.items():
        fits = grp.get("fits") or {}
        ids = set(map(str, grp.get("targets") or []))
        for fit in fits.values():
            ids |= set(map(str, (fit.get("targets") or {}).keys()))
        for decision in grp.get("decisions") or []:
            ids |= set(map(str, decision.get("targets") or [])) | set(map(str, (decision.get("residual") or {}).keys()))
        audit = _validation_fit_target_audit(sorted(ids))
        comparison = grp.get("comparison") or {}
        out += [f"**Group `{group}`** (nominal hypothesis `{grp.get('nominal')}`, best `{comparison.get('best')}`). "
                f"Targets: {', '.join(sorted(ids)) or 'none'}. Audit: "
                + ("**" + "; ".join(audit) + "**" if audit else "ok (calibration ids only)") + ".", ""]
        rows = comparison.get("rows") or []
        if rows:
            out += ["| hypothesis | chi2 | dof | Birge ratio^2 | delta chi2 | likelihood ratio (Birge) | delta AIC |",
                    "|---|---|---|---|---|---|---|"]
            for r in rows:
                fit = fits.get(r.get("hypothesis")) or {}
                out.append(f"| {_helper_md_cell(r.get('hypothesis'))} | {_helper_fmt_num(r.get('chi2'))} | {r.get('dof')} | "
                           f"{_helper_fmt_num(fit.get('birge2'))} | {_helper_fmt_num(r.get('delta_chi2'))} | "
                           f"{_helper_fmt_num(r.get('likelihood_ratio_birge'))} | {_helper_fmt_num(r.get('delta_aic'))} |")
            if comparison.get("note"):
                out += ["", _helper_md_cell(comparison["note"])]
            out.append("")
        decisions = grp.get("decisions") or []
        if decisions:
            out += ["| leaf | scope | value (was) | provenance (was) | 95 % profile hull | prior | width / prior | "
                    "rule | unique | targets |", "|---|---|---|---|---|---|---|---|---|---|"]
            for decision in decisions:
                ident = decision.get("identifiable") or {}
                out.append(f"| `{decision.get('path')}` | {decision.get('scope')} | "
                           f"{_helper_md_cell(_helper_fmt_value(decision.get('value')))} "
                           f"({_helper_md_cell(_helper_fmt_value(decision.get('previous_value')))}) | {decision.get('provenance')} "
                           f"({decision.get('previous_provenance')}) | "
                           f"{_helper_md_cell(_helper_fmt_value(ident.get('profile_95')))} | "
                           f"{_helper_md_cell(_helper_fmt_value(ident.get('prior')))} | {_helper_fmt_num(ident.get('width_frac'), 3)} | "
                           f"{_helper_md_cell(ident.get('rule'))} | {_helper_md_cell(_helper_fmt_value(ident.get('unique')))} | "
                           f"{_helper_md_cell(_helper_fmt_value(decision.get('targets')))} |")
            out.append("")
        # show profiles for the written nominal hypothesis to match the leaf decisions above.
        # use the best hypothesis when the nominal has no profiles.
        hyp = grp.get("nominal") if (grp.get("profiles") or {}).get(grp.get("nominal")) else comparison.get("best")
        profiles = (grp.get("profiles") or {}).get(hyp) or {}
        if profiles:
            f = chart_dir / f"profiles_{re.sub(r'[^a-z0-9_]+', '_', str(group).lower())}.svg"
            if charts:
                _io_chart_profiles(profiles, f)
            out += [f"![profile likelihoods, group {group}, hypothesis {hyp}]({helper_chart_link(f, report_dir)})", ""]
    if record.get("notes"):
        out += ["Calibration notes: " + _helper_md_cell("; ".join(map(str, record["notes"]))), ""]
    return out
