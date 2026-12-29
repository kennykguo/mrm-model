# Explain parameter identifiability, uncertainty, controller comparisons and source generations.
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Mapping

import numpy as np

from mrm.params import Config, Derived
from mrm.validation import sensitivity, targets_io
from mrm.validation.reporting.calibration import (
    _io_calibration_outputs,
    _validation_fit_target_audit,
    _helper_section_calibration_fit,
)
from mrm.validation.reporting.definitions import (
    SCENARIO_REPLICAS,
)
from mrm.validation.reporting.formatting import (
    _helper_fmt_num,
    _helper_fmt_value,
    _helper_md_cell,
)
from mrm.validation.reporting.plots import (
    _io_chart_sobol,
    _io_chart_svd,
    _io_chart_tornado,
)
from mrm.validation.reporting.provenance import (
    helper_chart_link,
)


# build section 3 Markdown - the Jacobian screen, calibration records and calibrated-leaf audit.
def _helper_section_identifiability(
    cfg: Config,  # cfg = preset (declared units) - loaded device configuration whose calibrated leaves are audited - type Config
    data: Mapping,  # data = sections (mixed units) - cached report data with the identifiability part - type Mapping
    preset: str,  # preset = device (1) - LIGHTMATTER_2026 preset named in the report - type str
    chart_dir: Path,  # chart_dir = charts (1) - folder for the section 3 charts - type Path
    charts: bool,  # charts = draw (1) - write chart files as well as linking them - type bool scalar
    report_dir: Path,  # report_dir = directory (1) - folder containing the Markdown report - type Path
) -> list[str]:  # return = lines (1) - Markdown lines for section 3 - type list[str]
    ident_part = data.get("identifiability")
    out = ["## 3. Identifiability of the calibration parameters", "", '<a id="identifiability"></a>', ""]
    # an uncomputed identifiability part leaves only the recompute instruction.
    if not ident_part:
        out += ["Not computed yet: run `python -m mrm.validation.report --recompute identifiability`.", ""]
    else:
        # describe the Jacobian screen from the cached part.
        svd = ident_part.get("svd") or {}
        # name the step as a percentage of the prior range, and the preset as uncalibrated for lightmatter_2026_eight_ring_transmitter or calibrated otherwise.
        out += [f"Jacobian of the calibration replicas (calibration targets only; the scenario calibrations "
                f"{', '.join(SCENARIO_REPLICAS)} and the never-fitted CAL-6 left out) with respect to "
                f"{len(ident_part['params'])} candidate parameters of the calibration targets, by central differences "
                f"of {_helper_fmt_num(100 * ident_part['meta'].get('rel_step', 0.05))} % of each prior range (one-sided at a "
                "range end), "
                "at the preset's values. Entries are normalized: residual sigmas (the target sigma; a quarter of an "
                "interval tolerance or half an abs/rel tolerance where no sigma is printed) per prior half-width "
                "(the leaf's `range`). In these units the half-prior rule (95 % interval at most half the "
                "prior range) is 1.96 sigma <= 0.5, i.e. a direction is identified when its singular value is at "
                f"least {sensitivity.HALF_PRIOR_SINGULAR_VALUE:.2f}.", "",
                "This is a local, linearized screen at a point that is not a fit (the preset is "
                + ("uncalibrated" if preset == "lightmatter_2026_eight_ring_transmitter" else "the calibrated one") + "): a parameter that fails it "
                "cannot be tagged `calibrated` from these targets; one that passes still needs the profile "
                "likelihood (below). The screen works in linear coordinates of each range and fits all "
                "candidates jointly; the calibration task applies the rule to profile intervals per group, in log "
                "coordinates for a log-scale parameter, so its verdicts can differ.", ""]
        # summarize the SVD when it was computed.
        if svd:
            # count the directions that pass the rule.
            out += [f"Residuals used: {svd.get('n_residuals_used')} (dropped as non-finite: "
                    f"{svd.get('n_residuals_dropped')}); rank {svd.get('rank')} of {len(svd.get('names', []))}; "
                    f"condition number {_helper_fmt_num(svd.get('condition'))}; directions passing the rule: "
                    f"{sum(1 for x in svd.get('directions', []) if x['identified'])} of "
                    f"{len(svd.get('directions', []))}.", ""]
            # draw the singular-value chart only when charts are requested.
            if charts:
                # write identifiability_svd.svg in the chart folder.
                _io_chart_svd(svd["s"], svd["threshold_singular_value"], chart_dir / "identifiability_svd.svg")
            # link the chart relative to the report folder.
            out += [f"![singular values]({helper_chart_link(chart_dir / 'identifiability_svd.svg', report_dir)})", ""]
            out += ["| k | singular value | rule | largest loadings |", "|---|---|---|---|"]
            # add one row per direction with its largest loadings.
            for k, direction in enumerate(svd["directions"], start=1):
                loadings = ", ".join(f"{n.split('.')[-1]} {v:+.2f}" for n, v in direction["loadings"])
                # show whether the direction passes the rule.
                out.append(f"| {k} | {_helper_fmt_num(direction['s'], 3)} | "
                           f"{'identified' if direction['identified'] else 'not identified'} | "
                           f"{_helper_md_cell(loadings)} |")
            out.append("")
        svd_index = {n: i for i, n in enumerate((svd or {}).get("names", []))}
        out += ["| parameter | meant to explain | prior range | value | column norm | linearized 95 % interval / "
                "prior range | half-prior rule | provenance |", "|---|---|---|---|---|---|---|---|"]
        # add one row per candidate parameter.
        for p in ident_part["params"]:
            # a skipped parameter shows its reason.
            if "skipped" in p:
                out.append(f"| `{p['path']}` | {_helper_md_cell(p['identifies'])} | | | | skipped: {_helper_md_cell(p['skipped'])} "
                           "| | |")
                # the row is complete without SVD columns.
                continue
            i = svd_index.get(p["path"])
            # a parameter outside the SVD has no interval.
            half_width = svd["half_width_95"][i] if i is not None else None
            # show the column norm of a parameter in the SVD, and pass when the interval is at most half the prior range.
            out.append(f"| `{p['path']}` | {_helper_md_cell(p['identifies'])} | "
                       f"[{_helper_fmt_num(p['prior'][0])}, {_helper_fmt_num(p['prior'][1])}] | "
                       f"{_helper_fmt_num(p.get('value'))} | {_helper_fmt_num(svd['column_norm'][i], 3) if i is not None else '-'} | "
                       f"{_helper_fmt_num(half_width, 3)} | "
                       f"{'pass' if half_width is not None and half_width <= 0.5 else 'fail'} "
                       f"| {p.get('provenance')} |")
        kept = [p for p in ident_part["params"] if p.get("kept")]
        # list the parameters moved on the LIGHTMATTER_2026 plant only.
        if kept:
            # join each parameter with the kept plants' notes.
            out += ["", "Moved on the LIGHTMATTER_2026 plant only (the other plant's leaf has another value, so it is a different "
                    "physical quantity there; its targets get a zero column): " + "; ".join(
                        f"`{p['path']}` ({_helper_md_cell('; '.join(p['kept'].values()))})" for p in kept) + "."]
        # list each base target result, with its z when one exists.
        out += ["", "Base point (the preset's values): " + ", ".join(
            f"{r['id']} {r['level']}" + (f" (z {_helper_fmt_num(r['z'], 3)})" if r.get("z") is not None else "")
            for r in ident_part.get("base_evaluation", [])) + ".", ""]
        # name the parameters with a zero column or a failing rule.
        if svd:
            col_norm = np.asarray(svd["column_norm"], float)
            # Flag numerically negligible slopes relative to the largest measured response in this particular study.
            zero = [n for n, c in zip(svd["names"], col_norm) if c <= 1e-9 * max(col_norm.max(), 1e-300)]
            # a parameter whose interval is not at most half the prior range fails the rule.
            fail = [n for n, h in zip(svd["names"], svd["half_width_95"]) if not h <= 0.5]
            # list the parameters that no target responds to.
            if zero:
                # join the parameter names into the sentence.
                out += ["The measured targets show negligible local response to " + ", ".join(f"`{n}`" for n in zero) + " in this preset "
                        "at the tested step size (column norm at most 1e-9 of the largest).", ""]
            # list the parameters that fail the rule.
            if fail:
                # join the parameter names into the sentence.
                out += [f"Failing the linearized half-prior rule (all {len(svd['names'])} fitted jointly): " +
                        ", ".join(f"`{n}`" for n in fail) + ". They keep `assumed` (or their current provenance) with "
                        "a range unless another target is added.", ""]
            # Ten scale units is a reporting threshold for a poor linearization point, independent of each target’s pass limit.
            big = [r["id"] for r in ident_part.get("base_evaluation", []) if r.get("z") is not None and r["z"] > 10]
            # add the caution only when such targets exist.
            if big:
                # join the target ids into the caution.
                out += ["Caution: " + ", ".join(big) + " miss by more than 10 sigma at this point, so the largest "
                        "singular values describe the slope far from any fit (CAL-2 also crosses critical coupling, "
                        "where the notch depth is not smooth). The linearization says which combinations the targets "
                        "constrain, not the values a fit would reach; a model-form error (a target no parameter "
                        "value can reach) shows up as a large residual that survives the fit, not here.", ""]
    # profile likelihoods (calibration task) and the calibrated-leaf audit
    out += ["### 3.1 Profile likelihoods (calibration task)", ""]
    cal_records = _io_calibration_outputs(preset)
    # state where calibration records are expected when none is found.
    if not cal_records:
        out += ["No calibration output for this preset was found (`mrm/calibration/latest_fit.json`, schema "
                "`mrm.calibration.fit/1`, or a JSON file under `mrm/calibration/` or `docs/calibration/` with "
                "`schema: mrm.calibration...`, `preset` and `parameters: [{path, prior, estimate, profile_ci95, "
                "half_prior_rule, unique, targets, residual}]`). The profile likelihoods are therefore not "
                "shown.", ""]
    # add each calibration record.
    for record in cal_records:
        # a record with groups is built by the fit/1 section builder.
        if isinstance(record.get("groups"), Mapping):
            out += _helper_section_calibration_fit(record, chart_dir, charts, report_dir)
            # skip the parameter table for this record.
            continue
        fitted_params = record.get("parameters") or []
        ids = sorted({str(x) for p in fitted_params for x in (p.get("targets") or [])})
        audit = _validation_fit_target_audit(ids)
        # state the record file, the fitted targets and the audit result.
        out += [f"From `{record['_file']}`. Fitted targets: {', '.join(ids) or 'none listed'}; audit: "
                + ("; ".join(audit) if audit else "every fitted id is a calibration.yaml id with fit allowed") + ".",
                "",
                "| parameter | prior | estimate | 95 % profile interval | half-prior rule | unique | targets | "
                "residual |",
                "|---|---|---|---|---|---|---|---|"]
        # add one row per fitted parameter.
        for p in fitted_params:
            out.append(f"| `{p.get('path')}` | {_helper_md_cell(_helper_fmt_value(p.get('prior')))} | "
                       f"{_helper_md_cell(_helper_fmt_value(p.get('estimate')))} | "
                       f"{_helper_md_cell(_helper_fmt_value(p.get('profile_ci95')))} | "
                       f"{_helper_md_cell(_helper_fmt_value(p.get('half_prior_rule')))} | "
                       f"{_helper_md_cell(_helper_fmt_value(p.get('unique')))} | {_helper_md_cell(_helper_fmt_value(p.get('targets')))} | "
                       f"{_helper_md_cell(_helper_fmt_value(p.get('residual')))} |")
        out.append("")
    calibrated_leaves = [(p, leaf) for p, leaf in sorted(cfg.leaves.items()) if leaf.provenance == "calibrated"]
    out += ["### 3.2 Leaves tagged `calibrated` in this preset", ""]
    # state that the preset has no calibrated leaf.
    if not calibrated_leaves:
        out += [f"None: preset `{cfg.name}` has no `calibrated` leaf.", ""]
    else:
        # audit each calibrated leaf.
        out += ["| leaf | value | targets | residual | identifiable | audit |", "|---|---|---|---|---|---|"]
        jacobian_params = {p["path"]: p for p in (ident_part or {}).get("params", [])}
        svd_index = {n: i for i, n in enumerate(((ident_part or {}).get("svd") or {}).get("names", []))}
        # add one row per calibrated leaf.
        for p, leaf in calibrated_leaves:
            audit = []
            # every calibrated leaf must name its targets.
            if not leaf.targets:
                audit.append("no targets listed (every calibrated leaf must name its targets)")
            audit += _validation_fit_target_audit([str(x) for x in (leaf.targets or [])])
            # the half-prior rule needs both the residual and the identifiability record.
            if leaf.residual is None or leaf.identifiable is None:
                audit.append("residual or identifiability missing (the half-prior rule needs both)")
            # check the linearized rule when the leaf is in the SVD.
            if p in svd_index and ident_part and (ident_part.get("svd") or {}).get("half_width_95"):
                # an interval above half the prior range fails the rule.
                if ident_part["svd"]["half_width_95"][svd_index[p]] > 0.5:
                    audit.append("fails the linearized half-prior rule above")
            # note a leaf outside the Jacobian parameter set.
            elif p not in jacobian_params:
                audit.append("not in the Jacobian parameter set")
            out.append(f"| `{p}` | {_helper_fmt_value(leaf.value)} | {_helper_fmt_value(leaf.targets)} | "
                       f"{_helper_fmt_value(leaf.residual)} | "
                       f"{_helper_fmt_value(leaf.identifiable)} | {_helper_md_cell('; '.join(audit) or 'ok')} |")
        out.append("")
    return out


# section 4 - uncertainty propagation
# build section 4 Markdown - the protocol, cost, tornado responses and screened Sobol indices.
def _helper_section_uncertainty(
    data: Mapping,  # data = sections (mixed units) - cached report data with the sensitivity part - type Mapping
    chart_dir: Path,  # chart_dir = charts (1) - folder for the tornado and Sobol charts - type Path
    charts: bool,  # charts = draw (1) - write chart files as well as linking them - type bool scalar
    report_dir: Path,  # report_dir = directory (1) - folder containing the Markdown report - type Path
) -> list[str]:  # return = lines (1) - Markdown lines for section 4 - type list[str]
    sens_part = data.get("sensitivity")
    out = ["## 4. Uncertainty propagation over the uncertainty set", "", '<a id="uncertainty"></a>', ""]
    # an uncomputed sensitivity part leaves only the recompute instruction.
    if not sens_part:
        return out + ["Not computed yet: run `python -m mrm.validation.report --recompute sensitivity`.", ""]
    meta = sens_part["meta"]
    n_top = len(sens_part["top"])
    # describe the protocol, the bootstrap intervals and the cost, stating whether noise replicates were measured.
    out += ["Performance is conditional on the assumed thermal dynamics (heater, crosstalk and aggressor poles) "
            "until question 1 for Lightmatter (the heater step response at the lock point) is answered.", "",
            f"Protocol: controller `{meta['controller']}` under {meta['scenario']}, warm start, self reference, "
            "metrics only (the compare_locks protocol for one controller), variation off (epistemic worlds "
            "only). "
            f"Every world is one row of a u-design injected into `assembly_device_worlds(..., uncertainty='lhs')` and checked "
            "against realize's draws (`mrm.validation.sensitivity`). The tornado moves one entry at a time to its "
            "interval ends or to each reachable hypothesis choice (stress choices with zero weight are corners, not "
            "part of the sampled set), all other entries at nominal; the base world is the nominal world (a "
            "nominal at an interval end becomes 1e-12 of the range from it). The top "
            f"{n_top} entries by normalized swing (largest swing over the metrics, each metric normalized by "
            "its largest finite swing) then get Saltelli (2010) first-order and Jansen total Sobol indices over "
            "their prior (u-space; hypotheses by their weights), the other entries held at nominal, so the indices "
            "are conditional on those. Bootstrap intervals: "
            f"{int(100 * 0.95)} %, {meta.get('n_boot')} resamples. "
            + ("Noise seeds differ by world index (world b uses base + b), so a Saltelli row and its AB_i partner "
               f"also differ in noise: the nominal world rerun with {meta['n_noise_replicates']} other noise seeds "
               "gives the noise variance of each metric below; its share of the output variance is added to every "
               "ST (and is the smallest ST that means anything)." if meta.get("n_noise_replicates") else
               "Noise seeds differ by world index (world b uses base + b); the noise variance was not measured in "
               "this computation."), "",
            f"Cost: {meta['n_tornado_worlds']} tornado worlds + {meta['n_sobol_worlds']} Sobol worlds "
            f"({meta['n_base']} base rows x ({n_top} + 2)), at most {meta['chunk']} worlds per Plant, "
            f"{meta['n_threads']} kernel threads; wall {_helper_fmt_num(meta['wall_s'])} s (Sobol part "
            f"{_helper_fmt_num(meta.get('sobol_wall_s'))} s), peak RSS {_helper_fmt_num(meta['peak_rss_gb'])} GB of the report "
            "process.", ""]
    # list the tornado worlds that start supply-limited.
    if sens_part.get("tornado_supply_limited"):
        # join the world labels into the sentence.
        out += ["Tornado worlds that start supply-limited (the bank cannot hold every lock at the warm start, "
                "experiments handoff): " + ", ".join(f"`{k}`" for k in sens_part["tornado_supply_limited"]) + ".", ""]
    # state the supply-limited fraction of Sobol worlds when it was recorded.
    if sens_part.get("sobol_supply_limited_frac") is not None:
        out += ["Fraction of Sobol worlds that start supply-limited: "
                f"{_helper_fmt_num(sens_part['sobol_supply_limited_frac'], 3)}.", ""]
    base = sens_part["base"]
    # list the nominal world's metric values.
    out += ["Nominal world: " + ", ".join(f"{k} {_helper_fmt_num(v)}" for k, v in base.items()) + ".", ""]

    # show at most 12 moving entries per metric in the tornado table and chart.
    out += ["### 4.1 Tornado (one entry at a time)", ""]
    # add a tornado chart and table for each metric.
    for metric in sens_part["metrics"]:
        key = metric["key"]
        rows = sens_part["tornado"].get(key, [])
        # add the unit to the chart title when the metric has one.
        title = f"{key}" + (f" ({metric['unit']})" if metric["unit"] else "") + "; blue: below nominal, orange: above"
        # name the chart file after the metric.
        f = chart_dir / f"tornado_{key}.svg"
        # a NaN swing means the metric is undefined at every tornado point for this entry.
        moving = [r for r in rows if r["swing"] != 0 and not math.isnan(r["swing"])]
        no_effect = [r["entry"] for r in rows if r["swing"] == 0]
        undefined = [r["entry"] for r in rows if math.isnan(r["swing"])]
        # draw the chart only when charts are requested and the metric has rows.
        if charts and rows:
            # draw the first row when no entry moves the metric.
            _io_chart_tornado(moving or rows[:1], base.get(key, float("nan")), title, f)
        out += [f"**{key}** (nominal {_helper_fmt_num(base.get(key))} {metric['unit']})", "",
                f"![tornado {key}]({helper_chart_link(f, report_dir)})", "",
                "| entry | low end | high end | swing |", "|---|---|---|---|"]
        # add the first 12 moving entries.
        for r in moving[:12]:
            out.append(f"| `{r['entry']}` | {_helper_fmt_num(r['lo'])} ({_helper_md_cell(r['lo_label'])}) | {_helper_fmt_num(r['hi'])} "
                       f"({_helper_md_cell(r['hi_label'])}) | {_helper_fmt_num(r['swing'])} |")
        more = moving[12:]
        # summarize the remaining moving entries by their largest swing.
        if more:
            out.append(f"| ({len(more)} more entries) | | | <= {_helper_fmt_num(max(r['swing'] for r in more))} |")
        out.append("")
        # list the entries that do not change the metric.
        if no_effect:
            # join the entry names into the sentence.
            out += [f"No change of {key} when moved alone (the others at nominal): "
                    + ", ".join(f"`{e}`" for e in no_effect) + ".", ""]
        # list the entries at which the metric is undefined.
        if undefined:
            # join the entry names into the sentence.
            out += [f"{key} is not defined (NaN) at every tornado point of: "
                    + ", ".join(f"`{e}`" for e in undefined) + ".", ""]

    # Sobol indices for the screened entries
    out += ["### 4.2 Sobol indices of the top entries", "",
            "Screened entries: " + ", ".join(f"`{e}`" for e in sens_part["top"]) + ".", ""]
    # draw the Sobol chart only when charts are requested.
    if charts:
        # write sobol.svg in the chart folder.
        _io_chart_sobol(sens_part["sobol"], sens_part["top"], chart_dir / "sobol.svg")
    # link sobol.svg relative to the report folder.
    out += [f"![Sobol indices]({helper_chart_link(chart_dir / 'sobol.svg', report_dir)})", ""]
    # add the Sobol summary and table for each metric.
    for metric in sens_part["metrics"]:
        key = metric["key"]
        sob = sens_part["sobol"].get(key, {})
        # name the transform in the header when one was applied.
        header = f"**{key}**" + (f" (indices of {sob['transform']})" if sob.get("transform") else "")
        # a metric without ST indices shows its notes or 'not computed'.
        if "st" not in sob:
            # show the notes in place of the table.
            out += [header + ": " + "; ".join(sob.get("notes", ["not computed"])), ""]
            # skip the table for this metric.
            continue
        has_binned = "s1_binned" in sob
        # report the noise variance and its share only when the share is finite.
        noise = (f", noise variance {_helper_fmt_num(sob['noise_variance'])} ({_helper_fmt_num(100 * sob['noise_share'], 2)} % of it)"
                 if sob.get("noise_share") is not None and np.isfinite(sob.get("noise_share", np.nan)) else "")
        # sum the available S1, ST and ST lower-bound values.
        sum_s1 = sum(x for x in sob["s1"] if x is not None)
        sum_st = sum(x for x in sob["st"] if x is not None)
        sum_st_lower = sum(r[0] for r in sob["st_ci"] if r[0] is not None)
        # summarize the variance and sums, and add the binned columns when they exist.
        out += [header + f": variance {_helper_fmt_num(sob['variance'])}{noise}, rows dropped as non-finite "
                f"{sob.get('n_rows_dropped_nonfinite', 0)}, sum of S1 {_helper_fmt_num(sum_s1, 3)}"
                + (f" (binned: {_helper_fmt_num(sum(x for x in sob['s1_binned'] if x is not None), 3)})" if has_binned
                   else "")
                + f", sum of ST {_helper_fmt_num(sum_st, 3)}"
                + (f" (sum of the ST lower 95 % bounds {_helper_fmt_num(sum_st_lower, 3)})")
                + ("; " + "; ".join(sob["notes"]) if sob.get("notes") else ""), "",
                "| entry | S1 | S1 95 % |" + (" S1 binned | S1 binned 95 % |" if has_binned else "")
                + " ST | ST 95 % |",
                "|---|---|---|" + ("---|---|" if has_binned else "") + "---|---|"]
        # add one row per screened entry.
        for i, n in enumerate(sob["names"]):
            # fill the binned cells only when the binned estimate exists.
            binned_cells = (f" {_helper_fmt_num(sob['s1_binned'][i], 3)} | [{_helper_fmt_num(sob['s1_binned_ci'][i][0], 2)}, "
                            f"{_helper_fmt_num(sob['s1_binned_ci'][i][1], 2)}] |" if has_binned else "")
            out.append(f"| `{n}` | {_helper_fmt_num(sob['s1'][i], 3)} | "
                       f"[{_helper_fmt_num(sob['s1_ci'][i][0], 2)}, {_helper_fmt_num(sob['s1_ci'][i][1], 2)}] |"
                       + binned_cells + f" {_helper_fmt_num(sob['st'][i], 3)} | "
                       f"[{_helper_fmt_num(sob['st_ci'][i][0], 2)}, {_helper_fmt_num(sob['st_ci'][i][1], 2)}] |")
        out.append("")
    n_base = sens_part["meta"]["n_base"]
    # count the free entries outside the screened set.
    n_other_free = sum(1 for x in sens_part["entries"].values() if x.get("pinned") is None) - n_top
    any_binned = any("s1_binned" in (sens_part["sobol"].get(m["key"]) or {}) for m in sens_part["metrics"])
    # append the reading guide, with the binned-estimate note only when a metric has one.
    out += ["Reading: ST - S1 is the share of variance through interactions; a sum of ST above 1 (judge it by the "
            "sum of the lower bounds) means the metric responds to combinations of entries, typically a threshold "
            "such as a lock loss or a supply limit. The Saltelli S1 (from the A, B and AB_i rows) is poorly resolved "
            f"with {n_base} base rows for these threshold-like metrics (a negative S1 or an interval "
            "that spans 0 is estimator noise, not a negative effect). "
            + ("'S1 binned' re-estimates S1 from the 2 x "
               f"{n_base} independent A and B rows by binning each entry (a hypothesis by its choices, "
               "an interval in 8 equal-probability bins, bias of the bin means removed; "
               "`sensitivity.helper_given_data_first_order`): better resolved, slightly low for a smooth interval effect. "
               if any_binned else "")
            + f"All indices are conditional on the other {n_other_free} "
            "free entries at nominal.", ""]
    return out


# section 5 - controller rank stability
# build section 5 Markdown - Kendall tau stability per metric and one row per controller.
def _helper_section_ranking(
    data: Mapping,  # data = sections (mixed units) - cached report data with the ranking part - type Mapping
) -> list[str]:  # return = lines (1) - Markdown lines for section 5 - type list[str]
    rank_part = data.get("ranking")
    out = ["## 5. Controller rank stability across worlds", "", '<a id="ranking"></a>', "",
           "Performance is conditional on the assumed thermal dynamics (heater, crosstalk and aggressor poles) until "
           "question 1 for Lightmatter (the heater step response at the lock point) is answered.", ""]
    # an uncomputed ranking part leaves only the recompute instruction.
    if not rank_part:
        return out + ["Not computed yet: run `python -m mrm.validation.report --recompute ranking`.", ""]
    source = rank_part["meta"].get("source", {})
    # name the saved comparison that an imported ranking came from.
    if rank_part["meta"].get("imported"):
        out += [f"These rankings come from the saved comparison `{source.get('run_id')}`. "
                f"Its configuration hash is `{source.get('run_config_hash')}`. The controller results describe "
                "that run’s device, scenarios and sampled worlds.", ""]
    rank_metrics = rank_part.get("rank_metrics") or []
    out += [f"Source: `mrm.sim.experiment` kind compare ({_helper_md_cell(json.dumps(source, sort_keys=True))}); wall "
            f"{_helper_fmt_num(rank_part['meta'].get('wall_s'))} s. For each rank metric (lower is better), Kendall's tau-b "
            "between every world's ranking (Latin-hypercube worlds and named corners) and the nominal ranking; "
            "'defined' is the fraction of worlds where tau exists (a ranking of all ties has none).", "",
            "| metric | nominal order (best first) | median order | tau mean | tau median | tau min | same order | "
            "defined |", "|---|---|---|---|---|---|---|---|"]
    # add one stability row per rank metric.
    for k, stab in (rank_part.get("rank_stability") or {}).items():
        out.append(f"| {k} | {' < '.join(stab.get('nominal_order') or [])} | "
                   f"{' < '.join(stab.get('median_order') or [])} | "
                   f"{_helper_fmt_num(stab.get('tau_mean'), 3)} | {_helper_fmt_num(stab.get('tau_median'), 3)} | "
                   f"{_helper_fmt_num(stab.get('tau_min'), 3)} | "
                   f"{_helper_fmt_num(stab.get('frac_same_order'), 3)} | {_helper_fmt_num(stab.get('frac_defined'), 3)} |")
    # add one column per rank metric to the controller table header.
    out += ["", "| controller | nominal | worst named corner | " + " | ".join(
        f"{k} median [p5, p95]" for k in rank_metrics) + " | supply-limited worlds |",
            "|---|---|---|" + "---|" * len(rank_metrics) + "---|"]
    # add one row per controller.
    for label, ctrl in rank_part["controllers"].items():
        nominal = ctrl.get("nominal") or {}
        quantiles = ctrl.get("quantiles") or {}
        cells = []
        # show each metric's median with its 5th and 95th percentiles.
        for k in rank_metrics:
            q = quantiles.get(k) or {}
            cells.append(f"{_helper_fmt_num(q.get('p50'))} [{_helper_fmt_num(q.get('p5'))}, {_helper_fmt_num(q.get('p95'))}]")
        worst = ctrl.get("worst_corner_overall") or {}
        supply_limited = (quantiles.get("warm_start_supply_limited") or {}).get("mean")
        # join the nominal values, worst corner, quantile cells and supply-limited mean into one row.
        out.append(f"| {label} | " + _helper_md_cell(", ".join(f"{k} {_helper_fmt_num(nominal.get(k))}" for k in rank_metrics))
                   + f" | {_helper_md_cell(worst.get('corner'))}: {_helper_md_cell(worst.get('why'))} | " + " | ".join(cells)
                   + f" | {_helper_fmt_num(supply_limited, 3)} |")
    out += ["", "A ranking claim holds only if it holds over the whole uncertainty set. The worlds mix controller "
            "robustness with warm-start failures (supply-limited worlds start with rings the bank cannot hold; "
            "experiments handoff 9.7 and 12).", ""]
    return out


# sections 6, 7 and the contamination warnings
# trace a derived quantity to its config leaves.
# return leaf paths grouped by generation.
# `seen` prevents a cycle in the derivation graph from causing infinite recursion.
def _helper_leaf_generations(
    path: str,  # path = quantity (1) - derived quantity or config leaf path to trace - type str
    cfg: Config,  # cfg = preset (declared units) - loaded device configuration with its leaves - type Config
    derivations: Mapping,  # derivations = equations (1) - derivation record with inputs for each derived path - type Mapping
    seen: frozenset = frozenset(),  # seen = ancestors (1) - paths already visited on this branch - type frozenset
) -> dict[str, set]:  # return = generations (1) - leaf paths grouped by generation - type dict[str, set]
    # a path already on this branch is a cycle and contributes no leaves.
    if path in seen:
        return {}
    # add this path to the visited set passed to its inputs.
    seen = seen | {path}
    leaf = cfg.leaves.get(path)
    # a config leaf with a value is its own generation, or 'none' when the generation is unset.
    if leaf is not None and not leaf.helper_needs_relation:
        return {str(leaf.generation or "none"): {path}}
    derivation = derivations.get(path)
    out: dict[str, set] = {}
    # a path with neither a leaf value nor a derivation contributes no leaves.
    if derivation is None:
        return out
    # merge the generations of each input.
    for input_path in derivation.inputs:
        # add the input's leaves under their generations.
        for generation, leaf_paths in _helper_leaf_generations(input_path, cfg, derivations, seen).items():
            out.setdefault(generation, set()).update(leaf_paths)
    return out


# build section 6 Markdown - input generations and weakest provenance for derived quantities.
# include diagnostics and counts of config leaves by generation and provenance.
def _helper_section_generation(
    cfg: Config,  # cfg = preset (declared units) - loaded device configuration with its leaves and meta - type Config
    derived: Derived,  # derived = nominal (mixed units) - derive(cfg) result with derivations, diagnostics and their inputs - type Derived
) -> list[str]:  # return = lines (1) - Markdown lines for section 6 - type list[str]
    from mrm.params.derive import helper_value_evidence
    derivations = derived.params.derivations
    # describe the preset's generation mix before the table.
    out = ["## 6. Generation mix of the derived quantities", "", '<a id="generation"></a>', "",
           f"Preset `{cfg.name}`: " + _helper_md_cell((cfg.meta or {}).get("generation_mix", "(no meta.generation_mix)")), "",
           "Each derived quantity (the relations of mrm.params.relations and the diagnostics of `derive()`) with the "
           "generation of every config leaf it rests on (recursively) and its weakest input provenance.", "",
           "| quantity | generations (leaves) | weakest provenance |", "|---|---|---|"]
    # list each derived relation except the timing values, then each diagnostic with recorded inputs.
    items = [(p, [p]) for p in sorted(derivations) if not p.startswith("derived.timing")]
    items += [(f"diagnostic `{k}`", list(derived.inputs.get(k) or [])) for k in derived.diagnostics
              if derived.inputs.get(k)]
    # add one row per quantity.
    for name, inputs in items:
        generations: dict[str, set] = {}
        # trace each input to its leaves.
        for input_path in inputs:
            # add the input's leaves under their generations.
            for generation, leaf_paths in _helper_leaf_generations(input_path, cfg, derivations).items():
                generations.setdefault(generation, set()).update(leaf_paths)
        # list leaves by generation, dropping the ring. prefix from ring leaf paths.
        generation_text = "; ".join(
            f"**{generation}**: " + ", ".join(sorted(p[5:] if p.startswith("ring.") else p for p in leaf_paths))
            for generation, leaf_paths in sorted(generations.items()))
        # use the weakest input evidence of a relation, or the recorded provenance of a diagnostic.
        provenance = (helper_value_evidence(name, cfg, derivations) if not name.startswith("diagnostic")
                      else derived.provenance.get(name.split("`")[1], ""))
        # quote a relation name as code, and keep a diagnostic label as written.
        out.append(
            f"| {('`' + name + '`') if not name.startswith('diagnostic') else name} | {_helper_md_cell(generation_text)} | "
            f"{provenance} |")
    counts: dict[tuple[str, str], int] = {}          # leaf counts by (generation, provenance)
    # count each config leaf that has a value.
    for p, leaf in cfg.leaves.items():
        # a relation-defined leaf is not counted.
        if leaf.helper_needs_relation:
            continue
        # increment the count for this generation and provenance.
        key = (str(leaf.generation or "none"), leaf.provenance)
        counts[key] = counts.get(key, 0) + 1
    generations = sorted({generation for generation, _ in counts})
    provenances = sorted({p for _, p in counts})
    # add one column per provenance and a total column.
    out += ["", "Leaves by generation and provenance:", "", "| generation | " + " | ".join(provenances) + " | total |",
            "|---|" + "---|" * (len(provenances) + 1)]
    # add one row per generation.
    for generation in generations:
        row = [counts.get((generation, p), 0) for p in provenances]
        # end the row with the generation's total.
        out.append(f"| {generation} | " + " | ".join(str(x) for x in row) + f" | {sum(row)} |")
    out.append("")
    return out


# build section 7 Markdown for leaves with `textbook:` or `disagrees:` fields.
def _helper_section_textbook(
    cfg: Config,  # cfg = preset (declared units) - loaded device configuration with its leaves - type Config
) -> list[str]:  # return = lines (1) - Markdown lines for section 7 - type list[str]
    from mrm.params.table import packing_display_value
    out = ["## 7. Disagreements with the textbook", "", '<a id="textbook"></a>', "",
           f"Generated from the `textbook:` and `disagrees:` fields of preset `{cfg.name}`. Where the "
           "leaf carries a `textbook` alternative, its value is shown (select it with `--alt <path>=textbook`).", "",
           "| key | value here | textbook field | textbook alternative | disagreement |", "|---|---|---|---|---|"]
    disagreement_count = 0
    # add one row per leaf with a textbook or disagrees field.
    for path, leaf in sorted(cfg.leaves.items()):
        # skip a leaf with neither field.
        if not (leaf.textbook or leaf.disagrees):
            continue
        disagreement_count += 1
        # read the textbook alternative when the leaf has alternatives.
        alternative = leaf.alternatives.get("textbook") if leaf.alternatives else None
        # show the alternative's value when it has one.
        alt_value = (packing_display_value(alternative.get("value"))
                     if isinstance(alternative, Mapping) and "value" in alternative else "")
        # a relation-defined leaf shows '(derived)' in place of a value.
        value = "(derived)" if leaf.helper_needs_relation else packing_display_value(leaf.value)
        out.append(f"| `{path}` | {_helper_md_cell(value)} | {_helper_md_cell(leaf.textbook)} | {_helper_md_cell(alt_value)} | "
                   f"{_helper_md_cell(leaf.disagrees)} |")
    out += ["", f"{disagreement_count} leaves disagree with the textbook.", ""]
    return out


# copy contamination warnings from the targets README into Markdown.
def _helper_section_contamination() -> list[str]:  # return = lines (1) - Markdown lines for the contamination warnings - type list[str]
    # read the README in the targets folder.
    text = (targets_io.TARGETS_DIR / "README.md").read_text()
    heading_start = text.find("## Contamination warnings")
    # copy the text after the heading, or note that the section is missing.
    body = (text[heading_start:].split("\n", 1)[1].strip()
            if heading_start >= 0 else "(section not found in the targets README)")
    return ["## Contamination warnings", "", '<a id="contamination"></a>', "",
            "Copied from `mrm/validation/targets/README.md`: research-report fits that used held-out data; their "
            "results must not become defaults or priors.", "", body, ""]
