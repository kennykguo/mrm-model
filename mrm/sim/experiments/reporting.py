"""Turn a set of case measurements and requirements into the text read after an experiment."""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence
import numpy as np

from .cases import CaseResult
from .configuration import Experiment
from .population import packing_world_quantiles
from .scoring import assembly_criteria, validation_experiment_criteria
from .settings import Q1_CAVEAT, RANK_METRICS


# a number for the report - nd decimals (trailing zeros dropped), or nd significant digits when very small or large - '-' for None.
def helper_report_number(
    x: Any,  # x = value (metric units) - one measurement, threshold or sequence to display - type Any
    nd: int = 3,  # nd = precision (digits) - decimal places for ordinary readings or significant digits in scientific notation - type int scalar
) -> (
    str  # return = text (display units) - compact representation of the supplied numbers for the experiment report - type str scalar
):
    # Some experiments lack a measurement or acceptance threshold for this field.
    if x is None:
        # A dash leaves an absent value distinguishable from a numerical zero.
        return "-"
    # A bounded criterion can report distinct lower and upper extremes.
    if isinstance(x, (list, tuple)):
        # Format its individual values by the same rules used for scalar results.
        return "[" + ", ".join(helper_report_number(v, nd) for v in x) + "]"
    # Counters can exceed the nearest representable floating-point integer.
    if isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_)):
        # Print exact integer digits so two neighboring observations remain distinguishable.
        return str(x)
    # Physical readings usually arrive as NumPy scalars or ordinary numbers.
    try:
        v = float(x)
    except (TypeError, ValueError):
        # Preserve text labels such as error messages in report tables.
        return str(x)
    # An undefined numerical reading can arise from an unavailable optical or traffic reference.
    if math.isnan(v):
        # Keep it distinct from a measured zero or an unbounded time to acquire lock.
        return "unavailable"
    # A device that never locks is represented by a positive infinite acquisition time.
    if math.isinf(v):
        # Preserve the sign because a vanishing optical power in decibels gives negative infinity.
        return "∞" if v > 0 else "−∞"
    # Very small probabilities and very large physical readings need a compact exponent representation.
    if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5):
        # Use significant digits so a nonzero bit error rate does not round to a displayed zero.
        return f"{v:.{nd}g}"
    fixed = f"{v:.{nd}f}"
    # Remove insignificant fractional zeros only when there is a decimal point.
    return fixed.rstrip("0").rstrip(".") if "." in fixed else fixed


# world_summary metrics in the report tables
_METRIC_LABELS = {
    "oma_penalty_db_worst": "Largest optical modulation penalty across rings (dB)",
    "oma_penalty_db_mean": "Mean optical modulation penalty across rings (dB)",
    "excursion_count": "Lock excursions across all rings",
    "excursion_max_s": "Longest lock excursion (s)",
    "time_unlocked_s": "Time unlocked after first lock, summed across rings (ring-seconds)",
    "wrong_line_rings": "Rings on a foreign line at the end",
    "time_to_lock_s": "Time from scoring start until all rings held their final lock (s)",
    "unlocked_rings": "Rings unlocked at the end",
    "max_abs_lock_error_pm": "Largest absolute lock error (pm)",
    "mean_reloma_db": "Mean relative optical modulation amplitude (dB)",
    "oracle_reloma_db": "Mean achievable relative optical modulation amplitude (dB)",
    "fsr_hop_events": "Resonance order hops across all rings",
    "ber_mean_worst": "Highest mean bit error rate across rings",
    "warm_start_no_code_rings": "Rings without a feasible starting heater code",
    "warm_start_order_hopped_rings": "Rings moved to another order at startup",
    "warm_start_supply_limited": "Warm start exceeded heater supply (1 = yes)",
}


_REPORT_METRICS = tuple(_METRIC_LABELS)


# the first report lines - Q1_CAVEAT (controller reports only), the experiment, its hashes and files.
def assembly_report_header(
    exp: Experiment,  # exp = experiment (mixed units) - resolved device, scoring interval, selected worlds and experiment options - type Experiment
    controller_report: bool,  # controller_report = controlled (1) - whether the run depends on controller performance under the assumed thermal response - type bool scalar
) -> (
    list[str]  # return = header (1) - device and experiment identifiers, source files and any applicable thermal caveat - type list[str]
):
    # The thermal-response caveat applies when a controller’s performance is being judged.
    lines = [Q1_CAVEAT] if controller_report else []
    lines += [f"experiment {exp.helper_experiment_name} (kind {exp.helper_experiment_kind}), config {exp.cfg.helper_device_fingerprint()[:12]}, experiment hash "
              f"{exp.helper_experiment_fingerprint[:12]}", f"files: {', '.join(exp.cfg.files)}"]
    return lines


# evaluate experiment.acceptance on the case results (every kind) - appends the table to the report.
def validation_report_criteria(
    exp: Experiment,  # exp = experiment (mixed units) - resolved device, scoring interval, selected worlds and experiment options - type Experiment
    results: Sequence[CaseResult],  # results = cases (mixed units) - completed experiment cases with per-world readings and group labels - type Sequence[CaseResult]
    lines: list[str],  # lines = lines (1) - output lines of the human-readable experiment report - type list[str]
    summary: dict,  # summary = summary (metric units) - measurements and decisions saved with the experiment - type dict
    title: str = '',  # title = heading (1) - optional context describing the conditions to which the acceptance table applies - type str scalar
) -> tuple[
    bool | None,  # return[0] = passed (1) - overall result of requested criteria, or None when the run has no decision - type bool | None
    str,  # return[1] = status (1) - outcome of this experiment, including refused compression or failed acceptance - type str scalar
]:
    crit = assembly_criteria(exp.helper_extension_option("acceptance"))
    # Without a requested criterion the scores describe the run, with no pass or fail judgment.
    if not crit:
        # Return a successful execution status separately from that absent judgment.
        return (
            None,
            "ok",
        )
    ev = validation_experiment_criteria(crit, {r.label: r.metrics for r in results if r.group != "convergence"})
    summary["criteria"] = ev
    passed = all(e["pass"] for e in ev)
    lines.append("")
    # The reader sees the same criterion readings and thresholds that were saved in the summary.
    lines += assembly_criterion_table(ev, title)
    # A run can execute successfully and still fail a physical acceptance limit.
    return (
        passed,
        "ok" if passed else "failed",
    )


# compare up to three experiment cases side by side so a long sweep stays readable in a terminal.
def helper_format_world_table(
    rows: Mapping[str, Mapping[str, np.ndarray]],  # rows = cases (metric units) - each case with its bank score arrays of shape (worlds,) - type Mapping[str, Mapping[str, np.ndarray]]
    metrics: Sequence[str] = _REPORT_METRICS,  # metrics = keys (1) - bank measurements in the desired row order - type Sequence[str]
) -> (
    list[str]  # return = table (1) - readable Markdown lines comparing bank scores across experiment cases - type list[str]
):
    labels = list(rows)
    output = []
    # repeat the metric column for each group so terminal readers can follow a sweep without horizontal scrolling.
    for first in range(0, len(labels), 3):
        # take only the cases that fit across this table.
        group = labels[first:first + 3]
        output.extend(["", "| Measurement | " + " | ".join(group) + " |", "|---" * (len(group) + 1) + "|"])
        # keep the report's metric order, including the units in each label.
        for key in metrics:
            cells = [_METRIC_LABELS.get(key, key)]
            # a single world has one value, while a batch also exposes its spread.
            for label in group:
                values = np.asarray(rows[label].get(key, [])).ravel()
                # a one-world result is already the complete measurement.
                if values.size == 1:
                    cells.append(helper_report_number(values[0]))
                # a missing measurement remains visible when comparing cases.
                elif values.size == 0:
                    cells.append("—")
                # report both extrema because the unfavorable direction depends on the measurement.
                else:  # summarize all worlds in the case
                    # the median is the middle world value and the endpoints are the observed range.
                    distribution = packing_world_quantiles(values, qs=(0.5,))
                    cells.append(f"{helper_report_number(distribution.get('p50'))} median ({helper_report_number(distribution.get('min'))} to {helper_report_number(distribution.get('max'))}, {distribution['nan']} missing)")
            # keep a complete measurement and its case values together on one line.
            output.append("| " + " | ".join(cells) + " |")
    return output


# the criteria table of the report.
def assembly_criterion_table(
    ev: Sequence[dict],  # ev = checks (metric units) - rule, threshold, observed worst reading and decision for each requirement - type Sequence[dict]
    title: str,  # title = heading (1) - optional context describing the conditions to which the acceptance table applies - type str scalar
) -> (
    list[str]  # return = table (1) - Markdown rows linking each condition to its worst reading and decision - type list[str]
):
    # A table title can identify the cases or device population covered by these criteria.
    out = ["## Criteria" + (f" ({title})" if title else ""),
           "| id | metric | op | value | worst | pass | source |", "|---|---|---|---|---|---|---|"]
    # Each reported requirement has a stable identifier and an observed extreme.
    for e in ev:
        # An omitted ring selection covers all rings of the chosen case.
        rings = "" if e["rings"] is None else f" rings {e['rings']}"
        # Keep the measurement, input threshold and source on the same row as the decision.
        out.append(f"| {e['id']} | {e['metric']} ({e['reduce']}{rings}) | {e['op']} | {helper_report_number(e['value'])} | "
                   f"{helper_report_number(e['worst'])} | {'PASS' if e['pass'] else 'FAIL'} | {e['source']} |")
    return out


# Summarize the distribution across devices, including how many banks ended with every ring locked.
def assembly_quantile_table(
    q: Mapping[str, dict],  # q = population (metric units) - named bank scores summarized over the sampled devices - type Mapping[str, dict]
) -> (
    list[str]  # return = table (metric units) - empirical percentiles, sample support and final-lock times in the report - type list[str]
):
    lines = ["Each device contributes one bank score. Percentiles select observed values. Missing scores are counted separately."]
    lines.append("| Measurement | p5 | p25 | p50 | p75 | p95 | maximum | missing |")
    lines.append("|---|---|---|---|---|---|---|---|")
    # Use the same row order in nominal, sweep and Monte Carlo reports.
    for k in _REPORT_METRICS:
        # Some bank metrics exist only for runs with a steady reference or warm start.
        if k not in q:
            # Omit a metric the run never requested. Missing scores within an existing metric still have a count.
            continue
        d = q[k]
        # Report observed order statistics and missing devices together so a percentile has a known sample base.
        lines.append(f"| {_METRIC_LABELS[k]} | " + " | ".join(helper_report_number(d.get(x)) for x in ("p5", "p25", "p50", "p75", "p95", "max"))
                     + f" | {d.get('nan', 0)} |")
    locking = q.get("time_to_lock_s")
    # Final lock time is available when the run assessed lock for every ring in each bank.
    if locking is not None:
        n = locking["n"]
        locked = locking["n_finite"]
        lines.append(f"{locked} of {n} devices ended with every ring locked. A device ending unlocked contributes ∞ to the lock-time row.")
        # A conditional mean time has a denominator only if at least one bank finished locked.
        if locked:
            # The stored lock times are seconds. Milliseconds make controller settling times easier to compare here.
            mean_ms = 1000.0 * locking["finite_mean"]
            lines.append(f"For those devices, mean time from scoring start to final lock was {mean_ms:.4f} ms.")
    # Keep the sample count and conditional lock time next to the distribution they describe.
    return lines

# Show a controller's measurements on each kind of device and its rank agreement with the nominal bank.
def assembly_comparison_tables(
    summary: Mapping[str, Any],  # summary = comparison (metric units) - per-controller bank scores, distributions and optional rankings - type Mapping[str, Any]
) -> (
    list[str]  # return = tables (1) - report text identifying nominal devices, sampled devices and deliberate corners separately - type list[str]
):
    lines = []
    # Group comparisons by controller so all its outcomes refer to the same named design.
    for lab, d in summary["controllers"].items():
        lines.append("")
        lines.append(f"## {lab}")
        main = {key: d[key] for key in ("nominal", "main") if key in d}
        # A robust protocol can have a single nominal device while acceptance can have a main batch.
        if main:
            lines.extend(helper_format_world_table(main))
        # A named corner changes specified device assumptions and is reported separately from random samples.
        if "worst_corner_overall" in d:
            w = d["worst_corner_overall"]
            lines.append(f"Most adverse named corner was {w['corner']} ({w['why']}).")
            lines.append("| Measurement | Most adverse named corner | Value |")
            lines.append("|---|---|---|")
            # Focus the corner table on the default bank performance measurements.
            for key in RANK_METRICS:
                # The experiment may lack the observations needed to name a corner for a particular quantity.
                if key in d["worst_corner"]:
                    worst = d["worst_corner"][key]
                    lines.append(f"| {_METRIC_LABELS[key]} | {worst['corner'] or 'unavailable'} | {helper_report_number(worst['value'])} |")
        # The sampled devices have an empirical distribution, independent of how many corners were tested.
        if "quantiles" in d:
            q = d["quantiles"]
            lines.append(f"Distribution over {q['excursion_count']['n']} sampled devices")
            lines.extend(assembly_quantile_table(q))
    # A relative ranking exists only when multiple controllers were compared on common devices.
    if summary.get("rank_stability"):
        lines.append("")
        lines.append("## Ranking stability")
        counts = next(iter(summary["rank_stability"].values()))
        lines.append(f"Compare the nominal order with each of {counts['n_sampled']} sampled devices and "
                     f"{counts['n_corners']} named corners. Each comparison has equal weight.")
        lines.append("Kendall tau-b is 1 for matching relative order and −1 for the reverse. "
                     "The defined fraction counts comparisons with enough distinct scores to rank.")
        lines.append("| metric | nominal order (best first) | tau mean | tau min | same order | defined |")
        # Include the fraction of comparisons with an identifiable ordering alongside the mean agreement.
        lines.append("|---|---|---|---|---|---|")
        # Each requested metric supplies a separate ranking because different physical outcomes can favor different controllers.
        for k, rs in summary["rank_stability"].items():
            lines.append(f"| {_METRIC_LABELS.get(k, k)} | {', '.join(rs['nominal_order'])} | {helper_report_number(rs['tau_mean'])} | "
                         f"{helper_report_number(rs['tau_min'])} | {helper_report_number(rs['frac_same_order'])} | {helper_report_number(rs['frac_defined'])} |")
    return lines
