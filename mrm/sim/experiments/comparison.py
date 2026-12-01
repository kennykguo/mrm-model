"""Run the same conditions for competing controllers and compare their bank scores."""
from __future__ import annotations

import math
from typing import Any, Callable, Mapping
import numpy as np

from .case_plan import assembly_experiment_cases
from .case_run import assembly_case_result
from .cases import CaseResult
from .compression import validation_compressed_case
from .configuration import Experiment
from .preflight import validation_experiment_cases
from .population import packing_world_quantiles, validation_rank_stability, packing_world_scores
from .reporting import (
    _REPORT_METRICS, assembly_comparison_tables,
    helper_report_number, assembly_report_header, validation_report_criteria,
)
from .settings import RANK_METRICS, ExperimentError


# Kinds compare, robust and acceptance - per controller the nominal (or main) case, the corners and the worlds - the worst corner, quantiles, the ranking stability (compare) and the criteria.
def assembly_controller_comparison(
    exp: Experiment,  # exp = experiment (mixed units) - resolved device, scoring interval, selected worlds and experiment options - type Experiment
    log: Callable[[str], Any],  # log = progress (1) - writer for one human-readable progress message - type Callable[[str], Any]
) -> tuple[
    dict,  # return[0] = summary (metric units) - measurements and decisions saved with the experiment - type dict
    list[CaseResult],  # return[1] = cases (mixed units) - measurements and traces from each executed condition - type list[CaseResult]
    list[str],  # return[2] = lines (1) - output lines of the human-readable experiment report - type list[str]
    bool | None,  # return[3] = passed (1) - overall result of requested criteria, or None when the run has no decision - type bool | None
    str,  # return[4] = status (1) - outcome of this experiment, including refused compression or failed acceptance - type str scalar
    dict,  # return[5] = extras (mixed units) - additional saved survey arrays or convergence evidence - type dict
]:
    kind = exp.helper_experiment_kind
    cases = assembly_experiment_cases(exp)
    accelerated = validation_experiment_cases(exp, cases)
    results = []
    extra: dict = {}
    pre_lines: list[str] = []
    # Single-case acceptance can request a compressed disturbance. The requested speed needs measured evidence.
    if accelerated is not None:
        ok, conv, extra, pre_lines = validation_compressed_case(exp, cases[0], log)
        results.extend(conv)
        # A failed or mismatched comparison cannot support running the main condition at that speed.
        if not ok:
            # Put the actual refusal reason beneath the experiment identity.
            lines = assembly_report_header(exp, any(case.controller is not None for case in cases)) + pre_lines
            # Preserve the completed convergence cases while leaving the untested main condition undecided.
            return (
                {"status": "refused", "reason": pre_lines[-1], "convergence": extra.get("convergence")},
                results,
                lines,
                None,
                "refused",
                extra,
            )
    by_group: dict[str, dict] = {}
    # Controllers are compared on matching nominal devices, named corners and sampled worlds.
    for case in cases:
        result = assembly_case_result(exp, case, log)
        results.append(result)
        group = by_group.setdefault(case.group, {"nominal": None, "corners": {}, "worlds": None, "main": None})
        scores = packing_world_scores(result.metrics)
        condition = case.meta["set"]
        # Retain each named corner separately so its physical input assumptions remain identifiable.
        if condition == "corner":
            group["corners"][case.meta["corner"]] = scores
        else:
            # The other set names each identify a single nominal, main or sampled group for this controller.
            group[condition] = scores
    # Describe the executed setup before presenting the bank scores that belong to it.
    lines = assembly_report_header(exp, any(case.controller is not None for case in cases)) + pre_lines
    rank_keys = tuple(exp.helper_extension_option("rank_metrics") or RANK_METRICS)
    summary: dict = {"controllers": {}, "rank_metrics": list(rank_keys)}
    # Each controller gets its own set of results with identical condition labels for comparisons.
    for controller, group in by_group.items():
        measurements: dict = {}
        # A nominal case contains one unperturbed device and one value per metric.
        if group["nominal"] is not None:
            measurements["nominal"] = {k: float(v[0]) for k, v in group["nominal"].items()}
        # A main acceptance case may contain a full batch, so keep all its world indices.
        if group["main"] is not None:
            measurements["main"] = {k: v.tolist() for k, v in group["main"].items()}
        # Deliberate device corners can expose different limiting measurements even for one controller.
        if group["corners"]:
            measurements["corners"] = {corner: {k: float(v[0]) for k, v in scores.items()} for corner, scores in group["corners"].items()}
            measurements["worst_corner"] = packing_worst_corner_scores(group["corners"])
            measurements["worst_corner_overall"] = helper_worst_device_corner(group["corners"])
        # Percentiles describe the sampled devices only. Giving the corners arbitrary sampling weight would change the result.
        if group["worlds"] is not None:
            measurements["quantiles"] = {k: packing_world_quantiles(v) for k, v in group["worlds"].items()}
        summary["controllers"][controller] = measurements
    # Rank agreement needs at least two controllers evaluated on the same set of devices.
    if kind == "compare" and len(by_group) >= 2:
        summary["rank_stability"] = packing_condition_rankings(by_group, rank_keys)
    lines.extend(assembly_comparison_tables(summary))
    # Robust criteria span the full test set. A single acceptance case already identifies its scope.
    passed, status = validation_report_criteria(exp, results, lines, summary,
                                    "across all tested devices"
                                    if kind != "acceptance" else "")
    # Include the measured speed bounds when an accelerated run used convergence evidence.
    if "convergence" in extra:
        summary["convergence"] = {k: extra["convergence"].get(k) for k in ("passed", "max_validated_factor",
                                                                             "factors", "from")
                                  if k in extra["convergence"]}
    return (
        summary,
        results,
        lines,
        passed,
        status,
        extra,
    )


# the worst named corner - most rings on a foreign line, then most rings unlocked at the end, then the largest worst-lane OMA penalty, then the most excursions.
def helper_worst_device_corner(
    corners: Mapping[str, Mapping[str, np.ndarray]],  # corners = corners (metric units) - named device conditions and bank score arrays of shape (worlds,) with one world at each corner - type Mapping[str, Mapping[str, np.ndarray]]
) -> (
    dict  # return = corner (metric units) - selected named condition and the observed failures that determined its rank - type dict
):
    keys = {}
    # Compare named corners in order of routing failures, lost locks, optical penalty and excursions.
    for label, scores in corners.items():
        penalty = float(scores["oma_penalty_db_worst"][0])
        # An unmeasured optical penalty earns no priority over a measured penalty at the same fault counts.
        keys[label] = (float(scores["wrong_line_rings"][0]), float(scores["unlocked_rings"][0]),
                       -np.inf if math.isnan(penalty) else penalty, float(scores["excursion_count"][0]))
    cn = max(keys, key=keys.__getitem__)
    k = keys[cn]
    return {"corner": cn, "why": f"wrong-line rings {helper_report_number(k[0])}, unlocked rings {helper_report_number(k[1])}, worst-lane OMA "
                                 f"penalty {helper_report_number(corners[cn]["oma_penalty_db_worst"][0])} dB, excursions {helper_report_number(k[3])}"}

# Find the named corner with the least favorable measured value of each score.
def packing_worst_corner_scores(
    corners: Mapping[str, Mapping[str, np.ndarray]],  # corners = corners (metric units) - named device conditions and bank score arrays of shape (worlds,) with one world at each corner - type Mapping[str, Mapping[str, np.ndarray]]
) -> (
    dict  # return = extremes (metric units) - most adverse observed corner and value for each comparable bank measurement - type dict
):
    worst = {}
    # A different named device can give the least favorable reading for each physical quantity.
    for metric in _REPORT_METRICS:
        # Comparing corners for a metric requires that all participating corners recorded that metric.
        if not all(metric in scores for scores in corners.values()):
            # A metric absent from one corner has no common set of readings here.
            continue
        values = {name: float(scores[metric][0]) for name, scores in corners.items()}
        observed = {name: value for name, value in values.items() if not np.isnan(value)}
        # A missing reading cannot identify which physical corner sets the limit.
        if not observed:
            worst[metric] = {"corner": None, "value": np.nan}
            # Keep this metric undefined without attributing a measured extreme to an arbitrary device.
            continue
        # Larger modulation is desirable. For the other reported bank scores, the largest error or count is adverse.
        select = min if metric in ("mean_reloma_db", "oracle_reloma_db") else max
        name = select(observed, key=observed.__getitem__)
        # Keep the corner name beside the observed value so its selected device assumptions can be inspected.
        worst[metric] = {"corner": name, "value": observed[name]}
    return worst


# Measure how often two or more controllers keep their nominal order on the same sampled devices and named corners.
def packing_condition_rankings(
    by_group: Mapping[str, dict],  # by_group = measurements (metric units) - each controller’s nominal, corner and sampled device readings - type Mapping[str, dict]
    rank_keys: tuple[str, ...],  # rank_keys = metrics (1) - lower-is-better bank scores requested in the comparison - type tuple[str, ...]
) -> (
    dict  # return = rankings (1) - agreement with nominal order and counts of sampled and deliberately selected devices - type dict
):
    ranks = {}
    # A requested controller ranking uses one shared physical score at a time.
    for k in rank_keys:
        vals, nom = {}, {}
        # Every score vector must use the same device order for all controllers.
        for lab, g in by_group.items():
            parts = []
            # Random world draws retain their original order across controllers.
            if g["worlds"] is not None:
                # Some optional measurements require an experiment to request a steady reference.
                if k not in g["worlds"]:
                    # Identify the missing measurement and affected controller before comparing mismatched data.
                    raise ExperimentError(f"rank metric {k!r} was not recorded for controller {lab!r}")
                parts.append(np.asarray(g["worlds"][k], float))
            # Append the same deliberately chosen corners in name order for every controller.
            for cn in sorted(g["corners"]):
                # Each corner must supply the metric to take its place in the comparison.
                if k not in g["corners"][cn]:
                    # Report the precise condition that lacks a usable measurement.
                    raise ExperimentError(f"rank metric {k!r} was not recorded for {lab!r} at corner {cn!r}")
                parts.append(np.asarray(g["corners"][cn][k], float))
            # Concatenate the matched conditions. With no corners or draws there is no ranking comparison to make.
            vals[lab] = np.concatenate(parts) if parts else np.zeros(0)
            # The nominal result supplies the reference order. An unavailable reference remains explicitly undefined.
            nom[lab] = float(g["nominal"][k][0]) if g["nominal"] is not None and k in g["nominal"] else np.nan
        # Compare ranks only once every controller has results for a condition.
        if all(v.size for v in vals.values()):
            scores = validation_rank_stability(vals, nom)
            first_group = next(iter(by_group.values()))
            scores["n_corners"] = len(first_group["corners"])
            # Named corners belong to the ranking experiment but are deliberately chosen. Count sampled devices separately.
            scores["n_sampled"] = scores["n_worlds"] - scores["n_corners"]
            ranks[k] = scores
    return ranks
