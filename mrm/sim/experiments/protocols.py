"""Run one setup, a parameter sweep or a population of sampled devices."""
from __future__ import annotations

import json
from typing import Any, Callable
import numpy as np

from .case_plan import assembly_experiment_cases
from .case_run import assembly_case_result
from .cases import CaseResult
from .comparison import assembly_controller_comparison
from .compression import validation_compressed_case
from .configuration import Experiment
from .population import packing_world_quantiles, packing_world_scores
from .preflight import validation_experiment_cases
from .reporting import assembly_quantile_table, assembly_report_header, validation_report_criteria, helper_format_world_table
from .survey import assembly_survey_experiment


# Kind run - the compression gate, the main case, its world table and the criteria.
# Every experiment returns its summary, case results, report lines, acceptance decision, status and extra data.
def assembly_single_run(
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
    (main,) = assembly_experiment_cases(exp)
    validation_experiment_cases(exp, [main])
    lines = assembly_report_header(exp, main.controller is not None)
    ok, results, extra, glines = validation_compressed_case(exp, main, log)
    lines += glines
    # A failed speed comparison leaves the main case without evidence that its disturbance is represented faithfully.
    if not ok:
        summary = {"status": "refused", "reason": glines[-1], "convergence": extra.get("convergence")}
        # Retain every comparison that ran so the reader can inspect the reason for refusal.
        return (
            summary,
            results,
            lines,
            None,
            "refused",
            extra,
        )
    # Once the time scale is supported, execute the device and score its own ring readings.
    r = assembly_case_result(exp, main, log)
    results.append(r)
    ws = packing_world_scores(r.metrics)
    summary = {"status": "ok", "world_summary": {k: v.tolist() for k, v in ws.items()},
               "start": main.start, "batch": main.batch, "duration_s": main.duration_s}
    # Identify startup, elapsed physical time and device count before presenting their measurements.
    lines.append(f"{main.start.capitalize()} start. {main.batch} simulated {'device' if main.batch == 1 else 'devices'}, {main.duration_s:g} s per device. Run time {r.wall_s:.1f} s.")
    lines += helper_format_world_table({"main": ws})
    # Decide acceptance from the main case. Speed comparisons address a separate numerical question.
    passed, status = validation_report_criteria(exp, [r], lines, summary)
    summary["status"] = status
    return (
        summary,
        results,
        lines,
        passed,
        status,
        extra,
    )


# Kind sweep - one case per grid point - one world-table row per point.
def assembly_parameter_sweep(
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
    cases = assembly_experiment_cases(exp)
    validation_experiment_cases(exp, cases)
    results = []
    rows = {}
    pts = []
    # Each grid point deliberately fixes different inputs, so retain its assignment next to its bank measurements.
    for c in cases:
        r = assembly_case_result(exp, c, log)
        results.append(r)
        world_scores = packing_world_scores(r.metrics)
        rows[f"{c.label} {json.dumps(c.meta['assignment'], default=str)}"] = world_scores
        pts.append({"label": c.label, "assignment": c.meta["assignment"],
                    "world_summary": {k: v.tolist() for k, v in world_scores.items()}})
    # Group cases into side-by-side tables with units for each measured quantity.
    lines = assembly_report_header(exp, any(c.controller is not None for c in cases)) + helper_format_world_table(rows)
    summary = {"points": pts}
    passed, status = validation_report_criteria(exp, results, lines, summary, "every point")
    return (
        summary,
        results,
        lines,
        passed,
        status,
        {},
    )


# Kind mc - the worlds in chunks - quantiles of every world metric.
def assembly_monte_carlo(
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
    cases = assembly_experiment_cases(exp)
    validation_experiment_cases(exp, cases)
    results = [assembly_case_result(exp, c, log) for c in cases]
    population = [result for result in results if result.group != "nominal"]
    ws = {}
    # Consecutive batches cover distinct device indices from the same sampling experiment.
    for r in population:
        # Collect one vector per measurement so the population includes every batch in world order.
        for k, v in packing_world_scores(r.metrics).items():
            ws.setdefault(k, []).append(v)
    ws = {k: np.concatenate(v) for k, v in ws.items()}
    # Calculate percentiles after joining the batches. Averaging batch percentiles would give a different distribution.
    q = {k: packing_world_quantiles(v) for k, v in ws.items()}
    lines = assembly_report_header(exp, any(c.controller is not None for c in cases))
    lines.append(f"{len(ws['excursion_count'])} worlds ({cases[-1].uncertainty}, variation {cases[-1].variation})")
    lines.extend(assembly_quantile_table(q))
    summary = {"quantiles": q, "world_summary": {k: v.tolist() for k, v in ws.items()}}
    passed, status = validation_report_criteria(exp, population, lines, summary, "every sampled world")
    # Preserve the case records as well as the population summary so a single device can be located and replayed.
    return (
        summary,
        results,
        lines,
        passed,
        status,
        {},
    )


# experiment.kind -> the function that runs it
_KIND_RUNNERS = {"run": assembly_single_run, "sweep": assembly_parameter_sweep, "mc": assembly_monte_carlo,
                 "compare": assembly_controller_comparison,
                 "robust": assembly_controller_comparison,
                 "acceptance": assembly_controller_comparison,
                 "locked_steady_state": assembly_survey_experiment}
