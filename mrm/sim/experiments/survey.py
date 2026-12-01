"""Measure where a bank can hold its optical operating point across ambient temperatures and bias voltages."""
from __future__ import annotations

import time
import warnings
from typing import Any, Callable
import numpy as np

from mrm.params.config import Config
from .configuration import Experiment
from .corners import helper_experiment_corners
from .case_plan import helper_world_settings
from .cases import CaseResult
from .reporting import helper_report_number, assembly_report_header, validation_report_criteria
from .settings import ExperimentError


# solve one locked steady-state survey and return its CaseResult, summary and arrays.
# amb contains ambient temperatures in degC.
# bv contains bias voltages in V.
# u and v select uncertainty and variation.
# Ring arrays have axes (ambient, bias, world, ring).
# the bank relOMA mean averages linear powers over rings, then converts to dB.
# BND-4 checks relOMA variation over ambient at a fixed bias.
def assembly_operating_point_survey(
    exp: Experiment,  # exp = experiment (mixed units) - resolved device, scoring interval, selected worlds and experiment options - type Experiment
    cfg: Config,  # cfg = device (mixed units) - resolved parameters of this survey case - type Config
    amb: np.ndarray,  # amb = ambient (degC) - ambient grid temperatures of shape (temperatures,) - type np.ndarray
    bv: np.ndarray,  # bv = bias (V) - reverse junction bias coordinates of shape (biases,) - type np.ndarray
    u: str,  # u = uncertainty (1) - shared device parameter sampling policy - type str scalar
    v: str,  # v = variation (1) - policy for drawing fabrication spread - type str scalar
    label: str,  # label = case (1) - stable survey name in the saved result - type str scalar
    log: Callable[[str], Any],  # log = progress (1) - writer for one human-readable progress message - type Callable[[str], Any]
) -> tuple[
    CaseResult,  # return[0] = case (metric units) - per-world acceptance readings, timings and device identity - type CaseResult
    dict,  # return[1] = summary (metric units) - measurements and decisions saved with the experiment - type dict
    dict,  # return[2] = arrays (mixed units) - optical, thermal and heater measurements on the full survey grid - type dict
]:
    from mrm.sim import runner
    t0 = time.perf_counter()
    # Save warnings about a particular device and operating grid alongside its measurements.
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        survey = runner.solver_locked_steady_state(cfg, ambient_c=amb, bias_v=bv, batch=exp.helper_batch_size, seeds=exp.helper_experiment_seeds,
                                                  p_in_w=exp.helper_extension_option("p_in_w"), uncertainty=u, variation=v)
    # Measure elapsed wall time separately from the static coordinates, which have no time axis.
    wall = time.perf_counter() - t0
    log(f"  {label}: {amb.size} ambient x {bv.size} bias x B = {exp.helper_batch_size}, {wall:.1f} s wall")
    arrays = {k: np.asarray(getattr(survey, k)) for k in ("ambient_c", "bias_v", "detuning_target_m", "reloma_db",
                                                          "reloma_unrestricted_db", "t_ring_k", "p_abs_w",
                                                          "p_heater_w", "heater_code", "code_ok", "fsr_hop_risk",
                                                          "wrong_line_risk", "code_range_coverage",
                                                          "bnd4_reloma_variation_db", "supply_scale",
                                                          "supply_limited")}
    # The solver computes bank contrast from simultaneous linear ring powers before converting to decibels.
    arrays["oracle_reloma_bank_db"] = survey.oracle_reloma_bank_db
    fin = np.isfinite(arrays["heater_code"])
    # A missing heater code is undefined. Report extrema only when some requested code is finite.
    summary = {
        "code_range_coverage": arrays["code_range_coverage"].tolist(),
        "points_without_code": int((~arrays["code_ok"]).sum()),
        "fsr_hop_risk_points": int(arrays["fsr_hop_risk"].sum()),
        "supply_limited_points": int(arrays["supply_limited"].sum()),
        "supply_scale_min": float(arrays["supply_scale"].min()) if arrays["supply_scale"].size else 1.0,
        "wrong_line_risk_max": int(arrays["wrong_line_risk"].max()) if arrays["wrong_line_risk"].size else 0,
        "wrong_line_risk_mean": float(arrays["wrong_line_risk"].mean()) if arrays["wrong_line_risk"].size else 0.0,
        "bnd4_reloma_variation_db": arrays["bnd4_reloma_variation_db"].tolist(),
        "bnd4_max_db": float(np.max(arrays["bnd4_reloma_variation_db"])),
        "oracle_reloma_bank_db": arrays["oracle_reloma_bank_db"].tolist(),
        "heater_code_min": float(np.nanmin(arrays["heater_code"])) if fin.any() else float("nan"),
        "heater_code_max": float(np.nanmax(arrays["heater_code"])) if fin.any() else float("nan"),
        "notes": list(survey.notes), "wall_s": wall,
        "warnings": sorted({f"UserWarning: {message}" for message in cfg.warnings} | {f"{w.category.__name__}: {w.message}" for w in wl}),
    }
    # Survey arrays retain bias before world. Acceptance measurements put world first, as they do for time traces.
    metrics = {"world": {"code_range_coverage": arrays["code_range_coverage"],
                         "bnd4_max_db": np.max(arrays["bnd4_reloma_variation_db"], axis=0)},
               "bnd4_reloma_variation_db": arrays["bnd4_reloma_variation_db"].T,
               "code_range_coverage": arrays["code_range_coverage"],
               "fsr_hop_risk_points": arrays["fsr_hop_risk"].sum(axis=(0, 1)),
               "supply_limited_points": arrays["supply_limited"].sum(axis=(0, 1)),
               "wrong_line_risk_max": arrays["wrong_line_risk"].max(axis=(0, 1)),
               "no_code_points": (~arrays["code_ok"]).sum(axis=(0, 1))}
    res = CaseResult(label=label, metrics=metrics, trace=None, truth_final={},
                     manifest_inputs={"locked_steady_state": True, "uncertainty": u, "variation": v, "batch": exp.helper_batch_size,
                                      "seeds": exp.helper_experiment_seeds, "p_in_w": exp.helper_extension_option("p_in_w"),
                                      "config_hash": cfg.helper_device_fingerprint(), "case_config_hash": cfg.helper_device_fingerprint()},
                     wall_s=wall, warnings=summary["warnings"], group="locked_steady_state")
    return (
        res,
        summary,
        arrays,
    )


# survey the main config and each requested corner at locked steady state.
# default to ambient 0..105 degC in 5 K steps and bias 1.0..3.75 V in 0.25 V steps.
# Report code coverage, FSR-hop risk, wrong-line risk and the oracle relOMA map.
# BND-4 asks for less than 1 dB variation over ambient.
def assembly_survey_experiment(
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
    g = exp.helper_sweep_grid
    # Include both endpoint temperatures in the default five-degree grid.
    amb = np.asarray(g.get("ambient_c", np.arange(0.0, 105.0 + 1e-9, 5.0)), float)
    bv = np.asarray(g.get("bias_v", np.arange(1.0, 3.75 + 1e-9, 0.25)), float)
    # Temperature and bias are separate coordinates of a rectangular operating-point map.
    for name, axis in (("ambient_c", amb), ("bias_v", bv)):
        # Every grid entry needs a finite physical value on a single nonempty axis.
        if axis.ndim != 1 or not axis.size or not np.isfinite(axis).all():
            # Identify the unusable coordinate before allocating arrays or solving any device.
            raise ExperimentError(f"survey {name} must be a nonempty list of finite coordinates")
    # Only temperature and reverse bias index this survey’s operating points.
    extra_keys = set(g) - {"ambient_c", "bias_v"}
    # An extra key can be a misspelled physical coordinate.
    if extra_keys:
        # A silently ignored grid dimension would run a different experiment.
        raise ExperimentError(f"locked_steady_state grid takes ambient_c and bias_v only, got {sorted(extra_keys)}")
    # The nominal survey uses nominal device properties and no fabrication spread unless the file specifies them.
    u, v = helper_world_settings(exp, default_unc="nominal", default_var="off")
    # A named corner repeats the same operating grid with specific alternative device values.
    cases = [("locked_steady_state", {})] + [(f"locked_steady_state/corner/{cn}", calts)
                                             for cn, calts in helper_experiment_corners(exp, ())]
    results, per, arrays_all = [], {}, {}
    # Save each corner under its own case name so coverage and optical range can be compared.
    for label, calts in cases:
        # The main case uses the resolved preset. A corner replaces only its specified device inputs.
        cfg = exp.io_load_device_variant((), calts) if calts else exp.cfg
        r, sm, ar = assembly_operating_point_survey(exp, cfg, amb, bv, u, v, label, log)
        results.append(r)
        per[label] = sm
        arrays_all[label.replace("/", "|")] = ar
    main = per["locked_steady_state"]
    arrays = arrays_all["locked_steady_state"]
    # The printed heat map uses the main case, while separate saved arrays retain every corner and world.
    bank = arrays["oracle_reloma_bank_db"]
    summary = {"ambient_c": amb.tolist(), "bias_v": bv.tolist(), "batch": exp.helper_batch_size, "uncertainty": u,
               "variation": v, **main, "cases": {k: {kk: vv for kk, vv in sm.items() if kk != "oracle_reloma_bank_db"}
                                                 for k, sm in per.items()}}
    lines = assembly_report_header(exp, False)
    lines.append(f"locked steady state (validation bound BND-4): {amb.size} ambient points "
                 f"{helper_report_number(amb.min())}..{helper_report_number(amb.max())} degC x {bv.size} bias points {helper_report_number(bv.min())}..{helper_report_number(bv.max())}"
                 f" V, B = {exp.helper_batch_size} ({u}, variation {v})")
    lines.append("| case | code-range coverage | points without a code | FSR-hop risk points | supply-limited points "
                 "(min droop) | wrong-line risk max (mean) | heater codes | BND-4 max (dB) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    # For each named device, report code feasibility and laser-line risks alongside the ideal optical bound.
    for lab, sm in per.items():
        lines.append(f"| {lab} | {helper_report_number(sm['code_range_coverage'])} | {sm['points_without_code']} | "
                     f"{sm['fsr_hop_risk_points']} | {sm['supply_limited_points']} ({helper_report_number(sm['supply_scale_min'])}) | "
                     f"{sm['wrong_line_risk_max']} ({helper_report_number(sm['wrong_line_risk_mean'])}) "
                     f"| {helper_report_number(sm['heater_code_min'])}..{helper_report_number(sm['heater_code_max'])} | {helper_report_number(sm['bnd4_max_db'])} |")
    lines.append("code-range coverage: fraction of (ambient, bias) points with every ring reachable within the array "
                 "heater supply limit; points without a code count rings (a supply-limited point counts all of its "
                 "rings); supply-limited: the bank's lock powers exceed the supply, with the smallest "
                 "droop factor; wrong-line risk: foreign lines a heater-up sweep from code_min crosses; BND-4: oracle "
                 "relative optical modulation span over ambient at a fixed bias (BND-4 asks for less than 1 dB)")
    lines.append("Best stable optical modulation at equilibrium, averaged over rings in linear power and shown in dB. "
                 "The table shows world 0. Rows give ambient temperature and columns give reverse bias.")
    # Label each column with its actual reverse bias so a reader can locate an operating point.
    lines.append("| degC | " + " | ".join(helper_report_number(b) for b in bv) + " |")
    lines.append("|---" * (bv.size + 1) + "|")
    # The printed slice follows world zero. Other worlds occupy separate indices in the saved arrays.
    for ia, a in enumerate(amb):
        # Each cell contains the bank optical contrast in decibels at this row’s temperature and column’s bias.
        lines.append(f"| {helper_report_number(a)} | " + " | ".join(helper_report_number(bank[ia, iv, 0], 2) for iv in range(bv.size)) + " |")
    # Acceptance uses the full arrays from every selected case even though the displayed map uses one world.
    passed, status = validation_report_criteria(exp, results, lines, summary)
    # one layout with or without corners - /locked_steady_state/<case label, '/' -> '|'>/<array>
    extra = {"locked_steady_state": arrays_all}
    return (
        summary,
        results,
        lines,
        passed,
        status,
        extra,
    )
