# Fit offsets, electro-optic response, detector and driver characteristics.
from __future__ import annotations

from collections.abc import Callable, Mapping
from mrm.validation.targets_io import Target
import dataclasses
import math
from operator import itemgetter

import numpy as np

from mrm.calibration import core
from mrm.calibration import groups as fit_groups
from mrm.calibration.fitting.decisions import (
    _solver_fit_hypotheses,
    _helper_format_estimate,
    _validation_parameter_range,
    _assembly_leaf_decision,
    _solver_profile_leaves,
    _validation_rejected_hypotheses,
)
from mrm.calibration.fitting.records import (
    GroupResult,
)


# Group offset (CAL-7)
def _solver_fit_offset(
    ctx: fit_groups.Context,  # ctx = earlier_fits (mixed units) - device and bank inputs inferred from preceding measurement groups - type fit_groups.Context
    targets: Mapping[str, Target],  # targets = measurements (target units) - calibration targets keyed by the published measurement identifier - type Mapping[str, Target]
    *,
    n_grid: int,  # n_grid = samples (points) - number of initial settings for a parameter profile - type int scalar
    inner: int,  # inner = budget (evaluations) - fit evaluation limit with one physical parameter held fixed - type int scalar
    quick: bool,  # quick = quick (1) - request the reduced fitting budget chosen by the pipeline - type bool scalar
    log: Callable[[str], None],  # log = progress (1) - consumer of fit scores, profile ranges and group progress - type Callable[[str], None]
) -> (
    GroupResult  # return = fit (mixed units) - estimates, alternatives and target residuals for the unheated resonance position - type GroupResult
):
    problems = fit_groups.assembly_offset_problems(ctx, targets)
    fits = _solver_fit_hypotheses(problems, log=log)
    comparison = core.validation_compare_hypotheses("offset", list(fits.values()))
    problem = problems[0]
    profiles = _solver_profile_leaves(problem, fits[problem.hypothesis], n_grid=n_grid, max_nfev=inner, log=log)
    ident = _validation_parameter_range(problem.params[0], {problem.hypothesis: profiles[problem.params[0].name]}, fits, set())
    # The original LIGHTMATTER_2025 bench supplies the reference source and range of the cold resonance offset.
    cfg = ctx.assembly_device(fit_groups.BENCH)
    decisions = [_assembly_leaf_decision(cfg, problem.params[0], fits[problem.hypothesis], ident, scope="device",
                                hypothesis=problem.hypothesis, targets=["CAL-7"],
                                extra_note="R3 closes it by construction: the fit confirms the cold-cavity "
                                           "definition of the phase model; the reference temperature is unknown")]
    return GroupResult("offset", ["CAL-7"], problem.hypothesis, fits, comparison, {problem.hypothesis: profiles},
                       decisions, {}, 0.0)


# Group junction (CAL-5)
def _solver_fit_junction(
    ctx: fit_groups.Context,  # ctx = earlier_fits (mixed units) - device and bank inputs inferred from preceding measurement groups - type fit_groups.Context
    targets: Mapping[str, Target],  # targets = measurements (target units) - calibration targets keyed by the published measurement identifier - type Mapping[str, Target]
    *,
    n_grid: int,  # n_grid = samples (points) - number of initial settings for a parameter profile - type int scalar
    inner: int,  # inner = budget (evaluations) - fit evaluation limit with one physical parameter held fixed - type int scalar
    quick: bool,  # quick = quick (1) - request the reduced fitting budget chosen by the pipeline - type bool scalar
    log: Callable[[str], None],  # log = progress (1) - consumer of fit scores, profile ranges and group progress - type Callable[[str], None]
) -> (
    GroupResult  # return = fit (mixed units) - estimates, alternatives and target residuals for junction tuning at each assumed measurement power - type GroupResult
):
    problems = fit_groups.assembly_junction_problems(ctx, targets)
    problem_by_hyp = {p.hypothesis: p for p in problems}
    fits = _solver_fit_hypotheses(problems, log=log)
    comparison = core.validation_compare_hypotheses("junction", list(fits.values()),
                                         note="measurement power of the LIGHTMATTER_2025 bias ladder")
    rejected = _validation_rejected_hypotheses(comparison)
    nominal = "analytic/p_in_4dbm"
    # Profile all statistically supported assumptions about the unpublished measurement power.
    profiles = {h: _solver_profile_leaves(problem_by_hyp[h], fits[h], n_grid=n_grid, max_nfev=inner, log=log) for h in fits
                if h not in rejected}
    cfg = ctx.assembly_device(fit_groups.BENCH)
    par = problem_by_hyp[nominal].params[0]
    ident = _validation_parameter_range(par, {h: profiles[h][par.name] for h in profiles}, fits, rejected)
    decision = _assembly_leaf_decision(cfg, par, fits[nominal], ident, scope="device", hypothesis=nominal, targets=["CAL-5"],
                              extra_note="self-heating relief removed at the measurement power; the LIGHTMATTER_2025 power is "
                                         "unpublished, so the P_in -> 0 fit is kept as the alternative "
                                         "'cal5_p_in_0'. In the analytic mode the fill fraction cancels from the DC "
                                         "shift (the ring-level efficiency is this leaf)")
    alt = fits["analytic/p_in_0"]
    # Retain the near-zero-power estimate so the effect of uncertain input power can be tested.
    decision.alternatives["cal5_p_in_0"] = {"value": float(alt.theta[par.name]), "provenance": decision.provenance,
                                            "note": f"CAL-5 fitted at P_in -> 0 (no self-heating relief), chi2 "
                                                    f"{alt.chi2:.3g}"}
    return GroupResult("junction", ["CAL-5"], nominal, fits, comparison, profiles, [decision], {}, 0.0)


# Group eo (CAL-10)
def _solver_fit_eo(
    ctx: fit_groups.Context,  # ctx = earlier_fits (mixed units) - device and bank inputs inferred from preceding measurement groups - type fit_groups.Context
    targets: Mapping[str, Target],  # targets = measurements (target units) - calibration targets keyed by the published measurement identifier - type Mapping[str, Target]
    *,
    n_grid: int,  # n_grid = samples (points) - number of initial settings for a parameter profile - type int scalar
    inner: int,  # inner = budget (evaluations) - fit evaluation limit with one physical parameter held fixed - type int scalar
    quick: bool,  # quick = quick (1) - request the reduced fitting budget chosen by the pipeline - type bool scalar
    log: Callable[[str], None],  # log = progress (1) - consumer of fit scores, profile ranges and group progress - type Callable[[str], None]
) -> (
    GroupResult  # return = fit (mixed units) - estimates, alternatives and target residuals for the electro-optic bandwidth - type GroupResult
):
    problems = fit_groups.assembly_eo_problems(ctx, targets)
    problem_by_hyp = {p.hypothesis: p for p in problems}
    fits = _solver_fit_hypotheses(problems, log=log)
    comparison = core.validation_compare_hypotheses("eo", list(fits.values()), note="which of R_s and C_j carries the R C")
    rejected = _validation_rejected_hypotheses(comparison)
    profiles = {h: _solver_profile_leaves(problem_by_hyp[h], fits[h], n_grid=n_grid, max_nfev=inner, log=log) for h in fits
                if h not in rejected}
    # The reference assumes fixed capacitance if the bandwidth data support it. Otherwise use the best supported fit.
    nominal = "rs_free" if "rs_free" not in rejected else comparison.best
    cfg = ctx.assembly_device(fit_groups.BENCH)
    par = problem_by_hyp[nominal].params[0]
    ident = _validation_parameter_range(par, {h: profiles[h][par.name] for h in profiles if par.name in profiles[h]}, fits,
                             rejected)
    derived = fits[nominal].derived
    decision = _assembly_leaf_decision(
        cfg, par, fits[nominal], ident, scope="device", hypothesis=nominal, targets=["CAL-10"],
        extra_note=f"only the junction R C is identified (RC pole {_helper_format_estimate(derived.get('rc_pole_ghz'))} GHz "
                   f"with the 50 ohm driver; FWHM {_helper_format_estimate(derived.get('fwhm_ghz'))} GHz): C_j(0) is held at "
                   f"its assumed 15 fF; with R_s held at 100 ohm no C_j(0) in [6, 30] fF reaches 30.9 GHz "
                   f"(hypothesis c_free).")
    # Keep the bandwidth and circuit diagnostics with the parameters estimated from this measurement.
    return GroupResult("eo", ["CAL-10"], nominal, fits, comparison, profiles, [decision], {"derived": derived}, 0.0)


# Group monitor (CAL-8)
def _solver_fit_monitor(
    ctx: fit_groups.Context,  # ctx = earlier_fits (mixed units) - device and bank inputs inferred from preceding measurement groups - type fit_groups.Context
    targets: Mapping[str, Target],  # targets = measurements (target units) - calibration targets keyed by the published measurement identifier - type Mapping[str, Target]
    *,
    n_grid: int,  # n_grid = samples (points) - number of initial settings for a parameter profile - type int scalar
    inner: int,  # inner = budget (evaluations) - fit evaluation limit with one physical parameter held fixed - type int scalar
    quick: bool,  # quick = quick (1) - request the reduced fitting budget chosen by the pipeline - type bool scalar
    log: Callable[[str], None],  # log = progress (1) - consumer of fit scores, profile ranges and group progress - type Callable[[str], None]
) -> (
    GroupResult  # return = fit (mixed units) - estimates, alternatives and target residuals for monitor gain at the assumed lock point - type GroupResult
):
    problems = fit_groups.assembly_monitor_problems(ctx, targets)
    problem_by_hyp = {p.hypothesis: p for p in problems}
    fits = _solver_fit_hypotheses(problems, log=log)
    comparison = core.validation_compare_hypotheses("monitor", list(fits.values()), note="lock set-point of the LIGHTMATTER_2026 loop")
    rejected = _validation_rejected_hypotheses(comparison)
    profiles = {h: _solver_profile_leaves(problem_by_hyp[h], fits[h], n_grid=n_grid, max_nfev=inner, log=log) for h in fits
                if h not in rejected}
    # Prefer the half-maximum lock convention while it remains compatible with the monitor readings.
    nominal = "setpoint=half_max" if "setpoint=half_max" not in rejected else comparison.best
    cfg = ctx.assembly_device(fit_groups.BANK)
    par = problem_by_hyp[nominal].params[0]
    ident = _validation_parameter_range(par, {h: profiles[h][par.name] for h in profiles}, fits, rejected)
    decision = _assembly_leaf_decision(cfg, par, fits[nominal], ident, scope="system", hypothesis=nominal, targets=["CAL-8"],
                              extra_note="CAL-8 identifies only gain x line power x lock factor (the weak drop "
                                         "coupler); the lock factor is the unpublished set-point, so the gain is "
                                         "conditional on it")
    # An unreported experimental lock setpoint leaves several possible monitor gains.
    for h, f in fits.items():
        # Store a gain alternative only for a different setpoint supported by the measurement.
        if h != nominal and h not in rejected:
            decision.alternatives[f"cal8_{h.split('=')[1]}_lock"] = {
                "value": float(f.theta[par.name]), "provenance": decision.provenance,
                "note": f"CAL-8 under the {h} lock (chi2 {f.chi2:.3g})"}
    # Attach all supported setpoints to the same fitted LIGHTMATTER_2026 monitor parameter.
    return GroupResult("monitor", ["CAL-8"], nominal, fits, comparison, profiles, [decision], {}, 0.0)


# Group modulation_depth (CAL-14)
def _solver_fit_modulation_depth(
    ctx: fit_groups.Context,  # ctx = earlier_fits (mixed units) - device and bank inputs inferred from preceding measurement groups - type fit_groups.Context
    targets: Mapping[str, Target],  # targets = measurements (target units) - calibration targets keyed by the published measurement identifier - type Mapping[str, Target]
    *,
    n_grid: int,  # n_grid = samples (points) - number of initial settings for a parameter profile - type int scalar
    inner: int,  # inner = budget (evaluations) - fit evaluation limit with one physical parameter held fixed - type int scalar
    quick: bool,  # quick = quick (1) - request the reduced fitting budget chosen by the pipeline - type bool scalar
    log: Callable[[str], None],  # log = progress (1) - consumer of fit scores, profile ranges and group progress - type Callable[[str], None]
) -> (
    GroupResult  # return = fit (mixed units) - estimates, alternatives and target residuals for the modulation depth at the scanned drive levels - type GroupResult
):
    problems = fit_groups.assembly_modulation_depth_problems(ctx, targets)
    problem_by_hyp = {p.hypothesis: p for p in problems}
    fits = _solver_fit_hypotheses(problems, log=log)
    comparison = core.validation_compare_hypotheses("modulation_depth", list(fits.values()), note="lock mode of the relOMA map")
    profiles = {h: _solver_profile_leaves(problem_by_hyp[h], fits[h], n_grid=n_grid, max_nfev=inner, log=log) for h in fits}
    # the swing that closes CAL-14 also at the CAL-5 alternative efficiency (P_in -> 0 - a refit, a few seconds)
    junction_problem_by_hyp = {p.hypothesis: p for p in fit_groups.assembly_junction_problems(ctx, targets)}
    eff_p_in_0_pm_per_v = float(core.solver_fit_parameters(junction_problem_by_hyp["analytic/p_in_0"]).theta["eff_at_0v_pm_per_v"])
    scan = fit_groups.validation_modulation_scan(ctx, targets, alt_effs={"cal5_p_in_0": eff_p_in_0_pm_per_v})
    dbm_reading = _validation_modulation_power(ctx, targets)
    nominal = "mode=oracle"
    nominal_fit = fits[nominal]
    # Interpret the observed modulation in the units and tolerance of CAL-14.
    cal14 = targets["CAL-14"]
    tolerance_db = float(cal14.tolerance["value"])
    reached = abs(nominal_fit.targets["CAL-14"]["prediction"] - float(cal14.value)) <= tolerance_db
    cfg = ctx.assembly_device(fit_groups.BANK)
    par = problem_by_hyp[nominal].params[0]
    # the hull over the lock modes that the data do not reject
    ident = _validation_parameter_range(par, {h: profiles[h][par.name] for h in profiles}, fits, _validation_rejected_hypotheses(comparison))
    closing = _assembly_modulation_scan_summary(scan, float(cal14.value), tolerance_db)
    # Report how far outside the swing prior the measured modulation falls when the fit misses it.
    note = (f"CAL-14 (oracle, the replica's primary) cannot be reached inside the swing prior: best "
            f"{_helper_format_estimate(nominal_fit.targets['CAL-14']['prediction'])} dB at {_helper_format_estimate(nominal_fit.theta[par.name])} V "
            f"(target -2.1 +- 0.3). Closing it needs a lumped depth (peak-to-peak resonance swing / FWHM) of about "
            f"{_helper_format_estimate(closing.get('depth', float('nan')), 3)}: {closing.get('text', '')}. The value is not "
            f"changed: the closing drive lies outside the swing prior (plausibility, the efficiency dependence and "
            f"the 'OMA in dBm' reading: docs/how-to/REFIT-A-DEVICE.md)") if not reached else ""
    decision = _assembly_leaf_decision(cfg, par, nominal_fit, ident, scope="system", hypothesis=nominal, targets=["CAL-14"],
                              extra_note=note, write_value=bool(reached))
    # Preserve the original physical swing when fitting inside its declared range misses the measurement.
    if not reached:
        decision.provenance = decision.previous_provenance
        decision.value = decision.previous_value
    return GroupResult("modulation_depth", ["CAL-14"], nominal, fits, comparison, profiles, [decision],
                       {"scan": scan, "closing": closing, "dbm_reading": dbm_reading}, 0.0)


# where the relOMA of the rows, sorted by `key`, first rises through `target_db` (dB) — (`key` there, the depth there, the largest relOMA), by linear interpolation.
# (None, None, max) when it never reaches it.
def _helper_first_drive_crossing(
    rows: list,  # rows = scan (mixed units) - sampled input setting, relative modulation in dB and normalized depth - type list
    key: str,  # key = coordinate (1) - input field to interpolate, swing in volts or dimensionless efficiency scale - type str scalar
    target_db: float,  # target_db = level (dB) - measured relative optical modulation to locate in the simulated scan - type float scalar
) -> tuple[
    float | None,  # return[0] = setting (scan units) - first measured or interpolated setting reaching the target - type float | None
    float | None,  # return[1] = depth (1) - normalized resonance swing at that setting - type float | None
    float,  # return[2] = peak (dB) - highest finite relative modulation in the scan or NaN when unavailable - type float scalar
]:
    ordered = sorted(rows, key=itemgetter(key))
    highest = max((row["reloma_db"] for row in ordered if math.isfinite(row["reloma_db"])), default=math.nan)
    # Look in increasing drive order. A measured point exactly on the target already gives its location.
    for index, row in enumerate(ordered):
        level = row["reloma_db"]
        # A scanned setting can land exactly on the target, including at the first point or on a plateau.
        if level == target_db:
            # In that case both the drive and normalized depth were sampled directly.
            return (
                float(row[key]),
                float(row["depth"]),
                highest,
            )
        # A rising crossing needs readings on both sides. Do not extend a trend beyond the scanned settings.
        if index == 0:
            continue
        # The immediately preceding setting is the lower side of any rising crossing.
        previous = ordered[index - 1]
        lower = previous["reloma_db"]
        if math.isfinite(lower) and math.isfinite(level) and lower < target_db < level:
            # The fraction of the measured dB interval fixes both the setting and the normalized depth there.
            fraction = (target_db - lower) / (level - lower)
            # Interpolate the drive and depth within the same measured bracket.
            return (
                float(previous[key] + fraction * (row[key] - previous[key])),
                float(previous["depth"] + fraction * (row["depth"] - previous["depth"])),
                highest,
            )
    return (
        None,
        None,
        highest,
    )


# the drive that reaches `target_db` (dB) in the CAL-14 scan of `groups.validation_modulation_scan`.
# by linear interpolation — the swing at the preset efficiency, the efficiency scale at a 1.3 Vpp swing, and the centered swing at each alternative efficiency of the scan (`alt_effs`).
# Also the swings at the tolerance edge (`target_db` - 0.3 dB, the CAL-14 tolerance), the median depth over the closing points (`depth`) and a summary sentence (`text`).
def _assembly_modulation_scan_summary(
    scan: dict,  # scan = scan (mixed units) - measured simulation rows across drive levels and efficiency assumptions - type dict
    target_db: float,  # target_db = level (dB) - measured relative optical modulation to locate in the simulated scan - type float scalar
    tolerance_db: float,  # tolerance_db = tolerance (dB) - allowed absolute departure of the simulated modulation from this measurement - type float scalar
) -> (
    dict  # return = summary (mixed units) - drive settings at the target modulation and its tolerance edge - type dict
):
    out = {}
    context_rows = [r for r in scan["rows"] if r.get("eff_base", "context") == "context"]
    # A junction-efficiency estimate from another measurement changes the voltage needed for the same modulation.
    for name in scan.get("alt_effs", {}):
        sw, dp, mx = _helper_first_drive_crossing([r for r in scan["rows"] if r.get("eff_base") == name], "swing_pp_v",
                                           target_db)
        out[f"centered_swing_v_at_{name}"] = sw
        out[f"centered_depth_at_{name}"] = dp
        out[f"centered_max_db_at_{name}"] = mx
        # Subtract the stated dB tolerance to find the smallest drive compatible with the low measurement edge.
        swing_tol_edge, _, _ = _helper_first_drive_crossing([r for r in scan["rows"] if r.get("eff_base") == name],
                                                     "swing_pp_v", target_db - tolerance_db)
        out[f"centered_swing_v_tolerance_edge_at_{name}"] = swing_tol_edge
    # Repeat that tolerance-edge calculation using the nominal junction efficiency.
    swing_tol_edge, _, _ = _helper_first_drive_crossing(
        [r for r in context_rows if r["level_convention"] == "centered" and r["eff_scale"] == 1.0], "swing_pp_v",
        target_db - tolerance_db)
    out["centered_swing_v_tolerance_edge"] = swing_tol_edge
    for conv in ("centered", "one_sided"):
        # the swing scan at scale 1
        rows = [r for r in context_rows if r["level_convention"] == conv and r["eff_scale"] == 1.0]
        swing, depth, highest = _helper_first_drive_crossing(rows, "swing_pp_v", target_db)
        out[f"{conv}_swing_v"] = swing
        # Keep a measured peak even when no pair of settings brackets the target.
        if swing is None:
            out[f"{conv}_max_db"] = highest
        else:
            # A measured crossing supplies the normalized physical drive depth at the target.
            out[f"{conv}_depth"] = depth
        # At fixed voltage, increasing junction efficiency changes resonance swing per volt.
        eff_rows = [r for r in context_rows if r["level_convention"] == conv and r["swing_pp_v"] == 1.3]
        scale, depth, _ = _helper_first_drive_crossing(eff_rows, "eff_scale", target_db)
        # Only a bracketed target gives a supported estimate of the required efficiency.
        if scale is not None:
            out[f"{conv}_eff_scale_at_1p3v"] = scale
            out[f"{conv}_depth_eff"] = depth
    depths = [v for k, v in out.items() if (k.endswith("_depth") or k.endswith("_depth_eff")
                                            or k.startswith("centered_depth_at_")) and v is not None]
    # Use the median depth across the observed crossings. With no crossing the depth is unknown.
    out["depth"] = float(np.median(depths)) if depths else float("nan")
    centered_swing = out.get("centered_swing_v")
    centered_eff_scale = out.get("centered_eff_scale_at_1p3v")
    # The largest sampled swing describes how far the voltage search actually went.
    max_swing = max(r["swing_pp_v"] for r in context_rows) if context_rows else float("nan")
    # A centered driver places both voltage levels equally far from the specified bias.
    bias_v = fit_groups.CAL14_BIAS_V
    # Quote a closing drive and its two voltage levels only when the scan measured a crossing.
    parts = [(f"a {_helper_format_estimate(centered_swing, 3)} Vpp centered swing (levels "
              f"{_helper_format_estimate(bias_v - centered_swing / 2, 3)} to {_helper_format_estimate(bias_v + centered_swing / 2, 3)} V; the "
              f"junction grid clips at -0.5 V forward)"
              if centered_swing is not None else f"no centered swing up to {_helper_format_estimate(max_swing, 3)} Vpp"),
             (f"x{_helper_format_estimate(centered_eff_scale, 3)} the junction efficiency at 1.3 Vpp" if centered_eff_scale is not None
              else "no crossing in the scanned efficiency range")]
    # Each alternative junction efficiency has its own measured drive range.
    for name in scan.get("alt_effs", {}):
        alt_swing = out.get(f"centered_swing_v_at_{name}")
        # Report the estimated drive when bracketed or the highest modulation seen under that assumption.
        parts.append(f"at the {name} efficiency ({_helper_format_estimate(scan['alt_effs'][name], 3)} pm/V) "
                     + (f"a {_helper_format_estimate(alt_swing, 3)} Vpp centered swing" if alt_swing is not None else
                        f"no centered swing up to {_helper_format_estimate(max_swing, 3)} Vpp (best "
                        f"{_helper_format_estimate(out.get(f'centered_max_db_at_{name}', float('nan')), 3)} dB)"))
    # A missing crossing can still set an upper observed modulation for the one-sided sweep.
    if out.get("one_sided_swing_v") is None:
        parts.append(f"the highest sampled one-sided modulation is "
                     f"{_helper_format_estimate(out.get('one_sided_max_db', float('nan')), 3)} dB")
    else:
        # A bracketed target gives a numerical one-sided swing estimate.
        parts.append(f"a {_helper_format_estimate(out['one_sided_swing_v'], 3)} Vpp one-sided swing")
    out["text"] = "; ".join(parts)
    return out


# the other reading of CAL-14, 'OMA in dBm at the actual input power' (not OMA / 1 mW) — the CAL-14 replica at the preset line power, plus that power in dBm.
# Reported, not fitted (the ring power is unpublished).
def _validation_modulation_power(
    ctx: fit_groups.Context,  # ctx = earlier_fits (mixed units) - device and bank inputs inferred from preceding measurement groups - type fit_groups.Context
    targets: Mapping[str, Target],  # targets = measurements (target units) - calibration targets keyed by the published measurement identifier - type Mapping[str, Target]
) -> (
    dict  # return = reading (mixed units) - relative modulation and the alternate absolute power reading in dBm - type dict
):
    from mrm.validation import replicas
    cfg = ctx.assembly_device(fit_groups.BANK)
    r = replicas.physics_reloma_map(cfg, targets["CAL-14"], p_in_dbm="preset", with_variants=False)
    _, plant = replicas.assembly_resolved_plant(cfg)
    ring = replicas.StaticRing(plant)
    # Divide the on-ring power by one milliwatt before converting to dBm with ten times the base-ten logarithm.
    p_dbm = 10.0 * math.log10(ring.p_line_w / 1e-3)
    # Adding the reference power in dBm converts relative modulation in dB to absolute modulation power in dBm.
    return {"reloma_db_at_preset_power": r.value, "p_ring_dbm": p_dbm, "oma_dbm": r.value + p_dbm,
            "target_db": float(targets["CAL-14"].value),
            "note": "relOMA re 1 mW (the printed definition) vs OMA in dBm at the actual ring power (an open "
                    "question); the ring power is unpublished (uncertainty 0 to +8 dBm), so this reading is not fitted"}


# Group dac (CAL-9a, CAL-9b, CAL-9c)
def _solver_fit_dac(
    ctx: fit_groups.Context,  # ctx = earlier_fits (mixed units) - device and bank inputs inferred from preceding measurement groups - type fit_groups.Context
    targets: Mapping[str, Target],  # targets = measurements (target units) - calibration targets keyed by the published measurement identifier - type Mapping[str, Target]
    *,
    n_grid: int,  # n_grid = samples (points) - number of initial settings for a parameter profile - type int scalar
    inner: int,  # inner = budget (evaluations) - fit evaluation limit with one physical parameter held fixed - type int scalar
    quick: bool,  # quick = quick (1) - request the reduced fitting budget chosen by the pipeline - type bool scalar
    log: Callable[[str], None],  # log = progress (1) - consumer of fit scores, profile ranges and group progress - type Callable[[str], None]
) -> (
    GroupResult  # return = fit (mixed units) - estimates, alternatives and target residuals for heater codes over banks and aggressor states - type GroupResult
):
    # Full fits sample eight device realizations, quick fits four, when predicting bank-wide DAC statistics.
    problems = fit_groups.assembly_dac_problems(ctx, targets, n_dies=4 if quick else 8)
    problem_by_hyp = {p.hypothesis: p for p in problems}
    fits = _solver_fit_hypotheses(problems, log=log, max_nfev=80)
    comparison = core.validation_compare_hypotheses("dac", list(fits.values()),
                                         note="thermo-optic hypothesis x aggressor referencing")
    rejected = _validation_rejected_hypotheses(comparison)
    nominal = comparison.best           # a reported fit (nothing is written unless it reaches the targets)
    # each CAL-9 evaluation locks 8 banks over an aggressor period (~2 s) - profile the best hypothesis only (the values are written only if a fit reaches the targets, which none does - the profiles are informative)
    profiles = {h: _solver_profile_leaves(problem_by_hyp[h], fits[h], n_grid=max(5, n_grid - 4), max_nfev=max(15, inner // 2),
                                   log=log) for h in fits if h == comparison.best}
    cfg = ctx.assembly_device(fit_groups.BANK)
    nominal_fit = fits[nominal]
    decisions = []
    # Separate physical driver settings from measurement-specific fitted offsets.
    for par in problem_by_hyp[nominal].params:
        # A nuisance coordinate can explain measurement scatter without changing the bank preset.
        if par.role != "leaf":
            # Its estimate remains in the fit diagnostics.
            continue
        ident = _validation_parameter_range(par, {h: profiles[h][par.name] for h in profiles}, fits, rejected)
        reaches_targets = all(v["tolerance_level"] == "pass" for v in nominal_fit.targets.values())
        # Record which heater and aggressor assumptions were tested and whether they reached the published code range.
        note = (f"CAL-9 under the voltage law, uniform aggressor, {nominal}; die offset nuisance "
                f"{_helper_format_estimate(nominal_fit.theta.get('die_resonance_offset_nm', float('nan')))} nm (not written). "
                + ("" if reaches_targets else "The fit does not reach CAL-9 within tolerance; the value is not "
                                              "changed."))
        path = par.path
        # Ring spread is recorded as a multiplier on the fabrication distribution.
        if par.name == "ring_sigma_scale":
            path = "variation.geometry.ring_sigma_scale"
        # Apply the measurement criterion to both the nominal setting and the source label in the child preset.
        d = _assembly_leaf_decision(cfg, dataclasses.replace(par, path=path), nominal_fit, ident, scope="system",
                           hypothesis=nominal, targets=["CAL-9a", "CAL-9b", "CAL-9c"], extra_note=note,
                           write_value=reaches_targets)
        # Keep the previous physical value when the fitted model fails to reproduce the DAC measurements.
        if not reaches_targets:
            d.provenance = d.previous_provenance
            d.value = d.previous_value
        decisions.append(d)
    return GroupResult("dac", ["CAL-9a", "CAL-9b", "CAL-9c"], nominal, fits, comparison, profiles, decisions, {}, 0.0)


# Group laser (CAL-12b)
def _solver_fit_laser(
    ctx: fit_groups.Context,  # ctx = earlier_fits (mixed units) - device and bank inputs inferred from preceding measurement groups - type fit_groups.Context
    targets: Mapping[str, Target],  # targets = measurements (target units) - calibration targets keyed by the published measurement identifier - type Mapping[str, Target]
    *,
    n_grid: int,  # n_grid = samples (points) - number of initial settings for a parameter profile - type int scalar
    inner: int,  # inner = budget (evaluations) - fit evaluation limit with one physical parameter held fixed - type int scalar
    quick: bool,  # quick = quick (1) - request the reduced fitting budget chosen by the pipeline - type bool scalar
    log: Callable[[str], None],  # log = progress (1) - consumer of fit scores, profile ranges and group progress - type Callable[[str], None]
) -> (
    GroupResult  # return = fit (mixed units) - estimates, alternatives and target residuals for laser frequency-offset statistics - type GroupResult
):
    problems = fit_groups.assembly_laser_problems(ctx, targets)
    fits = _solver_fit_hypotheses(problems, log=log)
    comparison = core.validation_compare_hypotheses("laser", list(fits.values()))
    problem = problems[0]
    nominal_fit = fits[problem.hypothesis]
    profiles = _solver_profile_leaves(problem, nominal_fit, n_grid=n_grid, max_nfev=inner, log=log)
    # The frequency errors describe laser lines delivered to the LIGHTMATTER_2026 bank.
    cfg = ctx.assembly_device(fit_groups.BANK)
    decisions = []
    # Each fitted population coordinate needs a confidence interval before it can update the variation model.
    for par in problem.params:
        ident = _validation_parameter_range(par, {problem.hypothesis: profiles[par.name]}, fits, set())
        decisions.append(_assembly_leaf_decision(cfg, par, nominal_fit, ident, scope="system", hypothesis=problem.hypothesis,
                                        targets=["CAL-12b"],
                                        extra_note="the Guide line-error population (median and quartiles); the "
                                                   "+-15 GHz is a yield limit, not a sigma (CAL-12b)"))
    return GroupResult("laser", ["CAL-12b"], problem.hypothesis, fits, comparison, {problem.hypothesis: profiles},
                       decisions, {}, 0.0)
