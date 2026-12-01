# Fit offsets, electro-optic response, detector and driver characteristics.
from __future__ import annotations

import dataclasses
import math

import numpy as np

from mrm.calibration import core
from mrm.calibration import groups as fit_groups
from mrm.calibration.fitting.decisions import (
    _fit_hypotheses,
    _fmt_sig,
    _identifiability,
    _leaf_decision,
    _profile_leaves,
    _rejected_hypotheses,
)
from mrm.calibration.fitting.records import (
    GroupResult,
)


# Group offset (CAL-7)
def _group_offset(ctx, targets, *, n_grid, inner, quick, log):
    problems = fit_groups.offset_problems(ctx, targets)
    fits = _fit_hypotheses(problems, log=log)
    comparison = core.compare_hypotheses("offset", list(fits.values()))
    problem = problems[0]
    profiles = _profile_leaves(problem, fits[problem.hypothesis], n_grid=n_grid, max_nfev=inner, log=log)
    ident = _identifiability(problem.params[0], {problem.hypothesis: profiles[problem.params[0].name]}, fits, set())
    cfg = ctx.config(fit_groups.BENCH)
    decisions = [_leaf_decision(cfg, problem.params[0], fits[problem.hypothesis], ident, scope="device",
                                hypothesis=problem.hypothesis, targets=["CAL-7"],
                                extra_note="R3 closes it by construction: the fit confirms the cold-cavity "
                                           "definition of the phase model; the reference temperature is unknown")]
    return GroupResult("offset", ["CAL-7"], problem.hypothesis, fits, comparison, {problem.hypothesis: profiles},
                       decisions, {}, 0.0)


# Group junction (CAL-5)
def _group_junction(ctx, targets, *, n_grid, inner, quick, log):
    problems = fit_groups.junction_problems(ctx, targets)
    problem_by_hyp = {p.hypothesis: p for p in problems}
    fits = _fit_hypotheses(problems, log=log)
    comparison = core.compare_hypotheses("junction", list(fits.values()),
                                         note="measurement power of the G25 bias ladder")
    rejected = _rejected_hypotheses(comparison)
    nominal = "analytic/p_in_4dbm"
    profiles = {h: _profile_leaves(problem_by_hyp[h], fits[h], n_grid=n_grid, max_nfev=inner, log=log) for h in fits
                if h not in rejected}
    cfg = ctx.config(fit_groups.BENCH)
    par = problem_by_hyp[nominal].params[0]
    ident = _identifiability(par, {h: profiles[h][par.name] for h in profiles}, fits, rejected)
    decision = _leaf_decision(cfg, par, fits[nominal], ident, scope="device", hypothesis=nominal, targets=["CAL-5"],
                              extra_note="self-heating relief removed at the measurement power; the G25 power is "
                                         "unpublished, so the P_in -> 0 fit is kept as the alternative "
                                         "'cal5_p_in_0'. In the analytic mode the fill fraction cancels from the DC "
                                         "shift (the ring-level efficiency is this leaf)")
    alt = fits["analytic/p_in_0"]
    decision.alternatives["cal5_p_in_0"] = {"value": float(alt.theta[par.name]), "provenance": decision.provenance,
                                            "note": f"CAL-5 fitted at P_in -> 0 (no self-heating relief), chi2 "
                                                    f"{alt.chi2:.3g}"}
    return GroupResult("junction", ["CAL-5"], nominal, fits, comparison, profiles, [decision], {}, 0.0)


# Group eo (CAL-10)
def _group_eo(ctx, targets, *, n_grid, inner, quick, log):
    problems = fit_groups.eo_problems(ctx, targets)
    problem_by_hyp = {p.hypothesis: p for p in problems}
    fits = _fit_hypotheses(problems, log=log)
    comparison = core.compare_hypotheses("eo", list(fits.values()), note="which of R_s and C_j carries the R C")
    rejected = _rejected_hypotheses(comparison)
    profiles = {h: _profile_leaves(problem_by_hyp[h], fits[h], n_grid=n_grid, max_nfev=inner, log=log) for h in fits
                if h not in rejected}
    nominal = "rs_free" if "rs_free" not in rejected else comparison.best
    cfg = ctx.config(fit_groups.BENCH)
    par = problem_by_hyp[nominal].params[0]
    ident = _identifiability(par, {h: profiles[h][par.name] for h in profiles if par.name in profiles[h]}, fits,
                             rejected)
    derived = fits[nominal].derived
    decision = _leaf_decision(
        cfg, par, fits[nominal], ident, scope="device", hypothesis=nominal, targets=["CAL-10"],
        extra_note=f"only the junction R C is identified (RC pole {_fmt_sig(derived.get('rc_pole_ghz', 0))} GHz "
                   f"with the 50 ohm driver; FWHM {_fmt_sig(derived.get('fwhm_ghz', 0))} GHz): C_j(0) is held at "
                   f"its assumed 15 fF; with R_s held at 100 ohm no C_j(0) in [6, 30] fF reaches 30.9 GHz "
                   f"(hypothesis c_free).")
    return GroupResult("eo", ["CAL-10"], nominal, fits, comparison, profiles, [decision], {"derived": derived}, 0.0)


# Group monitor (CAL-8)
def _group_monitor(ctx, targets, *, n_grid, inner, quick, log):
    problems = fit_groups.monitor_problems(ctx, targets)
    problem_by_hyp = {p.hypothesis: p for p in problems}
    fits = _fit_hypotheses(problems, log=log)
    comparison = core.compare_hypotheses("monitor", list(fits.values()), note="lock set-point of the G26 loop")
    rejected = _rejected_hypotheses(comparison)
    profiles = {h: _profile_leaves(problem_by_hyp[h], fits[h], n_grid=n_grid, max_nfev=inner, log=log) for h in fits
                if h not in rejected}
    nominal = "setpoint=half_max" if "setpoint=half_max" not in rejected else comparison.best
    cfg = ctx.config(fit_groups.BANK)
    par = problem_by_hyp[nominal].params[0]
    ident = _identifiability(par, {h: profiles[h][par.name] for h in profiles}, fits, rejected)
    decision = _leaf_decision(cfg, par, fits[nominal], ident, scope="system", hypothesis=nominal, targets=["CAL-8"],
                              extra_note="CAL-8 identifies only gain x line power x lock factor (the weak drop "
                                         "coupler); the lock factor is the unpublished set-point, so the gain is "
                                         "conditional on it")
    for h, f in fits.items():
        if h != nominal and h not in rejected:
            decision.alternatives[f"cal8_{h.split('=')[1]}_lock"] = {
                "value": float(f.theta[par.name]), "provenance": decision.provenance,
                "note": f"CAL-8 under the {h} lock (chi2 {f.chi2:.3g})"}
    return GroupResult("monitor", ["CAL-8"], nominal, fits, comparison, profiles, [decision], {}, 0.0)


# Group modulation_depth (CAL-14)
def _group_modulation_depth(ctx, targets, *, n_grid, inner, quick, log):
    problems = fit_groups.modulation_depth_problems(ctx, targets)
    problem_by_hyp = {p.hypothesis: p for p in problems}
    fits = _fit_hypotheses(problems, log=log)
    comparison = core.compare_hypotheses("modulation_depth", list(fits.values()), note="lock mode of the relOMA map")
    profiles = {h: _profile_leaves(problem_by_hyp[h], fits[h], n_grid=n_grid, max_nfev=inner, log=log) for h in fits}
    # the swing that closes CAL-14 also at the CAL-5 alternative efficiency (P_in -> 0 - a refit, a few seconds)
    junction_problem_by_hyp = {p.hypothesis: p for p in fit_groups.junction_problems(ctx, targets)}
    eff_p_in_0_pm_per_v = float(core.fit(junction_problem_by_hyp["analytic/p_in_0"]).theta["eff_at_0v_pm_per_v"])
    scan = fit_groups.modulation_depth_scan(ctx, targets, alt_effs={"cal5_p_in_0": eff_p_in_0_pm_per_v})
    dbm_reading = _reloma_dbm_reading(ctx, targets)
    nominal = "mode=oracle"
    nominal_fit = fits[nominal]
    cal14 = targets["CAL-14"]
    tolerance_db = float(cal14.tolerance["value"])
    reached = abs(nominal_fit.targets["CAL-14"]["prediction"] - float(cal14.value)) <= tolerance_db
    cfg = ctx.config(fit_groups.BANK)
    par = problem_by_hyp[nominal].params[0]
    # the hull over the lock modes that the data do not reject
    ident = _identifiability(par, {h: profiles[h][par.name] for h in profiles}, fits, _rejected_hypotheses(comparison))
    closing = _cal14_closing_drive(scan, float(cal14.value))
    note = (f"CAL-14 (oracle, the replica's primary) cannot be reached inside the swing prior: best "
            f"{_fmt_sig(nominal_fit.targets['CAL-14']['prediction'])} dB at {_fmt_sig(nominal_fit.theta[par.name])} V "
            f"(target -2.1 +- 0.3). Closing it needs a lumped depth (peak-to-peak resonance swing / FWHM) of about "
            f"{_fmt_sig(closing.get('depth', float('nan')), 3)}: {closing.get('text', '')}. The value is not "
            f"changed: the closing drive lies outside the swing prior (plausibility, the efficiency dependence and "
            f"the 'OMA in dBm' reading: docs/handoff/calibration.md)") if not reached else ""
    decision = _leaf_decision(cfg, par, nominal_fit, ident, scope="system", hypothesis=nominal, targets=["CAL-14"],
                              extra_note=note, write_value=bool(reached))
    if not reached:
        decision.provenance = decision.previous_provenance
        decision.value = decision.previous_value
    return GroupResult("modulation_depth", ["CAL-14"], nominal, fits, comparison, profiles, [decision],
                       {"scan": scan, "closing": closing, "dbm_reading": dbm_reading}, 0.0)


# where the relOMA of the rows, sorted by `key`, first rises through `target_db` (dB) — (`key` there, the depth there, the largest relOMA), by linear interpolation.
# (None, None, max) when it never reaches it.
def _interpolate_crossing(rows: list, key: str, target_db: float):
    rows = sorted(rows, key=lambda r: r[key])
    x = np.array([r[key] for r in rows])
    y = np.array([r["reloma_db"] for r in rows])
    depth = np.array([r["depth"] for r in rows])
    crossings = np.flatnonzero((y[:-1] < target_db) & (y[1:] >= target_db))
    if not crossings.size:
        return None, None, (float(np.max(y)) if y.size else float("nan"))
    i = int(crossings[0])
    fraction = (target_db - y[i]) / (y[i + 1] - y[i])
    return float(x[i] + fraction * (x[i + 1] - x[i])), float(depth[i] + fraction * (depth[i + 1] - depth[i])), float(np.max(y))


# the drive that reaches `target_db` (dB) in the CAL-14 scan of `groups.modulation_depth_scan`.
# by linear interpolation — the swing at the preset efficiency, the efficiency scale at a 1.3 Vpp swing, and the centered swing at each alternative efficiency of the scan (`alt_effs`).
# Also the swings at the tolerance edge (`target_db` - 0.3 dB, the CAL-14 tolerance), the median depth over the closing points (`depth`) and a summary sentence (`text`).
def _cal14_closing_drive(scan: dict, target_db: float) -> dict:
    out = {}
    context_rows = [r for r in scan["rows"] if r.get("eff_base", "context") == "context"]
    for name in scan.get("alt_effs", {}):
        sw, dp, mx = _interpolate_crossing([r for r in scan["rows"] if r.get("eff_base") == name], "swing_pp_v",
                                           target_db)
        out[f"centered_swing_v_at_{name}"] = sw
        out[f"centered_depth_at_{name}"] = dp
        out[f"centered_max_db_at_{name}"] = mx
        swing_tol_edge, _, _ = _interpolate_crossing([r for r in scan["rows"] if r.get("eff_base") == name],
                                                     "swing_pp_v", target_db - 0.3)
        out[f"centered_swing_v_tolerance_edge_at_{name}"] = swing_tol_edge
    swing_tol_edge, _, _ = _interpolate_crossing(
        [r for r in context_rows if r["level_convention"] == "centered" and r["eff_scale"] == 1.0], "swing_pp_v",
        target_db - 0.3)
    out["centered_swing_v_tolerance_edge"] = swing_tol_edge
    for conv in ("centered", "one_sided"):
        # the swing scan at scale 1
        rows = [r for r in context_rows if r["level_convention"] == conv and r["eff_scale"] == 1.0]
        rows.sort(key=lambda r: r["swing_pp_v"])
        x = np.array([r["swing_pp_v"] for r in rows])
        y = np.array([r["reloma_db"] for r in rows])
        dpt = np.array([r["depth"] for r in rows])
        k = np.flatnonzero((y[:-1] < target_db) & (y[1:] >= target_db))
        if k.size:
            i = int(k[0])
            f = (target_db - y[i]) / (y[i + 1] - y[i])
            out[f"{conv}_swing_v"] = float(x[i] + f * (x[i + 1] - x[i]))
            out[f"{conv}_depth"] = float(dpt[i] + f * (dpt[i + 1] - dpt[i]))
        else:
            out[f"{conv}_swing_v"] = None
            out[f"{conv}_max_db"] = float(np.max(y))
        # the efficiency scan at a 1.3 Vpp swing
        eff_rows = [r for r in context_rows if r["level_convention"] == conv and r["swing_pp_v"] == 1.3]
        eff_rows.sort(key=lambda r: r["eff_scale"])
        xs = np.array([r["eff_scale"] for r in eff_rows])
        ys = np.array([r["reloma_db"] for r in eff_rows])
        ds = np.array([r["depth"] for r in eff_rows])
        k = np.flatnonzero((ys[:-1] < target_db) & (ys[1:] >= target_db))
        if k.size:
            i = int(k[0])
            f = (target_db - ys[i]) / (ys[i + 1] - ys[i])
            out[f"{conv}_eff_scale_at_1p3v"] = float(xs[i] + f * (xs[i + 1] - xs[i]))
            out[f"{conv}_depth_eff"] = float(ds[i] + f * (ds[i + 1] - ds[i]))
    depths = [v for k, v in out.items() if (k.endswith("_depth") or k.endswith("_depth_eff")
                                            or k.startswith("centered_depth_at_")) and v is not None]
    out["depth"] = float(np.median(depths)) if depths else float("nan")
    centered_swing = out.get("centered_swing_v")
    centered_eff_scale = out.get("centered_eff_scale_at_1p3v")
    max_swing = max(r["swing_pp_v"] for r in context_rows) if context_rows else float("nan")
    bias_v = fit_groups.CAL14_BIAS_V
    parts = [(f"a {_fmt_sig(centered_swing, 3)} Vpp centered swing (levels "
              f"{_fmt_sig(bias_v - centered_swing / 2, 3)} to {_fmt_sig(bias_v + centered_swing / 2, 3)} V; the "
              f"junction grid clips at -0.5 V forward)"
              if centered_swing else f"no centered swing up to {_fmt_sig(max_swing, 3)} Vpp"),
             (f"x{_fmt_sig(centered_eff_scale, 3)} the junction efficiency at 1.3 Vpp" if centered_eff_scale
              else "more than x3 efficiency")]
    for name in scan.get("alt_effs", {}):
        alt_swing = out.get(f"centered_swing_v_at_{name}")
        parts.append(f"at the {name} efficiency ({_fmt_sig(scan['alt_effs'][name], 3)} pm/V) "
                     + (f"a {_fmt_sig(alt_swing, 3)} Vpp centered swing" if alt_swing else
                        f"no centered swing up to {_fmt_sig(max_swing, 3)} Vpp (best "
                        f"{_fmt_sig(out.get(f'centered_max_db_at_{name}', float('nan')), 3)} dB)"))
    if out.get("one_sided_swing_v") is None:
        parts.append(f"the one-sided convention saturates at "
                     f"{_fmt_sig(out.get('one_sided_max_db', float('nan')), 3)} dB")
    else:
        parts.append(f"a {_fmt_sig(out['one_sided_swing_v'], 3)} Vpp one-sided swing")
    out["text"] = "; ".join(parts)
    return out


# the other reading of CAL-14, 'OMA in dBm at the actual input power' (not OMA / 1 mW) — the CAL-14 replica at the preset line power, plus that power in dBm.
# Reported, not fitted (the ring power is unpublished).
def _reloma_dbm_reading(ctx, targets) -> dict:
    from mrm.validation import replicas
    cfg = ctx.config(fit_groups.BANK)
    r = replicas.relOMA_map(cfg, targets["CAL-14"], p_in_dbm="preset", with_variants=False)
    _, plant = replicas.resolve_plant(cfg)
    ring = replicas.StaticRing(plant)
    p_dbm = 10.0 * math.log10(ring.p_line_w / 1e-3)
    return {"reloma_db_at_preset_power": r.value, "p_ring_dbm": p_dbm, "oma_dbm": r.value + p_dbm,
            "target_db": float(targets["CAL-14"].value),
            "note": "relOMA re 1 mW (the printed definition) vs OMA in dBm at the actual ring power (an open "
                    "question); the ring power is unpublished (uncertainty 0 to +8 dBm), so this reading is not fitted"}


# Group dac (CAL-9a, CAL-9b, CAL-9c)
def _group_dac(ctx, targets, *, n_grid, inner, quick, log):
    problems = fit_groups.dac_problems(ctx, targets, n_dies=4 if quick else 8)
    problem_by_hyp = {p.hypothesis: p for p in problems}
    fits = _fit_hypotheses(problems, log=log, max_nfev=80)
    comparison = core.compare_hypotheses("dac", list(fits.values()),
                                         note="thermo-optic hypothesis x aggressor referencing")
    rejected = _rejected_hypotheses(comparison)
    nominal = comparison.best           # a reported fit (nothing is written unless it reaches the targets)
    # each CAL-9 evaluation locks 8 banks over an aggressor period (~2 s) - profile the best hypothesis only (the values are written only if a fit reaches the targets, which none does - the profiles are informative)
    profiles = {h: _profile_leaves(problem_by_hyp[h], fits[h], n_grid=max(5, n_grid - 4), max_nfev=max(15, inner // 2),
                                   log=log) for h in fits if h == comparison.best}
    cfg = ctx.config(fit_groups.BANK)
    nominal_fit = fits[nominal]
    decisions = []
    for par in problem_by_hyp[nominal].params:
        if par.role != "leaf":
            continue
        ident = _identifiability(par, {h: profiles[h][par.name] for h in profiles}, fits, rejected)
        reaches_targets = all(v["tolerance_level"] == "pass" for v in nominal_fit.targets.values())
        note = (f"CAL-9 under the voltage law, uniform aggressor, {nominal}; die offset nuisance "
                f"{_fmt_sig(nominal_fit.theta.get('die_resonance_offset_nm', float('nan')))} nm (not written). "
                + ("" if reaches_targets else "The fit does not reach CAL-9 within tolerance; the value is not "
                                              "changed."))
        path = par.path
        if par.name == "ring_sigma_scale":
            path = "variation.geometry.ring_sigma_scale"
        d = _leaf_decision(cfg, dataclasses.replace(par, path=path), nominal_fit, ident, scope="system",
                           hypothesis=nominal, targets=["CAL-9a", "CAL-9b", "CAL-9c"], extra_note=note,
                           write_value=reaches_targets)
        if not reaches_targets:
            d.provenance = d.previous_provenance
            d.value = d.previous_value
        decisions.append(d)
    return GroupResult("dac", ["CAL-9a", "CAL-9b", "CAL-9c"], nominal, fits, comparison, profiles, decisions, {}, 0.0)


# Group laser (CAL-12b)
def _group_laser(ctx, targets, *, n_grid, inner, quick, log):
    problems = fit_groups.laser_problems(ctx, targets)
    fits = _fit_hypotheses(problems, log=log)
    comparison = core.compare_hypotheses("laser", list(fits.values()))
    problem = problems[0]
    nominal_fit = fits[problem.hypothesis]
    profiles = _profile_leaves(problem, nominal_fit, n_grid=n_grid, max_nfev=inner, log=log)
    cfg = ctx.config(fit_groups.BANK)
    decisions = []
    for par in problem.params:
        ident = _identifiability(par, {problem.hypothesis: profiles[par.name]}, fits, set())
        decisions.append(_leaf_decision(cfg, par, nominal_fit, ident, scope="system", hypothesis=problem.hypothesis,
                                        targets=["CAL-12b"],
                                        extra_note="the Guide line-error population (median and quartiles); the "
                                                   "+-15 GHz is a yield limit, not a sigma (CAL-12b)"))
    return GroupResult("laser", ["CAL-12b"], problem.hypothesis, fits, comparison, {problem.hypothesis: profiles},
                       decisions, {}, 0.0)
