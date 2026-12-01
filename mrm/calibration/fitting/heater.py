# Fit the heater response under each admissible device hypothesis.
from __future__ import annotations

from mrm.calibration import core
from mrm.calibration import groups as fit_groups
from mrm.calibration.fitting.decisions import (
    _first_best,
    _fit_hypotheses,
    _fmt_sig,
    _identifiability,
    _leaf_decision,
    _profile_leaves,
    _rejected_hypotheses,
    _tolerance_gate,
)
from mrm.calibration.fitting.records import (
    GroupResult,
)

# Group heater (CAL-3a, CAL-3b, CAL-4)
# thermo-optic worlds of the heater group other than the nominal H_solver - (hypothesis prefix, uncertainty entry, choice, name of the alternative written on the heater leaves)
HEATER_WORLDS = (("H86", "thermo_optic", "H86", "cal_h86"),)


def _group_heater(ctx, targets, *, n_grid, inner, quick, log):
    problems = fit_groups.heater_problems(ctx, targets)
    problem_by_hyp = {p.hypothesis: p for p in problems}
    fits = _fit_hypotheses(problems, log=log)
    comparison = core.compare_hypotheses("heater", list(fits.values()),
                                         note="thermo-optic world x droop transfer from the swept device to the "
                                              "median device (CAL-4 vs CAL-3)")
    rejected = _rejected_hypotheses(comparison)
    world_of = {h: next((w for w in HEATER_WORLDS if h.startswith(w[0] + "/")), None) for h in problem_by_hyp}
    nominal_set = [h for h in problem_by_hyp if world_of[h] is None]
    # the nominal world is H_solver (rule 1 - the g26 nominal of uncertainty.thermo_optic unless rejected) - within it the droop-transfer hypothesis (a measurement model) takes the best
    nominal = _first_best([h for h in nominal_set if h not in rejected], fits) or comparison.best
    profiles = {h: _profile_leaves(p, fits[h], n_grid=n_grid, max_nfev=inner, log=log)
                for h, p in problem_by_hyp.items() if h not in rejected}
    cfg = ctx.config(fit_groups.BENCH)
    nominal_fit = fits[nominal]
    target_ids = ["CAL-3a", "CAL-3b", "CAL-4"]
    decisions = []
    derived = nominal_fit.derived
    for par in problem_by_hyp[nominal].params:
        if par.role != "leaf":
            continue
        # the leaf value is the H_solver world's - its tag follows the profiles of that world's hypotheses - each other thermo-optic world gets its own alternative, tagged from its own profiles (rule 3)
        ident = _identifiability(par, {h: pr[par.name] for h, pr in profiles.items() if h in nominal_set}, fits,
                                 rejected)
        extra, rng = "", None
        if par.path == fit_groups.LEAF_R_COLD:
            dlo, dhi = par.declared_range if par.declared_range is not None else (par.lo, par.hi)
            extra = (f"hot resistance at P_FSR {_fmt_sig(derived['r_hot_at_p_fsr_ohm'])} ohm (CAL-3b: "
                     f"1.195^2/25.45 = 56.1); the prior widens the leaf range [{_fmt_sig(dlo)}, {_fmt_sig(dhi)}] "
                     f"(R0 = R_hot/(1 + y P_FSR) over the droops of the thermo-optic worlds, the leaf's own note) to "
                     f"[{_fmt_sig(par.lo)}, {_fmt_sig(par.hi)}], as R0 trades against y; the half-prior fraction is "
                     f"taken on the declared {_fmt_sig(dhi - dlo)} ohm width")
            rng = [float(par.lo), float(par.hi)]
        if par.path == fit_groups.LEAF_HEATER_SELF_RATIO:
            extra = (f"y = TCR x R_th,H = {_fmt_sig(derived['y_per_mw'])} /mW at TCR "
                     f"{_fmt_sig(derived['tcr_per_k'])} /K (R_th,H {_fmt_sig(derived['r_th_heater_k_per_mw'])} K/mW, "
                     f"Z_heater->ring {_fmt_sig(derived['z_heater_ring_k_per_mw'])} K/mW); only y is identified "
                     f"(06 E1): the ratio "
                     f"is calibrated for the family's TCR. Swept device "
                     f"{_fmt_sig(derived['efficiency_swept_device_nm_per_mw'])} nm/mW (06 E4: 0.348), median "
                     f"{_fmt_sig(derived['efficiency_median_nm_per_mw'])} nm/mW")
        if par.path == fit_groups.LEAF_P_FSR:
            extra = ("the R2 anchor with the FSR at the line, set so the bench protocol (FSR between the cold order "
                     "and the next red order) gives the printed 25.45 mW median")
        extra += (f". Conditional on: the thermo-optic world H_solver (dlambda/dT rising with T; the H86 world has "
                  f"its own alternative 'cal_h86'), the droop transfer from the swept device (hull over "
                  f"same_rth_heater and same_ratio), the swept device's own R0 (a nuisance with the variation "
                  f"entry's log prior; fitted R0_dev {_fmt_sig(derived.get('r_cold_swept_device_ohm', float('nan')))} "
                  f"ohm), and the CAL-3a/3b medians read as one device")
        d = _leaf_decision(cfg, par, nominal_fit, ident, scope="device", hypothesis=nominal, targets=target_ids,
                           extra_note=extra, range_=rng)
        for prefix, entry, choice, alt in HEATER_WORLDS:
            world_hyps = [h for h in problem_by_hyp if world_of[h] and world_of[h][0] == prefix]
            world_ok = [h for h in world_hyps if h not in rejected]
            if not world_ok:
                d.note += f". World {entry}={choice}: rejected (no alternative written)"
                continue
            world_best = _first_best(world_ok, fits)
            world_ident = _tolerance_gate(_identifiability(par, {h: profiles[h][par.name] for h in world_ok}, fits,
                                                           rejected), fits[world_best])
            row = next(r for r in comparison.rows if r["hypothesis"] == world_best)
            hull = world_ident.get("profile_95")
            d.alternatives[alt] = {
                "value": float(fits[world_best].theta[par.name]),
                "calibrated": bool(world_ident.get("calibrated")),
                "provenance": "calibrated" if world_ident.get("calibrated") else d.previous_provenance,
                "select": {"entry": entry, "choice": choice},
                "identifiable": world_ident,
                "note": (f"world uncertainty.{entry}={choice} ({world_best}): chi2 {fits[world_best].chi2:.3g} "
                         f"against {nominal_fit.chi2:.3g} in the nominal world (LR {row['likelihood_ratio']:.2g}, "
                         f"Birge {row['likelihood_ratio_birge']:.2g}); 95 % profile "
                         + (f"{_fmt_sig(hull[0])}-{_fmt_sig(hull[1])} over {', '.join(world_ok)}" if hull else "none")
                         + f"; {world_ident.get('rule', '')}; y "
                           f"{_fmt_sig(fits[world_best].derived.get('y_per_mw', float('nan')))} /mW")}
        decisions.append(d)
    return GroupResult("heater", target_ids, nominal, fits, comparison, profiles, decisions,
                       {"derived": derived, "worlds": {w[0]: {"entry": w[1], "choice": w[2], "alternative": w[3]}
                                                       for w in HEATER_WORLDS}}, 0.0)
