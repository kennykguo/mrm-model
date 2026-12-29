# Fit the heater response under each admissible device hypothesis.
from __future__ import annotations

from collections.abc import Callable, Mapping
from mrm.validation.targets_io import Target
from mrm.calibration import core
from mrm.calibration import groups as fit_groups
from mrm.calibration.fitting.decisions import (
    _helper_best_hypothesis,
    _solver_fit_hypotheses,
    _helper_format_estimate,
    _validation_parameter_range,
    _assembly_leaf_decision,
    _solver_profile_leaves,
    _validation_rejected_hypotheses,
    _validation_target_tolerances,
)
from mrm.calibration.fitting.records import (
    GroupResult,
)

# Group heater (CAL-3a, CAL-3b, CAL-4)
# thermo-optic worlds of the heater group other than the nominal H_solver - (hypothesis prefix, uncertainty entry, choice, name of the alternative written on the heater leaves)
HEATER_WORLDS = (("H86", "thermo_optic", "H86", "cal_h86"),)


# Fit the heater power, cold resistance and self-heating under each thermally plausible world.
def _solver_fit_heater(
    ctx: fit_groups.Context,  # ctx = earlier_fits (mixed units) - device and bank inputs inferred from preceding measurement groups - type fit_groups.Context
    targets: Mapping[str, Target],  # targets = measurements (target units) - calibration targets keyed by the published measurement identifier - type Mapping[str, Target]
    *,
    n_grid: int,  # n_grid = samples (points) - number of initial settings for a parameter profile - type int scalar
    inner: int,  # inner = budget (evaluations) - fit evaluation limit with one physical parameter held fixed - type int scalar
    quick: bool,  # quick = quick (1) - request the reduced fitting budget chosen by the pipeline - type bool scalar
    log: Callable[[str], None],  # log = progress (1) - consumer of fit scores, profile ranges and group progress - type Callable[[str], None]
) -> (
    GroupResult  # return = fit (mixed units) - estimates, alternatives and target residuals for heater tuning power and resistance - type GroupResult
):
    problems = fit_groups.assembly_heater_problems(ctx, targets)
    problem_by_hyp = {p.hypothesis: p for p in problems}
    fits = _solver_fit_hypotheses(problems, log=log)
    comparison = core.validation_compare_hypotheses("heater", list(fits.values()),
                                         note="thermo-optic world x droop transfer from the swept device to the "
                                              "median device (CAL-4 vs CAL-3)")
    rejected = _validation_rejected_hypotheses(comparison)
    # Group fits by the assumed temperature sensitivity so a measurement convention can vary within a physical world.
    world_of = {h: next((w for w in HEATER_WORLDS if h.startswith(w[0] + "/")), None) for h in problem_by_hyp}
    # Hypotheses without an alternative-world prefix describe the reference thermo-optic response.
    nominal_set = [h for h in problem_by_hyp if world_of[h] is None]
    # the nominal world is H_solver (rule 1 - the lightmatter_2026_eight_ring_transmitter nominal of uncertainty.thermo_optic unless rejected) - within it the droop-transfer hypothesis (a measurement model) takes the best
    nominal = _helper_best_hypothesis([h for h in nominal_set if h not in rejected], fits) or comparison.best
    profiles = {h: _solver_profile_leaves(p, fits[h], n_grid=n_grid, max_nfev=inner, log=log)
                for h, p in problem_by_hyp.items() if h not in rejected}
    cfg = ctx.assembly_device(fit_groups.BENCH)
    nominal_fit = fits[nominal]
    target_ids = ["CAL-3a", "CAL-3b", "CAL-4"]
    decisions = []
    # Derived resistances and heating gains explain the measurements behind each fitted value.
    derived = nominal_fit.derived
    # Each physical heater parameter can have different uncertainty across temperature-response hypotheses.
    for par in problem_by_hyp[nominal].params:
        # Nuisance coordinates describe the test device or measurement conditions.
        if par.role != "leaf":
            # They remain in the fit record and do not change the production device directly.
            continue
        # the leaf value is the H_solver world's - its tag follows the profiles of that world's hypotheses - each other thermo-optic world gets its own alternative, tagged from its own profiles (rule 3)
        ident = _validation_parameter_range(par, {h: pr[par.name] for h, pr in profiles.items() if h in nominal_set}, fits,
                                 rejected)
        extra, rng = "", None
        # The measured hot resistance constrains cold resistance only after accounting for self-heating.
        if par.path == fit_groups.LEAF_R_COLD:
            # Use the declared device bounds when a fit had to explore a wider range.
            dlo, dhi = par.declared_range if par.declared_range is not None else (par.lo, par.hi)
            # Quote the independent hot-resistance estimate and the original width used to judge the cold value.
            extra = (f"hot resistance at P_FSR {_helper_format_estimate(derived['r_hot_at_p_fsr_ohm'])} ohm (CAL-3b: "
                     f"1.195^2/25.45 = 56.1); the prior widens the leaf range [{_helper_format_estimate(dlo)}, {_helper_format_estimate(dhi)}] "
                     f"(R0 = R_hot/(1 + y P_FSR) over the droops of the thermo-optic worlds, the leaf's own note) to "
                     f"[{_helper_format_estimate(par.lo)}, {_helper_format_estimate(par.hi)}], as R0 trades against y; the half-prior fraction is "
                     f"taken on the declared {_helper_format_estimate(dhi - dlo)} ohm width")
            rng = [float(par.lo), float(par.hi)]
        # Droop constrains the product of heater temperature rise and temperature coefficient of resistance.
        if par.path == fit_groups.LEAF_HEATER_SELF_RATIO:
            extra = (f"y = TCR x R_th,H = {_helper_format_estimate(derived['y_per_mw'])} /mW at TCR "
                     f"{_helper_format_estimate(derived['tcr_per_k'])} /K (R_th,H {_helper_format_estimate(derived['r_th_heater_k_per_mw'])} K/mW, "
                     f"Z_heater->ring {_helper_format_estimate(derived['z_heater_ring_k_per_mw'])} K/mW); only y is identified "
                     f"(06 E1): the ratio "
                     f"is calibrated for the family's TCR. Swept device "
                     f"{_helper_format_estimate(derived['efficiency_swept_device_nm_per_mw'])} nm/mW (06 E4: 0.348), median "
                     f"{_helper_format_estimate(derived['efficiency_median_nm_per_mw'])} nm/mW")
        # The published heater sweep covers one free spectral range between successive resonances.
        if par.path == fit_groups.LEAF_P_FSR:
            extra = ("the R2 anchor with the FSR at the line, set so the bench protocol (FSR between the cold order "
                     "and the next red order) gives the printed 25.45 mW median")
        extra += (f". Conditional on: the thermo-optic world H_solver (dlambda/dT rising with T; the H86 world has "
                  f"its own alternative 'cal_h86'), the droop transfer from the swept device (hull over "
                  f"same_rth_heater and same_ratio), the swept device's own R0 (a nuisance with the variation "
                  f"entry's log prior; fitted R0_dev {_helper_format_estimate(derived.get('r_cold_swept_device_ohm', float('nan')))} "
                  f"ohm), and the CAL-3a/3b medians read as one device")
        # Preserve the fitted point and group evidence before adding values conditional on other thermal worlds.
        d = _assembly_leaf_decision(cfg, par, nominal_fit, ident, scope="device", hypothesis=nominal, targets=target_ids,
                           extra_note=extra, range_=rng)
        # A different thermo-optic coefficient requires a compatible fit of the heater parameters.
        for prefix, entry, choice, alt in HEATER_WORLDS:
            world_hyps = [h for h in problem_by_hyp if world_of[h] and world_of[h][0] == prefix]
            world_ok = [h for h in world_hyps if h not in rejected]
            # A thermal world may have no measurement hypothesis remaining above the likelihood threshold.
            if not world_ok:
                d.note += f". World {entry}={choice}: rejected (no alternative written)"
                # Keep its rejection visible without supplying an unsupported parameter estimate.
                continue
            world_best = _helper_best_hypothesis(world_ok, fits)
            world_ident = _validation_target_tolerances(_validation_parameter_range(par, {h: profiles[h][par.name] for h in world_ok}, fits,
                                                           rejected), fits[world_best])
            row = next(r for r in comparison.rows if r["hypothesis"] == world_best)
            # Use the world's own interval and score to qualify its conditional value.
            hull = world_ident.get("profile_95")
            # The evidence category comes from this world's fit under its own thermal assumptions.
            d.alternatives[alt] = {
                "value": float(fits[world_best].theta[par.name]),
                "calibrated": bool(world_ident.get("calibrated")),
                "provenance": "calibrated" if world_ident.get("calibrated") else d.previous_provenance,
                "select": {"entry": entry, "choice": choice},
                "identifiable": world_ident,
                "note": (f"world uncertainty.{entry}={choice} ({world_best}): chi2 {fits[world_best].chi2:.3g} "
                         f"against {nominal_fit.chi2:.3g} in the nominal world (LR {row['likelihood_ratio']:.2g}, "
                         f"Birge {row['likelihood_ratio_birge']:.2g}); 95 % profile "
                         + (f"{_helper_format_estimate(hull[0])}-{_helper_format_estimate(hull[1])} over {', '.join(world_ok)}" if hull else "none")
                         + f"; {world_ident.get('rule', '')}; y "
                           f"{_helper_format_estimate(fits[world_best].derived.get('y_per_mw', float('nan')))} /mW")}
        decisions.append(d)
    return GroupResult("heater", target_ids, nominal, fits, comparison, profiles, decisions,
                       {"derived": derived, "worlds": {w[0]: {"entry": w[1], "choice": w[2], "alternative": w[3]}
                                                       for w in HEATER_WORLDS}}, 0.0)
