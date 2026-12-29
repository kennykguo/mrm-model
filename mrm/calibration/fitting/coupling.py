# Fit optical coupling and extinction and retain the evidence for alternatives.
from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Callable, Mapping
from mrm.validation.targets_io import Target
from mrm.params.config import Config
from pathlib import Path
from typing import Any

from mrm.calibration import core
from mrm.calibration import groups as fit_groups
from mrm.calibration.core import FitResult, Problem, Profile, packing_fit_value
from mrm.calibration.fitting.decisions import (
    _solver_fit_hypotheses,
    _helper_format_estimate,
    _validation_parameter_range,
    _assembly_leaf_decision,
    _helper_original_leaf,
    _solver_profile_leaves,
    _validation_rejected_hypotheses,
    _validation_target_tolerances,
)
from mrm.calibration.fitting.records import (
    GROUP_ORDER,
    REJECT_LR,
    RESULTS_PATH,
    GroupResult,
    LeafDecision,
    io_load_fit_record,
    io_write_fit_record,
    assembly_context_from_decisions,
)

# Group coupling_er (CAL-1, CAL-2)
# the worlds the calibrated preset composes from the CAL-1/CAL-2 hypotheses (rule 3) - (world, base hypothesis, leaves held at the nominal fit, {free leaf name: alternative name}).
# the loss mechanisms fit only on the over-coupled branch (the mirror of the dispersion fit), so their worlds carry their own alpha_other.
COUPLING_WORLDS = (
    ("coupling_regime=over", "over/dispersion/floor", ("q_loaded", "dln_kappa2_through"),
     {"alpha_other_abs": "over"}),
    ("er_mechanism=ring_t_loss", "over/ring_t_loss/floor", ("q_loaded",),
     {"alpha_other_abs": "cal_ring_t_loss_branch", "dln_alpha_dt_ring": "ring_t_loss"}),
    ("er_mechanism=heater_t_loss", "over/heater_t_loss/floor", ("q_loaded",),
     {"alpha_other_abs": "cal_heater_t_loss_branch", "dln_alpha_dt_heater": "heater_t_loss"}),
)
# the same loss worlds held on the nominal (under-coupled) branch - reported only, to show why the branch is tied
COUPLING_WORLDS_INFO = (
    ("er_mechanism=ring_t_loss on the nominal branch", "under/ring_t_loss/floor", ("q_loaded", "alpha_other_abs")),
    ("er_mechanism=heater_t_loss on the nominal branch", "under/heater_t_loss/floor",
     ("q_loaded", "alpha_other_abs")),
)
# leaves whose value belongs to one branch - their unconditional interval is the base hypothesis' alone
BRANCH_LEAVES = ("alpha_other_abs",)


# Fit the measured cold linewidth and heated notch depths across the allowed coupling mechanisms.
def _solver_fit_coupling_er(
    ctx: fit_groups.Context,  # ctx = earlier_fits (mixed units) - device and bank inputs inferred from preceding measurement groups - type fit_groups.Context
    targets: Mapping[str, Target],  # targets = measurements (target units) - calibration targets keyed by the published measurement identifier - type Mapping[str, Target]
    *,
    n_grid: int,  # n_grid = samples (points) - number of initial settings for a parameter profile - type int scalar
    inner: int,  # inner = budget (evaluations) - fit evaluation limit with one physical parameter held fixed - type int scalar
    quick: bool,  # quick = quick (1) - request the reduced fitting budget chosen by the pipeline - type bool scalar
    log: Callable[[str], None],  # log = progress (1) - consumer of fit scores, profile ranges and group progress - type Callable[[str], None]
) -> (
    GroupResult  # return = fit (mixed units) - estimates, alternatives and target residuals for linewidth and notch extinction - type GroupResult
):
    problems = fit_groups.assembly_coupling_er_problems(ctx, targets)
    problem_by_hyp = {p.hypothesis: p for p in problems}
    # A full coupling fit tries additional starting points to search for mirrored loss solutions.
    fits = _solver_fit_hypotheses(problems, extra_starts=0 if quick else 4, log=log)
    comparison = core.validation_compare_hypotheses("coupling_er", list(fits.values()),
                                         note="coupling branch x extinction mechanism x instrument floor")
    rejected = _validation_rejected_hypotheses(comparison)
    nominal = "under/dispersion/floor"
    # Retain the reference dispersion hypothesis only while it has statistical support.
    if nominal in rejected:
        nominal = comparison.best
    # Record the likelihood choice before calculating parameter-specific uncertainty.
    log(f"  coupling_er: best {comparison.best}, nominal {nominal}, rejected {sorted(rejected)}")
    profiles: dict[str, dict[str, Profile]] = {}
    # Each non-rejected hypothesis may contribute to the range of a shared physical parameter.
    for h, p in problem_by_hyp.items():
        # A hypothesis rejected by the group's measured scores cannot broaden an accepted interval.
        if h in rejected:
            # Skip its confidence profiles.
            continue
        # every leaf whose tag a hypothesis' profile can decide is profiled at the full resolution - the mechanism coefficients and the branch alpha_other of the composed worlds are tagged from those profiles alone.
        # only Q_L of a non-nominal hypothesis stays coarse - it can only widen the Q_L hull, which the nominal's profile
        # already opens at the CAL-1 edge (= the top of the leaf range), so its tag cannot depend on it.
        full_names = [q.name for q in p.params if q.role == "leaf" and (h == nominal or q.name != "q_loaded")]
        profiles[h] = _solver_profile_leaves(p, fits[h], n_grid=n_grid, max_nfev=inner, log=log, names=full_names)
        # Non-nominal loaded quality factors require a separate scan at reduced resolution.
        if h != nominal:
            # The coarser scan can still reveal an open linewidth bound under the alternative hypothesis.
            profiles[h].update(_solver_profile_leaves(p, fits[h], n_grid=max(5, n_grid - 4), max_nfev=max(12, inner // 2),
                                               log=log, names=["q_loaded"]))
    nominal_fit = fits[nominal]
    # CAL-1 is a flat interval, and Q_L trades against alpha_other along the CAL-2 fit valley.
    # use the CAL-1 interval centre if its fit is within delta_chi2<0.5 of the free optimum.
    # retain profile intervals from the free fit.
    q_mid = 0.5 * sum(float(x) for x in targets["CAL-1"].value)
    centred = core.solver_fit_parameters(core.assembly_conditional_problem(problem_by_hyp[nominal], {"q_loaded": q_mid}, hypothesis=nominal), max_nfev=150)
    log(f"  coupling_er nominal at Q_L {q_mid:g}: chi2 {centred.chi2:.4g} (free {nominal_fit.chi2:.4g})")
    # The center of the published linewidth interval is representative only if it costs less than half a chi-squared unit.
    if centred.chi2 - nominal_fit.chi2 < 0.5:
        centred.theta = {"q_loaded": q_mid, **centred.theta}
        centred.profiles = nominal_fit.profiles
        # Preserve both the free optimum and the accepted representative device point.
        fits[nominal + " (Q_L at the CAL-1 centre)"] = centred
        nominal_fit = centred
    decisions, composed = _assembly_coupling_decisions(ctx, problem_by_hyp, fits, profiles, rejected, nominal, nominal_fit,
                                              n_grid=n_grid, inner=inner, log=log)
    # only now does the nominal world take the fitted dispersion (the loss worlds above hold the solver value)
    ctx.device[fit_groups.LEAF_COUPLER_DISPERSION] = next(
        d for d in decisions if d.path == fit_groups.LEAF_COUPLER_DISPERSION).value
    extra = {"composed_worlds": composed,
             "topology_note": "the add-drop ring of the plant (kappa_d/kappa 0.007); the all-pass reading of the LIGHTMATTER_2025 "
                              "paper differs by the drop coupler only and is absorbed by alpha_other"}
    return GroupResult("coupling_er", ["CAL-1", "CAL-2"], nominal, fits, comparison, profiles, decisions, extra, 0.0)


# the leaf decisions of the coupling_er group (rules 2 and 3) from its fits and profiles.
# returns (decisions, the record of the composed worlds).
def _assembly_coupling_decisions(
    ctx: fit_groups.Context,  # ctx = earlier_fits (mixed units) - device and bank inputs inferred from preceding measurement groups - type fit_groups.Context
    problem_by_hyp: Mapping[str, Problem],  # problem_by_hyp = models (mixed units) - replica equations and priors indexed by hypothesis - type Mapping[str, Problem]
    fits: Mapping[str, FitResult],  # fits = fits (mixed units) - fitted parameter values and measurement scores keyed by hypothesis - type Mapping[str, FitResult]
    profiles: Mapping[str, Mapping[str, Profile]],  # profiles = profiles (parameter units) - parameter confidence scans grouped by measurement hypothesis - type Mapping[str, Mapping[str, Profile]]
    rejected: set[str],  # rejected = excluded (1) - hypotheses below the stated likelihood-ratio threshold - type set[str]
    nominal: str,  # nominal = nominal (1) - selected reference hypothesis whose common values define the conditional fits - type str scalar
    nominal_fit: FitResult,  # nominal_fit = reference (mixed units) - accepted reference fit with the shared optical values - type FitResult
    *,
    n_grid: int,  # n_grid = samples (points) - number of initial settings for a parameter profile - type int scalar
    inner: int,  # inner = budget (evaluations) - fit evaluation limit with one physical parameter held fixed - type int scalar
    log: Callable[[str], None] = print,  # log = progress (1) - consumer of fit scores, profile ranges and group progress - type Callable[[str], None]
) -> tuple[
    list[LeafDecision],  # return[0] = leaves (mixed units) - fitted coupling parameters and their evidence - type list[LeafDecision]
    dict,  # return[1] = worlds (mixed units) - conditional fits for compatible extinction mechanisms - type dict
]:
    cfg = ctx.assembly_device(fit_groups.BENCH)
    target_ids = ["CAL-1", "CAL-2"]
    decisions = []
    # Separate parameters shared by every optical world from the mechanism-specific dispersion.
    for par in problem_by_hyp[nominal].params:
        # The dispersion needs its own conditional alternative and nuisance quantities stay with the measurement.
        if par.role != "leaf" or par.path == fit_groups.LEAF_COUPLER_DISPERSION:
            # Neither receives an ordinary shared device decision here.
            continue
        sub = {h: pr[par.name] for h, pr in profiles.items() if par.name in pr}
        ident = _validation_parameter_range(par, sub, fits, rejected)
        decisions.append(_assembly_leaf_decision(cfg, par, nominal_fit, ident, scope="device", hypothesis=nominal,
                                        targets=target_ids, extra_note=_helper_coupling_note(nominal_fit)))
    # the nominal mechanism's own leaf (dispersion) - the hull of every non-rejected hypothesis that frees it (both branches) - written by the preset as the leaf value, the solver value kept as the alternative 'solver'
    disp_param = next(p for p in problem_by_hyp[nominal].params if p.path == fit_groups.LEAF_COUPLER_DISPERSION)
    disp_profiles = {h: pr[disp_param.name] for h, pr in profiles.items() if disp_param.name in pr}
    disp_decision = _assembly_leaf_decision(cfg, disp_param, nominal_fit,
                                   _validation_parameter_range(disp_param, disp_profiles, fits, rejected), scope="device",
                                   hypothesis=nominal, targets=target_ids, write_value=False,
                                   extra_note="lightmatter_2026_eight_ring_transmitter_calibrated writes this fit as the leaf value (the nominal world, "
                                              "uncertainty.er_mechanism 'dispersion') and keeps the solver value as "
                                              "the alternative 'solver', which the loss-mechanism worlds select (they "
                                              "take the solver dispersion). The value is conditional on "
                                              "the dispersion mechanism, which the data do not prefer over the loss "
                                              "mechanisms (docs/how-to/REFIT-A-DEVICE.md)")
    # A fitted dispersion has lost its identity as an independent value from the coupler solver.
    if disp_decision.provenance != "calibrated":
        disp_decision.provenance = "assumed"           # a fitted value is no longer the solver's
    disp_decision.alternatives["cal_dispersion"] = {"value": disp_decision.value,
                                                    "provenance": disp_decision.provenance,
                                                    "note": disp_decision.note}
    decisions.append(disp_decision)
    # Fit compatible alternatives with the shared physical values held at the accepted nominal point.
    composed, alt_by_path = solver_coupling_worlds(problem_by_hyp, nominal_fit, profiles=profiles, fits=fits,
                                            rejected=rejected, n_grid=n_grid, inner=inner, log=log)
    _assembly_world_alternatives(decisions, alt_by_path, cfg, target_ids)
    return (
        decisions,
        composed,
    )


# return composed-world records and alternatives grouped by preset path.
# conditional fits hold shared leaves at nominal values.
# provenance instead uses unconditional profiles from all relevant non-rejected hypotheses.
# a branch-specific leaf uses its own base hypothesis.
# also apply the world's target-tolerance gate.
# retain conditional intervals as additional information.
def solver_coupling_worlds(
    problem_by_hyp: Mapping[str, Problem],  # problem_by_hyp = models (mixed units) - replica equations and priors indexed by hypothesis - type Mapping[str, Problem]
    nominal_fit: FitResult,  # nominal_fit = reference (mixed units) - accepted reference fit with the shared optical values - type FitResult
    *,
    profiles: Mapping[str, Mapping[str, Profile]],  # profiles = profiles (parameter units) - likelihood scans used to decide which physical values remain plausible - type Mapping[str, Mapping[str, Profile]]
    fits: Mapping[str, FitResult],  # fits = fits (mixed units) - fitted parameter values and measurement scores keyed by hypothesis - type Mapping[str, FitResult]
    rejected: set[str],  # rejected = excluded (1) - hypotheses below the stated likelihood-ratio threshold - type set[str]
    n_grid: int,  # n_grid = samples (points) - number of initial settings for a parameter profile - type int scalar
    inner: int,  # inner = budget (evaluations) - fit evaluation limit with one physical parameter held fixed - type int scalar
    log: Callable[[str], None] = print,  # log = progress (1) - consumer of fit scores, profile ranges and group progress - type Callable[[str], None]
) -> tuple[
    dict,  # return[0] = worlds (mixed units) - conditional settings, estimates and scores by joint physical hypothesis - type dict
    dict,  # return[1] = alternatives (mixed units) - fitted values and their evidence indexed by device field - type dict
]:
    composed: dict = {}
    alts: dict = {}
    # Each defined world specifies which optical parameters remain free under its physical mechanism.
    for world, h, held, free in COUPLING_WORLDS:
        base = problem_by_hyp[h]
        world_problem = core.assembly_conditional_problem(base, {k: nominal_fit.theta[k] for k in held}, hypothesis=f"composed {world}")
        world_fit = core.solver_fit_parameters(world_problem, max_nfev=150)
        world_profiles = _solver_profile_leaves(world_problem, world_fit, n_grid=n_grid, max_nfev=inner, log=log,
                                         names=list(free))
        # Keep the conditional score with the shared settings so the resulting world can be checked.
        log(f"  composed {world}: chi2 {world_fit.chi2:.4g} "
            f"{{{', '.join(f'{k}: {_helper_format_estimate(v)}' for k, v in world_fit.theta.items())}}}")
        rec = {"chi2": world_fit.chi2, "nominal_chi2": nominal_fit.chi2, "theta": world_fit.theta,
               "held": {k: nominal_fit.theta[k] for k in held}, "targets": world_fit.targets,
               "derived": world_fit.derived, "identifiable": {}}
        # Each free physical coordinate needs both a value and evidence for its uncertainty.
        for leaf_name, alt in free.items():
            par = next(p for p in world_problem.params if p.name == leaf_name)
            # A branch-specific loss estimate uses only that branch. Shared coordinates use every compatible profile.
            hyps = [h] if leaf_name in BRANCH_LEAVES else [x for x in profiles if leaf_name in profiles[x]]
            sub = {x: profiles[x][leaf_name] for x in hyps if x in profiles and leaf_name in profiles[x]}
            # Without an unconditional profile the narrower conditional fit cannot establish calibration.
            ident = (_validation_parameter_range(par, sub, fits, rejected) if sub else
                     {"rule": f"kept: the base hypothesis {h} is rejected (no unconditional profile)",
                      "calibrated": False})
            ident = _validation_target_tolerances(ident, world_fit)
            conditional = world_profiles[leaf_name]
            # Store the conditional interval separately so fixed shared parameters do not narrow the provenance decision.
            ident["conditional_profile_95"] = list(conditional.interval)
            ident["conditional_on"] = {k: nominal_fit.theta[k] for k in held}
            rec["identifiable"][leaf_name] = ident
            hull = ident.get("profile_95")
            # Use the fitted conditional value in a world and report the unconditional range that justified its evidence label.
            alts.setdefault(par.path, {})[alt] = {
                "value": float(world_fit.theta[leaf_name]), "calibrated": bool(ident["calibrated"]),
                "note": f"world {world} ({h}, held at the nominal fit: {', '.join(held)}): chi2 {world_fit.chi2:.3g} "
                        f"against {nominal_fit.chi2:.3g} for the nominal world; CAL-2 "
                        f"{'within' if ident.get('within_tolerance') else 'OUTSIDE'} tolerance; 95 % profile "
                        + (f"{_helper_format_estimate(hull[0])}-{_helper_format_estimate(hull[1])} (unconditional, over {', '.join(sub)})"
                           if hull else "none")
                        + f", {_helper_format_estimate(conditional.interval[0])}-{_helper_format_estimate(conditional.interval[1])} conditional on "
                          f"the held leaves; {ident['rule']}"}
        composed[world] = rec
    # Crossed branch-mechanism combinations are measured to document why they were excluded.
    for world, h, held in COUPLING_WORLDS_INFO:
        world_problem = core.assembly_conditional_problem(problem_by_hyp[h], {k: nominal_fit.theta[k] for k in held},
                                      hypothesis=f"composed {world}")
        world_fit = core.solver_fit_parameters(world_problem, max_nfev=150)
        # Keep the residual for a reported-only world without assigning its parameters to the live preset.
        log(f"  composed {world} (reported): chi2 {world_fit.chi2:.4g}")
        composed[world] = {"chi2": world_fit.chi2, "nominal_chi2": nominal_fit.chi2, "theta": world_fit.theta,
                           "held": {k: nominal_fit.theta[k] for k in held}, "targets": world_fit.targets,
                           "reported_only": True}
    return (
        composed,
        alts,
    )


# add the world alternatives ({leaf path — {name — ...}}) to the decisions (LeafDecision or record dicts).
# a leaf without a decision gets one that keeps its value and carries only the alternatives.
def _assembly_world_alternatives(
    decisions: list,  # decisions = leaves (mixed units) - device decisions to receive each compatible conditional alternative - type list
    alt_by_path: Mapping[str, Mapping[str, dict]],  # alt_by_path = alternatives (mixed units) - conditional parameter values and evidence keyed by device path - type Mapping[str, Mapping[str, dict]]
    cfg: Config,  # cfg = device (mixed units) - resolved device whose original leaf and evidence are being examined - type Config
    target_ids: list[str],  # target_ids = measurements (1) - fitting target IDs attached to the optical decisions - type list[str]
) -> (
    None  # return = None - attach the fitted world-specific optical values to the appropriate leaf decisions - type None
):
    # Each physical leaf can receive alternatives from more than one fitted world.
    for path, alts in alt_by_path.items():
        # Locate the existing decision by its device path.
        d = next((x for x in decisions if (x.path if isinstance(x, LeafDecision) else x["path"]) == path), None)
        # A parameter varied only in an alternative needs a record that preserves its parent's nominal setting.
        if d is None:
            prev_value, prev_provenance = _helper_original_leaf(cfg, path)
            d = LeafDecision(path=path, value=prev_value, provenance=prev_provenance, previous_value=prev_value,
                             previous_provenance=prev_provenance, scope="device", targets=list(target_ids),
                             residual={}, identifiable={"rule": "the leaf value is not fitted; see its alternatives"},
                             hypothesis="composed worlds", note="value unchanged: the calibration writes the "
                             "alternatives the extinction-mechanism worlds select", write_value=False)
            decisions.append(d)
        # Recover the original evidence label as the fallback for a weakly constrained alternative.
        prev_provenance = d.previous_provenance if isinstance(d, LeafDecision) else d["previous_provenance"]
        # Append compatible alternatives to the same per-leaf decision.
        alt_store = d.alternatives if isinstance(d, LeafDecision) else d.setdefault("alternatives", {})
        # A leaf has one record per named physical alternative used by the sampling rules.
        for an, a in alts.items():
            # A calibrated alternative cites the fit. Otherwise retain a valid physical source category.
            alt_store[an] = {"value": a["value"], "note": a["note"],
                             "provenance": "calibrated" if a["calibrated"] else
                             (prev_provenance if prev_provenance not in ("absent", "derived", "override")
                              else "inferred")}


# the note text on the cold 0 V coupling ratio x0, Q_i and the notch floor of a coupling_er fit.
def _helper_coupling_note(
    fr: FitResult,  # fr = fit (mixed units) - parameter estimates and residuals under one fitted hypothesis - type FitResult
) -> (
    str  # return = note (1) - cold coupling ratio, intrinsic quality factor and assumed instrument floor - type str scalar
):
    d = fr.derived or {}
    th = fr.theta
    return (f"cold 0 V coupling ratio x0 {_helper_format_estimate(d.get('x0_cold_0v', float('nan')))} ({d.get('branch_at_0v')}), "
            f"Q_i {_helper_format_estimate(d.get('q_intrinsic', float('nan')))}, instrument notch floor "
            f"{_helper_format_estimate(th.get('notch_floor_db', float('nan')))} dB (measurement nuisance, not written)")


# the context on which the coupling_er problems of a fit record were built — the record's leaves of every group before coupling_er in `GROUP_ORDER` (and the scratch ranges).
def assembly_coupling_context(
    record: Mapping[str, Any],  # record = record (mixed units) - saved fit including the earlier device groups and their decisions - type Mapping[str, Any]
) -> (
    fit_groups.Context  # return = context (mixed units) - earlier fitted parameters available before the optical coupling fit - type fit_groups.Context
):
    ctx = fit_groups.Context(ranges={k: list(v) for k, v in record.get("context", {}).get("ranges", {}).items()})
    earlier = assembly_context_from_decisions(record, GROUP_ORDER[:GROUP_ORDER.index("coupling_er")])
    ctx.device.update(earlier["device"])
    ctx.system.update(earlier["system"])
    return ctx


# recompute the leaf decisions and composed worlds of the coupling_er group of a fit record, and rewrite the record.
# it uses the record's stored fits and profiles — the same code as a full run, without refitting the hypotheses or their profiles.
# the problems see the leaves of the groups before coupling_er in `GROUP_ORDER` (the heater), taken from the record.
def io_refresh_coupling_worlds(
    path: str | Path = RESULTS_PATH,  # path = file (1) - destination or source of the fit record - type str | Path
    *,
    log: Callable[[str], None] = print,  # log = progress (1) - consumer of fit scores, profile ranges and group progress - type Callable[[str], None]
) -> (
    dict  # return = record (mixed units) - rewritten fit with updated conditional optical parameters and diagnostics - type dict
):
    record = io_load_fit_record(path)
    group = record["groups"]["coupling_er"]
    nominal = group["nominal"]
    fits = {h: _packing_saved_fit(f) for h, f in group["fits"].items()}
    nominal_key = next((k for k in group["fits"] if k.startswith(nominal) and "CAL-1 centre" in k), nominal)
    profiles = {h: {n: _packing_saved_profile(p) for n, p in ps.items()} for h, ps in group["profiles"].items()}
    # Reuse only hypotheses meeting the support threshold recorded for the optical fit.
    rejected = {r["hypothesis"] for r in group["comparison"]["rows"] if r["likelihood_ratio_birge"] < REJECT_LR}
    targets = core.io_calibration_targets()
    ctx = assembly_coupling_context(record)
    problem_by_hyp = {p.hypothesis: p for p in fit_groups.assembly_coupling_er_problems(ctx, targets)}
    # Conditional predictions use the recorded optical hypothesis with its preceding heater calibration.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        decisions, composed = _assembly_coupling_decisions(ctx, problem_by_hyp, fits, profiles, rejected, nominal,
                                                  fits[nominal_key], n_grid=9, inner=30, log=log)
    group["decisions"] = [packing_fit_value(d) for d in decisions]
    # Store the revised conditional estimates with the exact decisions they support.
    group["extra"]["composed_worlds"] = packing_fit_value(composed)
    # Recomputed nominal decisions must agree with the context supplied to the next partial fit.
    record["context"].update(assembly_context_from_decisions(record))
    record["before_after"] = {}
    io_write_fit_record(record, path)
    return record


# a Profile rebuilt from its record dict.
def _packing_saved_profile(
    d: Mapping[str, Any],  # d = record (mixed units) - stored parameter estimates, settings or profile diagnostics - type Mapping[str, Any]
) -> (
    Profile  # return = profile (parameter units) - profile scan reconstructed from its saved measurement diagnostics - type Profile
):
    # Only the stored profile fields are needed to reconstruct the sampled likelihood.
    return Profile(**{f.name: d[f.name] for f in dataclasses.fields(Profile)})


# a FitResult rebuilt from its record dict (without its profiles).
def _packing_saved_fit(
    d: Mapping[str, Any],  # d = record (mixed units) - stored parameter estimates, settings or profile diagnostics - type Mapping[str, Any]
) -> (
    FitResult  # return = fit (mixed units) - parameter estimates and scores reconstructed from their record - type FitResult
):
    # The numeric fit can be restored independently of its nested profile cache.
    keys = {f.name for f in dataclasses.fields(FitResult)} - {"profiles"}
    return FitResult(**{k: d[k] for k in keys if k in d})
