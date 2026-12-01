# Fit optical coupling and extinction and retain the evidence for alternatives.
from __future__ import annotations

import dataclasses
import json
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mrm.calibration import core
from mrm.calibration import groups as fit_groups
from mrm.calibration.core import FitResult, Problem, Profile, jsonable
from mrm.calibration.fitting.decisions import (
    _fit_hypotheses,
    _fmt_sig,
    _identifiability,
    _leaf_decision,
    _leaf_value_and_provenance,
    _profile_leaves,
    _rejected_hypotheses,
    _tolerance_gate,
)
from mrm.calibration.fitting.records import (
    GROUP_ORDER,
    REJECT_LR,
    RESULTS_PATH,
    GroupResult,
    LeafDecision,
    load_results,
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


def _group_coupling_er(ctx, targets, *, n_grid, inner, quick, log):
    problems = fit_groups.coupling_er_problems(ctx, targets)
    problem_by_hyp = {p.hypothesis: p for p in problems}
    fits = _fit_hypotheses(problems, extra_starts=0 if quick else 4, log=log)
    comparison = core.compare_hypotheses("coupling_er", list(fits.values()),
                                         note="coupling branch x extinction mechanism x instrument floor")
    rejected = _rejected_hypotheses(comparison)
    nominal = "under/dispersion/floor"
    if nominal in rejected:
        nominal = comparison.best
    log(f"  coupling_er: best {comparison.best}, nominal {nominal}, rejected {sorted(rejected)}")
    profiles: dict[str, dict[str, Profile]] = {}
    for h, p in problem_by_hyp.items():
        if h in rejected:
            continue
        # every leaf whose tag a hypothesis' profile can decide is profiled at the full resolution - the mechanism coefficients and the branch alpha_other of the composed worlds are tagged from those profiles alone.
        # only Q_L of a non-nominal hypothesis stays coarse - it can only widen the Q_L hull, which the nominal's profile
        # already opens at the CAL-1 edge (= the top of the leaf range), so its tag cannot depend on it.
        full_names = [q.name for q in p.params if q.role == "leaf" and (h == nominal or q.name != "q_loaded")]
        profiles[h] = _profile_leaves(p, fits[h], n_grid=n_grid, max_nfev=inner, log=log, names=full_names)
        if h != nominal:
            profiles[h].update(_profile_leaves(p, fits[h], n_grid=max(5, n_grid - 4), max_nfev=max(12, inner // 2),
                                               log=log, names=["q_loaded"]))
    nominal_fit = fits[nominal]
    # CAL-1 is a flat interval, and Q_L trades against alpha_other along the CAL-2 fit valley.
    # use the CAL-1 interval centre if its fit is within delta_chi2<0.5 of the free optimum.
    # retain profile intervals from the free fit.
    q_mid = 0.5 * sum(float(x) for x in targets["CAL-1"].value)
    centred = core.fit(core.restrict(problem_by_hyp[nominal], {"q_loaded": q_mid}, hypothesis=nominal), max_nfev=150)
    log(f"  coupling_er nominal at Q_L {q_mid:g}: chi2 {centred.chi2:.4g} (free {nominal_fit.chi2:.4g})")
    if centred.chi2 - nominal_fit.chi2 < 0.5:
        centred.theta = {"q_loaded": q_mid, **centred.theta}
        centred.profiles = nominal_fit.profiles
        fits[nominal + " (Q_L at the CAL-1 centre)"] = centred
        nominal_fit = centred
    decisions, composed = _coupling_decisions(ctx, problem_by_hyp, fits, profiles, rejected, nominal, nominal_fit,
                                              n_grid=n_grid, inner=inner, log=log)
    # only now does the nominal world take the fitted dispersion (the loss worlds above hold the solver value)
    ctx.device[fit_groups.LEAF_COUPLER_DISPERSION] = next(
        d for d in decisions if d.path == fit_groups.LEAF_COUPLER_DISPERSION).value
    extra = {"composed_worlds": composed,
             "topology_note": "the add-drop ring of the plant (kappa_d/kappa 0.007); the all-pass reading of the G25 "
                              "paper differs by the drop coupler only and is absorbed by alpha_other"}
    return GroupResult("coupling_er", ["CAL-1", "CAL-2"], nominal, fits, comparison, profiles, decisions, extra, 0.0)


# the leaf decisions of the coupling_er group (rules 2 and 3) from its fits and profiles.
# returns (decisions, the record of the composed worlds).
def _coupling_decisions(ctx, problem_by_hyp, fits, profiles, rejected, nominal, nominal_fit, *, n_grid, inner,
                        log=print):
    cfg = ctx.config(fit_groups.BENCH)
    target_ids = ["CAL-1", "CAL-2"]
    decisions = []
    for par in problem_by_hyp[nominal].params:
        if par.role != "leaf" or par.path == fit_groups.LEAF_COUPLER_DISPERSION:
            continue
        sub = {h: pr[par.name] for h, pr in profiles.items() if par.name in pr}
        ident = _identifiability(par, sub, fits, rejected)
        decisions.append(_leaf_decision(cfg, par, nominal_fit, ident, scope="device", hypothesis=nominal,
                                        targets=target_ids, extra_note=_coupling_note(nominal_fit)))
    # the nominal mechanism's own leaf (dispersion) - the hull of every non-rejected hypothesis that frees it (both branches) - written by the preset as the leaf value, the solver value kept as the alternative 'solver'
    disp_param = next(p for p in problem_by_hyp[nominal].params if p.path == fit_groups.LEAF_COUPLER_DISPERSION)
    disp_profiles = {h: pr[disp_param.name] for h, pr in profiles.items() if disp_param.name in pr}
    disp_decision = _leaf_decision(cfg, disp_param, nominal_fit,
                                   _identifiability(disp_param, disp_profiles, fits, rejected), scope="device",
                                   hypothesis=nominal, targets=target_ids, write_value=False,
                                   extra_note="g26_calibrated writes this fit as the leaf value (the nominal world, "
                                              "uncertainty.er_mechanism 'dispersion') and keeps the solver value as "
                                              "the alternative 'solver', which the loss-mechanism worlds select (they "
                                              "take the solver dispersion). The value is conditional on "
                                              "the dispersion mechanism, which the data do not prefer over the loss "
                                              "mechanisms (docs/handoff/calibration.md)")
    if disp_decision.provenance != "calibrated":
        disp_decision.provenance = "assumed"           # a fitted value is no longer the solver's
    disp_decision.alternatives["cal_dispersion"] = {"value": disp_decision.value,
                                                    "provenance": disp_decision.provenance,
                                                    "note": disp_decision.note}
    decisions.append(disp_decision)
    composed, alt_by_path = coupling_worlds(problem_by_hyp, nominal_fit, profiles=profiles, fits=fits,
                                            rejected=rejected, n_grid=n_grid, inner=inner, log=log)
    _merge_world_alternatives(decisions, alt_by_path, cfg, target_ids)
    return decisions, composed


# return composed-world records and alternatives grouped by preset path.
# conditional fits hold shared leaves at nominal values.
# provenance instead uses unconditional profiles from all relevant non-rejected hypotheses.
# a branch-specific leaf uses its own base hypothesis.
# also apply the world's target-tolerance gate.
# retain conditional intervals as additional information.
def coupling_worlds(problem_by_hyp: Mapping[str, Problem], nominal_fit: FitResult, *,
                    profiles: Mapping[str, Mapping[str, Profile]], fits: Mapping[str, Any], rejected: set[str],
                    n_grid: int, inner: int, log=print) -> tuple[dict, dict]:
    composed: dict = {}
    alts: dict = {}
    for world, h, held, free in COUPLING_WORLDS:
        base = problem_by_hyp[h]
        world_problem = core.restrict(base, {k: nominal_fit.theta[k] for k in held}, hypothesis=f"composed {world}")
        world_fit = core.fit(world_problem, max_nfev=150)
        world_profiles = _profile_leaves(world_problem, world_fit, n_grid=n_grid, max_nfev=inner, log=log,
                                         names=list(free))
        log(f"  composed {world}: chi2 {world_fit.chi2:.4g} "
            f"{{{', '.join(f'{k}: {_fmt_sig(v)}' for k, v in world_fit.theta.items())}}}")
        rec = {"chi2": world_fit.chi2, "nominal_chi2": nominal_fit.chi2, "theta": world_fit.theta,
               "held": {k: nominal_fit.theta[k] for k in held}, "targets": world_fit.targets,
               "derived": world_fit.derived, "identifiable": {}}
        for leaf_name, alt in free.items():
            par = next(p for p in world_problem.params if p.name == leaf_name)
            hyps = [h] if leaf_name in BRANCH_LEAVES else [x for x in profiles if leaf_name in profiles[x]]
            sub = {x: profiles[x][leaf_name] for x in hyps if x in profiles and leaf_name in profiles[x]}
            ident = (_identifiability(par, sub, fits, rejected) if sub else
                     {"rule": f"kept: the base hypothesis {h} is rejected (no unconditional profile)",
                      "calibrated": False})
            ident = _tolerance_gate(ident, world_fit)
            conditional = world_profiles[leaf_name]
            ident["conditional_profile_95"] = list(conditional.interval)
            ident["conditional_on"] = {k: nominal_fit.theta[k] for k in held}
            rec["identifiable"][leaf_name] = ident
            hull = ident.get("profile_95")
            alts.setdefault(par.path, {})[alt] = {
                "value": float(world_fit.theta[leaf_name]), "calibrated": bool(ident["calibrated"]),
                "note": f"world {world} ({h}, held at the nominal fit: {', '.join(held)}): chi2 {world_fit.chi2:.3g} "
                        f"against {nominal_fit.chi2:.3g} for the nominal world; CAL-2 "
                        f"{'within' if ident.get('within_tolerance') else 'OUTSIDE'} tolerance; 95 % profile "
                        + (f"{_fmt_sig(hull[0])}-{_fmt_sig(hull[1])} (unconditional, over {', '.join(sub)})"
                           if hull else "none")
                        + f", {_fmt_sig(conditional.interval[0])}-{_fmt_sig(conditional.interval[1])} conditional on "
                          f"the held leaves; {ident['rule']}"}
        composed[world] = rec
    for world, h, held in COUPLING_WORLDS_INFO:
        world_problem = core.restrict(problem_by_hyp[h], {k: nominal_fit.theta[k] for k in held},
                                      hypothesis=f"composed {world}")
        world_fit = core.fit(world_problem, max_nfev=150)
        log(f"  composed {world} (reported): chi2 {world_fit.chi2:.4g}")
        composed[world] = {"chi2": world_fit.chi2, "nominal_chi2": nominal_fit.chi2, "theta": world_fit.theta,
                           "held": {k: nominal_fit.theta[k] for k in held}, "targets": world_fit.targets,
                           "reported_only": True}
    return composed, alts


# add the world alternatives ({leaf path — {name — ...}}) to the decisions (LeafDecision or record dicts).
# a leaf without a decision gets one that keeps its value and carries only the alternatives.
def _merge_world_alternatives(decisions: list, alt_by_path: Mapping[str, Mapping[str, dict]], cfg,
                              target_ids: list[str]) -> None:
    for path, alts in alt_by_path.items():
        d = next((x for x in decisions if (x.path if isinstance(x, LeafDecision) else x["path"]) == path), None)
        if d is None:
            prev_value, prev_provenance = _leaf_value_and_provenance(cfg, path)
            d = LeafDecision(path=path, value=prev_value, provenance=prev_provenance, previous_value=prev_value,
                             previous_provenance=prev_provenance, scope="device", targets=list(target_ids),
                             residual={}, identifiable={"rule": "the leaf value is not fitted; see its alternatives"},
                             hypothesis="composed worlds", note="value unchanged: the calibration writes the "
                             "alternatives the extinction-mechanism worlds select", write_value=False)
            decisions.append(d)
        prev_provenance = d.previous_provenance if isinstance(d, LeafDecision) else d["previous_provenance"]
        alt_store = d.alternatives if isinstance(d, LeafDecision) else d.setdefault("alternatives", {})
        for an, a in alts.items():
            alt_store[an] = {"value": a["value"], "note": a["note"],
                             "provenance": "calibrated" if a["calibrated"] else
                             (prev_provenance if prev_provenance not in ("absent", "derived", "override")
                              else "inferred")}


# the note text on the cold 0 V coupling ratio x0, Q_i and the notch floor of a coupling_er fit.
def _coupling_note(fr: FitResult) -> str:
    d = fr.derived or {}
    th = fr.theta
    return (f"cold 0 V coupling ratio x0 {_fmt_sig(d.get('x0_cold_0v', float('nan')))} ({d.get('branch_at_0v')}), "
            f"Q_i {_fmt_sig(d.get('q_intrinsic', float('nan')))}, instrument notch floor "
            f"{_fmt_sig(th.get('notch_floor_db', float('nan')))} dB (measurement nuisance, not written)")


# the context on which the coupling_er problems of a fit record were built — the record's leaves of every group before coupling_er in `GROUP_ORDER` (and the scratch ranges).
def coupling_context(record: Mapping[str, Any]) -> fit_groups.Context:
    ctx = fit_groups.Context(ranges={k: list(v) for k, v in record.get("context", {}).get("ranges", {}).items()})
    device_values = record.get("context", {}).get("device", {})
    for h in GROUP_ORDER[:GROUP_ORDER.index("coupling_er")]:
        paths = {d.get("path") for d in record.get("groups", {}).get(h, {}).get("decisions", [])}
        ctx.device.update({k: v for k, v in device_values.items() if k in paths})
    return ctx


# recompute the leaf decisions and composed worlds of the coupling_er group of a fit record, and rewrite the record.
# it uses the record's stored fits and profiles — the same code as a full run, without refitting the hypotheses or their profiles.
# the problems see the leaves of the groups before coupling_er in `GROUP_ORDER` (the heater), taken from the record.
def refresh_coupling_worlds(path: str | Path = RESULTS_PATH, *, log=print) -> dict:
    record = load_results(path)
    group = record["groups"]["coupling_er"]
    nominal = group["nominal"]
    fits = {h: _fit_from_dict(f) for h, f in group["fits"].items()}
    nominal_key = next((k for k in group["fits"] if k.startswith(nominal) and "CAL-1 centre" in k), nominal)
    profiles = {h: {n: _profile_from_dict(p) for n, p in ps.items()} for h, ps in group["profiles"].items()}
    rejected = {r["hypothesis"] for r in group["comparison"]["rows"] if r["likelihood_ratio_birge"] < REJECT_LR}
    targets = core.calibration_targets()
    ctx = coupling_context(record)
    problem_by_hyp = {p.hypothesis: p for p in fit_groups.coupling_er_problems(ctx, targets)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        decisions, composed = _coupling_decisions(ctx, problem_by_hyp, fits, profiles, rejected, nominal,
                                                  fits[nominal_key], n_grid=9, inner=30, log=log)
    group["decisions"] = [jsonable(d) for d in decisions]
    group["extra"]["composed_worlds"] = jsonable(composed)
    Path(path).write_text(json.dumps(record, indent=1, allow_nan=False, default=str))
    return record


# a Profile rebuilt from its record dict.
def _profile_from_dict(d: Mapping[str, Any]) -> Profile:
    return Profile(**{f.name: d[f.name] for f in dataclasses.fields(Profile)})


# a FitResult rebuilt from its record dict (without its profiles).
def _fit_from_dict(d: Mapping[str, Any]) -> FitResult:
    keys = {f.name for f in dataclasses.fields(FitResult)} - {"profiles"}
    return FitResult(**{k: d[k] for k in keys if k in d})
