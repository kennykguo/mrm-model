# Compare hypotheses and confidence intervals before updating the device preset.
from __future__ import annotations

import subprocess
import numpy as np
import time
from collections.abc import Callable, Mapping, Sequence
from operator import itemgetter
from mrm.params.config import Config
from pathlib import Path
from typing import Any

from mrm.calibration.profiles import helper_prior_width_fraction, helper_profile_regions, solver_parameter_profile
from mrm.calibration import core
from mrm.calibration.core import FitResult, Problem, Profile, packing_fit_value
from mrm.calibration.fitting.records import (
    REJECT_LR,
    TIE_DCHI2,
    LeafDecision,
)


# the short HEAD commit, with `-dirty` when the calibration code or its inputs (mrm/, tests/calibration/) differ from it, so a record made with uncommitted code does not name only the commit.
def _io_fit_revision(
) -> (
    str | None  # return = revision (1) - short Git revision with local-change status or None when unavailable - type str | None
):
    root = Path(__file__).resolve().parents[3]
    # A fit can run from a Git checkout or from an installed copy without revision metadata.
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=root, timeout=10, check=True).stdout.strip() or None
        # Without a revision the fit cannot make a reproducibility claim about its source checkout.
        if head is None:
            # A missing revision is recorded explicitly.
            return None
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "mrm", "tests/calibration",
                                ":!mrm/calibration/latest_fit.json", ":!mrm/params/presets/lightmatter_2026_eight_ring_transmitter_calibrated.yaml"],
                               capture_output=True, text=True, cwd=root, timeout=10, check=True).stdout.strip()
        # Local changes to code or fit inputs make the checked-out revision alone insufficient to reproduce the result.
        return head + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        # A source distribution may have no Git history to identify.
        return None


# rules 1 and 2 - shared group helpers
# rule 1 — the hypotheses whose Birge-scaled likelihood ratio is below `REJECT_LR`.
def _validation_rejected_hypotheses(
    comparison: core.HypothesisResult,  # comparison = comparison (1) - likelihood scores for hypotheses fitted to the same measurements - type core.HypothesisResult
) -> (
    set[str]  # return = rejected (1) - hypotheses below the relative support threshold after error rescaling - type set[str]
):
    return {r["hypothesis"] for r in comparison.rows if r["likelihood_ratio_birge"] < REJECT_LR}


# the best of `hyps` by chi2, the first listed one among ties (`TIE_DCHI2`).
def _helper_best_hypothesis(
    hyps: Sequence[str],  # hyps = candidates (1) - allowed hypotheses in their stable order for resolving near ties - type Sequence[str]
    fits: Mapping[str, FitResult],  # fits = fits (mixed units) - fitted parameter values and measurement scores keyed by hypothesis - type Mapping[str, FitResult]
) -> (
    str | None  # return = choice (1) - first hypothesis within the score tie margin, or None when none is eligible - type str | None
):
    # All candidates can be excluded by an earlier physical or statistical constraint.
    if not hyps:
        # There is then no eligible best model in this subset.
        return None
    c_min = min(fits[h].chi2 for h in hyps)
    # Taking the first near-minimum gives a stable answer when two parameterizations describe the same measurement.
    return next(h for h in hyps if fits[h].chi2 <= c_min + TIE_DCHI2)


# [lowest lo, highest hi] of the intervals.
def _helper_interval_hull(
    intervals: Sequence[Sequence[float]],  # intervals = intervals (parameter units) - low and high ends of each allowed physical range - type Sequence[Sequence[float]]
) -> (
    list[float]  # return = hull (parameter units) - smallest interval containing every input range - type list[float]
):
    return [min(float(i[0]) for i in intervals), max(float(i[1]) for i in intervals)]


# (value, provenance) of a leaf of `cfg`.
# (None, "absent") for a leaf absent from the preset.
def _helper_original_leaf(
    cfg: Config,  # cfg = device (mixed units) - resolved device whose original leaf and evidence are being examined - type Config
    path: str,  # path = key (1) - dotted physical parameter path in the loaded preset - type str scalar
) -> tuple[
    Any,  # return[0] = value (parameter units) - original resolved physical value or None when absent - type Any
    str,  # return[1] = source (1) - original evidence category or the label absent - type str scalar
]:
    leaf = cfg.leaves.get(path)
    # A variation scale or other synthetic coordinate need not have a physical leaf in the original preset.
    if leaf is None:
        return (
            None,
            "absent",
        )
    return (
        packing_fit_value(leaf.value),
        str(leaf.provenance),
    )


# apply the interval and declared-prior requirements to one leaf.
# combine profiles from non-rejected hypotheses.
# detect open endpoints and gaps, then compare the hull width with half the prior.
# the target-tolerance gate is applied separately.
# a unique optimum is recorded separately from calibration.
def _validation_parameter_range(
    par: core.Param,  # par = parameter (parameter units) - free physical variable with its preset path and declared prior - type core.Param
    profiles: Mapping[str, Profile],  # profiles = profiles (parameter units) - likelihood scans used to decide which physical values remain plausible - type Mapping[str, Profile]
    fits: Mapping[str, FitResult],  # fits = fits (mixed units) - fitted parameter values and measurement scores keyed by hypothesis - type Mapping[str, FitResult]
    rejected: set[str],  # rejected = excluded (1) - hypotheses below the stated likelihood-ratio threshold - type set[str]
) -> (
    dict[str, Any]  # return = evidence (parameter units) - confidence hull and verdict on whether the measurements constrain the parameter - type dict[str, Any]
):
    used = {h: p for h, p in profiles.items() if h not in rejected}
    # A rejected physical hypothesis provides no support for the proposed parameter interval.
    if not used:
        # Without an admissible profile the data cannot identify this parameter.
        return {"rule": "no profile", "calibrated": False}
    hull = _helper_interval_hull([p.interval for p in used.values()])
    has_open_endpoint = any(p.open_lo or p.open_hi for p in used.values())
    # Another admissible hypothesis can fill a gap between two accepted ranges of the first hypothesis.
    intervals = sorted((region for profile in used.values() for region in helper_profile_regions(
        np.asarray(profile.grid, dtype=float), np.asarray(profile.chi2, dtype=float), profile.threshold)), key=itemgetter(0))
    # A scan with no finite accepted score supplies no confidence region.
    if not intervals:
        # Record the missing interval without promoting the estimate to calibrated.
        return {"rule": "no finite profile inside the confidence threshold", "calibrated": False}
    n_components = 1
    reach = intervals[0][1]
    # Count physical gaps in the union after merging every pair of overlapping or touching intervals.
    for low, high in intervals[1:]:
        # A new disjoint component begins only beyond the union of all intervals already seen.
        if low > reach:
            n_components += 1
        reach = max(reach, high)
    width_fraction = helper_prior_width_fraction(par, hull)
    declared = bool(par.declared_prior)
    passes_interval_rule = width_fraction <= 0.5 and not has_open_endpoint and n_components == 1 and declared
    best_by_h = {h: fits[h].theta.get(par.name) for h in used}
    # Record the region and the exact prior, boundary or gap that determined the provenance verdict.
    return {"profile_95": hull, "prior": [par.lo, par.hi], "prior_source": par.prior_source,
            "log_prior": par.log, "width_frac": width_fraction, "open": has_open_endpoint, "components": n_components,
            "per_hypothesis": {h: {"interval": p.interval, "interval_raw": p.interval_raw, "best": best_by_h[h],
                                   "open_lo": p.open_lo, "open_hi": p.open_hi, "unique": p.unique,
                                   "chi2_min": p.chi2_min, "threshold": p.threshold}
                               for h, p in used.items()},
            "unique": bool(passes_interval_rule and all(p.unique for p in used.values()) and len(used) == 1),
            "calibrated": bool(passes_interval_rule),
            "rule": ("calibrated: 95 % profile hull within half the prior, closed, one interval" if passes_interval_rule else
                     "kept: " + "; ".join(x for x in (
                         f"width {width_fraction:.2f} of the prior > 0.5" if width_fraction > 0.5 else "",
                         "interval reaches the prior bound (open)" if has_open_endpoint else "",
                         f"{n_components} disjoint intervals across hypotheses" if n_components > 1 else "",
                         "no declared prior range (fit bounds only), so the half-prior rule cannot apply"
                         if not declared else "") if x))}


# prevent a calibrated label when any group target misses its tolerance.
# return a copied identifiability record with the tolerance result.
# a narrow parameter interval cannot compensate for a model that misses its data.
def _validation_target_tolerances(
    ident: dict,  # ident = range_evidence (parameter units) - confidence bounds, prior and outcome of the identifiability rule - type dict
    fr: FitResult,  # fr = fit (mixed units) - parameter estimates and residuals under one fitted hypothesis - type FitResult
) -> (
    dict  # return = evidence (parameter units) - interval verdict amended when a fitted prediction misses its measurement - type dict
):
    missed = [t for t, v in fr.targets.items() if not v.get("within_tolerance")]
    ident = dict(ident, within_tolerance=not missed)
    # A narrow interval around a model that misses the measured target cannot establish calibration.
    if missed and ident.get("calibrated"):
        # Identify each missed target and remove the evidence claim even when the profile alone was narrow.
        ident.update(calibrated=False, unique=False,
                     rule="kept: the fit misses the tolerance of " + ", ".join(missed)
                          + " (a model-form failure is not a calibration)")
    return ident


# per target of a fit — max |prediction - value| (target unit), z_max and the tolerance verdict.
def _packing_group_residuals(
    fr: FitResult,  # fr = fit (mixed units) - parameter estimates and residuals under one fitted hypothesis - type FitResult
) -> (
    dict[str, Any]  # return = residuals (target units) - maximum error, standardized error and tolerance outcome for each target - type dict[str, Any]
):
    return {t: {"max_abs_residual": v["max_abs_residual"], "z_max": v["z_max"],
                "tolerance_level": v["tolerance_level"]} for t, v in fr.targets.items()}


# `x` to `n` significant digits.
def _helper_format_estimate(
    x: float | None,  # x = estimate (field units) - numerical estimate to display or None when the measurement is missing - type float | None
    n: int = 4,  # n = precision (digits) - number of significant digits to show in the report - type int scalar
) -> (
    str  # return = text (1) - estimate at the requested precision for the reader - type str scalar
):
    # A missing measurement has no numeric precision to display.
    return "unavailable" if x is None else f"{x:.{n}g}"


# the LeafDecision of parameter `par` from the fit `fr` and its identifiability `ident` (rule 2, with the tolerance gate).
# `cfg` — the config whose leaf is the previous value.
def _assembly_leaf_decision(
    cfg: Config,  # cfg = device (mixed units) - resolved device whose original leaf and evidence are being examined - type Config
    par: core.Param,  # par = parameter (parameter units) - free physical variable with its preset path and declared prior - type core.Param
    fr: FitResult,  # fr = fit (mixed units) - parameter estimates and residuals under one fitted hypothesis - type FitResult
    ident: dict,  # ident = range_evidence (parameter units) - confidence bounds, prior and outcome of the identifiability rule - type dict
    *,
    scope: str,  # scope = scope (1) - device for shared chip physics or system for inputs specific to the LIGHTMATTER_2026 bank - type str scalar
    hypothesis: str,  # hypothesis = hypothesis (1) - physical or measurement assumptions under which the estimate was obtained - type str scalar
    targets: list[str],  # targets = measurements (1) - published target IDs whose errors informed this decision - type list[str]
    extra_note: str = '',  # extra_note = conditions (1) - group-specific assumptions needed to interpret this fitted value - type str scalar
    range_: list[float] | None = None,  # range_ = range (parameter units) - optional allowed device range restated in the child preset - type list[float] | None
    write_value: bool = True,  # write_value = write (1) - whether this decision replaces the original nominal physical value - type bool scalar
) -> (
    LeafDecision  # return = decision (parameter units) - proposed physical value with its source, range, targets and fit conditions - type LeafDecision
):
    prev_value, prev_provenance = _helper_original_leaf(cfg, par.path)
    # pseudo-paths - a scale on a preset variation entry, previously 1 (written by preset._assembly_fitted_variation)
    if par.path in ("variation.geometry.ring_sigma_scale", "variation.laser.line_offset_ghz.sigma_scale"):
        # Geometry scales start at one by construction. The laser spread inherits an inferred population estimate.
        prev_value, prev_provenance = 1.0, "assumed" if "geometry" in par.path else "inferred"
    value = float(fr.theta[par.name])
    ident = _validation_target_tolerances(ident, fr)
    # A weak fit can update a conditional value while its earlier evidence category still applies.
    provenance = "calibrated" if ident.get("calibrated") else prev_provenance
    hull = ident.get("profile_95")
    # Preserve the physical interval, prior and original evidence even when no new calibrated label was earned.
    note = (f"calibration ({', '.join(targets)}, hypothesis {hypothesis}): best fit {_helper_format_estimate(value)}"
            + (f", 95 % profile {_helper_format_estimate(hull[0])}-{_helper_format_estimate(hull[1])} over the non-rejected hypotheses"
               f" ({ident['width_frac']:.2f} of the "
               + (f"declared range {_helper_format_estimate(par.declared_range[0])}-{_helper_format_estimate(par.declared_range[1])}; fit prior "
                  if par.declared_range else "prior ")
               + f"{_helper_format_estimate(par.lo)}-{_helper_format_estimate(par.hi)}, {par.prior_source})"
               if hull else "")
            + f"; {ident.get('rule', '')}"
            + (f"; was {prev_value!r} ({prev_provenance})" if prev_value is not None else "")
            + (f". {extra_note}" if extra_note else ""))
    # Store the decision and its evidence together for later preset generation.
    return LeafDecision(path=par.path, value=value, provenance=provenance, previous_value=prev_value,
                        previous_provenance=prev_provenance, scope=scope, targets=list(targets),
                        residual=_packing_group_residuals(fr), identifiable=ident, hypothesis=hypothesis, note=note,
                        range=range_, write_value=write_value)


# {hypothesis — FitResult} of every problem of a group.
def _solver_fit_hypotheses(
    probs: Sequence[Problem],  # probs = hypotheses (mixed units) - candidate physical and measurement models to fit - type Sequence[Problem]
    *,
    extra_starts: int = 0,  # extra_starts = starts (count) - additional sampled initial points for the fit search - type int scalar
    max_nfev: int = 150,  # max_nfev = budget (evaluations) - maximum number of residual evaluations for each optimizer start - type int scalar
    log: Callable[[str], None] = print,  # log = progress (1) - consumer of fit scores, profile ranges and group progress - type Callable[[str], None]
) -> (
    dict[str, FitResult]  # return = fits (mixed units) - the best fitted parameters and scores under each hypothesis - type dict[str, FitResult]
):
    fits = {}
    # Each hypothesis has different physical or measurement assumptions but uses the group's targets.
    for problem in probs:
        started = time.perf_counter()
        fits[problem.hypothesis] = core.solver_fit_parameters(problem, max_nfev=max_nfev, extra_starts=extra_starts)
        # Elapsed seconds and fitted values identify long-running or poorly supported hypotheses in the log.
        log(f"  fit {problem.group} {problem.hypothesis}: chi2 {fits[problem.hypothesis].chi2:.4g} "
            f"theta {{{', '.join(f'{k}: {_helper_format_estimate(v)}' for k, v in fits[problem.hypothesis].theta.items())}}} "
            f"({time.perf_counter() - started:.0f} s)")
    return fits


# {param name — Profile} of every leaf parameter of `prob` (or of `names`).
# also stored in `fr.profiles`.
def _solver_profile_leaves(
    prob: Problem,  # prob = problem (mixed units) - measurement model whose physical parameters will be profiled - type Problem
    fr: FitResult,  # fr = fit (mixed units) - fitted point whose parameter confidence ranges are recorded in place - type FitResult
    *,
    n_grid: int,  # n_grid = samples (points) - number of initial settings for a parameter profile - type int scalar
    max_nfev: int,  # max_nfev = budget (evaluations) - maximum number of residual evaluations for each optimizer start - type int scalar
    log: Callable[[str], None] = print,  # log = progress (1) - consumer of fit scores, profile ranges and group progress - type Callable[[str], None]
    names: Sequence[str] | None = None,  # names = selection (1) - optional parameter names limiting which leaf profiles to compute - type Sequence[str] | None
) -> (
    dict[str, Profile]  # return = profiles (parameter units) - confidence scans for the selected physical leaf parameters - type dict[str, Profile]
):
    profiles = {}
    # A group includes nuisance settings as well as physical inputs eligible for a profile.
    for par in prob.params:
        # Only requested device fields need confidence scans for this decision.
        if par.role != "leaf" or (names is not None and par.name not in names):
            # Nuisance parameters remain free inside the other profiles.
            continue
        started = time.perf_counter()
        profiles[par.name] = solver_parameter_profile(prob, fr, par.name, n_grid=n_grid, max_nfev=max_nfev)
        profile_result = profiles[par.name]
        # Report the width relative to the prior and whether either end remained unconstrained.
        log(f"    profile {prob.hypothesis} {par.name}: [{_helper_format_estimate(profile_result.interval[0])}, {_helper_format_estimate(profile_result.interval[1])}] "
            f"frac {profile_result.width_frac:.2f} open {profile_result.open_lo}/{profile_result.open_hi} ({time.perf_counter() - started:.0f} s)")
    fr.profiles.update(profiles)
    return profiles
