# Compare hypotheses and confidence intervals before updating the device preset.
from __future__ import annotations

import subprocess
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mrm.calibration import core
from mrm.calibration.core import FitResult, Problem, Profile, jsonable
from mrm.calibration.fitting.records import (
    REJECT_LR,
    TIE_DCHI2,
    LeafDecision,
)


# the short HEAD commit, with `-dirty` when the calibration code or its inputs (mrm/, tests/calibration/) differ from it, so a record made with uncommitted code does not name only the commit.
def _git_commit() -> str | None:
    root = Path(__file__).resolve().parents[3]
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=root, timeout=10).stdout.strip() or None
        if head is None:
            return None
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "mrm", "tests/calibration",
                                ":!mrm/calibration/latest_fit.json", ":!mrm/params/presets/g26_calibrated.yaml"],
                               capture_output=True, text=True, cwd=root, timeout=10).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return None


# rules 1 and 2 - shared group helpers
# rule 1 — the hypotheses whose Birge-scaled likelihood ratio is below `REJECT_LR`.
def _rejected_hypotheses(comparison: core.HypothesisResult) -> set[str]:
    return {r["hypothesis"] for r in comparison.rows if r["likelihood_ratio_birge"] < REJECT_LR}


# the best of `hyps` by chi2, the first listed one among ties (`TIE_DCHI2`).
def _first_best(hyps: Sequence[str], fits: Mapping[str, FitResult]) -> str | None:
    if not hyps:
        return None
    c_min = min(fits[h].chi2 for h in hyps)
    return next(h for h in hyps if fits[h].chi2 <= c_min + TIE_DCHI2)


# [lowest lo, highest hi] of the intervals.
def _interval_hull(intervals: Sequence[Sequence[float]]) -> list[float]:
    return [min(float(i[0]) for i in intervals), max(float(i[1]) for i in intervals)]


# (value, provenance) of a leaf of `cfg`.
# (None, "absent") for a leaf absent from the preset.
def _leaf_value_and_provenance(cfg, path: str) -> tuple[Any, str]:
    try:
        leaf = cfg.leaves[path]
        return jsonable(leaf.value), str(leaf.provenance)
    except Exception:  # noqa: BLE001 - a leaf absent from the preset
        return None, "absent"


# apply the interval and declared-prior requirements to one leaf.
# combine profiles from non-rejected hypotheses.
# detect open endpoints and gaps, then compare the hull width with half the prior.
# the target-tolerance gate is applied separately.
# a unique optimum is recorded separately from calibration.
def _identifiability(par: core.Param, profiles: Mapping[str, Profile], fits: Mapping[str, FitResult],
                     rejected: set[str]) -> dict[str, Any]:
    used = {h: p for h, p in profiles.items() if h not in rejected}
    if not used:
        return {"rule": "no profile", "calibrated": False}
    hull = _interval_hull([p.interval for p in used.values()])
    has_open_endpoint = any(p.open_lo or p.open_hi for p in used.values())
    # components - gaps inside one hypothesis' profile, plus gaps between the hypotheses' intervals
    n_components = 1 + sum(p.n_components - 1 for p in used.values())
    intervals = sorted((list(p.interval) for p in used.values()), key=lambda iv: iv[0])
    reach = intervals[0][1]
    for iv in intervals[1:]:
        if iv[0] > reach:
            n_components += 1
        reach = max(reach, iv[1])
    width_fraction = core.half_prior(par, hull)
    declared = bool(getattr(par, "declared_prior", True))
    passes_interval_rule = width_fraction <= 0.5 and not has_open_endpoint and n_components == 1 and declared
    best_by_h = {h: fits[h].theta.get(par.name) for h in used}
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


# the per-target summaries of a fit (a FitResult or its record dict).
def _target_summaries(fr) -> Mapping[str, Any]:
    return fr.targets if isinstance(fr, FitResult) else fr["targets"]


# prevent a calibrated label when any group target misses its tolerance.
# return a copied identifiability record with the tolerance result.
# a narrow parameter interval cannot compensate for a model that misses its data.
def _tolerance_gate(ident: dict, fr) -> dict:
    missed = [t for t, v in _target_summaries(fr).items() if not v.get("within_tolerance")]
    ident = dict(ident, within_tolerance=not missed)
    if missed and ident.get("calibrated"):
        ident.update(calibrated=False, unique=False,
                     rule="kept: the fit misses the tolerance of " + ", ".join(missed)
                          + " (a model-form failure is not a calibration)")
    return ident


# per target of a fit — max |prediction - value| (target unit), z_max and the tolerance verdict.
def _residual_summary(fr: FitResult) -> dict[str, Any]:
    return {t: {"max_abs_residual": v["max_abs_residual"], "z_max": v["z_max"],
                "tolerance_level": v["tolerance_level"]} for t, v in fr.targets.items()}


# `x` to `n` significant digits.
def _fmt_sig(x: float, n: int = 4) -> str:
    return f"{x:.{n}g}"


# the LeafDecision of parameter `par` from the fit `fr` and its identifiability `ident` (rule 2, with the tolerance gate).
# `cfg` — the config whose leaf is the previous value.
def _leaf_decision(cfg, par: core.Param, fr: FitResult, ident: dict, *, scope: str, hypothesis: str,
                   targets: list[str], extra_note: str = "", range_: list[float] | None = None,
                   write_value: bool = True) -> LeafDecision:
    prev_value, prev_provenance = _leaf_value_and_provenance(cfg, par.path)
    # pseudo-paths - a scale on a preset variation entry, previously 1 (written by preset._variation_update)
    if par.path in ("variation.geometry.ring_sigma_scale", "variation.laser.line_offset_ghz.sigma_scale"):
        prev_value, prev_provenance = 1.0, "assumed" if "geometry" in par.path else "inferred"
    value = float(fr.theta[par.name])
    ident = _tolerance_gate(ident, fr)
    provenance = "calibrated" if ident.get("calibrated") else prev_provenance
    hull = ident.get("profile_95")
    note = (f"calibration ({', '.join(targets)}, hypothesis {hypothesis}): best fit {_fmt_sig(value)}"
            + (f", 95 % profile {_fmt_sig(hull[0])}-{_fmt_sig(hull[1])} over the non-rejected hypotheses"
               f" ({ident['width_frac']:.2f} of the "
               + (f"declared range {_fmt_sig(par.declared_range[0])}-{_fmt_sig(par.declared_range[1])}; fit prior "
                  if getattr(par, "declared_range", None) else "prior ")
               + f"{_fmt_sig(par.lo)}-{_fmt_sig(par.hi)}, {par.prior_source})"
               if hull else "")
            + f"; {ident.get('rule', '')}"
            + (f"; was {prev_value!r} ({prev_provenance})" if prev_value is not None else "")
            + (f". {extra_note}" if extra_note else ""))
    return LeafDecision(path=par.path, value=value, provenance=provenance, previous_value=prev_value,
                        previous_provenance=prev_provenance, scope=scope, targets=list(targets),
                        residual=_residual_summary(fr), identifiable=ident, hypothesis=hypothesis, note=note,
                        range=range_, write_value=write_value)


# {hypothesis — FitResult} of every problem of a group.
def _fit_hypotheses(probs: Sequence[Problem], *, extra_starts: int = 0, max_nfev: int = 150, log=print) -> dict:
    fits = {}
    for problem in probs:
        started = time.time()
        fits[problem.hypothesis] = core.fit(problem, max_nfev=max_nfev, extra_starts=extra_starts)
        log(f"  fit {problem.group} {problem.hypothesis}: chi2 {fits[problem.hypothesis].chi2:.4g} "
            f"theta {{{', '.join(f'{k}: {_fmt_sig(v)}' for k, v in fits[problem.hypothesis].theta.items())}}} "
            f"({time.time() - started:.0f} s)")
    return fits


# {param name — Profile} of every leaf parameter of `prob` (or of `names`).
# also stored in `fr.profiles`.
def _profile_leaves(prob: Problem, fr: FitResult, *, n_grid: int, max_nfev: int, log=print,
                    names: Sequence[str] | None = None) -> dict[str, Profile]:
    profiles = {}
    for par in prob.params:
        if par.role != "leaf" or (names is not None and par.name not in names):
            continue
        started = time.time()
        profiles[par.name] = core.profile(prob, fr, par.name, n_grid=n_grid, max_nfev=max_nfev)
        profile_result = profiles[par.name]
        log(f"    profile {prob.hypothesis} {par.name}: [{_fmt_sig(profile_result.interval[0])}, {_fmt_sig(profile_result.interval[1])}] "
            f"frac {profile_result.width_frac:.2f} open {profile_result.open_lo}/{profile_result.open_hi} ({time.time() - started:.0f} s)")
    fr.profiles.update(profiles)
    return profiles
