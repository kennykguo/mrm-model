# fit calibration targets, compare physical hypotheses, and decide preset updates.
# `run` fits groups in GROUP_ORDER.
# each group inherits values fitted earlier.
# the heater comes before coupling because the notch data use heater voltage, which must first be converted to power and temperature.
# device fits precede system fits.
# `write_results` saves the record.
# preset.py applies its decisions.
# compare chi-squared, likelihood ratios, Birge-scaled ratios, and AIC.
# retain the preset's nominal physical hypothesis unless its Birge-scaled likelihood ratio is below REJECT_LR.
# measurement-model choices take the best fit, with the first listed choice retained when chi-squared differs by less than TIE_DCHI2.
# record rejected hypotheses without deleting their preset alternatives.
# combine the 95 percent profile intervals of all non-rejected hypotheses that free the leaf.
# the resulting hull must be no wider than half the declared prior, closed at both ends, and connected.
# use log widths for log priors and the declared width when fitting requires wider bounds.
# invented fit bounds do not count as a declared prior.
# the fit must also meet every target tolerance.
# a successful fit can update a value without earning the calibrated label.
# a failed target match is evidence of a model limit, not a calibration.
# fit their free leaves with shared leaves held at the nominal fit.
# use those conditional values in alternatives.
# assign provenance from unconditional profiles, where the other parameters are re-fitted.
# record the narrower conditional intervals separately.
# heater thermo-optic worlds follow the same rule within their own hypotheses.
# see docs/handoff/calibration.md.
from __future__ import annotations

import datetime
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from mrm.calibration import core
from mrm.calibration import groups as fit_groups
from mrm.calibration.core import jsonable
from mrm.calibration.fitting.coupling import (
    BRANCH_LEAVES,
    COUPLING_WORLDS,
    COUPLING_WORLDS_INFO,
    _group_coupling_er,
    coupling_context,
    coupling_worlds,
    refresh_coupling_worlds,
)
from mrm.calibration.fitting.decisions import (
    _git_commit,
)
from mrm.calibration.fitting.devices import (
    _group_dac,
    _group_eo,
    _group_junction,
    _group_laser,
    _group_modulation_depth,
    _group_monitor,
    _group_offset,
)
from mrm.calibration.fitting.heater import (
    HEATER_WORLDS,
    _group_heater,
)
from mrm.calibration.fitting.records import (
    GROUP_ORDER,
    REJECT_LR,
    RESULTS_PATH,
    TIE_DCHI2,
    CalibrationRun,
    GroupResult,
    LeafDecision,
    context_from_decisions,
    load_results,
    write_results,
)

__all__ = [
    'BRANCH_LEAVES',
    'COUPLING_WORLDS',
    'COUPLING_WORLDS_INFO',
    'CalibrationRun',
    'GROUP_ORDER',
    'GroupResult',
    'HEATER_WORLDS',
    'LeafDecision',
    'REJECT_LR',
    'RESULTS_PATH',
    'TIE_DCHI2',
    '_git_commit',
    '_group_coupling_er',
    '_group_dac',
    '_group_eo',
    '_group_heater',
    '_group_junction',
    '_group_laser',
    '_group_modulation_depth',
    '_group_monitor',
    '_group_offset',
    'context_from_decisions',
    'coupling_context',
    'coupling_worlds',
    'load_results',
    'refresh_coupling_worlds',
    'run',
    'run_group',
    'write_results',
]


# the run
# fit all groups, or a subset in GROUP_ORDER, and optionally save the record.
# for a subset, load earlier groups from `prior` or the previous output file.
# carry over groups that are not run.
# only preceding groups supply fit context.
# a later group that is not run retains its old fit, so rerun it if its inputs changed.
# `quick` uses coarser profiles and fewer starting points.
def run(groups: Sequence[str] | None = None, *, quick: bool = False, out: str | Path | None = RESULTS_PATH,
        log: Callable[[str], None] = print, prior: CalibrationRun | dict | None = None) -> CalibrationRun:
    targets = core.calibration_targets()
    ctx = fit_groups.Context()
    names = list(GROUP_ORDER) if not groups else [g for g in GROUP_ORDER if g in groups]
    subset = names != list(GROUP_ORDER)
    previous = prior
    if subset and previous is None:
        source_path = Path(out) if out is not None and Path(out).exists() else RESULTS_PATH
        previous = load_results(source_path) if source_path.exists() else None
    previous_context = {}
    if previous is not None:
        previous_context = previous["context"] if isinstance(previous, dict) else previous.context
    previous_groups: dict = {}
    if previous is not None:
        previous_groups = previous.get("groups", {}) if isinstance(previous, dict) else \
            {g: {"decisions": [jsonable(d) for d in gr.decisions]} for g, gr in previous.groups.items()}
    if subset and previous is not None:
        ctx.ranges.update({k: list(v) for k, v in previous_context.get("ranges", {}).items()})
        if not previous_groups:
            # a bare context (no group records) - every leaf of it is an earlier group's
            ctx.device.update(previous_context.get("device", {}))
            ctx.system.update(previous_context.get("system", {}))

    # before rerun group g — load the previous record's leaves of every group that precedes g and is not rerun.
    # this holds for any subset, also a non-contiguous one such as `heater laser` (laser then sees the coupling ... dac leaves).
    # a later group's leaf never enters an earlier group's fit, as in a full run.
    def preceding_context(g: str) -> None:
        if not subset or previous is None:
            return
        for h in GROUP_ORDER[:GROUP_ORDER.index(g)]:
            if h in names or h not in previous_groups:
                continue
            paths = {d.get("path") for d in previous_groups[h].get("decisions", [])}
            previous_count = len(ctx.device) + len(ctx.system)
            ctx.device.update({k: v for k, v in previous_context.get("device", {}).items() if k in paths})
            ctx.system.update({k: v for k, v in previous_context.get("system", {}).items() if k in paths})
            if len(ctx.device) + len(ctx.system) > previous_count:
                log(f"context from the previous run of group {h}: "
                    f"{len(ctx.device) + len(ctx.system) - previous_count} leaves")
    calibration_run = CalibrationRun(
        created_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        git_commit=_git_commit(), groups={}, context={})
    if subset and isinstance(previous, dict):
        calibration_run.previous_groups = {g: v for g, v in previous.get("groups", {}).items() if g not in names}
        if calibration_run.previous_groups:
            calibration_run.notes.append(f"groups {', '.join(calibration_run.previous_groups)} from the run of "
                                         f"{previous.get('created_utc')}")

    def merged_context() -> dict:
        out_ctx = {k: dict(previous_context.get(k, {})) for k in ("device", "system", "ranges")} if subset else \
            {"device": {}, "system": {}, "ranges": {}}
        out_ctx["device"].update(ctx.device)
        out_ctx["system"].update(ctx.system)
        out_ctx["ranges"].update(ctx.ranges)
        return out_ctx
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for g in names:
            log(f"group {g}")
            preceding_context(g)
            calibration_run.groups[g] = run_group(g, ctx, targets, quick=quick, log=log)
            calibration_run.context = merged_context()
            if out is not None:
                write_results(calibration_run, out)
    return calibration_run


# fit one group, compare its hypotheses, profile, decide its leaves and update `ctx`.
# `targets` — the calibration targets by id.
# `quick` — a coarser profile grid (7 instead of 9 points) and a smaller inner budget (25 instead of 30 evaluations per profile point).
# coupling_er also skips its 4 extra Latin-hypercube starts, and dac uses 4 dies instead of 8.
def run_group(name: str, ctx: fit_groups.Context, targets: Mapping[str, Any], *, quick: bool = False,
              log=print) -> GroupResult:
    started = time.time()
    n_grid = 7 if quick else 9
    inner = 25 if quick else 30
    group_fn = {"coupling_er": _group_coupling_er, "heater": _group_heater, "offset": _group_offset,
                "junction": _group_junction, "eo": _group_eo, "monitor": _group_monitor,
                "modulation_depth": _group_modulation_depth, "dac": _group_dac, "laser": _group_laser}[name]
    result = group_fn(ctx, targets, n_grid=n_grid, inner=inner, quick=quick, log=log)
    result.runtime_s = time.time() - started
    for d in result.decisions:
        if d.write_value and d.path and not d.path.startswith("variation.") and d.path != "uncertainty":
            (ctx.device if d.scope == "device" else ctx.system)[d.path] = d.value
    return result
