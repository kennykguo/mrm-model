# fit calibration targets, compare physical hypotheses, and decide preset updates.
# `solver_fit_groups` fits groups in GROUP_ORDER.
# each group inherits values fitted earlier.
# the heater comes before coupling because the notch data use heater voltage, which must first be converted to power and temperature.
# device fits precede system fits.
# `io_write_fit_record` saves the record.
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
# see docs/how-to/REFIT-A-DEVICE.md.
from __future__ import annotations

import datetime
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from mrm.validation.targets_io import Target
from mrm.calibration import core
from mrm.calibration import groups as fit_groups
from mrm.calibration.fitting.coupling import (
    BRANCH_LEAVES,
    COUPLING_WORLDS,
    COUPLING_WORLDS_INFO,
    _solver_fit_coupling_er,
    assembly_coupling_context,
    solver_coupling_worlds,
    io_refresh_coupling_worlds,
)
from mrm.calibration.fitting.decisions import (
    _io_fit_revision,
)
from mrm.calibration.fitting.devices import (
    _solver_fit_dac,
    _solver_fit_eo,
    _solver_fit_junction,
    _solver_fit_laser,
    _solver_fit_modulation_depth,
    _solver_fit_monitor,
    _solver_fit_offset,
)
from mrm.calibration.fitting.heater import (
    HEATER_WORLDS,
    _solver_fit_heater,
)
from mrm.calibration.fitting.records import (
    GROUP_ORDER,
    REJECT_LR,
    RESULTS_PATH,
    TIE_DCHI2,
    CalibrationRun,
    GroupResult,
    LeafDecision,
    assembly_context_from_decisions,
    io_load_fit_record,
    io_write_fit_record,
    packing_calibration_record,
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
    '_io_fit_revision',
    '_solver_fit_coupling_er',
    '_solver_fit_dac',
    '_solver_fit_eo',
    '_solver_fit_heater',
    '_solver_fit_junction',
    '_solver_fit_laser',
    '_solver_fit_modulation_depth',
    '_solver_fit_monitor',
    '_solver_fit_offset',
    'assembly_context_from_decisions',
    'assembly_coupling_context',
    'solver_coupling_worlds',
    'io_load_fit_record',
    'io_refresh_coupling_worlds',
    'solver_fit_groups',
    'solver_fit_group',
    'io_write_fit_record',
    'packing_calibration_record',
]


# the run
# fit all groups, or a subset in GROUP_ORDER, and optionally save the record.
# for a subset, load earlier groups from `prior` or the previous output file.
# carry over groups that are not run.
# only preceding groups supply fit context.
# a later group that is not run retains its old fit, so rerun it if its inputs changed.
# `quick` uses coarser profiles and fewer starting points.
def solver_fit_groups(
    groups: Sequence[str] | None = None,  # groups = selection (1) - named measurement groups to fit, all when empty - type Sequence[str] | None
    *,
    quick: bool = False,  # quick = reduced_budget (1) - use fewer optimizer starts and profile evaluations - type bool scalar
    out: str | Path | None = RESULTS_PATH,  # out = record (1) - JSON checkpoint destination or None for an in-memory fit - type str | Path | None
    log: Callable[[str], None] = print,  # log = progress (1) - consumer of group names and fit diagnostics - type callable
    prior: CalibrationRun | dict | None = None,  # prior = previous_fit (mixed units) - source for groups carried into a partial fit - type CalibrationRun | dict | None
) -> CalibrationRun:  # return = fit (mixed units) - new group estimates with carried measurements and resolved device values - type CalibrationRun
    targets = core.io_calibration_targets()
    ctx = fit_groups.Context()
    requested = set(groups or GROUP_ORDER)
    # Report a misspelled group before saving a record with fewer fitted measurements than the caller intended.
    unknown = requested.difference(GROUP_ORDER)
    # Only registered groups have protocols that can constrain the requested parameters.
    if unknown:
        # A typo must not turn a request for a fit into a successful empty result.
        raise ValueError(f"unknown calibration groups: {', '.join(sorted(unknown))}")
    subset = requested != set(GROUP_ORDER)
    previous = {}
    # Only a partial fit inherits group records and their earlier parameter estimates.
    if subset:
        # Without an explicit starting fit, use an existing checkpoint or the shipped fit.
        if prior is None:
            # An existing destination takes priority so a partial run can resume from its own record.
            source = Path(out) if out is not None and Path(out).exists() else RESULTS_PATH
            # A new checkout may have no starting record, in which case the preceding settings come from the device preset.
            if source.exists():
                previous = io_load_fit_record(source)
        # A live fit and its JSON representation must carry exactly the same measurements and decisions.
        elif isinstance(prior, CalibrationRun):
            previous = packing_calibration_record(prior)
        else:
            # A decoded record already has the group decisions and full measurements under their stable keys.
            previous = prior
    previous_context = previous.get("context", {})
    carried = dict(previous.get("groups", {}))
    ctx.ranges.update({key: list(value) for key, value in previous_context.get("ranges", {}).items()})
    # An explicitly supplied context without group records describes starting overrides.
    if not carried:
        ctx.device.update(previous_context.get("device", {}))
        ctx.system.update(previous_context.get("system", {}))
    calibration_run = CalibrationRun(
        created_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        git_commit=_io_fit_revision(), groups={}, context={}, previous_groups=carried)
    # Replica fits repeatedly evaluate the same preset. Show fit progress once per group.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # Fit order follows measurement dependencies, even when the caller selects nonadjacent groups.
        for name in GROUP_ORDER:
            # A carried group supplies its own saved decisions only after its turn in the original fit order.
            if name not in requested:
                earlier = assembly_context_from_decisions(previous, (name,))
                ctx.device.update(earlier["device"])
                ctx.system.update(earlier["system"])
                # Its old fit is preserved. No new measurements were requested for this group.
                continue
            # This group will replace its old record once its new measurements have been fitted.
            log(f"group {name}")
            group = solver_fit_group(name, ctx, targets, quick=quick, log=log)
            calibration_run.groups[name] = group
            carried.pop(name, None)
            # A checkpoint identifies exactly which groups still come from a previous measurement fit.
            calibration_run.notes = [
                f"groups {', '.join(carried)} carried from record {previous.get('created_utc')}"
            ] if carried else []
            record = packing_calibration_record(calibration_run)
            # Save every applied decision, including carried later groups, without leaking later values into this fit.
            values = assembly_context_from_decisions(record)
            calibration_run.context = {
                "device": {**ctx.device, **values["device"]}, "system": {**ctx.system, **values["system"]},
                "ranges": dict(ctx.ranges),
            }
            record["context"] = calibration_run.context
            # An in-memory fit still builds the complete context, while a file-backed fit also saves each completed group.
            if out is not None:
                io_write_fit_record(record, out)
    return calibration_run


# fit one group, compare its hypotheses, profile, decide its leaves and update `ctx`.
# `targets` — the calibration targets by id.
# `quick` — a coarser profile grid (7 instead of 9 points) and a smaller inner budget (25 instead of 30 evaluations per profile point).
# coupling_er also skips its 4 extra Latin-hypercube starts, and dac uses 4 dies instead of 8.
def solver_fit_group(
    name: str,  # name = group (1) - registered measurement group whose parameters are being estimated - type str scalar
    ctx: fit_groups.Context,  # ctx = earlier_fits (mixed units) - earlier device and bank estimates, updated with this group's decisions - type Context
    targets: Mapping[str, Target],  # targets = measurements (target units) - calibration targets keyed by the measurement identifiers - type Mapping[str, Target]
    *,
    quick: bool = False,  # quick = reduced_budget (1) - shorten the profile search and use fewer starts - type bool scalar
    log: Callable[[str], None] = print,  # log = progress (1) - consumer of fit progress and uncertainty diagnostics - type callable
) -> GroupResult:  # return = fit (mixed units) - parameter estimates, alternatives, profile ranges and runtime for this group - type GroupResult
    started = time.perf_counter()
    # The quick profile samples seven parameter values. The standard profile samples nine.
    n_grid = 7 if quick else 9
    # At each value, the other free parameters get a shorter optimization budget on a quick run.
    inner = 25 if quick else 30
    group_fn = {"coupling_er": _solver_fit_coupling_er, "heater": _solver_fit_heater, "offset": _solver_fit_offset,
                "junction": _solver_fit_junction, "eo": _solver_fit_eo, "monitor": _solver_fit_monitor,
                "modulation_depth": _solver_fit_modulation_depth, "dac": _solver_fit_dac, "laser": _solver_fit_laser}[name]
    result = group_fn(ctx, targets, n_grid=n_grid, inner=inner, quick=quick, log=log)
    # Elapsed wall time includes all fits and uncertainty profiles for this group.
    result.runtime_s = time.perf_counter() - started
    # Only physical values accepted for the preset enter later replica measurements.
    for d in result.decisions:
        # Variation distributions and uncertainty labels describe worlds and do not override a scalar physical value.
        if d.write_value and d.path and not d.path.startswith("variation.") and d.path != "uncertainty":
            # Device parameters apply to both chip generations. System parameters belong to the bank.
            (ctx.device if d.scope == "device" else ctx.system)[d.path] = d.value
    return result
