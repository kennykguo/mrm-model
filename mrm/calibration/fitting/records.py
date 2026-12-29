# Store which physical values the fit changes and the evidence for each change.
from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mrm.calibration import core
from mrm.calibration import groups as fit_groups
from mrm.calibration.files import io_publish_fit_file
from mrm.calibration.core import FitResult, Profile, packing_fit_value

# the fit record of the last run (JSON, schema mrm.calibration.fit/1)
RESULTS_PATH = Path(__file__).resolve().parents[1] / "latest_fit.json"
# the order of the fit groups (module comments, "Group order")
GROUP_ORDER = ("heater", "coupling_er", "offset", "junction", "eo", "monitor", "modulation_depth", "dac", "laser")
# rule 1 - a hypothesis is rejected when its Birge-scaled likelihood ratio against the best hypothesis is below this
REJECT_LR = 0.05
# two hypotheses whose chi2 differ by less than this are a tie (a reparametrization such as the droop transfer fits the data identically) - the first listed one is taken, so the record does not depend on rounding noise
TIE_DCHI2 = 0.01


# Records
# value, provenance, and reason for updating one preset leaf.
# field names are saved record keys.
# `write_value=False` keeps the current value while allowing notes and alternatives to be written.
@dataclasses.dataclass
class LeafDecision:

    path: str
    value: Any
    provenance: str
    previous_value: Any
    previous_provenance: str
    scope: str                          # device (both presets) | system (the LIGHTMATTER_2026 bank only)
    targets: list[str]
    residual: dict[str, Any]            # target id -> max |prediction - value| (target unit) at the nominal fit
    identifiable: dict[str, Any]        # profile interval, prior, width fraction, uniqueness, rule outcome
    hypothesis: str
    note: str
    alternatives: dict[str, dict] = dataclasses.field(default_factory=dict)
    range: list[float] | None = None    # restated plausible range when the fit needs a wider one (stated in note)
    write_value: bool = True            # False - only alternatives / note are written, the value stays


# the result of one fit group — its fits (by hypothesis), the comparison, the profiles ({hypothesis — {param name — Profile}}), the leaf decisions, group-specific extras, and the wall time (s).
@dataclasses.dataclass
class GroupResult:

    group: str
    targets: list[str]
    nominal: str
    fits: dict[str, FitResult]
    comparison: core.HypothesisResult
    profiles: dict[str, dict[str, Profile]]
    decisions: list[LeafDecision]
    extra: dict[str, Any]
    runtime_s: float


# one calibration run — the group results, the context (leaves for later groups) and the notes.
@dataclasses.dataclass
class CalibrationRun:

    created_utc: str
    git_commit: str | None
    groups: dict[str, GroupResult]
    context: dict[str, dict]
    before_after: dict[str, Any] = dataclasses.field(default_factory=dict)
    notes: list[str] = dataclasses.field(default_factory=list)
    previous_groups: dict[str, dict] = dataclasses.field(default_factory=dict)   # records of groups not rerun



# Preserve a group's fitted hypotheses, parameter intervals and decisions in the public record format.
def packing_group_record(
    group: GroupResult,  # group = fit (mixed units) - completed estimates and decisions for one group of measurements - type GroupResult
) -> dict:  # return = record (mixed units) - serializable group with a separate confidence-profile table - type dict
    # FitResult also carries an in-memory profile cache. Save each profile once under the hypothesis that produced it.
    fits = {
        name: {key: value for key, value in packing_fit_value(fit).items() if key != "profiles"}
        for name, fit in group.fits.items()
    }
    return {
        "targets": group.targets, "nominal": group.nominal, "runtime_s": group.runtime_s,
        "comparison": packing_fit_value(group.comparison), "fits": fits,
        "profiles": packing_fit_value(group.profiles), "decisions": packing_fit_value(group.decisions),
        "extra": packing_fit_value(group.extra),
    }


# Assemble the same complete record whether a later fit receives this object in memory or reads it from disk.
def packing_calibration_record(
    run: CalibrationRun,  # run = fit (mixed units) - new measurements, carried groups and device inputs used by the fit - type CalibrationRun
) -> dict:  # return = record (mixed units) - saved calibration schema with groups in their dependency order - type dict
    groups = dict(run.previous_groups)
    groups.update({name: packing_group_record(group) for name, group in run.groups.items()})
    return {
        "schema": "mrm.calibration.fit/1", "created_utc": run.created_utc, "git_commit": run.git_commit,
        "reject_lr": REJECT_LR, "context": run.context, "notes": run.notes, "before_after": run.before_after,
        "groups": {name: groups[name] for name in GROUP_ORDER if name in groups},
    }


# Publish the whole record after checking that all numerical values have a valid JSON representation.
def io_write_fit_record(
    record: Mapping[str, Any],  # record = fit (mixed units) - complete calibration result, including carried groups and comparisons - type mapping
    path: str | Path = RESULTS_PATH,  # path = destination (1) - JSON file for the completed fit or latest checkpoint - type str | Path
) -> Path:  # return = file (1) - fit record that can be inspected or reused by a later run - type Path
    text = json.dumps(record, indent=1, allow_nan=False, default=str)
    return io_publish_fit_file(path, text)


# Read a saved calibration so its parameters and their evidence travel together.
def io_load_fit_record(
    path: str | Path = RESULTS_PATH,  # path = source (1) - calibration JSON to inspect or carry into a later fit - type str | Path
) -> dict:  # return = record (mixed units) - saved group fits, decisions, comparison table and context - type dict
    return json.loads(Path(path).read_text())


# Rebuild the physical values that named fit groups hand to later replica measurements.
def assembly_context_from_decisions(
    record: Mapping[str, Any],  # record = fit (mixed units) - group decisions and any conditional alternatives - type mapping
    names: tuple[str, ...] = GROUP_ORDER,  # names = groups (1) - groups whose decisions have already been applied, in fit order - type tuple[str, ...]
) -> dict[str, dict[str, Any]]:  # return = context (mixed units) - fitted values shared by both devices or used only by the LIGHTMATTER_2026 bank - type dict[str, dict[str, Any]]
    context: dict[str, dict[str, Any]] = {"device": {}, "system": {}}
    groups = record.get("groups") or {}
    # A later group's own decisions must never enter the predictions against which that group is fitted.
    for name in names:
        # Every written physical value feeds the corresponding part of the next simulated measurement.
        for decision in (groups.get(name) or {}).get("decisions", []):
            path = decision.get("path")
            # World distributions and hypothesis labels are preset metadata rather than scalar overrides.
            if not path or path.startswith("variation.") or path == "uncertainty":
                continue
            # The nominal coupling world uses its fitted dispersion even when the general decision only writes alternatives.
            use_dispersion = name == "coupling_er" and path == fit_groups.LEAF_COUPLER_DISPERSION
            # Transfer a nominal fitted value only when its decision controls the next measurement.
            if decision.get("write_value", True) or use_dispersion:
                context[decision["scope"]][path] = decision["value"]
    return context
