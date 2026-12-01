# Store which physical values the fit changes and the evidence for each change.
from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mrm.calibration import core
from mrm.calibration import groups as fit_groups
from mrm.calibration.core import FitResult, Profile, jsonable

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
    scope: str                          # device (both presets) | system (the G26 bank only)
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

    def decisions(self) -> list[LeafDecision]:
        return [d for g in self.groups.values() for d in g.decisions]


# write the fit record of `res` (JSON, schema `mrm.calibration.fit/1`), groups in `GROUP_ORDER`.
def write_results(res: CalibrationRun, path: str | Path = RESULTS_PATH) -> Path:
    path = Path(path)
    record = {"schema": "mrm.calibration.fit/1", "created_utc": res.created_utc, "git_commit": res.git_commit,
         "reject_lr": REJECT_LR, "context": res.context, "notes": res.notes, "before_after": res.before_after,
         "groups": {}}
    for g in GROUP_ORDER:
        if g in res.previous_groups and g not in res.groups:
            record["groups"][g] = res.previous_groups[g]
    for g, group_result in res.groups.items():
        record["groups"][g] = {
            "targets": group_result.targets, "nominal": group_result.nominal, "runtime_s": group_result.runtime_s,
            "comparison": jsonable(group_result.comparison),
            "fits": {h: {k: v for k, v in jsonable(f).items() if k != "profiles"} for h,
                f in group_result.fits.items()},
            "profiles": {h: {n: jsonable(p) for n, p in ps.items()} for h, ps in group_result.profiles.items()},
            "decisions": [jsonable(x) for x in group_result.decisions],
            "extra": jsonable(group_result.extra)}
    record["groups"] = {g: record["groups"][g] for g in GROUP_ORDER if g in record["groups"]}
    path.write_text(json.dumps(record, indent=1, allow_nan=False, default=str))
    return path


# the fit record as a dict.
def load_results(path: str | Path = RESULTS_PATH) -> dict:
    return json.loads(Path(path).read_text())


# the device and system leaves that a full serial run leaves in its context, rebuilt from a record's leaf decisions.
# `run_group` writes every decision with `write_value`.
# coupling_er also hands the fitted dispersion to the later groups.
# a record's `context` must equal this, because `bench_config` and every `--groups` rerun read it.
# (If a record's context disagrees with its decisions, the before/after table and every rerun use stale leaves.)
def context_from_decisions(record: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {"device": {}, "system": {}}
    groups = record.get("groups") or {}
    for g in GROUP_ORDER:
        for d in (groups.get(g) or {}).get("decisions") or []:
            p = d.get("path")
            if d.get("write_value", True) and p and not str(p).startswith("variation.") and p != "uncertainty":
                out["device" if d.get("scope") == "device" else "system"][p] = d["value"]
            if g == "coupling_er" and p == fit_groups.LEAF_COUPLER_DISPERSION:
                out["device"][p] = d["value"]
    return out
