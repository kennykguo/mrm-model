"""One planned device setup, its saved measurements, and the result of the full experiment."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from mrm.scenarios.definition import Scenario
from mrm.sim.scoring.records import RecordSpec


# one runner call of an experiment (also what `estimate` costs).
@dataclass
class Case:
    label: str
    controller: dict | None = None            # {name, params, overrides, alts, start, label}
    overrides: tuple = ()
    alts: dict = field(default_factory=dict)
    batch: int = 1
    seeds: dict | None = None
    uncertainty: str = "nominal"
    variation: str = "off"
    scenario: Scenario | None = None                      # None - the config's scenario section - or a Scenario
    duration_s: float = 0.0
    record: list[RecordSpec] | None = None                # RecordSpec list or None (resolved at execution when 'default')
    record_default: bool = False
    start: str = "cold"
    self_reference: dict | None = None
    group: str = ""
    meta: dict = field(default_factory=dict)


# Outcome of one case - the streaming ring metrics (plus derived metrics), traces, final Truth fields, the runner's manifest inputs, warnings and wall time.
@dataclass
class CaseResult:
    label: str
    metrics: dict
    trace: dict | None
    truth_final: dict
    manifest_inputs: dict
    wall_s: float
    warnings: list
    replay: dict | None = None
    reference: dict | None = None
    group: str = ""
    meta: dict = field(default_factory=dict)


# What `run` returns.
# summary holds the kind-specific reduction also saved in metrics.json.
# report holds the text report.
# passed is the acceptance or robust criteria outcome, or None when no criteria apply.
# status is ok, failed for unmet criteria, or refused for unvalidated compression.
# run_dir is the saved directory, or None when no run is written.
@dataclass
class ExperimentResult:
    kind: str
    name: str
    experiment_hash: str
    cases: dict
    summary: dict
    report: str
    passed: bool | None
    status: str
    run_dir: Path | None
    wall_s: float
    manifest: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)

    # Read the main score table or, for a sweep, the tables indexed by case label.
    def _packing_case_metrics(
        self: ExperimentResult,  # self = result (metric units) - completed experiment and its ordered case records - type ExperimentResult
    ) -> dict:  # return = scores (metric units) - per-ring readings of the main or sole case, otherwise the tables by label - type dict
        # A compressed run includes comparisons, but the main case answers the original question.
        if "main" in self.cases:
            # Publish the scores on the selected operating condition.
            return self.cases["main"].metrics
        # A single named case also has an unambiguous score table.
        if len(self.cases) == 1:
            # A one-point sweep can use the same Python access pattern as a nominal run.
            return next(iter(self.cases.values())).metrics
        # Retain the labels when more than one setup contributed measurements.
        return {label: case.metrics for label, case in self.cases.items()}

    metrics = property(_packing_case_metrics)
