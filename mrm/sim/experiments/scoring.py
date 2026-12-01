"""Evaluate an experiment's acceptance conditions against its recorded world and ring scores."""
from __future__ import annotations

import dataclasses
import operator
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .settings import ExperimentError, helper_current_case_label
from .population import packing_world_scores

# acceptance criteria
_CRITERION_OPS = ("<=", "<", ">=", ">", "==", "!=", "band", "band_either_sign")


_RING_REDUCTIONS = ("max", "min", "sum", "mean", "all", "any", "none")     # how a criterion reduces over the rings


_RING_OPERATIONS = {"max": np.max, "min": np.min, "sum": np.sum, "mean": np.mean, "all": np.all, "any": np.any}
_COMPARISONS = {"<=": operator.le, "<": operator.lt, ">=": operator.ge, ">": operator.gt,
                "==": operator.eq, "!=": operator.ne}


# define a test that must hold in every world of every selected case.
# apply `reduce` over the selected `rings`, then compare the value with `op`.
# `cases` selects all cases or case-label prefixes.
# Band tests use <metric>_min and <metric>_max with the inclusive limits [lo, hi].
# `band_either_sign` also accepts [-hi, -lo] for BND-3a, whose sign convention is unpublished.
@dataclass(frozen=True)
class Criterion:
    id: str
    metric: str
    op: str
    value: Any
    reduce: str = "max"
    rings: tuple | None = None
    cases: Any = "all"
    source: str = ""
    note: str = ""

    # Reject acceptance rules that cannot select a physical quantity and make a well-defined comparison.
    def __post_init__(
        self: Criterion,  # self = rule (metric units) - acceptance condition, selected cases and ring indices - type Criterion
    ) -> (
        None  # return = None - check the threshold, ring selection and reduction before the experiment starts - type None
    ):
        # Each rule must describe a comparison the scorer can evaluate.
        if self.op not in _CRITERION_OPS:
            # Include the rule identifier so an author can locate it in the experiment.
            raise ExperimentError(f"criterion {self.id}: op {self.op!r} not in {_CRITERION_OPS}")
        # A reduction specifies how ring measurements become the comparison input.
        if self.reduce not in _RING_REDUCTIONS:
            # An unsupported reducer could silently change which ring determines the result.
            raise ExperimentError(f"criterion {self.id}: reduce {self.reduce!r} not in {_RING_REDUCTIONS}")
        # Omission means every ring participates. An explicit selection names physical ring indices.
        if self.rings is not None:
            # Empty selections provide no observations. Duplicates would count a single ring twice.
            if (not isinstance(self.rings, (tuple, list)) or not self.rings
                    or any(isinstance(r, (bool, np.bool_)) or not isinstance(r, (int, np.integer)) or r < 0
                           for r in self.rings) or len(set(self.rings)) != len(self.rings)):
                # Negative or fractional indices cannot identify a physical ring in the experiment.
                raise ExperimentError(f"criterion {self.id}: rings must be distinct nonnegative integer indices")
        # Band conditions compare measured extrema with an allowed interval.
        if self.op.startswith("band"):
            # Two endpoints are required to test both sides of the interval.
            if not isinstance(self.value, (list, tuple)) or len(self.value) != 2:
                # Identify the malformed rule before running any cases.
                raise ExperimentError(f"criterion {self.id}: {self.op} needs value [lo, hi]")
            # A valid interval has a lower limit at or below its upper limit.
            if not float(self.value[0]) <= float(self.value[1]):
                # Reversed or undefined endpoints provide no acceptable measurement range.
                raise ExperimentError(f"criterion {self.id}: band limits must be ordered [lo, hi]")


# Criterion objects from the experiment.acceptance entries (checked - ids default to C1, C2, ...).
def assembly_criteria(
    spec: Sequence[Mapping[str, Any]] | None,  # spec = conditions (metric units) - acceptance entries from the experiment YAML - type Sequence[Mapping[str, Any]] | None
) -> (
    list[Criterion]  # return = conditions (metric units) - named rules checked for every selected case and world - type list[Criterion]
):
    out = []
    # Keep the experiment order so reports can be read beside their input rules.
    for i, c in enumerate(spec or []):
        # Each condition must name its measurement, operator and threshold.
        if not isinstance(c, Mapping):
            # Identify the malformed entry by its position in the experiment.
            raise ExperimentError(f"experiment.acceptance[{i}] must be a mapping")
        # Compare the supplied field names with the full acceptance schema.
        bad = set(c) - {"id", "metric", "op", "value", "reduce", "rings", "cases", "source", "note"}
        # A misspelled field could leave an intended selection or threshold inactive.
        if bad:
            # Expose unrecognized fields while the author can still correct the request.
            raise ExperimentError(f"experiment.acceptance[{i}]: unknown keys {sorted(bad)}")
        # These three fields define the physical question each acceptance rule asks.
        for need in ("metric", "op", "value"):
            # The scorer cannot supply an implicit quantity, comparison or threshold.
            if need not in c:
                # Report the actual field missing from this rule.
                raise ExperimentError(f"experiment.acceptance[{i}]: missing {need!r}")
        rings = c.get("rings")
        # A sequence distinguishes a selection of rings from a single channel label.
        if rings is not None and not isinstance(rings, (tuple, list)):
            # Reject the scalar before it can be misread as a positional slice.
            raise ExperimentError(f"experiment.acceptance[{i}]: rings must be a list of ring indices")
        # The default applies the rule to every planned case.
        cases = c.get("cases", "all")
        # A single case selector can use the historical spelling of an experiment kind.
        if isinstance(cases, str) and cases != "all":
            cases = helper_current_case_label(cases)
        # Lists can combine historical and current case names.
        elif isinstance(cases, (list, tuple)):
            cases = [helper_current_case_label(x) for x in cases]
        # Number unnamed rules from one and preserve explicitly supplied ring and case selectors.
        out.append(Criterion(id=str(c.get("id", f"C{i + 1}")), metric=str(c["metric"]), op=str(c["op"]),
                             value=c["value"], reduce=str(c.get("reduce", "max")),
                             rings=None if rings is None else tuple(rings),
                             cases=cases, source=str(c.get("source", "")),
                             note=str(c.get("note", ""))))
    ids = [c.id for c in out]
    # Each reported outcome must resolve to exactly one input rule.
    if len(set(ids)) != len(ids):
        # Duplicate identifiers would make a failure ambiguous in the results table.
        raise ExperimentError(f"experiment.acceptance: duplicate ids {ids}")
    return out


# a metric by name - a key of the metrics dict, a dotted path into it, or a world_summary name.
def helper_metric_value(
    m: Mapping,  # m = metrics (native units) - one case with per-world, per-ring or survey measurements by name - type Mapping
    name: str,  # name = key (1) - metric name or a dotted path into a grouped measurement - type str scalar
) -> (
    Any  # return = readings (metric units) - stored measurement or a derived per-device score - type Any
):
    # A literal name takes precedence over interpretations of dots within that name.
    if name in m:
        # The directly stored measurement already has its original units and axes.
        return m[name]
    cur: Any = m
    # Nested records use dot-separated paths, for example world.excursion_count.
    for p in name.split("."):
        # Descend only while the current group contains the requested component.
        if isinstance(cur, Mapping) and p in cur:
            cur = cur[p]
        else:
            # A missing component leaves the lookup open to a derived bank score.
            cur = None
            # Descendants of a missing group cannot contain the field.
            break
    # A nested measurement is already sufficient evidence for this rule.
    if cur is not None:
        # Keep its ring and world axes until the criterion applies its reduction.
        return cur
    # Some scores, such as the worst BER in a bank, are derived from the ring readings.
    try:
        ws = packing_world_scores(m)
    except KeyError:                       # not an engine metrics dict (e.g. a locked steady-state survey)
        ws = {}
    # A derived bank score can supply one observed value per simulated world.
    if name in ws:
        # Use the bank reduction specified by the metric definition.
        return ws[name]
    # Neither the stored measurements nor the bank summaries supply this quantity.
    raise ExperimentError(f"unknown metric {name!r}")


# reduce a (B, N) metric over rings to one value per world.
# B is the number of worlds and N is the number of rings.
# apply c.rings before c.reduce.
# the `none` reduction keeps the ring axis.
# Scalars become length-one arrays and (B,) arrays pass through unchanged.
def helper_reduce_rings(
    a: Any,  # a = readings (metric units) - scalar, per-world values, or world-by-ring measurements - type Any
    c: Criterion,  # c = rule (metric units) - ring selection and comparison from an experiment acceptance entry - type Criterion
) -> (
    np.ndarray  # return = readings (metric units) - comparison data of shape (worlds,) or (worlds, selected rings) when unreduced - type np.ndarray
):
    x = np.asarray(a)
    # Apply the user's ring selection before combining measurements.
    if c.rings is not None:
        # A per-world quantity has no ring axis. A selected ring must exist on a per-ring quantity.
        if x.ndim < 2 or max(c.rings) >= x.shape[1]:
            # Identify the case's actual shape so the author can fix the selection.
            raise ExperimentError(f"criterion {c.id}: rings {c.rings} do not select ring measurements of shape {x.shape}")
        x = x[:, list(c.rings)]
    # An empty array would otherwise pass a universal comparison by default.
    if x.size == 0:
        # Require at least one observed value for a case to establish acceptance.
        raise ExperimentError(f"criterion {c.id}: no recorded values for {c.metric!r}")
    # A scalar or vector already supplies at most one reading per world.
    if x.ndim < 2:
        # Keep a world axis even for a single scalar observation.
        return np.atleast_1d(x)
    # Some requirements apply individually to every selected ring.
    if c.reduce == "none":
        # Retain the ring axis so the report can show the individual values that failed.
        return x
    if c.reduce in ("any", "all"):
        # NumPy considers NaN truthy. Keep an incomplete ring measurement undefined for acceptance.
        missing = np.isnan(x).any(axis=1)
        result = _RING_OPERATIONS[c.reduce](x, axis=1)
        # Keep Boolean results where available. A missing flag makes that world's logical reduction unknown.
        return np.where(missing, np.nan, result) if missing.any() else result
    return _RING_OPERATIONS[c.reduce](x, axis=1)


# v op ref, element by element (NaN never holds, for every op).
def validation_compare_values(
    v: np.ndarray,  # v = readings (metric units) - numerical values with shape given by the selected worlds and rings - type np.ndarray
    op: str,  # op = operator (1) - comparison requested in the acceptance condition - type str scalar
    ref: int | float | bool,  # ref = threshold (metric units) - reference value for the comparison - type int | float | bool
) -> (
    np.ndarray  # return = passed (1) - Boolean result with the same shape as the observed values - type np.ndarray
):
    values = np.asarray(v)
    if values.dtype.kind in "biu" and isinstance(ref, (int, np.integer, bool)):
        # Compare exact Python counts. Mixed signed and unsigned native integers can otherwise promote to floats.
        return np.asarray(_COMPARISONS[op](values.astype(object), int(ref)), dtype=bool)
    with np.errstate(invalid="ignore"):
        # IEEE unequal would accept a missing reading. All six acceptance operators require defined operands.
        return _COMPARISONS[op](values, ref) & ~np.isnan(values) & ~np.isnan(ref)


# test a criterion's case selector against one label.
# accept 'all', an exact label, or a prefix ending in '/' or '*', such as 'locked_steady_state/corner/*'.
def validation_case_selected(
    c: Criterion,  # c = rule (metric units) - ring selection and comparison from an experiment acceptance entry - type Criterion
    label: str,  # label = case (1) - planned case name as it appears in the experiment result - type str scalar
) -> (
    bool  # return = selected (1) - whether this case is covered by the acceptance condition - type bool scalar
):
    # An omitted selector applies the acceptance rule to every planned case.
    if c.cases is None or c.cases == "all":
        # Every case supplies evidence for this rule.
        return True
    # A single case name and a sequence of names use the same matching rules.
    selectors = (c.cases,) if isinstance(c.cases, str) else c.cases
    # A slash selects a case family. A trailing star selects all names beginning with the given text.
    for selector in selectors:
        selector = str(selector)
        # Ordinary case names must match exactly so that nearby numbered cases stay separate.
        matches = label.startswith(selector.removesuffix("*")) if selector.endswith(("*", "/")) else label == selector
        # Matching any selection is sufficient to include this case once.
        if matches:
            # Remaining selectors cannot change this case's inclusion.
            return True
    return False


# test each criterion in every world of each selected case.
# `cases` maps labels to metrics, including derived metrics.
# a criterion passes only when all selected values pass and at least one case was selected.
# NaN always fails.
# Missing metrics fail the affected case.
# return one dict per criterion with its definition, pass flag, worst value and per-case values or errors.
# `worst` is the adverse extreme for inequalities and a min/max pair for other comparisons.
def validation_experiment_criteria(
    criteria: Sequence[Criterion],  # criteria = rules (metric units) - acceptance conditions supplied by the experiment - type Sequence[Criterion]
    cases: Mapping[str, Mapping],  # cases = results (metric units) - each named case with its recorded measurements - type Mapping[str, Mapping]
) -> (
    list[dict]  # return = outcomes (metric units) - pass decision, observed readings and adverse value for each rule - type list[dict]
):
    out = []
    # Each rule produces one outcome across all of its selected cases.
    for c in criteria:
        per = {}
        allv = []
        ok_all = True
        # A case may be a nominal device, a deliberate corner or a population of sampled devices.
        for label, m in cases.items():
            # Only the cases named in this rule can contribute measurements to it.
            if not validation_case_selected(c, label):
                # Leave other cases out of both the acceptance decision and the worst value.
                continue
            # A missing or inapplicable metric is a failed observation in this case.
            try:
                # This survey spans the whole bank at each bias voltage, so selecting rings would select the wrong axis.
                if c.rings is not None and c.metric == "bnd4_reloma_variation_db":
                    # A wavelength-channel selection cannot identify a point on a bias-voltage grid.
                    raise ExperimentError(f"criterion {c.id}: BND-4 has world and bias axes. It has no ring axis.")
                # An interval condition needs both measured extrema.
                if c.op.startswith("band"):
                    # Reduce the lowest and highest observations over the selected rings independently.
                    lo_v = helper_reduce_rings(helper_metric_value(m, c.metric + "_min"), dataclasses.replace(c, reduce="min"))
                    hi_v = helper_reduce_rings(helper_metric_value(m, c.metric + "_max"), dataclasses.replace(c, reduce="max"))
                    lo, hi = float(c.value[0]), float(c.value[1])
                    # Undefined extrema fail their numerical comparisons without stopping the other cases.
                    with np.errstate(invalid="ignore"):
                        # Both extrema must lie in order and inside the allowed band.
                        ok = (lo_v <= hi_v) & (lo_v >= lo) & (hi_v <= hi)
                        # One published bound leaves the sign convention unspecified.
                        if c.op == "band_either_sign":
                            # Accept either the complete original interval or its sign reversal, preserving both endpoints.
                            ok = ok | ((lo_v <= hi_v) & (lo_v >= -hi) & (hi_v <= -lo))
                    vals = np.stack([lo_v, hi_v], axis=-1)
                else:
                    # A scalar comparison uses the ring reduction selected in the rule.
                    vals = helper_reduce_rings(helper_metric_value(m, c.metric), c)
                    # A YAML text threshold needs numerical conversion. Keep native integer references exact.
                    ref = float(c.value) if isinstance(c.value, str) else c.value
                    ok = validation_compare_values(vals, c.op, ref)
            except ExperimentError as e:
                # Keep the missing evidence and its reason beside the affected case.
                per[label] = {"error": str(e), "pass": False}
                ok_all = False
                # Other cases and criteria can still be evaluated from their recorded data.
                continue
            p = bool(np.all(ok))
            per[label] = {"values": np.asarray(vals).tolist(), "pass": p}
            ok_all = ok_all and p
            allv.append(np.asarray(vals).reshape(-1))
        worst = helper_worst_criterion_value(allv, c.op)
        # A rule needs a selected case and a passing reading in every selected case.
        out.append({"id": c.id, "metric": c.metric, "op": c.op, "value": c.value, "reduce": c.reduce,
                    "rings": None if c.rings is None else list(c.rings), "pass": ok_all and bool(per),
                    "worst": worst, "per_case": per, "source": c.source, "note": c.note})
    return out



# Display the adverse reading in the same units and integer precision as the saved measurement.
def helper_worst_criterion_value(
    allv: Sequence[np.ndarray],  # allv = cases (metric units) - one flattened array per case with length equal to its observed values - type Sequence[np.ndarray]
    op: str,  # op = operator (1) - comparison requested in the acceptance condition - type str scalar
) -> (
    int | float | list | None  # return = adverse (metric units) - least favorable observation or range, undefined for missing data - type int | float | list | None
):
    # A rule that selected no usable measurement has no adverse value to display.
    if not allv:
        # Keep missing evidence distinct from a precisely zero deviation.
        return None
    # An undefined observation cannot establish a complete worst-case bound.
    if any(np.any(np.isnan(values)) for values in allv):
        # Display it as missing alongside the case that contains it.
        return float("nan")
    # Extract each case extreme before comparing Python scalars so mixed signed and unsigned counts stay exact.
    if op in ("<", "<="):
        return max(values.max().item() for values in allv)
    # The smallest reading is adverse for a lower-limit comparison.
    if op in (">", ">="):
        # Compare per-case minima without promoting differing integer types into floating point.
        return min(values.min().item() for values in allv)
    return [min(values.min().item() for values in allv), max(values.max().item() for values in allv)]
