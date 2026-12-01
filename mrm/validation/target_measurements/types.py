# Describe a measured target, excluded source and the result of a comparison.
from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from typing import Any

# the free-text field that says what an entry is for - what it identifies, tests or bounds
PURPOSE_FIELD = {"calibration": "identifies", "validation": "tests", "bounds": "bounds"}


# records
# one calibration, validation or bound entry.
# field meanings — README.md in mrm/validation/targets.
# `value`/`sigma` are in `unit` as printed by the source.
# `raw` keeps the full YAML mapping, including the free-text fields (verification, identifies/tests/bounds, notes).
@dataclasses.dataclass(frozen=True)
class Target:

    id: str
    role: str
    quantity: str
    description: str
    kind: str
    value: Any
    unit: str
    sigma: Any
    conditions: Mapping[str, Any]
    generation: str
    source: tuple[str, ...]
    locator: str
    provenance: str
    replica: str
    replica_args: Mapping[str, Any]
    tolerance: Mapping[str, Any]
    status: str
    data_points: tuple[str, ...]
    uses: tuple[str, ...]
    rechecked: bool | None
    raw: Mapping[str, Any]

    # what the entry identifies (calibration), tests (validation) or bounds (bounds).
    @property
    def helper_purpose(
        self: Target,  # self = entry (1) - one calibration, validation or bound entry with its raw YAML mapping - type Target
    ) -> str:  # return = purpose (1) - free text of the role's identifies, tests or bounds field, or empty - type str
        # the role selects which free-text field states the purpose, and an entry without it reads as empty text.
        return str(self.raw.get(PURPOSE_FIELD[self.role], ""))

    # true if a comparison counts as a pass or a failure (status active and a real tolerance).
    @property
    def validation_scored(
        self: Target,  # self = entry (1) - one calibration, validation or bound entry with its status and tolerance - type Target
    ) -> bool:  # return = scored (1) - whether a comparison counts as a pass or a failure - type bool
        return self.status == "active" and self.tolerance.get("kind") not in ("none", "pending")

    # for calibration entries — whether the value is fitted (CAL-6 is not).
    @property
    def validation_fit(
        self: Target,  # self = entry (1) - one target entry whose raw mapping may set fit - type Target
    ) -> bool:  # return = fitted (1) - whether calibration may fit the value - type bool
        # calibration entries are fitted unless the YAML sets fit false, as for CAL-6, and other roles are never fitted.
        return bool(self.raw.get("fit", self.role == "calibration"))


# one entry of excluded.yaml — a published number that is not fitted and not scored, with its reason.
@dataclasses.dataclass(frozen=True)
class ExcludedItem:

    id: str
    quantity: str
    value: Any
    unit: str
    generation: str
    source: tuple[str, ...]
    locator: str
    provenance: str
    category: str
    origin: str
    reason: str
    data_points: tuple[str, ...]
    raw: Mapping[str, Any]


# comparison result with a target's acceptance rule.
# `level` is pass, soft_fail, fail, or not_scored.
# soft_fail lies between an inequality's preferred and hard limits.
# `scored` is false for non-active entries, even when their pass result can be calculated.
# `max_abs_residual` reports the miss in the target's unit.
# for an interval, band, or inequality, it is zero inside the allowed region.
# `z` is the largest sigma-normalized residual when uncertainty aligns with the prediction.
@dataclasses.dataclass(frozen=True)
class Evaluation:

    target_id: str
    scored: bool
    passed: bool | None
    level: str
    max_abs_residual: float | None
    z: float | None
    detail: str


# true for a finite int or float (a bool is not a number here).
def _validation_is_number(
    x: Any,  # x = value (target unit) - candidate YAML leaf or tolerance entry - type Any
) -> bool:  # return = numeric (1) - whether x is a finite int or float other than bool - type bool
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))
