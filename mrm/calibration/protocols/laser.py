"""Use a population of simulated laser lines to fit error in line frequency."""
from __future__ import annotations

from functools import partial
from mrm.validation.targets_io import Target

from collections.abc import Mapping
from typing import Any
from mrm.calibration.fit_problem import Param, Problem
from mrm.validation import replicas
from mrm.calibration.protocols.inputs import (
    BANK,
    Context,
    LEAF_LINE_OFFSET,
)


# CAL-12b - the static line-error population (the preset's variation entry)
# Measure the line-frequency population after scaling the common and per-line spread.
def _validation_line_frequency(
    th: Mapping[str, float],  # th = estimates (parameter units) - physical fit coordinates in the units named by the problem - type Mapping[str, float]
    *,
    ctx: Context,  # ctx = context (mixed units) - device and bank inputs inferred from earlier fit groups - type Context
    cal12b: Target,  # cal12b = measurement (target units) - laser line-frequency quartiles and the protocol to repeat it - type Target
    spreads: Mapping[str, float],  # spreads = baseline_spreads (field units) - resolved device sigmas keyed by their variation settings - type Mapping[str, float]
) -> (
    dict[str, Any]  # return = quartiles (GHz) - simulated line-frequency distribution in the sign convention of CAL-12b - type dict[str, Any]
):
    ov = {LEAF_LINE_OFFSET: th["line_offset_ghz"]}
    # Scale both parts of the resolved population spread, preserving their common-to-independent ratio.
    ov.update({k: v * th["line_sigma_scale"] for k, v in spreads.items()})
    r = replicas.physics_laser_line_statistics(ctx.assembly_device(BANK, ov), cal12b)
    return {"CAL-12b": r.value}

# problems of the laser group — CAL-12b (median and quartiles of the Guide line-error population).
# Free — `laser.line_offset_ghz` (the centre. prior — the leaf range [-20, 20] GHz) and a scale on the die and line sigmas of variation.laser.line_offset_ghz (4 and 6 GHz. prior [0.25, 2], log. the die —line split is held).
# the replica samples 256 worlds (seed 0) and clips at the +-20 GHz requirement.
def assembly_laser_problems(
    ctx: Context,  # ctx = context (mixed units) - device and bank inputs inferred from earlier fit groups - type Context
    targets: Mapping[str, Target],  # targets = measurements (target units) - calibration-only measurement definitions keyed by stable ID - type Mapping[str, Target]
) -> (
    list[Problem]  # return = problems (mixed units) - measurement hypotheses for fitting the laser frequency distribution - type list[Problem]
):
    cal12b = targets["CAL-12b"]
    params = [Param("line_offset_ghz", LEAF_LINE_OFFSET, -20.0, 20.0, 0.0, unit="ghz",
                    prior_source="leaf range [-20, 20]"),
              Param("line_sigma_scale", "variation.laser.line_offset_ghz.sigma_scale", 0.25, 2.0, 1.0, log=True,
                    declared_prior=False,
                    prior_source="fit bounds [0.25, 2] x the preset's 4 / 6 GHz die / line sigma (the variation "
                                 "entry declares no range)")]

    entry = ctx.assembly_device(BANK).variation[LEAF_LINE_OFFSET].fields
    spreads = {f"variation.{LEAF_LINE_OFFSET}.{field}": float(entry[field]) for field in ("die_sigma", "line_sigma")}
    predict = partial(_validation_line_frequency, ctx=ctx, cal12b=cal12b, spreads=spreads)
    return [Problem(group="laser", hypothesis="gaussian_die_plus_line", params=params, targets=[cal12b],
                    predict=predict, fixed={"preset": BANK, "worlds": 256, "clip_ghz": 20.0})]
