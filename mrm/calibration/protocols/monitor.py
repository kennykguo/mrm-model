"""Compare LIGHTMATTER_2026 monitor gain under the plausible locking setpoints."""
from __future__ import annotations

from functools import partial
from mrm.validation.targets_io import Target

from collections.abc import Mapping
from mrm.calibration.fit_problem import Param, Problem
from mrm.validation import replicas
from mrm.calibration.protocols.inputs import (
    BANK,
    Context,
    LEAF_MONITOR_GAIN,
)


# CAL-8 - the lumped monitor gain
# lock set-point hypotheses of CAL-8 (the replica's primary first - the list was fixed before any comparison)
CAL8_SETPOINTS = ("half_max", "peak", "oracle")


# Measure the bank monitor current with this gain at the chosen experimental lock point.
def _validation_monitor_current(
    th: Mapping[str, float],  # th = estimates (parameter units) - physical fit coordinates in the units named by the problem - type Mapping[str, float]
    *,
    ctx: Context,  # ctx = context (mixed units) - device and bank inputs inferred from earlier fit groups - type Context
    cal8: Target,  # cal8 = measurement (target units) - LIGHTMATTER_2026 monitor current at the lock point and the protocol to repeat it - type Target
    setpoint: str,  # setpoint = lock (1) - assumed lock location for reading the monitor photocurrent - type str scalar
) -> (
    dict[str, float]  # return = current (uA) - monitored LIGHTMATTER_2026 photocurrent at the chosen lock point - type dict[str, float]
):
    r = replicas.physics_monitor_current_at_lock(ctx.assembly_device(BANK, {LEAF_MONITOR_GAIN: th["gain_scale"]}), cal8,
                                         setpoint=setpoint)
    return {"CAL-8": r.value}

# problems of the monitor group — CAL-8 (15.5 uA monitor current held at lock during the aggressor).
# the current identifies only the product gain x line power x lock factor (the line power at the ring, the drop coupling, the responsivity and the readout gain stay nuisances).
# so the fitted leaf is `ring.monitor.gain_scale`, the lumped nuisance on the monitor gain (prior — uncertainty.monitor.gain_scale, [0.5, 2], log-uniform), once per set-point hypothesis.
# the replica — the bank locked with every line on (bus-filtered), NRZ at the scenario bias, the preset line power, 25 degC base.
def assembly_monitor_problems(
    ctx: Context,  # ctx = context (mixed units) - device and bank inputs inferred from earlier fit groups - type Context
    targets: Mapping[str, Target],  # targets = measurements (target units) - calibration-only measurement definitions keyed by stable ID - type Mapping[str, Target]
) -> (
    list[Problem]  # return = problems (mixed units) - measurement hypotheses for fitting monitor photocurrent - type list[Problem]
):
    cal8 = targets["CAL-8"]
    probs = []
    # The unpublished lock location changes drop-port optical power and therefore the gain inferred from the same photocurrent.
    for setpoint in CAL8_SETPOINTS:
        params = [Param("gain_scale", LEAF_MONITOR_GAIN, 0.5, 2.0, 1.0, log=True,
                        prior_source="uncertainty.monitor.gain_scale [0.5, 2] (log-uniform)")]

        predict = partial(_validation_monitor_current, ctx=ctx, cal8=cal8, setpoint=setpoint)
        probs.append(Problem(group="monitor", hypothesis=f"setpoint={setpoint}", params=params, targets=[cal8],
                             predict=predict, fixed={"preset": BANK, "setpoint": setpoint, "lines": "all",
                                                     "p_in": "preset line power"}))
    return probs
