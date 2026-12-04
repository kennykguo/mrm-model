# Determine whether the drive and monitor limits can track a heated device.
from __future__ import annotations

from collections.abc import Callable, Mapping
import math
from typing import Any
import numpy as np
from mrm.validation import targets_io
from mrm.validation.target_measurements.types import Target

from mrm.validation.measurements.aggressor import _helper_aggressor_site
from mrm.validation.measurements.inputs import (
    ReplicaBlocked, ReplicaResult, _assembly_blocked_result, _packing_plant_record, _helper_replica_args, _helper_target_unit, assembly_resolved_plant,
)
from mrm.validation.measurements.tracking import _physics_dynamic_lock, _helper_scenario_bias, helper_default_run_fn
from mrm.validation.measurements.tracking import LockRunRequest


# Replica - aggressor feasibility (BND-3a/b)
# x as a float (None stays None).
# physics_aggressor_feasibility reads the controller rate and latency limits this way.
def _helper_optional_float(
    x: str | float | None,  # x = limit (limit units) - number or numeric string from the target file, or None - type str | float | None
) -> float | None:  # return = limit (limit units) - the same limit as a float, or None - type float | None
    return None if x is None else float(x)          # the target file writes 1.0e6 as a string


# BND-3a/b - test listed causal controllers against the A1 or A2 aggressor.
# warm-start every ring at half maximum drop.
# run n_periods at the stated rate and latency limits.
# measure only the last period.
# signed_error_pct_min_max returns the victim's signed monitor error band as a percentage of setpoint.
# monitor_deviation_ua_min_max returns its deviation band in uA.
# rank controllers by the miss of the target band from targets_io.validation_score_prediction, then by band width.
# the bound passes if any listed causal controller holds the ring.
# return blocked when no controllers are listed, a listed controller is unregistered, or the default runner is unavailable.
# axes - T = recorded samples, B = simulated worlds, N = rings.
def physics_aggressor_feasibility(
    plant: Any,  # plant = device (mixed units) - preset, Config or realized bank to measure - type Any
    target: Target | None = None,  # target = measurement (target units) - registered protocol, measurement conditions and published tolerance, or None - type Target | None
    *,
    run_fn: Callable[[LockRunRequest], Mapping[str, np.ndarray]] | None = None,  # run_fn = runner (mixed units) - engine adapter returning traces of shape (T, B, N), or None for mrm.sim.runner - type Callable | None
    **kw: Any,  # kw = conditions (protocol units) - explicit conditions passed to the named measurement - type Any
) -> ReplicaResult:  # return = band (target units) - best controller's signed error band in percent or deviation band in uA, or a blocked result - type ReplicaResult
    # a is the target's replica arguments merged with the caller's keywords.
    a = _helper_replica_args(target, kw)
    unit = _helper_target_unit(target, "pct")
    from mrm.control import registry
    names = list(a.get("controllers") or [])
    # return blocked when no controllers are listed.
    if not names:
        return _assembly_blocked_result("aggressor_feasibility", target, unit, "no controllers listed in replica_args",
                        controllers=names, aggressor=a.get("aggressor"))
    have = set(registry.helper_available_controllers())
    missing = [c for c in names if c not in have]
    # return blocked when a listed controller is unregistered.
    if missing:
        return _assembly_blocked_result("aggressor_feasibility", target, unit,
                        f"controllers not registered yet: {missing} (mrm/control/baselines)",
                        controllers=names, aggressor=a.get("aggressor"))
    # the caller's runner, else the default runner, which may be unavailable.
    try:
        fn = run_fn or helper_default_run_fn()
    except ReplicaBlocked as e:
        # return blocked when the default runner is unavailable.
        return _assembly_blocked_result("aggressor_feasibility", target, unit, str(e), controllers=names)
    cfg, pp = assembly_resolved_plant(plant)
    # CAL-13a or a1 names the A1 aggressor - any other value the A2 aggressor.
    which = "a1" if a.get("aggressor") in ("CAL-13a", "a1") else "a2"
    bias = float(a.get("bias_v", _helper_scenario_bias(cfg)))
    victim = int(a.get("victim_ring", 0))
    from mrm.scenarios import library
    site = _helper_aggressor_site(pp)
    # only the A2 aggressor has alternative readings of its printed rate.
    readings = a.get("interpretation", [None]) if which == "a2" else [None]
    # the argument holds one reading or a list of readings.
    readings = [readings] if isinstance(readings, str) or readings is None else list(readings)
    # the run function must respect the stated controller update rate and total latency.
    limits = {"max_update_rate_hz": _helper_optional_float(a.get("max_update_rate_hz")),
              "min_total_latency_s": _helper_optional_float(a.get("min_total_latency_s"))}
    best, rows = None, []
    # test every listed controller.
    for ctrl in names:
        # test each controller under every reading of the aggressor.
        for rd in readings:
            # the delta_t_per_period reading uses the symmetric triangle waveform.
            rd_ = {"delta_t_per_period": "symmetric_triangle"}.get(rd, rd)
            # build the A1 or A2 aggressor scenario at the replicas' site.
            sc = (library.assembly_nearby_heater_cycle(site=site, victim_ring=victim) if which == "a1" else
                  library.assembly_periodic_heater_ramp(site=site, victim_ring=victim, reading=rd_ or "symmetric_triangle"))
            per = sc.aggressors[0].target.period_s
            t_base = float(sc.defaults.get("thermal.t_base_k", 298.15))
            # run n_periods aggressor periods.
            # the run function must respect the stated controller limits (rate, total latency)
            tr = _physics_dynamic_lock(cfg, pp, "half_max", bias=bias, t_base=t_base, run_fn=fn, scenario=sc,
                               duration_s=float(a.get("n_periods", 3)) * per, controller=ctrl, options=limits)
            # m is the mask of samples in the last aggressor period of the run.
            m = tr["t_s"] >= tr["t_s"][-1] - per
            # i is the victim's monitor current in A over that period.
            i = tr["monitor_a"][m][:, 0, victim]
            if "controller_setpoint_a" in tr:       # the controller's own set-point (last value), if it reports one
                csp = np.asarray(tr["controller_setpoint_a"], dtype=float)
                # the set-point trace has shape (T, B, N) or (B, N) - take its last value.
                sp = float(csp[-1, 0, victim] if csp.ndim == 3 else csp[0, victim])
            else:
                # otherwise use the factory set-point of the quasi-static lock.
                sp = float(tr["setpoint_a"][0, victim])
            # signed_error_pct_min_max is the signed error band in percent of setpoint, otherwise the deviation band in uA.
            band = ([float((i.min() - sp) / sp * 100), float((i.max() - sp) / sp * 100)]
                    if a.get("output") == "signed_error_pct_min_max" else
                    [float((i.min() - sp) * 1e6), float((i.max() - sp) * 1e6)])
            # rank by target-band miss, including tolerance slack and the either_sign rule.
            # use band width to break ties because the bound asks whether any causal controller can hold the ring.
            miss = 0.0
            # only a target with a tolerance can score the band.
            if target is not None and getattr(target, "tolerance", None):
                # the miss is the largest residual of the band from the target.
                try:
                    miss = float(targets_io.validation_score_prediction(target, band).max_abs_residual or 0.0)
                except Exception:                                   # noqa: BLE001 - malformed band: rank last
                    # a malformed band ranks last.
                    miss = math.inf
            # record the set-point in uA.
            rows.append({"controller": ctrl, "reading": rd, "band": band, "setpoint_ua": sp * 1e6, "miss": miss})
            # keep the controller with the smallest miss, then the narrowest band.
            if best is None or (miss, band[1] - band[0]) < (best["miss"], best["band"][1] - best["band"][0]):
                best = rows[-1]
    out = ReplicaResult("aggressor_feasibility", best["band"], unit, target_id=getattr(target, "id", None),
                        detail={"rows": rows})
    out.conditions = {**_packing_plant_record(cfg, pp), "best": best, **limits, "victim_ring": victim,
                      "setpoint": "half maximum of the drop on the hot side (the model's CAL-8 lock; the target's "
                                  f"setpoint_ua = {a.get('setpoint_ua')!r} names that protocol)",
                      "window": "last aggressor period of the run"}
    return out
