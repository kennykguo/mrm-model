# Apply a monitor setpoint and measure lock on a moving resonance.
from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable
from collections.abc import Mapping
from typing import Any
import numpy as np
from mrm.params.realization.properties import PlantParams
from mrm.units import T0_K
from mrm.validation.target_measurements.types import Target

from mrm.validation.measurements.inputs import (
    ReplicaBlocked, ReplicaResult, _packing_plant_record, _helper_replica_args, _helper_target_unit, assembly_resolved_plant,
)
from mrm.validation.measurements.operating_point import _solver_bank_codes
from mrm.validation.measurements.spectrum import _physics_dbm_to_w
from mrm.validation.measurements.static_ring import StaticRing
from mrm.validation.measurements.static_ring import LockPoint


# Replicas - closed loop (quasi-static by default - run_fn for the dynamic path)
# describe a closed-loop measurement for the engine runner.
# cfg and pp specify the plant, with B = pp.batch worlds and N rings.
# scenario may contain uncalibrated
# aggressors.
# the runner calibrates them on the plant's thermal ROM before compiling the scenario.
# controller is a registry name or controller object.
# setpoint_a (B, N) gives factory monitor-current setpoints in A from the bank's quasi-static lock.
# initial_code (B, N) gives heater codes for a warm start.
# duration_s and record_every_s are in s.
# record names the required traces, such as monitor_a, heater_code, t_ring_k and t_base_k.
# options carries bias_v in V, lock_mode, lock_side, start_branch and warm_state.
# warm_state holds t_ring_k in K and p_abs_w, p_heater_w, p_j_w and p_d_w in W, each (B, N), plus scalar t_base_k in K.
# give this true state only to plant initialization.
# it must never reach the controller.
# for BND-3 aggressor feasibility, options also gives max_update_rate_hz and min_total_latency_s.
# the runner must enforce these controller limits.
# the runner returns t_s (T,) in s and traces with shape (T, B, N) or (T, B).
# it can also return setpoint_a with shape (T, B, N) or (B, N) for the controller's measured setpoint.
# _physics_dynamic_lock keeps that trace as controller_setpoint_a and returns the factory values as setpoint_a.
@dataclasses.dataclass
class LockRunRequest:
    cfg: Any
    pp: Any
    scenario: Any
    controller: Any
    setpoint_a: np.ndarray
    initial_code: np.ndarray
    duration_s: float
    record_every_s: float
    record: tuple = ("monitor_a", "heater_code", "t_ring_k", "t_base_k")
    options: dict = dataclasses.field(default_factory=dict)


# return the engine adapter mrm.sim.runner.run_lock_request(request).
# raise ReplicaBlocked if the runner module or its adapter is unavailable.
# axes - T = recorded samples, B = simulated worlds, N = rings.
def helper_default_run_fn() -> (
    Callable[[LockRunRequest], Mapping[str, np.ndarray]]  # return = run_fn (mixed units) - engine adapter that runs a LockRunRequest and returns t_s and traces of shape (T, B, N) or (T, B) - type Callable[[LockRunRequest], Mapping[str, np.ndarray]]
):
    # an unavailable runner module blocks the replica instead of failing it.
    try:
        from mrm.sim import runner  # noqa: PLC0415
    except Exception as e:                                              # noqa: BLE001
        # report the missing runner and the import error as the blocking input.
        raise ReplicaBlocked(f"mrm.sim.runner is not available ({e.__class__.__name__}: {e})") from None
    fn = getattr(runner, "run_lock_request", None)
    # a runner without the adapter also blocks the replica.
    if fn is None:
        raise ReplicaBlocked("mrm.sim.runner has no run_lock_request(LockRunRequest) adapter yet "
                             "(archive/docs/handoff/replicas.md)")
    return fn


# the set-point modes to evaluate - args['setpoint'] (one name or a list) - "hypothesis" or None gives all three.
def _helper_setpoint_modes(
    a: Mapping,  # a = args (protocol units) - merged replica arguments that may name the set-point - type Mapping
) -> list[str]:  # return = modes (1) - set-point modes to evaluate, the first being primary - type list[str]
    sp = a.get("setpoint", "hypothesis")
    # hypothesis or None evaluates all three set-point modes.
    if sp in (None, "hypothesis"):
        return ["half_max", "peak", "oracle"]
    # the argument holds one name or a list of names.
    return [sp] if isinstance(sp, str) else list(sp)


# the scenario's DC bias `scenario.bias_v` (V) of the Config, else `default`.
def _helper_scenario_bias(
    cfg: Any,  # cfg = config (mixed units) - loaded configuration, or None for a realized bank - type Config or None
    default: float = 1.05,  # default = V_bias (V) - DC bias used when the Config gives none - type float scalar
) -> float:  # return = V_bias (V) - DC reverse bias of the scenario - type float scalar
    # read scenario.bias_v from the Config when there is one.
    try:
        # a realized bank without a Config has no scenario bias.
        v = cfg.helper_device_value("scenario.bias_v") if cfg is not None else None
    except Exception:                                                   # noqa: BLE001
        # a value that cannot be read falls back to the default.
        v = None
    # only a numeric bias replaces the default.
    return float(v) if isinstance(v, (int, float)) else default


# (monitor current in A, LockPoint) of the ring locked in mode m at base temperature tb (K).
# lines_ `all` - the ring inside the locked bank (every line on) - `own` - the ring alone on its line.
# physics_monitor_current_at_lock binds the ring and power and varies the mode, base and lines.
def _physics_locked_current(
    pp: PlantParams,  # pp = bank (mixed units) - realized bank whose world 0 is locked - type PlantParams
    r: StaticRing,  # r = ring (mixed units) - ring under test in world 0 - type StaticRing
    ring: int,  # ring = n (1) - index of the ring whose monitor current is reported - type int scalar
    bias: float,  # bias = V_bias (V) - DC reverse bias of the NRZ traffic - type float scalar
    p_spec: Any,  # p_spec = power (1) - preset, a power in dBm or None, as given by p_in_dbm - type str | float | None
    p_in: float,  # p_in = P_in (W) - own-line power at the ring - type float scalar
    m: str,  # m = mode (1) - set-point hypothesis of the lock - type str scalar
    tb: float,  # tb = T_base (K) - stage temperature - type float scalar
    lines_: str,  # lines_ = lines (1) - all for the ring inside the locked bank, own for the ring alone on its line - type str scalar
) -> tuple[
    float,  # return[0] = I_mon (A) - monitor photocurrent, signal plus dark - type float scalar
    LockPoint,  # return[1] = lock (mixed units) - steady state of the locked ring - type LockPoint
]:
    if lines_ == "all" and r.other_lines.size:
        # the ring inside the locked bank - lines filtered by the rings upstream, PD heated by every source
        bc = _solver_bank_codes(pp, 0, t_base=tb, bias=bias, mode=m, p_in_w=None if p_spec == "preset" else p_in,
                         lines="all")
        lp = bc["locks"][ring]
        # the bank lock gives the drop and bus power, and the PD temperature of the locked bank.
        return (
            float(r.physics_monitor_current_a(lp.p_drop_w, lp.p_bus_w, bc["t_pd_k"][0, ring])[0]),
            lp,
        )
    # the ring alone on its own line.
    lp = r.physics_lock(mode=m, t_base=tb, p_in_w=p_in, bias_v=bias, modulate=True, lines="own")
    # the lone ring's lock gives its drop power, bus power and PD temperature.
    return (
        float(r.physics_monitor_current_a(lp.p_drop_w, lp.p_bus_w, lp.t_pd_k)[0]),
        lp,
    )


# CAL-8 (monitor current at lock) - the drop-monitor photocurrent (uA, signal + dark, sensing.MonitorHw) that the loop holds.
# Quasi-static method (the default) -
# the ring is locked at the set-point hypothesis `setpoint` - `half_max` (half the peak drop on the hot side - the lightmatter_2026_eight_ring_transmitter drop coupling was chosen for this lock), `peak`, or `oracle` (maximum relOMA).
# power - the preset's line power (`p_in_dbm` - a power in dBm, `"preset"` (default) or None for P_in -> 0).
# NRZ traffic at the scenario bias, base 25 degC.
# every TX line of the bank is on and every ring is locked (`lines='all'`, the LIGHTMATTER_2026 measurement - `_solver_bank_codes`).
# the other lines leak into the drop PD and heat the ring, after the rings upstream filtered them.
# Variant `lines=own` - the ring alone with its own line.
# the set-point levels refer to the monitor's total drop power, as a fraction-of-peak controller measures it.
# the dark current is taken at the monitor-PD temperature of the locked state.
# Under a set-point lock the current follows the aggressor only through the loss temperature coefficients and the PD temperature.
# the value is therefore also evaluated at a 105 degC base (`t_hot_c` - in the detail).
# `method='dynamic'` runs the lock of the whole bank through `run_fn` (LockRunRequest, every ring at its own set-point) and reports the median monitor current of ring `ring` over the second half of the run.
def physics_monitor_current_at_lock(
    plant: Any,  # plant = device (mixed units) - preset, Config or realized bank to measure - type Any
    target: Target | None = None,  # target = measurement (target units) - registered protocol, measurement conditions and published tolerance, or None - type Target | None
    *,
    ring: int = 0,  # ring = n (1) - index of the ring whose monitor current is reported - type int scalar
    method: str = "quasi_static",  # method = method (1) - quasi_static lock or dynamic run through run_fn - type str scalar
    run_fn: Callable[[LockRunRequest], Mapping[str, np.ndarray]] | None = None,  # run_fn = runner (mixed units) - engine adapter for the dynamic method, or None for mrm.sim.runner - type Callable | None
    **kw: Any,  # kw = conditions (protocol units) - explicit conditions passed to the named measurement - type Any
) -> ReplicaResult:  # return = prediction (uA) - monitor current at lock of the primary set-point with variants and detail - type ReplicaResult
    # a is the target's replica arguments merged with the caller's keywords.
    a = _helper_replica_args(target, kw)
    cfg, pp = assembly_resolved_plant(plant)
    modes = _helper_setpoint_modes(a)
    # r is the ring under test in world 0.
    r = StaticRing(pp, n=ring)
    bias = float(a.get("bias_v", _helper_scenario_bias(cfg)))
    p_spec = a.get("p_in_dbm", "preset")
    # the preset's line power, or a power in dBm with None for P_in -> 0.
    p_in = r.p_line_w if p_spec == "preset" else _physics_dbm_to_w(p_spec)
    # stage temperature in K from t_c in degC, default 25 degC.
    t_base = float(a.get("t_c", 25.0)) + T0_K
    # hot base temperature in K from t_hot_c in degC, default 105 degC.
    t_hot = float(a.get("t_hot_c", 105.0)) + T0_K
    lines = a.get("lines", "all")
    res, det = {}, {}

    # physics_locked_current locks this ring at this bias and power for one mode, base temperature and line setting.
    physics_locked_current = functools.partial(_physics_locked_current, pp, r, ring, bias, p_spec, p_in)
    # evaluate each set-point hypothesis at the base and at the hot base temperature.
    for m in modes:
        i_a, lp = physics_locked_current(m, t_base, lines)
        i_hot, _ = physics_locked_current(m, t_hot, lines)
        # report the current in uA.
        res[m] = i_a * 1e6
        # detail in uA, degC, W, mW and pm.
        det[m] = {"current_ua": i_a * 1e6, "t_pd_c": lp.t_pd_k - T0_K,
                  f"current_ua_at_base_{t_hot - T0_K:g}c": i_hot * 1e6, "drop_w": lp.p_drop_w,
                  "drop_other_lines_w": lp.p_drop_other_w, "drop_peak_w": lp.drop_peak_w,
                  "t_ring_c": lp.t_ring_k - T0_K, "heater_mw": lp.p_heater_w * 1e3, "p_abs_mw": lp.p_abs_w * 1e3,
                  "stable": lp.stable, "detuning_pm": lp.detuning_m * 1e12}
    primary = modes[0]
    # the other line setting is the variant.
    other_lines = "own" if lines == "all" else "all"
    # the variant current in uA.
    i_other = physics_locked_current(primary, t_base, other_lines)[0] * 1e6
    if method == "dynamic":
        # method='dynamic' runs the bank lock through run_fn at the preset's line power or the stated power.
        dyn = _physics_dynamic_lock(cfg, pp, primary, bias=bias, p_in=None if p_spec == "preset" else p_in, t_base=t_base,
                            run_fn=run_fn, duration_s=float(a.get("duration_s", 2e-3)))
        # median monitor current of ring `ring` over the second half of the run, in uA.
        val = float(np.median(dyn["monitor_a"][dyn["t_s"] >= 0.5 * dyn["t_s"][-1]][:, 0, ring]) * 1e6)
        # the quasi-static current is a variant and the factory set-point is reported in uA.
        out = ReplicaResult("monitor_current_at_lock", val, _helper_target_unit(target, "ua"),
                            target_id=getattr(target, "id", None),
                            variants={"quasi_static": res[primary]},
                            detail={"dynamic": {"setpoint_ua": float(dyn["setpoint_a"][0, ring]) * 1e6},
                                    "quasi_static": det})
    else:
        # the quasi-static method reports the primary set-point, with the other set-points as variants.
        out = ReplicaResult("monitor_current_at_lock", res[primary], _helper_target_unit(target, "ua"),
                            target_id=getattr(target, "id", None),
                            variants={f"setpoint={m}": res[m] for m in modes if m != primary}, detail=det)
        # a plant with other lines also reports the other line setting.
        if r.other_lines.size:
            out.variants[f"lines={other_lines}"] = i_other
    # record the conditions with the base temperature in degC - a single-line plant can only run lines=own.
    out.conditions = {**_packing_plant_record(cfg, pp), "ring": ring, "method": method, "setpoint": primary, "bias_v": bias,
                      "lines": lines if r.other_lines.size else "own (single-line plant)",
                      "p_in_w": p_in, "t_base_c": t_base - T0_K, "traffic": "random NRZ", "port": "drop",
                      "monitor": "MonitorHw.physics_signal_and_dark_currents (gain_scale x responsivity x drop + dark at the PD "
                                 "temperature of the lock)"}
    return out


# run every ring from the bank's quasi-static warm start and return recorded traces.
# _solver_bank_codes supplies each ring's order, lock point and heater code, with all lines on and crosstalk included.
# return factory setpoint_a (B, N) in A alongside the traces.
# preserve a runner-supplied setpoint_a trace as controller_setpoint_a.
# p_in is each line's power at the bus input in W, before upstream rings filter it.
# None uses preset line powers.
# duration_s is in s.
# axes - T = recorded samples, B = simulated worlds, N = rings.
def _physics_dynamic_lock(
    cfg: Any,  # cfg = config (mixed units) - loaded configuration passed to the runner, or None for a realized bank - type Config or None
    pp: PlantParams,  # pp = bank (mixed units) - realized devices whose rings are locked - type PlantParams
    mode: str,  # mode = rule (1) - lock rule of StaticRing.physics_lock - type str scalar
    *,
    bias: float,  # bias = bias (V) - DC reverse bias - type float scalar
    t_base: float,  # t_base = t_base (K) - stage temperature - type float scalar
    p_in: float | None = None,  # p_in = P_in (W) - each line's power at the bus input before upstream rings filter it, or None for preset line powers - type float | None
    run_fn: Callable[[LockRunRequest], Mapping[str, np.ndarray]] | None = None,  # run_fn = runner (mixed units) - engine adapter, or None for mrm.sim.runner - type Callable | None
    scenario: Any = None,  # scenario = scenario (mixed units) - experiment run by the engine, or None for a static lock at t_base - type Scenario or None
    duration_s: float = 2e-3,  # duration_s = duration (s) - length of the run - type float scalar
    controller: str = "drop_setpoint_pi",  # controller = controller (1) - registry name of the controller - type str scalar
    options: Mapping[str, Any] | None = None,  # options = options (mixed units) - extra runner options, such as controller rate and latency limits - type Mapping[str, Any] | None
) -> dict:  # return = traces (mixed units) - t_s shape (T,), recorded traces shape (T, B, N) or (T, B), factory setpoint_a shape (B, N) and any controller_setpoint_a - type dict
    fn = run_fn or helper_default_run_fn()
    B, N = int(pp.batch), int(pp.n_rings)
    # factory set-points, heater codes and warm states are filled per world and ring.
    sp = np.zeros((B, N))
    code = np.zeros((B, N), np.int64)
    warm = {k: np.zeros((B, N)) for k in ("t_ring_k", "p_abs_w", "p_heater_w", "p_j_w", "p_d_w")}
    # warm-start every ring of each world from the bank's quasi-static lock.
    for b in range(B):
        bc = _solver_bank_codes(pp, b, t_base=t_base, bias=bias, mode=mode, p_in_w=p_in)
        # each ring's factory set-point and heater code come from its lock point.
        for n in range(N):
            ring = StaticRing(pp, b=b, n=n)
            lp = bc["locks"][n]
            sp[b, n] = float(ring.physics_monitor_current_a(lp.p_drop_w, lp.p_bus_w, bc["t_pd_k"][0, n])[0])
            code[b, n] = int(np.rint(bc["codes"][0, n]))
            # the warm state is the true lock state - it goes only to plant initialization.
            warm["t_ring_k"][b, n] = lp.t_ring_k
            warm["p_abs_w"][b, n] = lp.p_abs_w
            warm["p_j_w"][b, n] = lp.p_j_w
            warm["p_d_w"][b, n] = lp.p_d_w
            warm["p_heater_w"][b, n] = bc["p_w"][0, n]
    warm["t_base_k"] = float(t_base)
    # without a scenario the run is a static lock at the base temperature.
    if scenario is None:
        from mrm.scenarios.generators import Scenario
        scenario = Scenario(name="static_lock", defaults={"thermal.t_base_k": float(t_base)})
    dt = float(pp.timing.dt_s)
    # the warm state of the quasi-static lock, for a runner that can start the plant from it (a warm start)
    opts = {"bias_v": bias, "lock_mode": mode, "start_branch": "hot", "warm_state": warm,
            "lock_side": "hot (laser blue of the resonance: more heater, less drop)"}
    opts.update(options or {})
    # record_every_s keeps at most 200000 samples over the run and is never shorter than the plant tick.
    req = LockRunRequest(cfg=cfg, pp=pp, scenario=scenario, controller=controller, setpoint_a=sp, initial_code=code,
                         duration_s=duration_s, record_every_s=max(dt, float(duration_s) / 200_000.0), options=opts)
    tr = dict(fn(req))
    if "setpoint_a" in tr:          # a controller that sets its own set-point (fraction of its measured peak)
        tr["controller_setpoint_a"] = np.asarray(tr["setpoint_a"], dtype=float)
    tr["setpoint_a"] = sp
    tr["t_s"] = np.asarray(tr["t_s"], dtype=float)
    # convert the numeric traces to float arrays.
    for k in ("monitor_a", "heater_code"):
        # convert only the traces the runner returned.
        if k in tr:
            tr[k] = np.asarray(tr[k], dtype=float)
    return tr
