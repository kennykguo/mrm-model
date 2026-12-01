# Repeat heater-code and temperature stabilization measurements under the specified drive.
from __future__ import annotations

import functools
import math
from collections.abc import Callable, Mapping
from typing import Any
import numpy as np
from mrm.params.realization.properties import PlantParams
from mrm.plant import electrical
from mrm.units import T0_K
from mrm.validation.target_measurements.types import Target

from mrm.validation.measurements.aggressor import _physics_aggressor_rises, _assembly_calibrated_aggressor
from mrm.validation.measurements.inputs import (
    ReplicaBlocked, ReplicaResult, _FULL_SCALE_KEY, _helper_hypothesis_choices, _packing_plant_record, _helper_replica_args,
    _helper_target_unit, assembly_resolved_plant,
)
from mrm.validation.measurements.operating_point import _solver_bank_codes, _helper_code_stats, _helper_median_stats
from mrm.validation.measurements.spectrum import _physics_dbm_to_w, _solver_relax, _helper_t_base_k
from mrm.validation.measurements.static_ring import StaticRing
from mrm.validation.measurements.tracking import _physics_dynamic_lock, _helper_scenario_bias
from mrm.validation.measurements.tracking import LockRunRequest


# (value, detail) for one hypothesis - driver law `law` and DAC full scale `fs` (None - the plant's), `uniform` - the victim's aggressor rise on every ring, `variation` - die variation (`sample` or `off`).
# physics_stabilizer_code_vs_t binds the protocol and varies the hypothesis.
def _physics_hypothesis_codes(
    a: Mapping,  # a = args (protocol units) - merged replica arguments with seed, referencing and t_c in degC - type Mapping
    cfg0: Any,  # cfg0 = config (mixed units) - loaded configuration to re-load per hypothesis, or None for a realized bank - type Config or None
    pp0: PlantParams,  # pp0 = bank (mixed units) - realized bank used as given when cfg0 is None - type PlantParams
    n_dies: int,  # n_dies = dies (1) - number of sampled dies with device variation - type int scalar
    own_law: str,  # own_law = law (1) - name of the plant's own driver law - type str scalar
    ambient: bool,  # ambient = ambient (1) - ambient protocol (VAL-6) rather than the aggressor protocol - type bool scalar
    agg: str | None,  # agg = aggressor (1) - aggressor name of the protocol, or None - type str | None
    bias: float,  # bias = V_bias (V) - scenario DC reverse bias - type float scalar
    mode: str,  # mode = rule (1) - lock rule of StaticRing.physics_lock - type str scalar
    output: str,  # output = statistic (1) - per-die statistic reduced by _helper_median_stats - type str scalar
    law: str | None,  # law = law (1) - driver-law hypothesis, or None for the plant's - type str | None
    fs: float | None,  # fs = full scale (law units) - DAC full scale of the law in use, or None for the plant's - type float | None
    uniform: bool = False,  # uniform = uniform (1) - put the victim's aggressor rise on every ring - type bool scalar
    variation: str = "sample",  # variation = variation (1) - sample for n_dies varied dies, off for one nominal die - type str scalar
) -> tuple[
    Any,  # return[0] = value (codes) - median over dies of the requested statistic - type dict[str, float] | list[float] | float
    dict,  # return[1] = detail (mixed units) - per-die statistics, driver law and aggressor read-outs - type dict
]:
    # alts selects the driver-law hypothesis - an empty dict keeps the plant's.
    alts = {"uncertainty.heater.driver_mode": law} if law else {}
    # ov overrides the full scale of the law in use - an empty dict keeps the plant's.
    ov = {_FULL_SCALE_KEY[law or own_law]: fs} if fs is not None else {}
    # a realized bank has no Config to re-load, so it is used as given.
    if cfg0 is None:
        pp = pp0
    else:
        # n_dies sampled dies with device variation and every uncertainty entry nominal, or one die with variation off.
        _, pp = assembly_resolved_plant(cfg0, batch=n_dies if variation == "sample" else 1, uncertainty="nominal",
                              variation=variation, seeds={"device": int(a.get("seed", 0)), "uncertainty": 0},
                              alts=alts, overrides=ov)
    stats, info = [], {}
    # `excursion` (VAL-6) - an ambient sweep with no aggressor.
    if ambient:
        # tl and thi are T_lo and T_hi converted from degC to K.
        tl, thi = [float(x) + T0_K for x in a["t_c"]]
        # one sweep per die.
        for b in range(pp.batch):
            # one order per ring, acquired at the cold end and held over the sweep (an order hop would show as an infeasible code at the hot end, not as a smaller excursion)
            cl = _solver_bank_codes(pp, b, t_base=tl, bias=bias, mode=mode, t_order_base=tl)
            ch = _solver_bank_codes(pp, b, t_base=thi, bias=bias, mode=mode, t_order_base=tl)
            # exc is code(T_lo) - code(T_hi) of each lane.
            exc = cl["codes"][0] - ch["codes"][0]
            # the mean over lanes, and whether either end has an infeasible code.
            stats.append({"excursion": float(np.mean(exc)), "per_lane": exc.tolist(),
                          "infeasible": bool(np.any(cl["infeasible"]) or np.any(ch["infeasible"]))})
        # record the driver law the codes used.
        info["law"] = cl["law"]
    else:
        # only the A1 aggressor (CAL-13a) is defined for this protocol.
        if agg not in (None, "CAL-13a", "a1"):
            raise ValueError(f"unknown aggressor {agg!r} (CAL-13a / a1)")
        # the A1 aggressor power is calibrated on each die's ROM.
        sc, cw, site = _assembly_calibrated_aggressor(pp, which="a1", referencing=a.get("referencing", "resonance"))
        # ris holds its periodic steady-state rise at every ring and heater-resistor observer.
        ris = _physics_aggressor_rises(pp, cw)
        # t_base is the scenario's base temperature in K, 298.15 K when it gives none.
        t_base = float(sc.defaults.get("thermal.t_base_k", 298.15))
        n_inf = 0
        # one bank solve per die over the aggressor period.
        for b in range(pp.batch):
            # ar and ah are die b's aggressor rises in K at the ring and heater-resistor observers.
            ar, ah = ris["ring"][:, b, :], ris["heater"][:, b, :]
            # `aggressor_model=uniform` - every ring sees the victim's rise.
            if uniform:
                # copy the victim ring's rise to every ring.
                ar = np.repeat(ar[:, :1], pp.n_rings, axis=1)
                # copy the victim heater resistor's rise to every heater resistor.
                ah = np.repeat(ah[:, :1], pp.n_rings, axis=1)
            bc = _solver_bank_codes(pp, b, t_base=t_base, bias=bias, mode=mode, agg_r=ar, agg_h=ah)
            # count the infeasible code samples.
            n_inf += int(np.sum(bc["infeasible"]))
            stats.append(_helper_code_stats(bc["codes"]))
        # the victim's rise range and each lane's peak rise in K, the peak power converted to mW and the base converted to degC.
        info.update(law=bc["law"], victim_rise_k=[float(ris["ring"][:, :, 0].min()),
                                                  float(ris["ring"][:, :, 0].max())],
                    lane_rise_k=np.max(ris["ring"][:, 0, :], axis=0).tolist(), infeasible_samples=n_inf,
                    calibration_residual_rms_k=np.asarray(cw.residual_rms_k).tolist(),
                    peak_power_mw=(np.asarray(cw.physics_peak_power_w) * 1e3).tolist(), t_base_c=t_base - T0_K)
    # outputs per die, then the median over dies.
    return (
        _helper_median_stats(stats, output),
        {"per_die": stats, **info},
    )


# CAL-9a/b/c and VAL-6 (heater codes under the aggressor) - the heater DAC codes the loop holds over the slide-10 aggressor, per driver-law and full-scale hypothesis.
# the codes identify the DAC LSB only under an assumed driver law and full scale, so each hypothesis is a variant.
# Protocol (quasi-static) -
# `n_dies` sampled dies - per-ring device variation on, every uncertainty entry nominal, device seeds 0..n_dies-1.
# the A1 aggressor power is calibrated on each die's ROM (`referencing`, default resonance - mrm.scenarios).
# Its periodic steady-state rise at every ring and heater-resistor observer comes from an exact FOH simulation of the ThermalSystem.
# every ring is locked (`setpoint`, default half_max on the hot side) at its own line, with NRZ traffic at the scenario bias.
# the codes come from the bank heat balance (crosstalk included), the driver law with the TCR and the realized DAC (`_solver_bank_codes`).
# outputs per die, then the median over dies -
# `swing` (CAL-9a) - [smallest, largest] per-lane swing -
# `lane_offsets` (CAL-9b) - max - min over lanes of the per-lane code maxima and minima -
# `code_range` (CAL-9c) - lowest and highest code over all lanes -
# `excursion` (VAL-6, with `t_c` = [T_lo, T_hi] in degC and no aggressor) - the mean over lanes of code(T_lo) - code(T_hi) for an ambient sweep.
# Variants - every driver law (`driver_mode: hypothesis`), the full-scale range ends of the primary law (`dac_full_scale: hypothesis`), `aggressor_model=uniform` (every ring sees the victim's rise) and the nominal die.
# `method='dynamic'` (ambient protocol only) runs the locks through `run_fn`.
def physics_stabilizer_code_vs_t(
    plant: Any,  # plant = device (mixed units) - preset, Config or realized bank to measure - type Any
    target: Target | None = None,  # target = measurement (target units) - registered protocol, measurement conditions and published tolerance, or None - type Target | None
    *,
    method: str = "quasi_static",  # method = method (1) - quasi_static bank heat balance, or dynamic locks through run_fn for the ambient protocol - type str scalar
    run_fn: Callable[[LockRunRequest], Mapping[str, np.ndarray]] | None = None,  # run_fn = runner (mixed units) - engine adapter for the dynamic method, or None for mrm.sim.runner - type Callable | None
    **kw: Any,  # kw = conditions (protocol units) - explicit conditions passed to the named measurement - type Any
) -> ReplicaResult:  # return = codes (codes) - median over dies of the requested heater-code statistic, with hypothesis variants - type ReplicaResult
    # a is the target's replica arguments merged with the caller's keywords.
    a = _helper_replica_args(target, kw)
    output = a.get("output")
    agg = a.get("aggressor")
    # the ambient protocol (VAL-6) gives `t_c` and no aggressor.
    ambient = agg is None and a.get("t_c") is not None
    # without an explicit output, the protocol selects its statistic.
    if output is None:
        # the ambient protocol reports the excursion and the aggressor protocol the swing.
        output = "excursion" if ambient else "swing"
    # a set-valued target is read as `lane_offsets` (CAL-9b).
    if output == "lane_offsets" or (target is not None and getattr(target, "kind", None) == "set"):
        output = "lane_offsets"
    n_dies = int(a.get("n_dies", 8))
    mode = a.get("setpoint", "half_max")
    # setpoint='hypothesis' uses the default half_max on the hot side.
    mode = "half_max" if mode == "hypothesis" else mode
    cfg0, pp0 = assembly_resolved_plant(plant)
    # bias is the scenario's DC bias in V unless `bias_v` is given.
    bias = float(a.get("bias_v", _helper_scenario_bias(cfg0)))
    # None stands for the plant's own driver law.
    laws = [None]
    # driver_mode='hypothesis' adds every driver law as a variant - choices come from a Config.
    if cfg0 is not None and a.get("driver_mode", "hypothesis") == "hypothesis":
        # append the choice names of the heater.driver_mode hypothesis.
        laws += list(_helper_hypothesis_choices(cfg0, "heater.driver_mode"))
    # None stands for the plant's own full scale.
    fs_vals = [None]
    # own_law is the name of the plant's driver law.
    own_law = {v: k for k, v in electrical.DRIVER_LAWS.items()}[StaticRing(pp0).law]
    # dac_full_scale='hypothesis' adds the full-scale range ends of the primary law - the range comes from a Config.
    if cfg0 is not None and a.get("dac_full_scale") == "hypothesis":
        leaf = cfg0.leaves.get(_FULL_SCALE_KEY[own_law])
        # only an entry with a range tuple gives the two ends.
        if leaf is not None and isinstance(leaf.range, tuple):
            # append the low and high ends of the range.
            fs_vals += [float(leaf.range[0]), float(leaf.range[1])]

    # physics_hypothesis_codes evaluates this protocol for one driver law, full scale, aggressor model and variation.
    physics_hypothesis_codes = functools.partial(_physics_hypothesis_codes, a, cfg0, pp0, n_dies, own_law, ambient, agg,
                                                 bias, mode, output)
    # `method='dynamic'` (ambient protocol only) runs the locks through `run_fn`.
    if method == "dynamic":
        # the aggressor protocol is blocked - its 130.7 ms periods need the engine.
        if not ambient:
            raise ReplicaBlocked("the dynamic aggressor protocol needs the engine (130.7 ms periods); use the "
                                 "quasi-static method or run it through mrm.sim")
        # the dynamic ambient step is the result of this method.
        return _physics_stabilizer_dynamic(cfg0, pp0, a, run_fn=run_fn, target=target, bias=bias, mode=mode)
    # the primary uses the plant's own driver law and full scale.
    val, info = physics_hypothesis_codes(None, None)
    out = ReplicaResult("stabilizer_code_vs_T", val, _helper_target_unit(target, "codes"),
                        target_id=getattr(target, "id", None),
                        detail={"primary": info})
    # with_variants=False keeps only the primary hypothesis.
    if not a.get("with_variants", True):
        laws, fs_vals = laws[:1], fs_vals[:1]
    # Variants - every driver law (`driver_mode: hypothesis`).
    for law in laws[1:]:
        # the law the primary already used adds no variant.
        if law == info.get("law"):
            continue
        # v is the variant value and i is its detail.
        v, i = physics_hypothesis_codes(law, None)
        out.variants[f"driver_mode={law}"] = v
        out.detail[f"driver_mode={law}"] = {k: i[k] for k in i if k != "per_die"}
    # the full-scale range ends of the primary law (`dac_full_scale: hypothesis`).
    for fs in fs_vals[1:]:
        v, i = physics_hypothesis_codes(None, fs)
        out.variants[f"{_FULL_SCALE_KEY[own_law]}={fs}"] = v
    # `aggressor_model=uniform` applies only to the aggressor protocol.
    if not ambient and a.get("with_variants", True):
        v, i = physics_hypothesis_codes(None, None, uniform=True)
        out.variants["aggressor_model=uniform"] = v
    # the nominal die needs a Config to re-load with variation off.
    if cfg0 is not None and a.get("with_variants", True):
        v, i = physics_hypothesis_codes(None, None, variation="off")
        out.variants["variation=off (nominal die)"] = v
        # the detail lists the read-outs first and the per-die statistics last.
        out.detail["variation=off (nominal die)"] = {k: i[k] for k in i if k != "per_die"} | {"per_die": i["per_die"]}
    # the ambient protocol records no aggressor.
    out.conditions = {**_packing_plant_record(cfg0, pp0), "method": "quasi_static", "output": output, "n_dies": n_dies,
                      "variation": "sample (device seeds 0..n_dies-1)", "uncertainty": "nominal",
                      "setpoint": mode, "bias_v": bias, "driver_law": info.get("law"),
                      "aggressor": None if ambient else "A1 slide-10 (rectified sine), calibrated on each die's ROM",
                      "referencing": a.get("referencing", "resonance"), "statistic": "median over dies",
                      "laser": "every TX line on at the preset chip-input power, filtered along the bus by the "
                               "rings upstream (single forward pass); each ring locks its own line, the others "
                               "heat it and leak into its drop monitor"}
    return out


# step ambient temperature and measure the settled change in heater code.
# a['t_c'] gives the initial and final stage temperatures in degC.
# step at half of duration_s, in s.
# use median codes before and after the step.
# return the mean change across lanes of world 0 in codes.
def _physics_stabilizer_dynamic(
    cfg: Any,  # cfg = config (mixed units) - loaded configuration passed to the runner, or None for a realized bank - type Config or None
    pp: PlantParams,  # pp = bank (mixed units) - realized devices whose rings are locked - type PlantParams
    a: Mapping,  # a = args (protocol units) - merged replica arguments with t_c in degC and optional duration_s in s - type Mapping
    *,
    run_fn: Callable[[LockRunRequest], Mapping[str, np.ndarray]] | None,  # run_fn = runner (mixed units) - engine adapter, or None for mrm.sim.runner - type Callable | None
    target: Target | None,  # target = measurement (target units) - target whose id and unit are reported, or None - type Target | None
    bias: float,  # bias = bias (V) - DC reverse bias - type float scalar
    mode: str,  # mode = rule (1) - lock rule of StaticRing.physics_lock - type str scalar
) -> ReplicaResult:  # return = excursion (codes) - mean settled code change across lanes of world 0, with the quasi-static variant - type ReplicaResult
    from mrm.scenarios.generators import Scenario, assembly_constant, assembly_step
    # tl and thi are the initial and final stage temperatures in degC.
    tl, thi = [float(x) for x in a["t_c"]]
    # dur is the run duration in s, 2 ms by default.
    dur = float(a.get("duration_s", 2e-3))
    # hold the base at tl, then step it by thi - tl at half of duration_s.
    sc = Scenario(name="ambient_step", components=(
        assembly_constant("thermal.t_base_k", tl + T0_K, absolute=True), assembly_step("thermal.t_base_k", 0.5 * dur, thi - tl)))
    # run the locks from the base in K at tl.
    tr = _physics_dynamic_lock(cfg, pp, mode, bias=bias, t_base=tl + T0_K, run_fn=run_fn, scenario=sc, duration_s=dur)
    # t is the recorded time in s.
    t = tr["t_s"]
    # c is the recorded heater code of every world and ring.
    c = tr["heater_code"]
    # lo is the median code between 0.3 and 0.5 of the duration, before the step.
    lo = np.median(c[(t > 0.3 * dur) & (t < 0.5 * dur)], axis=0)
    # hi is the median code after 0.85 of the duration, after the step.
    hi = np.median(c[t > 0.85 * dur], axis=0)
    # exc is the code change before minus after the step of each lane of world 0.
    exc = (lo - hi)[0]
    # the quasi-static codes of world 0 at the initial temperature, with each order acquired there.
    qs_lo = _solver_bank_codes(pp, 0, t_base=tl + T0_K, bias=bias, mode=mode, t_order_base=tl + T0_K)["codes"][0]
    # the quasi-static codes at the final temperature, holding the order acquired at the initial temperature.
    qs_hi = _solver_bank_codes(pp, 0, t_base=thi + T0_K, bias=bias, mode=mode, t_order_base=tl + T0_K)["codes"][0]
    # the mean change across lanes, with the quasi-static mean change as a variant.
    out = ReplicaResult("stabilizer_code_vs_T", float(np.mean(exc)), _helper_target_unit(target, "codes"),
                        target_id=getattr(target, "id", None),
                        variants={"quasi_static": float(np.mean(qs_lo - qs_hi))},
                        detail={"dynamic_per_lane": exc.tolist(), "quasi_static_per_lane": (qs_lo - qs_hi).tolist()})
    out.conditions = {**_packing_plant_record(cfg, pp), "method": "dynamic", "t_c": [tl, thi], "duration_s": dur,
                      "setpoint": mode, "bias_v": bias}
    return out


# Replica - bistability (slow heater sweeps at power)
# a jump is a step in T between consecutive drive steps larger than a quarter linewidth
# (drive at the largest step of ring temperature tt along drive sequence seq, that step in K).
# the drive is nan when the step is not larger than a quarter linewidth (no jump).
# physics_bistability_sweep locates the up and down fold jumps with it.
# axes - S = drive steps.
def _physics_largest_jump(
    tt: np.ndarray,  # tt = T (K) - ring temperature at each drive step - type float64 ndarray, shape (S,)
    seq: np.ndarray,  # seq = u (drive units) - drive sequence of the sweep - type float64 ndarray, shape (S,)
    w: float,  # w = width (K) - loaded linewidth in ring-temperature units at resonance - type float scalar
) -> tuple[
    float,  # return[0] = u_jump (drive units) - drive at the largest step, or nan without a jump - type float scalar
    float,  # return[1] = step (K) - size of the largest step - type float scalar
]:
    # dt is the absolute temperature step in K between consecutive drive steps.
    dt = np.abs(np.diff(tt))
    # k is the index of the largest step.
    k = int(np.argmax(dt))
    # the jump drive is the midpoint of the two drives around the step.
    return (float(0.5 * (seq[k] + seq[k + 1])), float(dt[k])) if dt[k] > 0.25 * w else (math.nan, float(dt[k]))


# Bistability - slow heater sweeps up and down at power, with the laser parked at the line.
# no target file uses it yet.
# it is a verification protocol for the self-heating bistability (the thermal triangle and its fold jumps).
# it is listed in targets_io.REPLICA_NAMES, so it is registered.
# CW at `bias_v` (V), base `t_c` (degC - default the reference temperature), `p_in_dbm` - dBm, `"preset"` (default - the preset's line power at the ring) or None for P_in -> 0.
# the quasi-static branch is followed in both directions and the jumps (folds) are located.
# value - {"jump_up_u", "jump_down_u", "hysteresis_u", "hysteresis_codes", "hysteresis_mw", "bistable"}, with u the normalized drive of the plant's driver law (codes through the realized DAC).
# the detail carries both traces.
def physics_bistability_sweep(
    plant: Any,  # plant = device (mixed units) - preset, Config or realized bank to measure - type Any
    target: Target | None = None,  # target = measurement (target units) - registered protocol, measurement conditions and published tolerance, or None - type Target | None
    *,
    ring: int = 0,  # ring = ring (1) - index of the ring under test - type int scalar
    **kw: Any,  # kw = conditions (protocol units) - explicit conditions passed to the named measurement - type Any
) -> ReplicaResult:  # return = jumps (mixed units) - jump drives and hysteresis in drive, codes and mW, and whether the ring is bistable - type ReplicaResult
    # a is the target's replica arguments merged with the caller's keywords.
    a = _helper_replica_args(target, kw)
    cfg, pp = assembly_resolved_plant(plant)
    # r is the ring under test.
    r = StaticRing(pp, n=ring)
    p_spec = a.get("p_in_dbm", "preset")
    # p_in is the line power at the ring in W - the preset's by default, otherwise from dBm, with None meaning P_in -> 0.
    p_in = r.p_line_w if p_spec == "preset" else _physics_dbm_to_w(p_spec)
    # v is the CW reverse bias in V.
    v = float(a.get("bias_v", 0.0))
    # tb is the base temperature in K.
    tb = _helper_t_base_k(a, r)
    lam = r.lam_line
    # t_r is the ring temperature in K for exact resonance on the line.
    t_r = r.solver_t_res(lam, v)
    # w is the loaded linewidth in K at that temperature.
    w = r.physics_linewidth_k(t_r)
    # the grid top passes the hot branch - resonance plus the self-heating rise Z_or P_in plus 8 linewidths.
    t_top = t_r + r.z["or"] * p_in + 8 * w
    # n_grid keeps at least 60 grid points per linewidth.
    n_grid = max(int(a.get("n_grid", 6001)), int((t_top - tb) / (w / 60.0)))
    tg = np.linspace(tb - 1.0, t_top, n_grid)            # from the heater-off ring to past the hot branch
    # st is the heat balance on the grid with the laser parked at the line, CW at v.
    st = r.physics_state_grid(lam, tg, t_base=tb, p_in_w=p_in, v_lo=v)
    # u_t is the required drive at each grid temperature.
    u_t = st["u"][:, 0]
    # u_hi is the largest required drive on the grid.
    u_hi = float(np.max(u_t))
    # us is the drive sweep from 0 to the largest required drive, capped at full scale 1 except for bench_voltage.
    us = np.linspace(0.0, min(u_hi, 1.0 if r.law != -1 else u_hi), int(a.get("n_steps", 2001)))
    trace = {}
    # the quasi-static branch is followed in both directions.
    for d, seq in (("up", us), ("down", us[::-1])):
        # the up sweep starts at the cold grid edge, the down sweep at the hot edge.
        i_prev = 0.0 if d == "up" else float(tg.size - 1)
        tt = np.zeros(seq.size)
        # each drive step starts its walk from the previous root.
        for k, u0 in enumerate(seq):
            # g = u_0 - u(T), so the root is the ring temperature at fixed drive u0.
            tt[k], i_prev, _ = _solver_relax(tg, u0 - u_t, i_prev)
        trace[d] = tt
    # ju and du are the up-sweep jump drive and step, jd and dd those of the down sweep.
    ju, du = _physics_largest_jump(trace["up"], us, w)
    jd, dd = _physics_largest_jump(trace["down"], us[::-1], w)
    # bistable when both sweeps jump and the up jump comes at a higher drive than the down jump.
    bistable = bool(math.isfinite(ju) and math.isfinite(jd) and ju > jd)
    # hysteresis in drive, zero when the ring is not bistable.
    hyst_u = (ju - jd) if bistable else 0.0
    # hysteresis in codes through the realized DAC, zero when not bistable.
    hyst_codes = float(r.physics_u_to_code(ju) - r.physics_u_to_code(jd)) if bistable else 0.0
    # hysteresis in heater power at the base temperature, converted from W to mW, zero when not bistable.
    hyst_mw = float((r.physics_power_from_u([ju], tb)[0] - r.physics_power_from_u([jd], tb)[0]) * 1e3) if bistable else 0.0
    val = {"jump_up_u": ju, "jump_down_u": jd, "hysteresis_u": hyst_u, "hysteresis_codes": hyst_codes,
           "hysteresis_mw": hyst_mw, "bistable": bistable}
    from mrm.plant.selfheat import physics_lorentzian_bistability_ratio
    # o is the optics at exact resonance on the line.
    o = r.physics_optics(lam, [t_r], None, v)
    # bistability ratio with G_sh = s(T_r) Z_or in m/W, P_peak = P_in A_0 on resonance and FWHM = lambda / Q_L in m.
    ratio = float(physics_lorentzian_bistability_ratio(r.physics_s_at(t_r) * r.z["or"], p_in * float(o["abs0"][0, 0]),
                                    r.lam_res / r.q_loaded))
    # the detail keeps every 20th sweep point, temperatures converted from K to degC.
    out = ReplicaResult("bistability_sweep", val, "1", target_id=getattr(target, "id", None),
                        detail={"drive_u": us.tolist()[::20], "t_up_c": (trace["up"][::20] - T0_K).tolist(),
                                "t_down_c": (trace["down"][::-1][::20] - T0_K).tolist(), "jump_up_k": du,
                                "jump_down_k": dd, "bistability_ratio": ratio})
    # the base temperature is recorded in degC.
    out.conditions = {**_packing_plant_record(cfg, pp), "ring": ring, "p_in_w": p_in, "bias_v": v, "t_base_c": tb - T0_K,
                      "laser": "parked at the ring's line, CW", "sweep": "slow heater drive up then down"}
    return out
