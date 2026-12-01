# Repeat heater-code and temperature stabilization measurements under the specified drive.
from __future__ import annotations

import math
import numpy as np
from mrm.plant import electrical
from mrm.units import T0_K

from mrm.validation.measurements.aggressor import _physics_aggressor_rises, _assembly_calibrated_aggressor
from mrm.validation.measurements.inputs import (
    ReplicaBlocked, ReplicaResult, _FULL_SCALE_KEY, _helper_hypothesis_choices, _packing_plant_record, _helper_replica_args,
    _helper_target_unit, assembly_resolved_plant,
)
from mrm.validation.measurements.operating_point import _solver_bank_codes, _helper_code_stats, _helper_median_stats
from mrm.validation.measurements.spectrum import _physics_dbm_to_w, _solver_relax, _helper_t_base_k
from mrm.validation.measurements.static_ring import StaticRing
from mrm.validation.measurements.tracking import _physics_dynamic_lock, _helper_scenario_bias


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
    plant,
    target=None,
    *,
    method: str = "quasi_static",
    run_fn=None,
    **kw,
) -> ReplicaResult:
    a = _helper_replica_args(target, kw)
    output = a.get("output")
    agg = a.get("aggressor")
    ambient = agg is None and a.get("t_c") is not None
    if output is None:
        output = "excursion" if ambient else "swing"
    if output == "lane_offsets" or (target is not None and getattr(target, "kind", None) == "set"):
        output = "lane_offsets"
    n_dies = int(a.get("n_dies", 8))
    mode = a.get("setpoint", "half_max")
    mode = "half_max" if mode == "hypothesis" else mode
    cfg0, pp0 = assembly_resolved_plant(plant)
    bias = float(a.get("bias_v", _helper_scenario_bias(cfg0)))
    laws = [None]
    if cfg0 is not None and a.get("driver_mode", "hypothesis") == "hypothesis":
        laws += list(_helper_hypothesis_choices(cfg0, "heater.driver_mode"))
    fs_vals = [None]
    own_law = {v: k for k, v in electrical.DRIVER_LAWS.items()}[StaticRing(pp0).law]
    if cfg0 is not None and a.get("dac_full_scale") == "hypothesis":
        leaf = cfg0.leaves.get(_FULL_SCALE_KEY[own_law])
        if leaf is not None and isinstance(leaf.range, tuple):
            fs_vals += [float(leaf.range[0]), float(leaf.range[1])]

    # (value, detail) for one hypothesis - driver law `law` and DAC full scale `fs` (None - the plant's), `uniform` - the victim's aggressor rise on every ring, `variation` - die variation (`sample` or `off`).
    def physics_hypothesis_codes(
        law,
        fs,
        uniform=False,
        variation="sample",
    ):
        alts = {"uncertainty.heater.driver_mode": law} if law else {}
        ov = {_FULL_SCALE_KEY[law or own_law]: fs} if fs is not None else {}
        if cfg0 is None:
            pp = pp0
        else:
            _, pp = assembly_resolved_plant(cfg0, batch=n_dies if variation == "sample" else 1, uncertainty="nominal",
                                  variation=variation, seeds={"device": int(a.get("seed", 0)), "uncertainty": 0},
                                  alts=alts, overrides=ov)
        stats, info = [], {}
        if ambient:
            tl, thi = [float(x) + T0_K for x in a["t_c"]]
            for b in range(pp.batch):
                # one order per ring, acquired at the cold end and held over the sweep (an order hop would show as an infeasible code at the hot end, not as a smaller excursion)
                cl = _solver_bank_codes(pp, b, t_base=tl, bias=bias, mode=mode, t_order_base=tl)
                ch = _solver_bank_codes(pp, b, t_base=thi, bias=bias, mode=mode, t_order_base=tl)
                exc = cl["codes"][0] - ch["codes"][0]
                stats.append({"excursion": float(np.mean(exc)), "per_lane": exc.tolist(),
                              "infeasible": bool(np.any(cl["infeasible"]) or np.any(ch["infeasible"]))})
            info["law"] = cl["law"]
        else:
            if agg not in (None, "CAL-13a", "a1"):
                raise ValueError(f"unknown aggressor {agg!r} (CAL-13a / a1)")
            sc, cw, site = _assembly_calibrated_aggressor(pp, which="a1", referencing=a.get("referencing", "resonance"))
            ris = _physics_aggressor_rises(pp, cw)
            t_base = float(sc.defaults.get("thermal.t_base_k", 298.15))
            n_inf = 0
            for b in range(pp.batch):
                ar, ah = ris["ring"][:, b, :], ris["heater"][:, b, :]
                if uniform:
                    ar = np.repeat(ar[:, :1], pp.n_rings, axis=1)
                    ah = np.repeat(ah[:, :1], pp.n_rings, axis=1)
                bc = _solver_bank_codes(pp, b, t_base=t_base, bias=bias, mode=mode, agg_r=ar, agg_h=ah)
                n_inf += int(np.sum(bc["infeasible"]))
                stats.append(_helper_code_stats(bc["codes"]))
            info.update(law=bc["law"], victim_rise_k=[float(ris["ring"][:, :, 0].min()),
                                                      float(ris["ring"][:, :, 0].max())],
                        lane_rise_k=np.max(ris["ring"][:, 0, :], axis=0).tolist(), infeasible_samples=n_inf,
                        calibration_residual_rms_k=np.asarray(cw.residual_rms_k).tolist(),
                        peak_power_mw=(np.asarray(cw.physics_peak_power_w) * 1e3).tolist(), t_base_c=t_base - T0_K)
        return (
            _helper_median_stats(stats, output),
            {"per_die": stats, **info},
        )

    if method == "dynamic":
        if not ambient:
            raise ReplicaBlocked("the dynamic aggressor protocol needs the engine (130.7 ms periods); use the "
                                 "quasi-static method or run it through mrm.sim")
        return _physics_stabilizer_dynamic(cfg0, pp0, a, run_fn=run_fn, target=target, bias=bias, mode=mode)
    val, info = physics_hypothesis_codes(None, None)
    out = ReplicaResult("stabilizer_code_vs_T", val, _helper_target_unit(target, "codes"),
                        target_id=getattr(target, "id", None),
                        detail={"primary": info})
    if not a.get("with_variants", True):
        laws, fs_vals = laws[:1], fs_vals[:1]
    for law in laws[1:]:
        if law == info.get("law"):
            continue
        v, i = physics_hypothesis_codes(law, None)
        out.variants[f"driver_mode={law}"] = v
        out.detail[f"driver_mode={law}"] = {k: i[k] for k in i if k != "per_die"}
    for fs in fs_vals[1:]:
        v, i = physics_hypothesis_codes(None, fs)
        out.variants[f"{_FULL_SCALE_KEY[own_law]}={fs}"] = v
    if not ambient and a.get("with_variants", True):
        v, i = physics_hypothesis_codes(None, None, uniform=True)
        out.variants["aggressor_model=uniform"] = v
    if cfg0 is not None and a.get("with_variants", True):
        v, i = physics_hypothesis_codes(None, None, variation="off")
        out.variants["variation=off (nominal die)"] = v
        out.detail["variation=off (nominal die)"] = {k: i[k] for k in i if k != "per_die"} | {"per_die": i["per_die"]}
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
    cfg,
    pp,
    a,
    *,
    run_fn,
    target,
    bias: float,
    mode: str,
) -> ReplicaResult:
    from mrm.scenarios.generators import Scenario, assembly_constant, assembly_step
    tl, thi = [float(x) for x in a["t_c"]]
    dur = float(a.get("duration_s", 2e-3))
    sc = Scenario(name="ambient_step", components=(
        assembly_constant("thermal.t_base_k", tl + T0_K, absolute=True), assembly_step("thermal.t_base_k", 0.5 * dur, thi - tl)))
    tr = _physics_dynamic_lock(cfg, pp, mode, bias=bias, t_base=tl + T0_K, run_fn=run_fn, scenario=sc, duration_s=dur)
    t = tr["t_s"]
    c = tr["heater_code"]
    lo = np.median(c[(t > 0.3 * dur) & (t < 0.5 * dur)], axis=0)
    hi = np.median(c[t > 0.85 * dur], axis=0)
    exc = (lo - hi)[0]
    qs_lo = _solver_bank_codes(pp, 0, t_base=tl + T0_K, bias=bias, mode=mode, t_order_base=tl + T0_K)["codes"][0]
    qs_hi = _solver_bank_codes(pp, 0, t_base=thi + T0_K, bias=bias, mode=mode, t_order_base=tl + T0_K)["codes"][0]
    out = ReplicaResult("stabilizer_code_vs_T", float(np.mean(exc)), _helper_target_unit(target, "codes"),
                        target_id=getattr(target, "id", None),
                        variants={"quasi_static": float(np.mean(qs_lo - qs_hi))},
                        detail={"dynamic_per_lane": exc.tolist(), "quasi_static_per_lane": (qs_lo - qs_hi).tolist()})
    out.conditions = {**_packing_plant_record(cfg, pp), "method": "dynamic", "t_c": [tl, thi], "duration_s": dur,
                      "setpoint": mode, "bias_v": bias}
    return out


# Replica - bistability (slow heater sweeps at power)
# Bistability - slow heater sweeps up and down at power, with the laser parked at the line.
# no target file uses it yet.
# it is a verification protocol for the self-heating bistability (the thermal triangle and its fold jumps).
# it is listed in targets_io.REPLICA_NAMES, so it is registered.
# CW at `bias_v` (V), base `t_c` (degC - default the reference temperature), `p_in_dbm` - dBm, `"preset"` (default - the preset's line power at the ring) or None for P_in -> 0.
# the quasi-static branch is followed in both directions and the jumps (folds) are located.
# value - {"jump_up_u", "jump_down_u", "hysteresis_u", "hysteresis_codes", "hysteresis_mw", "bistable"}, with u the normalized drive of the plant's driver law (codes through the realized DAC).
# the detail carries both traces.
def physics_bistability_sweep(
    plant,
    target=None,
    *,
    ring: int = 0,
    **kw,
) -> ReplicaResult:
    a = _helper_replica_args(target, kw)
    cfg, pp = assembly_resolved_plant(plant)
    r = StaticRing(pp, n=ring)
    p_spec = a.get("p_in_dbm", "preset")
    p_in = r.p_line_w if p_spec == "preset" else _physics_dbm_to_w(p_spec)
    v = float(a.get("bias_v", 0.0))
    tb = _helper_t_base_k(a, r)
    lam = r.lam_line
    t_r = r.solver_t_res(lam, v)
    w = r.physics_linewidth_k(t_r)
    t_top = t_r + r.z["or"] * p_in + 8 * w
    n_grid = max(int(a.get("n_grid", 6001)), int((t_top - tb) / (w / 60.0)))
    tg = np.linspace(tb - 1.0, t_top, n_grid)            # from the heater-off ring to past the hot branch
    st = r.physics_state_grid(lam, tg, t_base=tb, p_in_w=p_in, v_lo=v)
    u_t = st["u"][:, 0]
    u_hi = float(np.max(u_t))
    us = np.linspace(0.0, min(u_hi, 1.0 if r.law != -1 else u_hi), int(a.get("n_steps", 2001)))
    trace = {}
    for d, seq in (("up", us), ("down", us[::-1])):
        i_prev = 0.0 if d == "up" else float(tg.size - 1)
        tt = np.zeros(seq.size)
        for k, u0 in enumerate(seq):
            tt[k], i_prev, _ = _solver_relax(tg, u0 - u_t, i_prev)
        trace[d] = tt
    # a jump is a step in T between consecutive drive steps larger than a quarter linewidth
    # (drive at the largest step of ring temperature tt along drive sequence seq, that step in K).
    # the drive is nan when the step is not larger than a quarter linewidth (no jump).
    def physics_largest_jump(
        tt,
        seq,
    ) -> tuple[
        float,
        float,
    ]:
        dt = np.abs(np.diff(tt))
        k = int(np.argmax(dt))
        return (float(0.5 * (seq[k] + seq[k + 1])), float(dt[k])) if dt[k] > 0.25 * w else (math.nan, float(dt[k]))
    ju, du = physics_largest_jump(trace["up"], us)
    jd, dd = physics_largest_jump(trace["down"], us[::-1])
    bistable = bool(math.isfinite(ju) and math.isfinite(jd) and ju > jd)
    hyst_u = (ju - jd) if bistable else 0.0
    hyst_codes = float(r.physics_u_to_code(ju) - r.physics_u_to_code(jd)) if bistable else 0.0
    hyst_mw = float((r.physics_power_from_u([ju], tb)[0] - r.physics_power_from_u([jd], tb)[0]) * 1e3) if bistable else 0.0
    val = {"jump_up_u": ju, "jump_down_u": jd, "hysteresis_u": hyst_u, "hysteresis_codes": hyst_codes,
           "hysteresis_mw": hyst_mw, "bistable": bistable}
    from mrm.plant.selfheat import physics_lorentzian_bistability_ratio
    o = r.physics_optics(lam, [t_r], None, v)
    ratio = float(physics_lorentzian_bistability_ratio(r.physics_s_at(t_r) * r.z["or"], p_in * float(o["abs0"][0, 0]),
                                    r.lam_res / r.q_loaded))
    out = ReplicaResult("bistability_sweep", val, "1", target_id=getattr(target, "id", None),
                        detail={"drive_u": us.tolist()[::20], "t_up_c": (trace["up"][::20] - T0_K).tolist(),
                                "t_down_c": (trace["down"][::-1][::20] - T0_K).tolist(), "jump_up_k": du,
                                "jump_down_k": dd, "bistability_ratio": ratio})
    out.conditions = {**_packing_plant_record(cfg, pp), "ring": ring, "p_in_w": p_in, "bias_v": v, "t_base_c": tb - T0_K,
                      "laser": "parked at the ring's line, CW", "sweep": "slow heater drive up then down"}
    return out
