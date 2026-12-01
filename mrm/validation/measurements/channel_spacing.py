# Measure a neighboring channel during heating and compare successive resonance orders.
from __future__ import annotations

import math
import numpy as np
from mrm.plant import optics
from mrm.plant import phase
from mrm.units import C0
from mrm.units import T0_K

from mrm.validation.measurements.aggressor import _helper_aggressor_site, _assembly_calibrated_aggressor
from mrm.validation.measurements.bank import physics_bank_gains
from mrm.validation.measurements.inputs import (
    ReplicaResult, _packing_plant_record, _helper_replica_args, _helper_target_unit, assembly_resolved_plant,
)
from mrm.validation.measurements.operating_point import _solver_bank_codes
from mrm.validation.measurements.static_ring import StaticRing, _physics_fsr_m


# Replica - aggressor trajectory in resonance units (CAL-13a/b)
# the victim ring's aggressor-only response over one period, converted to the printed degC.
# the response is an exact FOH simulation of the victim's Foster response in periodic steady state (mrm.scenarios.calibrate.physics_foster_power_trace), independent of the calibration's own response matrix.
# Conversion -
# resonance referencing y = T_base + shift / s_ref, with the model's R1 law from the ring's starting temperature -
# temperature referencing y = T_base + thermometer_fraction x rise.
# returns t_s, y_c (degC), rise_k and t_start_k.
def _physics_victim_trajectory_c(
    pp,
    cw,
    target_obj,
    *,
    victim: int = 0,
    ring_t0: str = "lock",
    n_periods: int = 4,
    n_samples: int = 512,
) -> dict:
    from mrm.scenarios.calibrate import assembly_heater_responses, physics_shift_from_ring_rise, physics_foster_power_trace
    site = _helper_aggressor_site(pp)
    resp = assembly_heater_responses(pp.thermal.system, victim_ring=victim, site=site)[0]
    P = float(cw.period_s)
    h = P / n_samples
    t = np.arange(n_periods * n_samples + 1) * h
    rise, _ = physics_foster_power_trace(resp, cw.physics_knot_power_at_time(t, b=0), h)
    tl = t[-(n_samples + 1):-1] - (n_periods - 1) * P
    x = rise[-(n_samples + 1):-1]
    tt = pp.thermal
    t_start = float(np.asarray(tt.t_ring_lock_k)[0, victim]) if ring_t0 == "lock" else target_obj.t_base_k
    if target_obj.units == "resonance":
        sh = physics_shift_from_ring_rise(x, s0_m_per_k=float(np.asarray(tt.dlambda_dt_s0_m_per_k)[0, victim]),
                                 beta_per_k=float(np.asarray(tt.dlambda_dt_beta_per_k)[0, 0]),
                                 t_ref_k=float(np.asarray(tt.dlambda_dt_t0_k)[0, 0]), t_base_k=t_start)
        y = target_obj.t_base_k - T0_K + sh / target_obj.s_ref_m_per_k
    else:
        y = target_obj.t_base_k - T0_K + target_obj.thermometer_fraction * x
    return {"t_s": tl, "y_c": y, "rise_k": x, "t_start_k": t_start}


# CAL-13a/b (aggressor trajectory) - the aggressor of mrm.scenarios, calibrated on the plant's ROM, then simulated independently through the victim's Foster response in periodic steady state (t = 0 at the cusp).
# the aggressor is A1 (slide 10) or A2 (808 degC/s).
# the calibration is the scenario's own step, as the engine runs it.
# the default referencing is `resonance` with 85.86 pm/K (`mrm.scenarios.calibrate.LM_DLAMBDA_DT_M_PER_K`).
# CAL-13a - {"t_s", "y"} over one period, y in the printed degC (resonance referencing - base + model resonance shift / 85.86 pm/K).
# CAL-13b (`interpretation` present) - the printed-rate equivalent of the simulated trajectory.
# `delta_t_per_period` = (max - min) / period - `one_sided_sawtooth` = (max - min) / rise time.
# the other readings and interpretations are variants.
def physics_aggressor_trajectory(
    plant,
    target=None,
    **kw,
) -> ReplicaResult:
    a = _helper_replica_args(target, kw)
    cfg, pp = assembly_resolved_plant(plant)
    ref = a.get("referencing", "resonance")
    if "interpretation" not in a:
        wf = a.get("waveform", "rectified_sine")
        sc, cw, site = _assembly_calibrated_aggressor(pp, which="a1", referencing=ref, waveform=wf)
        tgt = sc.aggressors[0].target
        tr = _physics_victim_trajectory_c(pp, cw, tgt)
        val = {"t_s": tr["t_s"].tolist(), "y": tr["y_c"].tolist()}
        from mrm.validation.targets_io import physics_rectified_sine
        p = (getattr(target, "value", None) or {}).get("params", {"t_max_c": 113.6, "delta_t_k": 88.5,
                                                                  "period_s": 0.1307})
        rms = float(np.sqrt(np.mean((tr["y_c"] - physics_rectified_sine(tr["t_s"], p["t_max_c"], p["delta_t_k"],
                                                                 p["period_s"])) ** 2)))
        out = ReplicaResult("aggressor_trajectory", val, _helper_target_unit(target, "c"),
                            target_id=getattr(target, "id", None),
                            detail={"rms_vs_target_c": rms, "victim_rise_k": [float(tr["rise_k"].min()),
                                                                              float(tr["rise_k"].max())],
                                    "calibration_residual_rms_k": np.asarray(cw.residual_rms_k).tolist(),
                                    "peak_power_mw": float(np.asarray(cw.physics_peak_power_w)[0] * 1e3),
                                    "mean_power_mw": float(np.asarray(cw.physics_mean_power_w)[0] * 1e3)})
        out.conditions = {**_packing_plant_record(cfg, pp), "aggressor": "A1 slide-10", "waveform": wf, "referencing": ref,
                          "s_ref_pm_per_k": tgt.s_ref_m_per_k * 1e12,
                          "ring_t0": "lock temperature (ring.thermal.t_ring_lock_c)",
                          "window": "one period in periodic steady state, t = 0 at the cusp", "site": site}
        out.notes.append("CAL-13a is a scenario calibration: the power waveform is fitted to this target by "
                         "mrm.scenarios, so the residual measures the calibration (and the waveform family), not a "
                         "prediction")
        return out
    interps = a["interpretation"]
    interps = [interps] if isinstance(interps, str) else list(interps)
    readings = a.get("waveform", ["rectified_sine", "symmetric_triangle"])
    readings = [readings] if isinstance(readings, str) else list(readings)
    res = {}
    for it in interps:
        rds = ["one_sided_sawtooth"] if it == "one_sided_sawtooth" else readings
        for rd in rds:
            sc, cw, _ = _assembly_calibrated_aggressor(pp, which="a2", referencing=ref, reading=rd)
            tgt = sc.aggressors[0].target
            tr = _physics_victim_trajectory_c(pp, cw, tgt)
            y, t = tr["y_c"], tr["t_s"]
            if it == "delta_t_per_period":
                rate = (y.max() - y.min()) / float(cw.period_s)
            else:
                i0, i1 = int(np.argmin(y)), int(np.argmax(y))
                dt_ = (t[i1] - t[i0]) % float(cw.period_s)
                rate = (y.max() - y.min()) / dt_ if dt_ > 0 else math.nan
            res[f"{it}/{rd}"] = float(rate)
    primary = f"{interps[0]}/{'one_sided_sawtooth' if interps[0] == 'one_sided_sawtooth' else 'symmetric_triangle'}"
    if primary not in res:
        primary = next(iter(res))
    out = ReplicaResult("aggressor_trajectory", res[primary], _helper_target_unit(target, "k_per_s"),
                        target_id=getattr(target, "id", None), variants={k: v for k, v in res.items() if k != primary})
    out.conditions = {**_packing_plant_record(cfg, pp), "aggressor": "A2 808 degC/s", "primary": primary, "referencing": ref}
    out.notes.append("a scenario calibration (the A2 power is fitted to each reading); the one-sided sawtooth cannot "
                     "be followed by a heater, so its residual is large by construction")
    return out


# Replicas - bounds
# BND-1 (adjacent orders) - how close the other resonance orders of each ring come to the other TX lines.
# every ring is locked with its resonance on its own line.
# for every other resonance order inside the TX span (+- 2 FWHM), the replica takes the distance to the nearest other TX line, in units of that order's FWHM (the TCMT linewidth at the order's wavelength, coupling dispersion included).
# the orders come from the cold phase curve of the phase model - the comb translates rigidly.
# the lines are at their realized frequencies.
# Primary - the nominal world, minimum over rings and orders.
# Variant - the minimum over `batch` sampled worlds (uncertainty and variation sampled).
def physics_adjacent_order_penalty(
    plant,
    target=None,
    **kw,
) -> ReplicaResult:
    a = _helper_replica_args(target, kw)

    # (smallest distance in FWHM from another order to another TX line, rows of every order in the span).
    def physics_min_order_distance(pp) -> tuple[
        float,
        list,
    ]:
        rows = []
        best = math.inf
        tx = np.array([d == "tx" for d in pp.laser.direction]) if len(pp.laser.direction) else \
            np.ones(pp.n_lines, bool)
        for b in range(pp.batch):
            f_lines = np.asarray(pp.laser.line_freq_hz)[b]
            ftx = f_lines[tx]
            for n in range(pp.n_rings):
                r = StaticRing(pp, b=b, n=n)
                own = r.line
                lam_own = C0 / f_lines[own]
                delta = lam_own - r.lam_res
                fsr = _physics_fsr_m(r)
                lam_tx = C0 / ftx
                x_lo = lam_tx.min() - delta - 2.5 * fsr
                x_hi = lam_tx.max() - delta + 2.5 * fsr
                x = np.arange(x_lo, x_hi, 0.5e-12)
                M = x.size
                rp = np.ascontiguousarray(r.rp[None, :])
                level_outs = [np.zeros((1, M)) for _ in range(9)]       # phi0 first (see StaticRing.physics_optics())
                pair_outs = [np.zeros((1, 2)) for _ in range(3)]        # shift, cj, rs
                flags = np.zeros(1, np.int8)
                phase.physics_evaluate_ring_optical_inputs(rp, x, np.array([r.t_ref]), np.array([r.t_ref]), np.array([0.0]),
                                      np.array([0.0]), r.grid, *r.junction_tables, *level_outs, *pair_outs, flags)
                phi = level_outs[0][0]
                q = phi / (2 * np.pi)
                m_own = int(round(float(np.interp(r.lam_res, x, q))))
                k = np.flatnonzero(np.diff(np.floor(q)) != 0)
                for i in k:
                    order = int(max(np.floor(q[i]), np.floor(q[i + 1])))
                    if order == m_own:
                        continue
                    xi = x[i] + (order - q[i]) / (q[i + 1] - q[i]) * (x[i + 1] - x[i])
                    lam_o = xi + delta
                    f_o = C0 / lam_o
                    oo = r.physics_optics([lam_o], [r.t_ref], None, 0.0)
                    ki, ke, kd = optics.physics_exact_ring_to_coupled_mode_parameters(oo["k2t"][0, 0], oo["k2d"][0, 0], oo["a0"][0, 0], oo["trt"][0, 0])
                    fwhm = float(ki + ke + kd) / (2 * np.pi)
                    if not (ftx.min() - 2 * fwhm <= f_o <= ftx.max() + 2 * fwhm):
                        continue
                    others = np.delete(f_lines, own)[np.delete(tx, own)]
                    if others.size == 0:
                        continue
                    d = float(np.min(np.abs(others - f_o))) / fwhm
                    rows.append({"b": b, "ring": n, "order_offset": order - m_own, "lam_nm": lam_o * 1e9,
                                 "distance_fwhm": d})
                    best = min(best, d)
        return (
            best,
            rows,
        )
    cfg, pp = assembly_resolved_plant(plant)
    val, rows = physics_min_order_distance(pp)
    out = ReplicaResult("adjacent_order_penalty", float(val) if math.isfinite(val) else 1e9, _helper_target_unit(target, "1"),
                        target_id=getattr(target, "id", None),
                        detail={"rows": sorted(rows, key=lambda r_: r_["distance_fwhm"])[:16],
                                "orders_in_span": len(rows)})
    if not rows:
        out.notes.append("no other order falls inside the TX span +- 2 FWHM (value set to 1e9)")
    B = int(a.get("batch", 32))
    if cfg is not None and B > 1:
        _, pps = assembly_resolved_plant(cfg, batch=B, uncertainty="sample", variation="sample")
        vs, rs = physics_min_order_distance(pps)
        out.variants["sampled_worlds_min"] = float(vs) if math.isfinite(vs) else 1e9
        per_world = {}
        for r_ in rs:
            per_world[r_["b"]] = min(per_world.get(r_["b"], math.inf), r_["distance_fwhm"])
        d = np.array(list(per_world.values()) or [math.inf])
        out.detail["sampled"] = {"batch": B, "fraction_below_2": float(np.mean(d < 2.0)),
                                 "fraction_below_1": float(np.mean(d < 1.0))}
    out.conditions = {**_packing_plant_record(cfg, pp), "lines": "tx bank at realized frequencies", "orders": "all inside span "
                      "+- 2 FWHM", "lock": "resonance on its own line (rigid comb)", "fwhm": "TCMT at each order"}
    return out


# BND-2 (order-hop margin) - the resonance shift that each ring's OWN heater still provides at the hot end, in nm.
# Conditions - base temperature `t_hot_c` (degC), every ring of the bank locked (`lock` - default `oracle` = maximum relOMA, the G26 operating point - variants half_max and peak), NRZ at `bias_v`, each line at the preset's chip-input power.
# the margin is the R1 shift from T_lock - Z_hr,ii P_i to T_lock.
# negative means the heater would have to cool the ring (an order hop or a remap is needed).
# Primary - the worst lane of the nominal world.
# Variant - the worst lane over `n_dies` sampled dies.
# the cold offset is the preset's at its reference temperature (T0 = 25 degC assumed, the target's condition).
def physics_order_hop_margin(
    plant,
    target=None,
    **kw,
) -> ReplicaResult:
    a = _helper_replica_args(target, kw)
    t_hot = float(a.get("t_hot_c", 105.0)) + T0_K
    bias = float(a.get("bias_v", 3.75))
    lock = a.get("lock", "oracle")

    t0 = float(a.get("t0_c", 25.0)) + T0_K

    # Own-heater share of the resonance shift at lock (nm) of every lane of every world, locked in `mode`.
    def physics_own_heater_margins(
        pp,
        mode,
    ) -> np.ndarray:
        out_ = []
        for b in range(pp.batch):
            bc = _solver_bank_codes(pp, b, t_base=t_hot, bias=bias, mode=mode, t_order_base=t0)
            G = physics_bank_gains(pp, b)
            for n in range(pp.n_rings):
                r = StaticRing(pp, b=b, n=n)
                tl = bc["t_lock_k"][n]
                dt = G["hr"][n, n] * bc["p_w"][0, n]
                out_.append(float(r.physics_thermal_shift_m(tl) - r.physics_thermal_shift_m(tl - dt)) * 1e9)
        return np.array(out_)
    cfg, pp = assembly_resolved_plant(plant)
    m = physics_own_heater_margins(pp, lock)
    out = ReplicaResult("order_hop_margin", float(m.min()), _helper_target_unit(target, "nm"),
                        target_id=getattr(target, "id", None), detail={"per_lane_nm": m.tolist()})
    for alt in ("half_max", "peak"):
        if alt != lock:
            out.variants[f"lock={alt}"] = float(physics_own_heater_margins(pp, alt).min())
    n_dies = int(a.get("n_dies", 8))
    if cfg is not None and n_dies > 1:
        _, pps = assembly_resolved_plant(cfg, batch=n_dies, uncertainty="nominal", variation="sample")
        out.variants["sampled_dies_worst_lane"] = float(physics_own_heater_margins(pps, lock).min())
    out.conditions = {**_packing_plant_record(cfg, pp), "t_hot_c": t_hot - T0_K, "bias_v": bias, "lock": lock,
                      "lanes": "worst", "traffic": "random NRZ", "t0_c": t0 - T0_K,
                      "order": "the order a heater-only acquisition takes at t0 (cold start), held to the hot end",
                      "definition": "own-heater share of the shift at lock (R1), nm"}
    return out
