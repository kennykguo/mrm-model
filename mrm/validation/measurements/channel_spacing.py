# Measure a neighboring channel during heating and compare successive resonance orders.
from __future__ import annotations

import math
import operator
from typing import Any
import numpy as np
from mrm.params.realization.properties import PlantParams
from mrm.plant import optics
from mrm.plant import phase
from mrm.units import C0
from mrm.units import T0_K
from mrm.validation.target_measurements.types import Target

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
    pp: PlantParams,  # pp = bank (mixed units) - realized device parameters whose thermal system holds the aggressor and victim - type PlantParams
    cw: Any,  # cw = waveform (W) - calibrated aggressor power with its period - type CalibratedWaveform
    target_obj: Any,  # target_obj = target (K) - aggressor target with its referencing, base temperature and conversion factors - type AggressorTarget
    *,
    victim: int = 0,  # victim = ring (1) - index of the ring whose temperature the measurement represents - type int scalar
    ring_t0: str = "lock",  # ring_t0 = start (1) - lock starts the R1 law at the victim's lock temperature, any other value at the target's base temperature - type str scalar
    n_periods: int = 4,  # n_periods = periods (1) - aggressor periods simulated, of which the last is returned - type int scalar
    n_samples: int = 512,  # n_samples = samples (1) - samples per period - type int scalar
) -> dict:  # return = trajectory (mixed units) - t_s (s), y_c (degC) and rise_k (K) each shape (n_samples,), t_start_k (K) float - type dict
    from mrm.scenarios.calibrate import assembly_heater_responses, physics_shift_from_ring_rise, physics_foster_power_trace
    site = _helper_aggressor_site(pp)
    # resp is world 0's Foster response in K/W from the aggressor site to the victim ring.
    resp = assembly_heater_responses(pp.thermal.system, victim_ring=victim, site=site)[0]
    # P is the aggressor period in s.
    P = float(cw.period_s)
    # h is the time step in s, n_samples steps per period.
    h = P / n_samples
    # t is the simulation time in s over n_periods periods, including both end points.
    t = np.arange(n_periods * n_samples + 1) * h
    # exact FOH simulation of the victim's Foster response to world 0's aggressor power.
    rise, _ = physics_foster_power_trace(resp, cw.physics_knot_power_at_time(t, b=0), h)
    # keep the last period in periodic steady state and shift time so it starts at t = 0, the cusp.
    tl = t[-(n_samples + 1):-1] - (n_periods - 1) * P
    # x is the victim's aggressor-only rise in K over that period.
    x = rise[-(n_samples + 1):-1]
    tt = pp.thermal
    # with ring_t0='lock' the R1 law starts at the victim's lock temperature, otherwise at the target's base temperature.
    t_start = float(np.asarray(tt.t_ring_lock_k)[0, victim]) if ring_t0 == "lock" else target_obj.t_base_k
    # resonance referencing converts the rise through the model's R1 law from the ring's starting temperature.
    if target_obj.units == "resonance":
        # sh is the resonance shift in m of rise x under the R1 law of world 0's victim.
        sh = physics_shift_from_ring_rise(x, s0_m_per_k=float(np.asarray(tt.dlambda_dt_s0_m_per_k)[0, victim]),
                                 beta_per_k=float(np.asarray(tt.dlambda_dt_beta_per_k)[0, 0]),
                                 t_ref_k=float(np.asarray(tt.dlambda_dt_t0_k)[0, 0]), t_base_k=t_start)
        # y = T_base + shift / s_ref, in degC.
        y = target_obj.t_base_k - T0_K + sh / target_obj.s_ref_m_per_k
    else:
        # temperature referencing y = T_base + thermometer_fraction x rise, in degC.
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
    plant: Any,  # plant = device (mixed units) - preset, Config or realized bank to measure - type Any
    target: Target | None = None,  # target = measurement (target units) - registered protocol, measurement conditions and published tolerance, or None - type Target | None
    **kw: Any,  # kw = conditions (protocol units) - explicit conditions passed to the named measurement - type Any
) -> ReplicaResult:  # return = trajectory (target units) - CAL-13a trajectory in degC over one period, or CAL-13b printed-rate equivalent in K/s with variants - type ReplicaResult
    # a is the target's replica arguments merged with the caller's keywords.
    a = _helper_replica_args(target, kw)
    cfg, pp = assembly_resolved_plant(plant)
    # the default referencing is resonance.
    ref = a.get("referencing", "resonance")
    # CAL-13a has no interpretation - it returns the A1 trajectory over one period.
    if "interpretation" not in a:
        wf = a.get("waveform", "rectified_sine")
        # calibrate the A1 aggressor and simulate the victim's response to it.
        sc, cw, site = _assembly_calibrated_aggressor(pp, which="a1", referencing=ref, waveform=wf)
        tgt = sc.aggressors[0].target
        tr = _physics_victim_trajectory_c(pp, cw, tgt)
        val = {"t_s": tr["t_s"].tolist(), "y": tr["y_c"].tolist()}
        from mrm.validation.targets_io import physics_rectified_sine
        # p is the target's rectified-sine parameters, or AggressorTarget's default 113.6 degC peak, 88.5 K swing and 0.1307 s period.
        p = (getattr(target, "value", None) or {}).get("params", {"t_max_c": 113.6, "delta_t_k": 88.5,
                                                                  "period_s": 0.1307})
        # rms is the RMS difference in degC between the simulated trajectory and the target's rectified sine.
        rms = float(np.sqrt(np.mean((tr["y_c"] - physics_rectified_sine(tr["t_s"], p["t_max_c"], p["delta_t_k"],
                                                                 p["period_s"])) ** 2)))
        # the detail records the victim rise range in K and the calibrated peak and mean power converted to mW.
        out = ReplicaResult("aggressor_trajectory", val, _helper_target_unit(target, "c"),
                            target_id=getattr(target, "id", None),
                            detail={"rms_vs_target_c": rms, "victim_rise_k": [float(tr["rise_k"].min()),
                                                                              float(tr["rise_k"].max())],
                                    "calibration_residual_rms_k": np.asarray(cw.residual_rms_k).tolist(),
                                    "peak_power_mw": float(np.asarray(cw.physics_peak_power_w)[0] * 1e3),
                                    "mean_power_mw": float(np.asarray(cw.physics_mean_power_w)[0] * 1e3)})
        # the conditions record the reference slope converted from m/K to pm/K.
        out.conditions = {**_packing_plant_record(cfg, pp), "aggressor": "A1 slide-10", "waveform": wf, "referencing": ref,
                          "s_ref_pm_per_k": tgt.s_ref_m_per_k * 1e12,
                          "ring_t0": "lock temperature (ring.thermal.t_ring_lock_c)",
                          "window": "one period in periodic steady state, t = 0 at the cusp", "site": site}
        out.notes.append("CAL-13a is a scenario calibration: the power waveform is fitted to this target by "
                         "mrm.scenarios, so the residual measures the calibration (and the waveform family), not a "
                         "prediction")
        # CAL-13a is complete - the rate readings below belong to CAL-13b.
        return out
    # CAL-13b (`interpretation` present) - the printed-rate equivalent of the simulated trajectory.
    interps = a["interpretation"]
    # the argument holds one interpretation or a list of them.
    interps = [interps] if isinstance(interps, str) else list(interps)
    readings = a.get("waveform", ["rectified_sine", "symmetric_triangle"])
    # the argument holds one reading or a list of readings.
    readings = [readings] if isinstance(readings, str) else list(readings)
    res = {}
    # evaluate every interpretation under each of its readings.
    for it in interps:
        # the one_sided_sawtooth interpretation has its own reading - the others use every listed reading.
        rds = ["one_sided_sawtooth"] if it == "one_sided_sawtooth" else readings
        # calibrate the A2 aggressor to each reading and simulate the victim's response.
        for rd in rds:
            sc, cw, _ = _assembly_calibrated_aggressor(pp, which="a2", referencing=ref, reading=rd)
            tgt = sc.aggressors[0].target
            tr = _physics_victim_trajectory_c(pp, cw, tgt)
            # y is the trajectory in degC and t its time in s over one period.
            y, t = tr["y_c"], tr["t_s"]
            # `delta_t_per_period` = (max - min) / period.
            if it == "delta_t_per_period":
                # rate in K/s - the excursion divided by the period.
                rate = (y.max() - y.min()) / float(cw.period_s)
            else:
                # `one_sided_sawtooth` = (max - min) / rise time, the time from the minimum to the maximum within one period.
                i0, i1 = int(np.argmin(y)), int(np.argmax(y))
                # the rise time in s is wrapped into one period, since the maximum may come before the minimum in the window.
                dt_ = (t[i1] - t[i0]) % float(cw.period_s)
                # a zero rise time leaves the rate undefined.
                rate = (y.max() - y.min()) / dt_ if dt_ > 0 else math.nan
            res[f"{it}/{rd}"] = float(rate)
    # the primary pairs the first interpretation with symmetric_triangle, or with its own reading for one_sided_sawtooth.
    primary = f"{interps[0]}/{'one_sided_sawtooth' if interps[0] == 'one_sided_sawtooth' else 'symmetric_triangle'}"
    # when that pair was not computed, the first computed result is primary.
    if primary not in res:
        primary = next(iter(res))
    # the other readings and interpretations are variants.
    out = ReplicaResult("aggressor_trajectory", res[primary], _helper_target_unit(target, "k_per_s"),
                        target_id=getattr(target, "id", None), variants={k: v for k, v in res.items() if k != primary})
    out.conditions = {**_packing_plant_record(cfg, pp), "aggressor": "A2 808 degC/s", "primary": primary, "referencing": ref}
    out.notes.append("a scenario calibration (the A2 power is fitted to each reading); the one-sided sawtooth cannot "
                     "be followed by a heater, so its residual is large by construction")
    return out


# Replicas - bounds
# (smallest distance in FWHM from another order to another TX line, rows of every order in the span).
# physics_adjacent_order_penalty evaluates it for the nominal world and the sampled worlds.
def _physics_min_order_distance(
    pp: PlantParams,  # pp = bank (mixed units) - realized rings and laser lines of every world - type PlantParams
) -> tuple[
    float,  # return[0] = distance (1) - smallest distance in FWHM over worlds, rings and orders, inf when no order is in the span - type float scalar
    list,  # return[1] = rows (mixed units) - world, ring, order offset, wavelength in nm and distance in FWHM of every order in the span - type list[dict]
]:
    rows = []
    best = math.inf
    # tx marks the TX lines - without line directions every line counts as TX.
    tx = np.array([d == "tx" for d in pp.laser.direction]) if len(pp.laser.direction) else \
        np.ones(pp.n_lines, bool)
    # every world and every ring.
    for b in range(pp.batch):
        # f_lines are world b's realized line frequencies in Hz.
        f_lines = np.asarray(pp.laser.line_freq_hz)[b]
        ftx = f_lines[tx]
        # every ring is locked with its resonance on its own line.
        for n in range(pp.n_rings):
            # r is ring n of world b.
            r = StaticRing(pp, b=b, n=n)
            own = r.line
            # lam_own is the own line's wavelength in m, lambda = c / f.
            lam_own = C0 / f_lines[own]
            # delta is the rigid comb translation in m that moves the cold resonance onto the own line.
            delta = lam_own - r.lam_res
            fsr = _physics_fsr_m(r)
            # lam_tx are the TX line wavelengths in m.
            lam_tx = C0 / ftx
            # the cold-comb window covers the TX lines shifted back by delta, with 2.5 FSR on each side.
            x_lo = lam_tx.min() - delta - 2.5 * fsr
            # upper edge of the same window.
            x_hi = lam_tx.max() - delta + 2.5 * fsr
            # x is the cold wavelength grid in m at a 0.5 pm step.
            x = np.arange(x_lo, x_hi, 0.5e-12)
            # M is the number of grid wavelengths.
            M = x.size
            rp = np.ascontiguousarray(r.rp[None, :])
            level_outs = [np.zeros((1, M)) for _ in range(9)]       # phi0 first (see StaticRing.physics_optics())
            pair_outs = [np.zeros((1, 2)) for _ in range(3)]        # shift, cj, rs
            flags = np.zeros(1, np.int8)
            phase.physics_evaluate_ring_optical_inputs(rp, x, np.array([r.t_ref]), np.array([r.t_ref]), np.array([0.0]),
                                  np.array([0.0]), r.grid, *r.junction_tables, *level_outs, *pair_outs, flags)
            # phi is the cold round-trip phase in rad at T_ref and 0 V on the grid.
            phi = level_outs[0][0]
            # q is the round-trip phase in cycles - order m sits where q = m.
            q = phi / (2 * np.pi)
            # m_own is the order of the cold resonance.
            m_own = int(round(float(np.interp(r.lam_res, x, q))))
            # k is the grid indices just before q crosses an integer, one per order in the window.
            k = np.flatnonzero(np.diff(np.floor(q)) != 0)
            # i is the grid index of each crossing.
            for i in k:
                # order is the integer that q crosses between samples i and i + 1.
                order = int(max(np.floor(q[i]), np.floor(q[i + 1])))
                # the own order sits on the own line, so it is no adjacent order.
                if order == m_own:
                    continue
                # xi is the cold wavelength in m where q equals the order, interpolated linearly between the samples.
                xi = x[i] + (order - q[i]) / (q[i + 1] - q[i]) * (x[i + 1] - x[i])
                # the comb translates rigidly, so the order sits at xi + delta at lock.
                lam_o = xi + delta
                # f_o is that order's frequency in Hz, f = c / lambda.
                f_o = C0 / lam_o
                # oo is the TCMT linewidth input - the ring's optics at the order's wavelength, coupling dispersion included.
                oo = r.physics_optics([lam_o], [r.t_ref], None, 0.0)
                # intrinsic, through and drop energy decay rates in 1/s.
                ki, ke, kd = optics.physics_exact_ring_to_coupled_mode_parameters(oo["k2t"][0, 0], oo["k2d"][0, 0], oo["a0"][0, 0], oo["trt"][0, 0])
                # FWHM in Hz is the total energy decay rate divided by 2 pi.
                fwhm = float(ki + ke + kd) / (2 * np.pi)
                # only orders inside the TX span +- 2 FWHM count.
                if not (ftx.min() - 2 * fwhm <= f_o <= ftx.max() + 2 * fwhm):
                    continue
                # others are the frequencies of the TX lines other than the own line.
                others = np.delete(f_lines, own)[np.delete(tx, own)]
                # without another TX line there is no distance to measure.
                if others.size == 0:
                    continue
                # d is the distance to the nearest other TX line in units of this order's FWHM.
                d = float(np.min(np.abs(others - f_o))) / fwhm
                # record the order offset from the own order and its wavelength converted from m to nm.
                rows.append({"b": b, "ring": n, "order_offset": order - m_own, "lam_nm": lam_o * 1e9,
                             "distance_fwhm": d})
                # best keeps the smallest distance seen so far.
                best = min(best, d)
    # every world, ring and order in the span has been visited.
    return (
        best,
        rows,
    )


# BND-1 (adjacent orders) - how close the other resonance orders of each ring come to the other TX lines.
# every ring is locked with its resonance on its own line.
# for every other resonance order inside the TX span (+- 2 FWHM), the replica takes the distance to the nearest other TX line, in units of that order's FWHM (the TCMT linewidth at the order's wavelength, coupling dispersion included).
# the orders come from the cold phase curve of the phase model - the comb translates rigidly.
# the lines are at their realized frequencies.
# Primary - the nominal world, minimum over rings and orders.
# Variant - the minimum over `batch` sampled worlds (uncertainty and variation sampled).
def physics_adjacent_order_penalty(
    plant: Any,  # plant = device (mixed units) - preset, Config or realized bank to measure - type Any
    target: Target | None = None,  # target = measurement (target units) - registered protocol, measurement conditions and published tolerance, or None - type Target | None
    **kw: Any,  # kw = conditions (protocol units) - explicit conditions passed to the named measurement - type Any
) -> ReplicaResult:  # return = distance (1) - smallest distance in FWHM from another order to another TX line, 1e9 when none is in the span, with the sampled-world variant - type ReplicaResult
    # a is the target's replica arguments merged with the caller's keywords.
    a = _helper_replica_args(target, kw)
    cfg, pp = assembly_resolved_plant(plant)
    # Primary - the nominal world, minimum over rings and orders.
    val, rows = _physics_min_order_distance(pp)
    # with no other order inside the span the value is set to 1e9.
    out = ReplicaResult("adjacent_order_penalty", float(val) if math.isfinite(val) else 1e9, _helper_target_unit(target, "1"),
                        target_id=getattr(target, "id", None),
                        detail={"rows": sorted(rows, key=operator.itemgetter("distance_fwhm"))[:16],
                                "orders_in_span": len(rows)})
    # report when the 1e9 placeholder stands in for the value.
    if not rows:
        out.notes.append("no other order falls inside the TX span +- 2 FWHM (value set to 1e9)")
    # B is the number of sampled worlds for the variant, 32 by default.
    B = int(a.get("batch", 32))
    # Variant - the minimum over `batch` sampled worlds, which needs a Config to sample them.
    if cfg is not None and B > 1:
        _, pps = assembly_resolved_plant(cfg, batch=B, uncertainty="sample", variation="sample")
        vs, rs = _physics_min_order_distance(pps)
        # with no other order inside the span the variant is set to 1e9.
        out.variants["sampled_worlds_min"] = float(vs) if math.isfinite(vs) else 1e9
        per_world = {}
        # per_world keeps each sampled world's smallest distance.
        for r_ in rs:
            # the smaller of the stored and the current distance.
            per_world[r_["b"]] = min(per_world.get(r_["b"], math.inf), r_["distance_fwhm"])
        # d is each world's smallest distance in FWHM, or inf when no world has an order in the span.
        d = np.array(list(per_world.values()) or [math.inf])
        # the fractions of those worlds closer than 2 and 1 FWHM.
        out.detail["sampled"] = {"batch": B, "fraction_below_2": float(np.mean(d < 2.0)),
                                 "fraction_below_1": float(np.mean(d < 1.0))}
    out.conditions = {**_packing_plant_record(cfg, pp), "lines": "tx bank at realized frequencies", "orders": "all inside span "
                      "+- 2 FWHM", "lock": "resonance on its own line (rigid comb)", "fwhm": "TCMT at each order"}
    return out


# Own-heater share of the resonance shift at lock (nm) of every lane of every world, locked in `mode`.
# physics_order_hop_margin evaluates it for the primary and variant lock rules and dies.
# axes - K = lanes of every world, world by world.
def _physics_own_heater_margins(
    pp: PlantParams,  # pp = bank (mixed units) - realized devices whose rings are locked - type PlantParams
    mode: str,  # mode = rule (1) - lock rule of StaticRing.physics_lock - type str scalar
    t_hot: float,  # t_hot = T_hot (K) - hot-end base temperature at which every ring is locked - type float scalar
    bias: float,  # bias = V_bias (V) - DC reverse bias of the NRZ traffic - type float scalar
    t0: float,  # t0 = T_0 (K) - base temperature at which the heater-only acquisition takes its order - type float scalar
) -> np.ndarray:  # return = margin (nm) - own-heater share of the resonance shift at lock of each lane - type float64 ndarray, shape (K,)
    out_ = []
    # every lane of every world.
    for b in range(pp.batch):
        # lock every ring of world b at the hot end, with the order a heater-only acquisition takes at t0.
        bc = _solver_bank_codes(pp, b, t_base=t_hot, bias=bias, mode=mode, t_order_base=t0)
        # G is world b's ring-to-ring DC gain matrices in K/W.
        G = physics_bank_gains(pp, b)
        # each ring's margin uses its own heater only.
        for n in range(pp.n_rings):
            # r is ring n of world b.
            r = StaticRing(pp, b=b, n=n)
            tl = bc["t_lock_k"][n]
            # dt is the own-heater rise Z_hr,ii P_i in K at lock.
            dt = G["hr"][n, n] * bc["p_w"][0, n]
            # the margin is the R1 shift from T_lock - Z_hr,ii P_i to T_lock, converted from m to nm.
            out_.append(float(r.physics_thermal_shift_m(tl) - r.physics_thermal_shift_m(tl - dt)) * 1e9)
    # every lane of every world has a margin.
    return np.array(out_)


# BND-2 (order-hop margin) - the resonance shift that each ring's OWN heater still provides at the hot end, in nm.
# Conditions - base temperature `t_hot_c` (degC), every ring of the bank locked (`lock` - default `oracle` = maximum relOMA, the G26 operating point - variants half_max and peak), NRZ at `bias_v`, each line at the preset's chip-input power.
# the margin is the R1 shift from T_lock - Z_hr,ii P_i to T_lock.
# negative means the heater would have to cool the ring (an order hop or a remap is needed).
# Primary - the worst lane of the nominal world.
# Variant - the worst lane over `n_dies` sampled dies.
# the cold offset is the preset's at its reference temperature (T0 = 25 degC assumed, the target's condition).
def physics_order_hop_margin(
    plant: Any,  # plant = device (mixed units) - preset, Config or realized bank to measure - type Any
    target: Target | None = None,  # target = measurement (target units) - registered protocol, measurement conditions and published tolerance, or None - type Target | None
    **kw: Any,  # kw = conditions (protocol units) - explicit conditions passed to the named measurement - type Any
) -> ReplicaResult:  # return = margin (nm) - worst-lane own-heater shift at lock of the nominal world, with lock-rule and sampled-die variants - type ReplicaResult
    # a is the target's replica arguments merged with the caller's keywords.
    a = _helper_replica_args(target, kw)
    # t_hot is the hot-end base temperature in K, converted from `t_hot_c` in degC.
    t_hot = float(a.get("t_hot_c", 105.0)) + T0_K
    bias = float(a.get("bias_v", 3.75))
    # default `oracle` = maximum relOMA, the G26 operating point.
    lock = a.get("lock", "oracle")

    # t0 is the preset's reference temperature in K, T0 = 25 degC assumed, the target's condition.
    t0 = float(a.get("t0_c", 25.0)) + T0_K
    cfg, pp = assembly_resolved_plant(plant)
    # m is the margin in nm of every lane of the nominal world.
    m = _physics_own_heater_margins(pp, lock, t_hot, bias, t0)
    # Primary - the worst lane of the nominal world.
    out = ReplicaResult("order_hop_margin", float(m.min()), _helper_target_unit(target, "nm"),
                        target_id=getattr(target, "id", None), detail={"per_lane_nm": m.tolist()})
    # variants half_max and peak.
    for alt in ("half_max", "peak"):
        # the primary already uses the selected lock rule.
        if alt != lock:
            # the variant is the worst lane under the alternative lock rule.
            out.variants[f"lock={alt}"] = float(_physics_own_heater_margins(pp, alt, t_hot, bias, t0).min())
    n_dies = int(a.get("n_dies", 8))
    # Variant - the worst lane over `n_dies` sampled dies, which needs a Config to sample them.
    if cfg is not None and n_dies > 1:
        _, pps = assembly_resolved_plant(cfg, batch=n_dies, uncertainty="nominal", variation="sample")
        # the variant is the worst lane over every sampled die.
        out.variants["sampled_dies_worst_lane"] = float(_physics_own_heater_margins(pps, lock, t_hot, bias, t0).min())
    # the conditions record both temperatures converted back to degC.
    out.conditions = {**_packing_plant_record(cfg, pp), "t_hot_c": t_hot - T0_K, "bias_v": bias, "lock": lock,
                      "lanes": "worst", "traffic": "random NRZ", "t0_c": t0 - T0_K,
                      "order": "the order a heater-only acquisition takes at t0 (cold start), held to the hot end",
                      "definition": "own-heater share of the shift at lock (R1), nm"}
    return out
