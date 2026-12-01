# Predict drive-induced shifts and measure optical modulation across a bank.
from __future__ import annotations

import math
from collections.abc import Sequence
import numpy as np
from scipy import optimize
from mrm.plant import electrical
from mrm.plant import phase
from mrm.units import T0_K

from mrm.validation.measurements.aggressor import _physics_aggressor_heater_to_ring_ratio
from mrm.validation.measurements.buffers import _helper_refine_argmax
from mrm.validation.measurements.inputs import (
    ReplicaResult, _helper_hypothesis_choices, _packing_plant_record, _helper_replica_args, _helper_target_unit, assembly_resolved_plant,
)
from mrm.validation.measurements.spectrum import _physics_dbm_to_w, _solver_relax
from mrm.validation.measurements.static_ring import StaticRing


# Replicas - apparent thermal sensitivity at a fixed heater code (CAL-6)
# the realized value `pp.values[key]` of world b as a float (`default` when the key is absent).
def _helper_plant_value(
    pp,
    key: str,
    b: int = 0,
    default: float = 1.0,
) -> float:
    v = (getattr(pp, "values", {}) or {}).get(key)
    if v is None:
        return default
    v = np.asarray(v, dtype=float).reshape(-1)
    return float(v[b if v.size > 1 else 0])


# Ring temperature (K) along a slow path at a fixed drive u0, with the laser parked at `lam` (m).
# steps - (t_base, agg_r, agg_h) per step, all K - the base temperature and the aggressor rises at the ring and at the heater resistor.
# Self-heating is included at p_in_w (W), by quasi-static branch continuation from the cold side.
# with P_in -> 0 the temperature is explicit.
def _solver_fixed_drive_track(
    ring: StaticRing,
    u0: float,
    steps: Sequence[tuple[float, float, float]],
    *,
    p_in_w: float,
    lam: float,
    v: float = 0.0,  # v = v (V) - junction reverse bias - type float scalar
    n_grid: int = 3001,
) -> np.ndarray:
    out = np.zeros(len(steps))
    if p_in_w <= 0.0:
        for i, (t_base_k, agg_r_k, agg_h_k) in enumerate(steps):
            p_h = float(ring.physics_power_from_u([u0], t_base_k + agg_h_k)[0])
            out[i] = t_base_k + agg_r_k + ring.z["hr"] * p_h
        return out
    t_res_k = ring.solver_t_res(lam, v)
    width_k = ring.physics_linewidth_k(t_res_k)
    lo = min(s[0] + s[1] for s in steps) - 1.0
    hi = max(s[0] + s[1] for s in steps) + ring.z["hr"] * float(ring.physics_power_from_u([u0], steps[0][0])[0]) * 1.2 \
        + ring.z["or"] * p_in_w + 4 * width_k
    tg = np.linspace(lo, hi, int(n_grid))
    o = ring.physics_optics(lam, tg, None, v)
    i_prev = 0.0
    for i, (t_base_k, agg_r_k, agg_h_k) in enumerate(steps):
        if ring.rp[phase.RING_PARAMETER_COLUMN_LOG_LOSS_HEATER_TEMPERATURE_DERIVATIVE] != 0.0:
            state = ring.physics_state_grid(lam, tg, t_base=t_base_k, p_in_w=p_in_w, v_lo=v, agg_r=agg_r_k, agg_h=agg_h_k)
        else:
            state = ring.physics_heat_balance(o, tg, t_base=t_base_k, p_in_w=p_in_w, v_lo=v, agg_r=agg_r_k, agg_h=agg_h_k)
        out[i], i_prev, _ = _solver_relax(tg, u0 - state["u"][:, 0], i_prev)
    return out


# CAL-6 (apparent thermal sensitivity) - the dlambda/dT a bench would report from a temperature sweep at a FIXED heater DAC code.
# the replica loops over each thermo-optic hypothesis (`hypotheses`, re-loaded with `uncertainty.thermo_optic`), each driver law (`driver_laws`, default every choice of `uncertainty.heater.driver_mode`) and each heating path (`heating`) -
# the code is the one that puts the cold resonance on the ring's line at the first temperature (P_in -> 0), as an integer code through the realized DAC.
# it is then held.
# `ambient` - the stage (T_base) steps from t_grid_c[0] to t_grid_c[-1] (degC).
# the reported temperature is the stage's.
# `aggressor` - an on-die aggressor raises the ring's own temperature by the same span.
# the heater resistor rises by the ROM's DC ratio (aggressor -> heater_resistor) / (aggressor -> ring).
# the reported temperature is the base plus `ring.thermal.reference_rise_frac` of the ring's rise (1 for H_solver / H86, 0.8 for H86_sensor - the thermometer behind Lightmatter's degC sees that fraction of the rise).
# the heater power follows the driver law with the TCR solved at the heater-resistor temperature.
# Voltage drive lowers the apparent sensitivity, current drive raises it, power drive is neutral.
# with `p_in_dbm` (default the preset's line power at the ring) the laser is parked at the line and the self-heating feedback is included (quasi-static, cold-side start).
# the resonance position is that of the ring's state (read by a low-power probe).
# apparent = Delta lambda_res / Delta T_reported (pm/K).
# the primary value is the plant as given (its hypothesis and driver law), on the ambient path, at the stated power - every combination is in `variants`.
def physics_apparent_shift_fixed_code(
    plant,
    target=None,
    *,
    ring: int = 0,
    **kw,
) -> ReplicaResult:
    a = _helper_replica_args(target, kw)
    t_grid = [float(x) for x in a.get("t_grid_c", [25.0, 105.0])]
    heating = a.get("heating", ["ambient", "aggressor"])
    heating = [heating] if isinstance(heating, str) else list(heating)
    n_steps = int(a.get("n_steps", 41))
    p_spec = a.get("p_in_dbm", "preset")
    cfg0, pp0 = assembly_resolved_plant(plant)
    if cfg0 is None:
        hyps, laws = [None], [None]
    else:
        hyps = [None] + [h for h in (a.get("hypotheses") or []) if h in _helper_hypothesis_choices(cfg0, "thermo_optic")]
        laws = [None] + [x for x in (a.get("driver_laws") or _helper_hypothesis_choices(cfg0, "heater.driver_mode"))]
    res, rows = {}, []
    for hyp in dict.fromkeys(hyps):
        for law in dict.fromkeys(laws):
            alts = {}
            if hyp is not None:
                alts["uncertainty.thermo_optic"] = hyp
            if law is not None:
                alts["uncertainty.heater.driver_mode"] = law
            cfg, pp = (cfg0, pp0) if not alts else assembly_resolved_plant(cfg0, alts=alts)
            r = StaticRing(pp, n=ring)
            law_name = {v: k for k, v in electrical.DRIVER_LAWS.items()}[r.law]
            p_in = r.p_line_w if p_spec == "preset" else _physics_dbm_to_w(p_spec)
            frac = _helper_plant_value(pp, "ring.thermal.reference_rise_frac")
            t0, t1 = t_grid[0] + T0_K, t_grid[-1] + T0_K
            # the fixed code - cold resonance on the line at the first temperature (P_in -> 0)
            t_lock = r.solver_t_res(r.lam_line, 0.0)
            p_h0 = (t_lock - t0) / r.z["hr"]
            u_lock = float(r.physics_u_from_power(p_h0, t0 + r.z["hh"] * p_h0))
            code = int(np.rint(r.physics_u_to_code(u_lock)))
            u0 = float(r.physics_code_to_u(code))
            xs = np.linspace(0.0, t1 - t0, n_steps)
            for mode in heating:
                if mode == "ambient":
                    steps = [(t0 + x, 0.0, 0.0) for x in xs]
                    t_rep = t0 + xs
                elif mode == "aggressor":
                    k = _physics_aggressor_heater_to_ring_ratio(pp, r)
                    if k is None:
                        continue
                    steps = [(t0, x, k * x) for x in xs]
                    t_rep = t0 + frac * xs
                else:
                    raise ValueError(f"unknown heating path {mode!r}")
                label = f"{hyp or 'plant'}/{mode}/{law_name}"
                if label in res:
                    continue
                t_ring = _solver_fixed_drive_track(r, u0, steps, p_in_w=p_in, lam=r.lam_line)
                lam_r = r.lam_res + r.physics_thermal_shift_m(t_ring)
                app = float((lam_r[-1] - lam_r[0]) / (t_rep[-1] - t_rep[0]) * 1e12)
                true_s = float(np.mean(r.physics_s_at(np.linspace(t_ring[0], t_ring[-1], 101))) * 1e12)
                res[label] = app
                rows.append({"hypothesis": hyp or "plant", "heating": mode, "driver_law": law_name, "code": code,
                             "apparent_pm_per_k": app, "ring_mean_s_pm_per_k": true_s,
                             "reference_rise_frac": frac, "p_in_w": p_in,
                             "ring_rise_k": float(t_ring[-1] - t_ring[0]), "reported_rise_k": float(t_rep[-1] -
                                                                                                    t_rep[0])})
    own_law = {v: k for k, v in electrical.DRIVER_LAWS.items()}[StaticRing(pp0, n=ring).law]
    key = f"plant/ambient/{own_law}"
    if key not in res:
        key = next(iter(res))
    out = ReplicaResult("apparent_shift_fixed_code", res[key], _helper_target_unit(target, "pm_per_k"),
                        target_id=getattr(target, "id", None), variants={k: v for k, v in res.items() if k != key},
                        detail={"rows": rows})
    out.conditions = {**_packing_plant_record(cfg0, pp0), "ring": ring, "t_grid_c": t_grid, "primary": key,
                      "fixed_code": "cold resonance on the line at the first temperature (P_in -> 0)",
                      "p_in": p_spec, "laser": "parked at the ring's line", "readout": "resonance of the ring state"}
    return out


# Replicas - relOMA maps (relOMA = OMA / P_in at the through port)
# 10 log10(x) in dB - x <= 0 gives -inf.
def _physics_decibels(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    with np.errstate(divide="ignore"):
        return 10.0 * np.log10(np.where(x > 0, x, 0.0))


# relOMA (linear) of the ring locked at every (bias, ambient) point of a map by an ideal settled controller.
# biases (nb,) in V - temps_k (nt,) base temperatures in K - p_in_w - own-line power at the ring (W) - rho - probability of a one.
# NRZ at the datapath swing around each bias, the laser at the ring's line.
# mode `oracle` - the maximum |T1 - T0| over the ring temperature.
# mode `setpoint_lock` - drop = fraction x peak on the hot side (laser blue of the resonance).
# in both modes a lock point counts only where the heater can deliver it (0 <= P_h, u <= 1 and the driver compliance) and, with `stable_only`, where it is fixed-drive stable.
# Otherwise reloma stays NaN and feasible is False (`setpoint_lock` still records t_lock_k).
# returns reloma (nb, nt), feasible (nb, nt), t_lock_k (K), p_heater_w (W) and u.
def _physics_lock_map(
    r: StaticRing,
    biases,
    temps_k,
    *,
    p_in_w: float,
    mode: str = "oracle",
    fraction: float = 0.5,
    stable_only: bool = True,
    n_grid: int = 1201,
    span: float = 6.0,
    rho: float = 0.5,
) -> dict:
    nb, nt = len(biases), len(temps_k)
    out = {k: np.full((nb, nt), np.nan) for k in ("reloma", "t_lock_k", "p_heater_w", "u")}
    out["feasible"] = np.zeros((nb, nt), bool)
    lam = r.lam_line
    # d ln alpha / dT_heater != 0 - the loss depends on the heater temperature, so physics_state_grid recomputes the optics
    loss_depends_on_heater = r.rp[phase.RING_PARAMETER_COLUMN_LOG_LOSS_HEATER_TEMPERATURE_DERIVATIVE] != 0.0
    for i, vb in enumerate(biases):
        v_lo, v_hi = r.physics_nrz_levels(vb)
        p_j, p_d = r.physics_data_heat(v_lo, v_hi)
        t_r = r.solver_t_res(lam, 0.5 * (v_lo + v_hi))
        w = r.physics_linewidth_k(t_r)
        tg = np.linspace(t_r - span * w, t_r + span * w, int(n_grid))
        o = None if loss_depends_on_heater else r.physics_optics(lam, tg, None, v_lo, v_hi)
        for j, tb in enumerate(temps_k):
            kw = dict(t_base=tb, p_in_w=p_in_w, v_lo=v_lo, v_hi=v_hi, rho=rho, p_j=p_j, p_d=p_d)
            st = r.physics_state_grid(lam, tg, **kw) if loss_depends_on_heater else r.physics_heat_balance(o, tg, **kw)
            u = st["u"][:, 0]
            ok = (st["p_h"][:, 0] >= 0.0) & (u <= 1.0) & r.validation_compliance_ok(st["p_h"][:, 0], st["t_h"][:, 0])
            if stable_only:
                ok &= np.gradient(u, tg) > 0
            om = st["reloma"][:, 0]
            if mode == "oracle":
                cand = np.where(ok, om, -np.inf)
                if not np.any(np.isfinite(cand)):
                    continue
                k = _helper_refine_argmax(cand, int(np.argmax(cand)))
            elif mode == "setpoint_lock":
                drop = st["drop_avg"][:, 0]
                ipk = int(np.argmax(drop))
                lev = fraction * drop[ipk]
                jj = np.flatnonzero(drop[ipk:] <= lev)
                if jj.size == 0:
                    continue
                j1 = ipk + int(jj[0])
                k = (j1 - 1) + (drop[j1 - 1] - lev) / (drop[j1 - 1] - drop[j1])
                if not ok[int(round(k))]:
                    out["t_lock_k"][i, j] = np.interp(k, np.arange(tg.size), tg)
                    continue
            else:
                raise ValueError(f"unknown map mode {mode!r}")
            idx = np.arange(tg.size, dtype=float)
            out["reloma"][i, j] = float(np.interp(k, idx, om))
            out["t_lock_k"][i, j] = float(np.interp(k, idx, tg))
            out["p_heater_w"][i, j] = float(np.interp(k, idx, st["p_h"][:, 0]))
            out["u"][i, j] = float(np.interp(k, idx, u))
            out["feasible"][i, j] = True
    return out


# first x where y crosses `level` going down (linear interpolation) - nan if it never does.
def _helper_first_crossing(
    x,
    y,
    level,
) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    for k in range(1, x.size):
        if np.isfinite(y[k - 1]) and np.isfinite(y[k]) and y[k - 1] > level >= y[k]:
            return float(x[k - 1] + (y[k - 1] - level) / (y[k - 1] - y[k]) * (x[k] - x[k - 1]))
    return math.nan


# Offsets (K) below and above `peak_c` (degC) where the curve y_db(t_c) first falls to each level (dB).
# the walk goes away from the peak in both directions, with linear interpolation in dB between samples.
def _physics_contour_offsets(
    t_c,
    y_db,
    peak_c: float,
    levels,
) -> tuple[
    list[float],
    list[float],
]:
    t_c, y = np.asarray(t_c, float), np.asarray(y_db, float)
    below, above = [], []
    ip = int(np.argmin(np.abs(t_c - peak_c)))
    for lev in levels:
        tb = _helper_first_crossing(t_c[:ip + 1][::-1], y[:ip + 1][::-1], lev)
        ta = _helper_first_crossing(t_c[ip:], y[ip:], lev)
        below.append(peak_c - tb if math.isfinite(tb) else math.nan)
        above.append(ta - peak_c if math.isfinite(ta) else math.nan)
    return (
        below,
        above,
    )


# Loop-open relOMA against ambient at one fixed heater drive (VAL-5 - the loop-open map).
# the loop-open code is unpublished, so the drive is chosen such that the relOMA peak of the swept curve sits at `align_peak_c` (degC).
# the ambient sweeps from t_lo_c to t_hi_c (degC) in steps of step_k (K), quasi-statically with branch continuation (`up` - from cold, `down` - from hot).
# Laser at the line, NRZ at the datapath swing around bias_v (V), own-line power p_in_w (W).
# returns the drive u0, the curve (temps_c, reloma, t_ring_k, edge), the peak position, the opposite-direction branch and the hysteresis window (degC) where the two branches differ.
def _physics_fixed_code_open_loop(
    r: StaticRing,
    *,
    bias_v: float,
    p_in_w: float,
    align_peak_c: float,
    t_lo_c: float = 0.0,
    t_hi_c: float = 105.0,
    step_k: float = 0.25,
    direction: str = "up",
    n_grid: int = 2401,
    span: float = 12.0,
) -> dict:
    lam = r.lam_line
    v_lo, v_hi = r.physics_nrz_levels(bias_v)
    p_j, p_d = r.physics_data_heat(v_lo, v_hi)
    t_r = r.solver_t_res(lam, 0.5 * (v_lo + v_hi))
    w = r.physics_linewidth_k(t_r)
    tg = np.linspace(t_r - span * w, t_r + span * w, int(n_grid))
    # d ln alpha / dT_heater != 0 - the loss depends on the heater temperature, so physics_state_grid recomputes the optics
    loss_depends_on_heater = r.rp[phase.RING_PARAMETER_COLUMN_LOG_LOSS_HEATER_TEMPERATURE_DERIVATIVE] != 0.0
    o = r.physics_optics(lam, tg, None, v_lo, v_hi)
    temps = np.arange(t_lo_c, t_hi_c + 0.5 * step_k, step_k) + T0_K
    bal = {}

    # (u(T), relOMA(T)) on the grid at base temperature tb (K), cached.
    def physics_balance_at_base(tb):
        if tb not in bal:
            kw = dict(t_base=tb, p_in_w=p_in_w, v_lo=v_lo, v_hi=v_hi, p_j=p_j, p_d=p_d)
            st = r.physics_state_grid(lam, tg, **kw) if loss_depends_on_heater else r.physics_heat_balance(o, tg, **kw)
            bal[tb] = (st["u"][:, 0], st["reloma"][:, 0])
        return bal[tb]

    # relOMA, ring temperature and edge flag against ambient at the fixed drive u0 (one sweep direction).
    def physics_fixed_drive_curve(
        u0,
        direction_=direction,
    ):
        y = np.zeros(temps.size)
        tr = np.zeros(temps.size)
        edge = np.zeros(temps.size, bool)
        order = np.arange(temps.size) if direction_ == "up" else np.arange(temps.size)[::-1]
        i_prev = 0.0 if direction_ == "up" else float(tg.size - 1)
        idx = np.arange(tg.size, dtype=float)
        for j in order:
            u, om = physics_balance_at_base(temps[j])
            tr[j], i_prev, edge[j] = _solver_relax(tg, u0 - u, i_prev)
            y[j] = 0.0 if edge[j] else float(np.interp(i_prev, idx, om))
        return (
            y,
            tr,
            edge,
        )

    # Ambient (degC) of the relOMA peak of the swept curve at drive u0.
    def physics_peak_ambient(u0) -> float:
        y, _, _ = physics_fixed_drive_curve(u0)
        k = _helper_refine_argmax(y, int(np.argmax(y)))
        return float(np.interp(k, np.arange(temps.size), temps)) - T0_K

    # bracket - the drive that puts the resonance at the line at the two ends of the sweep
    # Drive that puts the resonance on the line at ambient tc (degC), without self-heating.
    def physics_drive_on_line(tc) -> float:
        tb = tc + T0_K
        p_h = (t_r - tb - r.z["jr"] * p_j - r.z["dr"] * p_d) / r.z["hr"]
        return float(r.physics_u_from_power(p_h, tb + r.z["hh"] * p_h + r.z["jh"] * p_j + r.z["dh"] * p_d))
    u_a, u_b = physics_drive_on_line(t_hi_c + 10.0), physics_drive_on_line(t_lo_c - 10.0)
    fa, fb = physics_peak_ambient(u_a) - align_peak_c, physics_peak_ambient(u_b) - align_peak_c
    if not fa * fb < 0:
        raise ValueError(f"cannot bracket the loop-open peak at {align_peak_c} degC (peaks {fa + align_peak_c:.1f}, "
                         f"{fb + align_peak_c:.1f})")
    u0 = optimize.brentq(lambda u: physics_peak_ambient(u) - align_peak_c, u_a, u_b, xtol=1e-9, rtol=1e-10)
    y, tr, edge = physics_fixed_drive_curve(u0)
    # hysteresis of the fixed-drive line - the opposite sweep at the same drive (where the ring states differ)
    _, tr_rev, _ = physics_fixed_drive_curve(u0, "down" if direction == "up" else "up")
    gap = np.abs(tr - tr_rev)
    hyst = gap > 0.05 * w
    return {"u0": u0, "temps_c": temps - T0_K, "reloma": y, "t_ring_k": tr, "edge": edge,
            "peak_c": physics_peak_ambient(u0), "t_ring_reverse_k": tr_rev,
            "hysteresis_c": ([float(temps[hyst].min() - T0_K), float(temps[hyst].max() - T0_K)]
                             if np.any(hyst) else None),
            "max_branch_gap_k": float(gap.max())}


# CAL-14, VAL-4a/b/c, VAL-5, BND-4 - the G26 relOMA maps (bias 1.0-3.75 V x 0-105 degC, slide 9).
# relOMA = OMA / P_in at the through port (the printed definition, "1 mW of laser into the MRM").
# NRZ at the datapath swing around the bias, the laser at the ring's line.
# Modes -
# `oracle` (loop closed, best achievable) - at every point, the ring temperature that maximizes relOMA among the fixed-drive-stable points the heater can deliver.
# `setpoint_lock` - the drop monitor held at half its peak on the hot side.
# `fixed_code` (loop open, VAL-5) - one heater drive for the whole ambient sweep, chosen so that the swept relOMA peaks at `align_peak_c` (the peak is an alignment input, not a test).
# Quasi-static up-sweep in ambient, sampled every `sample_step_k` and interpolated linearly in dB like the published map - contour offsets from the aligned peak.
# outputs by target -
# CAL-14 (relOMA level) - the mean over its bias and temperature window (`level_db`) -
# VAL-4a/b (contour bias) - the bias of the `contour_db` crossing at `t_c` (scanning up to 4.0 V - nan if not reached - `contour_bias_v`) -
# VAL-4c (map spread) - `spread_db`, max - min over the map -
# BND-4 (oracle flatness) - `max_variation_over_t_at_fixed_bias_db`.
# Optical power - the target's `p_in_dbm` (0 dBm, "1 mW into the MRM") for the self-heating, with a variant at the preset's line power.
# an explicit `p_in_dbm` argument wins (None - P_in -> 0, no self-heating - `"preset"` - the preset's line power at the ring).
# a target that does not print the power uses the preset's.
# `alternative_mode` gives a variant.
def physics_reloma_map(
    plant,
    target=None,
    *,
    ring: int = 0,
    **kw,
) -> ReplicaResult:
    a = _helper_replica_args(target, kw)
    cfg, pp = assembly_resolved_plant(plant)
    r = StaticRing(pp, n=ring)
    mode = a.get("mode", "oracle")
    cond = dict(getattr(target, "conditions", {}) or {})
    if "p_in_dbm" in a:
        p_dbm = a["p_in_dbm"]
    else:
        p_dbm = cond.get("p_in_dbm")
        p_dbm = "preset" if p_dbm is None else p_dbm
    p_in = r.p_line_w if p_dbm == "preset" else _physics_dbm_to_w(p_dbm)
    output = a.get("output")
    if output is None:
        if mode == "fixed_code":
            output = "contour_offsets"
        elif a.get("contour_db") is not None:
            output = "contour_bias_v"
        else:
            output = "level_db"
    bias_axis = np.round(np.arange(1.0, 3.75 + 1e-9, 0.05), 4)
    t_axis_c = np.arange(0.0, 105.0 + 1e-9, 5.0)

    # (value, detail) of the requested `output` for map mode md at own-line power p_w (W).
    def physics_evaluate_map_output(
        md,
        p_w,
    ):
        if output == "contour_offsets":
            levels = (target.value["levels_db"] if target is not None and getattr(target, "kind", "") ==
                      "contour_offsets" else a.get("levels_db", [-16.0, -24.0]))
            step = float(a.get("sample_step_k", 5.0))
            fc = _physics_fixed_code_open_loop(r, bias_v=float(a.get("bias_v", 2.25)), p_in_w=p_w,
                                       align_peak_c=float(a.get("align_peak_c", 69.6)),
                                       direction=a.get("direction", "up"))
            y_db = _physics_decibels(fc["reloma"])
            tc = fc["temps_c"]
            on = np.isclose(np.mod(tc + 1e-9, step), 0.0, atol=1e-6)
            below_sampled, above_sampled = _physics_contour_offsets(tc[on], y_db[on], fc["peak_c"], levels)
            below_continuous, above_continuous = _physics_contour_offsets(tc, y_db, fc["peak_c"], levels)
            return ({"below_peak_k": below_sampled, "above_peak_k": above_sampled},
                    {"continuous": {"below_peak_k": below_continuous, "above_peak_k": above_continuous},
                     "u0": fc["u0"],
                     "peak_c": fc["peak_c"], "peak_db": float(np.max(y_db)),
                     "samples_c": tc[on].tolist(), "samples_db": y_db[on].tolist(),
                     "hysteresis_c": fc["hysteresis_c"], "max_branch_gap_k": fc["max_branch_gap_k"]})
        if output == "contour_bias_v":
            tc = float(a.get("t_c", cond.get("t_c", 25.0)))
            biases = np.round(np.arange(1.0, 4.0 + 1e-9, 0.025), 4)
            mp = _physics_lock_map(r, biases, [tc + T0_K], p_in_w=p_w, mode=md)
            y = _physics_decibels(mp["reloma"][:, 0])
            lev = float(a["contour_db"])
            ref_db = float(a.get("reference_level_db", -2.1))
            # the same contour measured from the map's own low-bias level (the printed map's top contour is the CAL-14 level, -2.1 dB) - tests the bias shape when the absolute level is not calibrated yet
            rel = _helper_first_crossing(biases, y - float(np.mean(y[biases <= 1.15 + 1e-9])), lev - ref_db)
            return (
                _helper_first_crossing(biases, y, lev),
                {
"t_c": tc, "reloma_db_at_1v": float(y[0]), "reloma_db_min": float(np.nanmin(y)),
"reloma_db_at_3p75v": float(np.interp(3.75, biases, y)),
"contour_bias_relative_to_low_bias_level_v": rel, "relative_drop_db": lev - ref_db,
"infeasible_points": int(np.sum(~mp["feasible"]))},
            )
        if output == "level_db":
            bw = a.get("bias_v", [1.0, 1.15])
            tw = a.get("t_c", [0.0, 105.0])
            bw = [bw, bw] if isinstance(bw, (int, float)) else bw
            tw = [tw, tw] if isinstance(tw, (int, float)) else tw
            biases = np.linspace(float(bw[0]), float(bw[1]), 4)
            temps = t_axis_c[(t_axis_c >= tw[0] - 1e-9) & (t_axis_c <= tw[1] + 1e-9)]
            mp = _physics_lock_map(r, biases, temps + T0_K, p_in_w=p_w, mode=md)
            y = _physics_decibels(mp["reloma"])
            return (
                float(np.nanmean(y)),
                {"min_db": float(np.nanmin(y)), "max_db": float(np.nanmax(y)),
                 "infeasible_points": int(np.sum(~mp["feasible"])),
                 "biases_v": biases.tolist(), "temps_c": temps.tolist()},
            )
        if output in ("spread_db", "max_variation_over_t_at_fixed_bias_db"):
            mp = _physics_lock_map(r, bias_axis, t_axis_c + T0_K, p_in_w=p_w, mode=md)
            y = _physics_decibels(mp["reloma"])
            info = {"max_db": float(np.nanmax(y)), "min_db": float(np.nanmin(y)),
                    "infeasible_points": int(np.sum(~mp["feasible"]))}
            if output == "spread_db":
                return (
                    float(np.nanmax(y) - np.nanmin(y)),
                    info,
                )
            per_bias = np.nanmax(y, axis=1) - np.nanmin(y, axis=1)
            info["worst_bias_v"] = float(bias_axis[int(np.nanargmax(per_bias))])
            return (
                float(np.nanmax(per_bias)),
                info,
            )
        raise ValueError(f"unknown relOMA_map output {output!r}")

    val, info = physics_evaluate_map_output(mode, p_in)
    out = ReplicaResult("relOMA_map", val, _helper_target_unit(target, "db" if output != "contour_bias_v" else "v"),
                        target_id=getattr(target, "id", None), detail={"primary": info})
    if output == "contour_bias_v":
        out.variants["relative_to_low_bias_level"] = info["contour_bias_relative_to_low_bias_level_v"]
        if not math.isfinite(val):
            out.notes.append(f"the {a['contour_db']} dB contour is not reached between 1.0 and 4.0 V (map from "
                             f"{info['reloma_db_at_1v']:.2f} to {info['reloma_db_min']:.2f} dB); the variant "
                             "'relative_to_low_bias_level' places it the printed 0.9 dB below the map's own "
                             "low-bias level instead")
    if output == "contour_offsets" and a.get("with_variants", True):
        other = "down" if a.get("direction", "up") == "up" else "up"
        a_dir = dict(a)
        a["direction"] = other
        v_o, i_o = physics_evaluate_map_output(mode, p_in)
        a.clear()
        a.update(a_dir)
        out.variants[f"ambient_sweep={other}"] = v_o
        out.detail[f"ambient_sweep={other}"] = i_o
        same = np.allclose(np.r_[v_o["below_peak_k"], v_o["above_peak_k"]], np.r_[val["below_peak_k"],
                                                                                   val["above_peak_k"]],
                           equal_nan=True)
        hy = info.get("hysteresis_c")
        if hy is None:
            line = "At this power the fixed-code line is single-valued (no hysteresis), so both directions agree."
        else:
            line = (f"At this power the fixed-code line is hysteretic (bistable) between {hy[0]:.2f} and "
                    f"{hy[1]:.2f} degC (the two branches differ by up to {info['max_branch_gap_k']:.1f} K of ring "
                    "temperature); " + ("the 5 degC sampled offsets of both directions nevertheless agree, because "
                                        "no sample falls inside that window." if same else
                                        "the sweep direction changes the sampled offsets (see the variant)."))
        out.notes.append("the ambient sweep direction of the loop-open map is not published; the primary is the "
                         "up-sweep (from cold), chosen before any comparison. " + line + " The self-heating "
                         "steepens the cold side (laser red of the resonance, positive feedback" +
                         ("; the up-sweep jumps across it" if hy is not None else "") + ") and widens the hot side.")
    alt = a.get("alternative_mode") if a.get("with_variants", True) else None
    if alt and alt != mode and mode != "fixed_code":
        v2, i2 = physics_evaluate_map_output(alt, p_in)
        out.variants[f"mode={alt}"] = v2
        out.detail[f"mode={alt}"] = i2
    if a.get("with_variants", True) and p_dbm != "preset" and abs(r.p_line_w - p_in) > 1e-9 * max(p_in, 1e-12):
        v3, i3 = physics_evaluate_map_output(mode, r.p_line_w)
        out.variants["p_in=preset_line_power"] = v3
        out.detail["p_in=preset_line_power"] = i3
    out.conditions = {**_packing_plant_record(cfg, pp), "ring": ring, "mode": mode, "output": output, "p_in_w": p_in,
                      "line_nm": r.lam_line * 1e9, "swing_pp_v": r.swing_pp_v,
                      "level_convention": {v: k for k, v in electrical.LEVEL_MODES.items()}[r.level_mode],
                      "data_heat": "on (random NRZ)", "rho": 0.5,
                      "reloma": "|T(level 1) - T(level 0)| at the through port (OMA / P_in)",
                      "map_axes": "bias 1.0-3.75 V step 0.05, 0-105 degC step 5 (contours: bias step 0.025 to 4.0 V)"}
    return out
