# Predict drive-induced shifts and measure optical modulation across a bank.
from __future__ import annotations

import functools
import math
from collections.abc import Sequence
from typing import Any
import numpy as np
from numpy.typing import ArrayLike
from mrm.params.realization.properties import PlantParams
from mrm.plant import electrical
from mrm.plant import phase
from mrm.units import T0_K
from mrm.validation.target_measurements.types import Target

from mrm.validation.measurements.aggressor import _physics_aggressor_heater_to_ring_ratio
from mrm.validation.measurements.buffers import _helper_refine_argmax
from mrm.validation.measurements.fixed_code import _physics_fixed_code_open_loop
from mrm.validation.measurements.inputs import (
    ReplicaResult, _helper_hypothesis_choices, _packing_plant_record, _helper_replica_args, _helper_target_unit, assembly_resolved_plant,
)
from mrm.validation.measurements.spectrum import _physics_dbm_to_w, _solver_relax
from mrm.validation.measurements.static_ring import StaticRing


# Replicas - apparent thermal sensitivity at a fixed heater code (CAL-6)
# the realized value `pp.values[key]` of world b as a float (`default` when the key is absent).
def _helper_plant_value(
    pp: PlantParams,  # pp = bank (mixed units) - realized device parameters with their flat values by key - type PlantParams
    key: str,  # key = key (1) - dotted parameter name such as ring.thermal.reference_rise_frac - type str scalar
    b: int = 0,  # b = world (1) - device realization whose value is read - type int scalar
    default: float = 1.0,  # default = value (key units) - value returned when the key is absent - type float scalar
) -> float:  # return = value (key units) - realized value of world b, or default - type float scalar
    # v is the realized value of the key, None when the plant has no values or no such key.
    v = (getattr(pp, "values", {}) or {}).get(key)
    # an absent key gives the default.
    if v is None:
        return default
    v = np.asarray(v, dtype=float).reshape(-1)
    # a single value is shared by every world - otherwise take world b.
    return float(v[b if v.size > 1 else 0])


# Ring temperature (K) along a slow path at a fixed drive u0, with the laser parked at `lam` (m).
# steps - (t_base, agg_r, agg_h) per step, all K - the base temperature and the aggressor rises at the ring and at the heater resistor.
# Self-heating is included at p_in_w (W), by quasi-static branch continuation from the cold side.
# with P_in -> 0 the temperature is explicit.
# axes - S = path steps.
def _solver_fixed_drive_track(
    ring: StaticRing,  # ring = ring (mixed units) - selected ring with its optics, thermal gains and heater driver - type StaticRing
    u0: float,  # u0 = u_0 (drive units) - fixed heater drive - type float scalar
    steps: Sequence[tuple[float, float, float]],  # steps = steps (K) - base temperature and aggressor rises at the ring and heater resistor per step - type Sequence[tuple[float, float, float]], length S
    *,
    p_in_w: float,  # p_in_w = P_in (W) - own-line power at the ring for self-heating, zero or less for P_in -> 0 - type float scalar
    lam: float,  # lam = lambda (m) - parked laser wavelength - type float scalar
    v: float = 0.0,  # v = v (V) - junction reverse bias - type float scalar
    n_grid: int = 3001,  # n_grid = samples (1) - ring-temperature grid points for the branch continuation - type int scalar
) -> np.ndarray:  # return = T_ring (K) - ring temperature at each step - type float64 ndarray, shape (S,)
    out = np.zeros(len(steps))
    # with P_in -> 0 the temperature is explicit.
    if p_in_w <= 0.0:
        # without self-heating each step is solved on its own.
        for i, (t_base_k, agg_r_k, agg_h_k) in enumerate(steps):
            # p_h is the heater power in W at drive u0 with the heater resistor at T_base + agg_h.
            p_h = float(ring.physics_power_from_u([u0], t_base_k + agg_h_k)[0])
            # T = T_base + agg_r + Z_hr P_h.
            out[i] = t_base_k + agg_r_k + ring.z["hr"] * p_h
        # no optical feedback remains, so no branch continuation is needed.
        return out
    # the grid is placed around the resonance on the line.
    t_res_k = ring.solver_t_res(lam, v)
    width_k = ring.physics_linewidth_k(t_res_k)
    # the grid starts 1 K below the coldest base plus ring aggressor rise.
    lo = min(s[0] + s[1] for s in steps) - 1.0
    # it ends above the hottest such temperature plus 1.2 times the first step's heater rise, the self-heating rise Z_or P_in and 4 linewidths.
    hi = max(s[0] + s[1] for s in steps) + ring.z["hr"] * float(ring.physics_power_from_u([u0], steps[0][0])[0]) * 1.2 \
        + ring.z["or"] * p_in_w + 4 * width_k
    tg = np.linspace(lo, hi, int(n_grid))
    # o is the optics on the grid, reused while the loss does not depend on the heater temperature.
    o = ring.physics_optics(lam, tg, None, v)
    # quasi-static branch continuation starts from the cold side.
    i_prev = 0.0
    # each step continues from the previous step's root.
    for i, (t_base_k, agg_r_k, agg_h_k) in enumerate(steps):
        # d ln alpha / dT_heater != 0 - the loss depends on the heater temperature, so physics_state_grid recomputes the optics
        if ring.rp[phase.RING_PARAMETER_COLUMN_LOG_LOSS_HEATER_TEMPERATURE_DERIVATIVE] != 0.0:
            state = ring.physics_state_grid(lam, tg, t_base=t_base_k, p_in_w=p_in_w, v_lo=v, agg_r=agg_r_k, agg_h=agg_h_k)
        else:
            # otherwise the cached optics give the heat balance directly.
            state = ring.physics_heat_balance(o, tg, t_base=t_base_k, p_in_w=p_in_w, v_lo=v, agg_r=agg_r_k, agg_h=agg_h_k)
        # the root of u_0 - u(T) is the ring temperature at the fixed drive.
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
    plant: Any,  # plant = device (mixed units) - preset, Config or realized bank to measure - type Any
    target: Target | None = None,  # target = measurement (target units) - registered protocol, measurement conditions and published tolerance, or None - type Target | None
    *,
    ring: int = 0,  # ring = ring (1) - index of the ring under test - type int scalar
    **kw: Any,  # kw = conditions (protocol units) - explicit conditions passed to the named measurement - type Any
) -> ReplicaResult:  # return = apparent (pm/K) - apparent sensitivity of the plant as given on the ambient path, every combination in variants - type ReplicaResult
    # a is the target's replica arguments merged with the caller's keywords.
    a = _helper_replica_args(target, kw)
    # t_grid is the stage temperatures in degC.
    t_grid = [float(x) for x in a.get("t_grid_c", [25.0, 105.0])]
    heating = a.get("heating", ["ambient", "aggressor"])
    # the argument holds one heating path or a list of them.
    heating = [heating] if isinstance(heating, str) else list(heating)
    n_steps = int(a.get("n_steps", 41))
    p_spec = a.get("p_in_dbm", "preset")
    cfg0, pp0 = assembly_resolved_plant(plant)
    # a realized bank has no Config to re-load, so only the plant as given is evaluated.
    if cfg0 is None:
        hyps, laws = [None], [None]
    else:
        # the plant as given, then each listed thermo-optic hypothesis that the Config offers.
        hyps = [None] + [h for h in (a.get("hypotheses") or []) if h in _helper_hypothesis_choices(cfg0, "thermo_optic")]
        # the plant's law, then `driver_laws`, by default every choice of `uncertainty.heater.driver_mode`.
        laws = [None] + [x for x in (a.get("driver_laws") or _helper_hypothesis_choices(cfg0, "heater.driver_mode"))]
    res, rows = {}, []
    # each thermo-optic hypothesis once, in order.
    for hyp in dict.fromkeys(hyps):
        # each driver law once, in order.
        for law in dict.fromkeys(laws):
            alts = {}
            # re-load with `uncertainty.thermo_optic`.
            if hyp is not None:
                alts["uncertainty.thermo_optic"] = hyp
            # re-load with the driver law.
            if law is not None:
                alts["uncertainty.heater.driver_mode"] = law
            # without alternatives the plant is reused - otherwise the Config is re-loaded.
            cfg, pp = (cfg0, pp0) if not alts else assembly_resolved_plant(cfg0, alts=alts)
            # r is the ring under test.
            r = StaticRing(pp, n=ring)
            law_name = {v: k for k, v in electrical.DRIVER_LAWS.items()}[r.law]
            # p_in is the own-line power at the ring in W - the preset's line power by default, otherwise from dBm.
            p_in = r.p_line_w if p_spec == "preset" else _physics_dbm_to_w(p_spec)
            # frac is `ring.thermal.reference_rise_frac`, 1 when absent.
            frac = _helper_plant_value(pp, "ring.thermal.reference_rise_frac")
            # t0 and t1 are the first and last stage temperatures converted to K.
            t0, t1 = t_grid[0] + T0_K, t_grid[-1] + T0_K
            # the fixed code - cold resonance on the line at the first temperature (P_in -> 0)
            t_lock = r.solver_t_res(r.lam_line, 0.0)
            # P_h0 = (T_lock - T0) / Z_hr is the heater power that holds the ring at T_lock.
            p_h0 = (t_lock - t0) / r.z["hr"]
            # u_lock inverts the driver law with the heater resistor at T0 + Z_hh P_h0.
            u_lock = float(r.physics_u_from_power(p_h0, t0 + r.z["hh"] * p_h0))
            # round to an integer code through the realized DAC.
            code = int(np.rint(r.physics_u_to_code(u_lock)))
            # u0 is that code's drive - it is then held.
            u0 = float(r.physics_code_to_u(code))
            # xs are the rises in K along the slow path, from 0 to the span t1 - t0.
            xs = np.linspace(0.0, t1 - t0, n_steps)
            # each heating path at this code.
            for mode in heating:
                # `ambient` - the stage (T_base) steps from t_grid_c[0] to t_grid_c[-1].
                if mode == "ambient":
                    # the base rises by x with no aggressor.
                    steps = [(t0 + x, 0.0, 0.0) for x in xs]
                    # the reported temperature is the stage's.
                    t_rep = t0 + xs
                elif mode == "aggressor":
                    # k is the ROM's DC ratio (aggressor -> heater_resistor) / (aggressor -> ring).
                    k = _physics_aggressor_heater_to_ring_ratio(pp, r)
                    # a plant without an aggressor has no aggressor path.
                    if k is None:
                        continue
                    # `aggressor` - an on-die aggressor raises the ring by x and the heater resistor by k x at a fixed base.
                    steps = [(t0, x, k * x) for x in xs]
                    # the reported temperature is the base plus `reference_rise_frac` of the ring's rise.
                    t_rep = t0 + frac * xs
                else:
                    # any other name selects no heating path.
                    raise ValueError(f"unknown heating path {mode!r}")
                label = f"{hyp or 'plant'}/{mode}/{law_name}"
                # the plant's own law listed again repeats a label that is already evaluated.
                if label in res:
                    continue
                # t_ring is the ring temperature in K along the path at the fixed drive.
                t_ring = _solver_fixed_drive_track(r, u0, steps, p_in_w=p_in, lam=r.lam_line)
                # lam_r is the resonance wavelength in m of the ring's state.
                lam_r = r.lam_res + r.physics_thermal_shift_m(t_ring)
                # apparent = Delta lambda_res / Delta T_reported, converted from m/K to pm/K.
                app = float((lam_r[-1] - lam_r[0]) / (t_rep[-1] - t_rep[0]) * 1e12)
                # true_s is the ring's mean slope s(T) over its own temperature span, converted to pm/K.
                true_s = float(np.mean(r.physics_s_at(np.linspace(t_ring[0], t_ring[-1], 101))) * 1e12)
                res[label] = app
                # each row records one combination with its ring and reported rises in K.
                rows.append({"hypothesis": hyp or "plant", "heating": mode, "driver_law": law_name, "code": code,
                             "apparent_pm_per_k": app, "ring_mean_s_pm_per_k": true_s,
                             "reference_rise_frac": frac, "p_in_w": p_in,
                             "ring_rise_k": float(t_ring[-1] - t_ring[0]), "reported_rise_k": float(t_rep[-1] -
                                                                                                    t_rep[0])})
    own_law = {v: k for k, v in electrical.DRIVER_LAWS.items()}[StaticRing(pp0, n=ring).law]
    # the primary value is the plant as given, on the ambient path.
    key = f"plant/ambient/{own_law}"
    # when that combination is absent the first evaluated one is primary.
    if key not in res:
        key = next(iter(res))
    # every other combination is a variant.
    out = ReplicaResult("apparent_shift_fixed_code", res[key], _helper_target_unit(target, "pm_per_k"),
                        target_id=getattr(target, "id", None), variants={k: v for k, v in res.items() if k != key},
                        detail={"rows": rows})
    out.conditions = {**_packing_plant_record(cfg0, pp0), "ring": ring, "t_grid_c": t_grid, "primary": key,
                      "fixed_code": "cold resonance on the line at the first temperature (P_in -> 0)",
                      "p_in": p_spec, "laser": "parked at the ring's line", "readout": "resonance of the ring state"}
    return out


# Replicas - relOMA maps (relOMA = OMA / P_in at the through port)
# Convert a linear power ratio to decibels. Missing readings stay NaN.
def _physics_decibels(
    x: ArrayLike,  # x = x (1) - linear power ratio - type array-like, broadcast to the input shape
) -> np.ndarray:  # return = x_dB (dB) - 10 log10(x), with NaN for a missing reading and -inf for zero power - type float64 ndarray, broadcast input shape
    x = np.asarray(x, dtype=float)
    # log10(0) is -inf by design, so its divide warning is silenced.
    with np.errstate(divide="ignore"):
        # x is a power ratio. Clipping its lower bound to zero preserves NaN for an unreachable operating point.
        return 10.0 * np.log10(np.maximum(x, 0.0))


# relOMA (linear) of the ring locked at every (bias, ambient) point of a map by an ideal settled controller.
# biases (nb,) in V - temps_k (nt,) base temperatures in K - p_in_w - own-line power at the ring (W) - rho - probability of a one.
# NRZ at the datapath swing around each bias, the laser at the ring's line.
# mode `oracle` - the maximum |T1 - T0| over the ring temperature.
# mode `setpoint_lock` - drop = fraction x peak on the hot side (laser blue of the resonance).
# in both modes a lock point counts only where the heater can deliver it (0 <= P_h, u <= 1 and the driver compliance) and, with `stable_only`, where it is fixed-drive stable.
# Otherwise reloma stays NaN and feasible is False (`setpoint_lock` still records t_lock_k).
# returns reloma (nb, nt), feasible (nb, nt), t_lock_k (K), p_heater_w (W) and u.
# axes - nb = biases, nt = base temperatures.
def _physics_lock_map(
    r: StaticRing,  # r = ring (mixed units) - selected ring with its optics, thermal gains, driver and datapath swing - type StaticRing
    biases: ArrayLike,  # biases = V_bias (V) - DC biases of the map - type array-like, shape (nb,)
    temps_k: ArrayLike,  # temps_k = T_base (K) - base temperatures of the map - type array-like, shape (nt,)
    *,
    p_in_w: float,  # p_in_w = P_in (W) - own-line power at the ring - type float scalar
    mode: str = "oracle",  # mode = rule (1) - oracle or setpoint_lock - type str scalar
    fraction: float = 0.5,  # fraction = f (1) - fraction of peak drop for setpoint_lock - type float scalar
    stable_only: bool = True,  # stable_only = stable (1) - count only fixed-drive stable lock points - type bool scalar
    n_grid: int = 1201,  # n_grid = samples (1) - ring-temperature grid points - type int scalar
    span: float = 6.0,  # span = span (1) - linewidths on each side of resonance covered by the grid - type float scalar
    rho: float = 0.5,  # rho = rho (1) - probability of a one - type float scalar
) -> dict:  # return = map (mixed units) - reloma (1), feasible (1), t_lock_k (K), p_heater_w (W) and u (drive units), each shape (nb, nt) - type dict
    nb, nt = len(biases), len(temps_k)
    # every read-out starts as NaN until a deliverable lock point is found.
    out = {k: np.full((nb, nt), np.nan) for k in ("reloma", "t_lock_k", "p_heater_w", "u")}
    # feasible starts False everywhere.
    out["feasible"] = np.zeros((nb, nt), bool)
    lam = r.lam_line
    # d ln alpha / dT_heater != 0 - the loss depends on the heater temperature, so physics_state_grid recomputes the optics
    loss_depends_on_heater = r.rp[phase.RING_PARAMETER_COLUMN_LOG_LOSS_HEATER_TEMPERATURE_DERIVATIVE] != 0.0
    # one map row per bias.
    for i, vb in enumerate(biases):
        # NRZ at the datapath swing around the bias.
        v_lo, v_hi = r.physics_nrz_levels(vb)
        # junction and driver heat of random data at those levels.
        p_j, p_d = r.physics_data_heat(v_lo, v_hi)
        # t_r is the resonance temperature in K on the line at the mean junction bias.
        t_r = r.solver_t_res(lam, 0.5 * (v_lo + v_hi))
        # w is the loaded linewidth in K.
        w = r.physics_linewidth_k(t_r)
        # the grid spans `span` linewidths on each side of resonance.
        tg = np.linspace(t_r - span * w, t_r + span * w, int(n_grid))
        # o is the optics on the grid, cached per bias unless physics_state_grid recomputes them.
        o = None if loss_depends_on_heater else r.physics_optics(lam, tg, None, v_lo, v_hi)
        # one map column per base temperature.
        for j, tb in enumerate(temps_k):
            kw = dict(t_base=tb, p_in_w=p_in_w, v_lo=v_lo, v_hi=v_hi, rho=rho, p_j=p_j, p_d=p_d)
            # heater-dependent loss needs physics_state_grid - otherwise the cached optics suffice.
            st = r.physics_state_grid(lam, tg, **kw) if loss_depends_on_heater else r.physics_heat_balance(o, tg, **kw)
            # u is the required drive at each grid temperature.
            u = st["u"][:, 0]
            # the heater can deliver a point where 0 <= P_h, u <= 1 and the driver compliance holds.
            ok = (st["p_h"][:, 0] >= 0.0) & (u <= 1.0) & r.validation_compliance_ok(st["p_h"][:, 0], st["t_h"][:, 0])
            # with `stable_only`, a point must also be fixed-drive stable.
            if stable_only:
                # fixed-drive stable points have du/dT > 0.
                ok &= np.gradient(u, tg) > 0
            # om is relOMA on the grid.
            om = st["reloma"][:, 0]
            # mode `oracle` - the maximum |T1 - T0| over the ring temperature.
            if mode == "oracle":
                # cand excludes the points the heater cannot deliver.
                cand = np.where(ok, om, -np.inf)
                # without a deliverable point reloma stays NaN and feasible stays False.
                if not np.any(np.isfinite(cand)):
                    continue
                # k is the fractional grid index of the lock point.
                k = _helper_refine_argmax(cand, int(np.argmax(cand)))
            elif mode == "setpoint_lock":
                # mode `setpoint_lock` - drop = fraction x peak on the hot side (laser blue of the resonance).
                drop = st["drop_avg"][:, 0]
                ipk = int(np.argmax(drop))
                # lev is the lock level, the fraction of the peak drop.
                lev = fraction * drop[ipk]
                # jj are the hot-side offsets from the peak at or below the level.
                jj = np.flatnonzero(drop[ipk:] <= lev)
                # a level not reached inside the grid leaves this point infeasible.
                if jj.size == 0:
                    continue
                # j1 is the grid index of the first such sample.
                j1 = ipk + int(jj[0])
                # interpolate linearly between j1 - 1 and j1 to the fractional index of the level.
                k = (j1 - 1) + (drop[j1 - 1] - lev) / (drop[j1 - 1] - drop[j1])
                # an undeliverable lock point still records t_lock_k, while reloma stays NaN and feasible False.
                if not ok[int(round(k))]:
                    # the lock temperature at the fractional index.
                    out["t_lock_k"][i, j] = np.interp(k, np.arange(tg.size), tg)
                    # the remaining read-outs need a deliverable lock point, so this point is done.
                    continue
            else:
                # any other name selects no map mode.
                raise ValueError(f"unknown map mode {mode!r}")
            idx = np.arange(tg.size, dtype=float)
            # relOMA at the fractional lock index.
            out["reloma"][i, j] = float(np.interp(k, idx, om))
            # lock temperature in K at the same index.
            out["t_lock_k"][i, j] = float(np.interp(k, idx, tg))
            # heater power in W at the same index.
            out["p_heater_w"][i, j] = float(np.interp(k, idx, st["p_h"][:, 0]))
            # drive at the same index.
            out["u"][i, j] = float(np.interp(k, idx, u))
            out["feasible"][i, j] = True
    return out


# first x where y crosses `level` going down (linear interpolation) - nan if it never does.
# axes - S = samples.
def _helper_first_crossing(
    x: ArrayLike,  # x = x (x units) - sample positions in walk order - type array-like, shape (S,)
    y: ArrayLike,  # y = y (y units) - curve values at the samples - type array-like, shape (S,)
    level: float,  # level = level (y units) - level crossed going down - type float scalar
) -> float:  # return = x_cross (x units) - first position where y falls to the level, or nan - type float scalar
    x, y = np.asarray(x, float), np.asarray(y, float)
    # walk forward through consecutive sample pairs.
    for k in range(1, x.size):
        # a finite pair stepping from above the level to at or below it brackets the crossing.
        if np.isfinite(y[k - 1]) and np.isfinite(y[k]) and y[k - 1] > level >= y[k]:
            # interpolate x linearly between the pair at y = level.
            return float(x[k - 1] + (y[k - 1] - level) / (y[k - 1] - y[k]) * (x[k] - x[k - 1]))
    # y never crosses the level going down.
    return math.nan


# Offsets (K) below and above `peak_c` (degC) where the curve y_db(t_c) first falls to each level (dB).
# the walk goes away from the peak in both directions, with linear interpolation in dB between samples.
# axes - S = ambient samples.
def _physics_contour_offsets(
    t_c: ArrayLike,  # t_c = T (degC) - ascending ambient samples - type array-like, shape (S,)
    y_db: ArrayLike,  # y_db = relOMA (dB) - curve at the samples - type array-like, shape (S,)
    peak_c: float,  # peak_c = T_peak (degC) - ambient of the curve's peak - type float scalar
    levels: Sequence[float],  # levels = levels (dB) - contour levels - type Sequence[float]
) -> tuple[
    list[float],  # return[0] = below (K) - offset below the peak at each level, nan when not reached - type list[float]
    list[float],  # return[1] = above (K) - offset above the peak at each level, nan when not reached - type list[float]
]:
    # y is the curve in dB.
    t_c, y = np.asarray(t_c, float), np.asarray(y_db, float)
    below, above = [], []
    # ip is the sample nearest the peak.
    ip = int(np.argmin(np.abs(t_c - peak_c)))
    # each level is found in both directions.
    for lev in levels:
        # walk from the peak towards colder samples.
        tb = _helper_first_crossing(t_c[:ip + 1][::-1], y[:ip + 1][::-1], lev)
        # walk from the peak towards hotter samples.
        ta = _helper_first_crossing(t_c[ip:], y[ip:], lev)
        # the offset below the peak in K, nan when the level is not reached.
        below.append(peak_c - tb if math.isfinite(tb) else math.nan)
        # the offset above the peak in K, nan when the level is not reached.
        above.append(ta - peak_c if math.isfinite(ta) else math.nan)
    return (
        below,
        above,
    )


# (value, detail) of the requested `output` for map mode md at own-line power p_w (W).
# physics_reloma_map binds the ring, arguments and axes, and varies the mode and power.
# axes - V = map biases, T = map ambients.
def _physics_evaluate_map_output(
    r: StaticRing,  # r = ring (mixed units) - ring under test - type StaticRing
    target: Target | None,  # target = measurement (target units) - target that may give contour levels, or None - type Target | None
    a: dict,  # a = args (protocol units) - merged replica arguments, read at each call so a changed direction applies - type dict
    cond: dict,  # cond = conditions (protocol units) - the target's measurement conditions - type dict
    output: str,  # output = output (1) - contour_offsets, contour_bias_v, level_db, spread_db or max_variation_over_t_at_fixed_bias_db - type str scalar
    bias_axis: np.ndarray,  # bias_axis = V_bias (V) - map bias axis - type float64 ndarray, shape (V,)
    t_axis_c: np.ndarray,  # t_axis_c = T_amb (degC) - map ambient axis - type float64 ndarray, shape (T,)
    md: str,  # md = mode (1) - oracle, setpoint_lock or fixed_code map mode - type str scalar
    p_w: float,  # p_w = P_in (W) - own-line power at the ring - type float scalar
    fixed_drive: float | None = None,  # fixed_drive = u_0 (drive units) - primary drive to retain when reversing a fixed-heater sweep - type float or None
) -> tuple[
    Any,  # return[0] = value (output units) - level, spread or variation in dB, contour bias in V, or offset lists in K - type float or dict
    dict,  # return[1] = detail (mixed units) - read-outs of the evaluated map or curve - type dict
]:
    # `fixed_code` - contour offsets from the aligned peak.
    if output == "contour_offsets":
        # a contour_offsets target gives its levels - otherwise `levels_db`, -16 and -24 dB by default.
        levels = (target.value["levels_db"] if target is not None and getattr(target, "kind", "") ==
                  "contour_offsets" else a.get("levels_db", [-16.0, -24.0]))
        # step is the sampling step `sample_step_k` in K.
        step = float(a.get("sample_step_k", 5.0))
        # A sampling interval must advance along the ambient axis.
        if not math.isfinite(step) or step <= 0.0:
            raise ValueError("sample_step_k must be a finite positive temperature interval")
        # Fit the unknown drive to the primary peak. A reverse sweep uses that same drive.
        fc = _physics_fixed_code_open_loop(r, bias_v=float(a.get("bias_v", 2.25)), p_in_w=p_w,
                                   align_peak_c=float(a.get("align_peak_c", 69.6)),
                                   direction=a.get("direction", "up"), fixed_drive=fixed_drive)
        # y_db is relOMA in dB.
        y_db = _physics_decibels(fc["reloma"])
        tc = fc["temps_c"]
        # Sample every requested interval, including the last ambient only when a sample falls there.
        sample_c = tc[0] + step * np.arange(math.floor((tc[-1] - tc[0]) / step + 1e-12) + 1)
        # Between simulated ambients use the same linear interpolation in dB as the measured contour readout.
        sample_db = np.interp(sample_c, tc, y_db)
        # The scored offsets use the spacing of the measurement.
        below_sampled, above_sampled = _physics_contour_offsets(sample_c, sample_db, fc["peak_c"], levels)
        # offsets from the continuous curve for the detail.
        below_continuous, above_continuous = _physics_contour_offsets(tc, y_db, fc["peak_c"], levels)
        # the sampled offsets are the value - the detail adds the continuous offsets, peak and hysteresis.
        return ({"below_peak_k": below_sampled, "above_peak_k": above_sampled},
                {"continuous": {"below_peak_k": below_continuous, "above_peak_k": above_continuous},
                 "u0": fc["u0"],
                 "peak_c": fc["peak_c"], "peak_db": float(np.nanmax(y_db)),
                 "unresolved_temperatures_c": tc[fc["edge"]].tolist(),
                 "samples_c": sample_c.tolist(), "samples_db": sample_db.tolist(),
                 "hysteresis_c": fc["hysteresis_c"], "max_branch_gap_k": fc["max_branch_gap_k"]})
    # VAL-4a/b (contour bias) - the bias of the `contour_db` crossing at `t_c`.
    if output == "contour_bias_v":
        # tc is the ambient in degC.
        tc = float(a.get("t_c", cond.get("t_c", 25.0)))
        # scanning up to 4.0 V at 0.025 V.
        biases = np.round(np.arange(1.0, 4.0 + 1e-9, 0.025), 4)
        # one map column at tc, converted to K.
        mp = _physics_lock_map(r, biases, [tc + T0_K], p_in_w=p_w, mode=md)
        # y is relOMA in dB at each bias.
        y = _physics_decibels(mp["reloma"][:, 0])
        lev = float(a["contour_db"])
        ref_db = float(a.get("reference_level_db", -2.1))
        # the same contour measured from the map's own low-bias level (the printed map's top contour is the CAL-14 level, -2.1 dB) - tests the bias shape when the absolute level is not calibrated yet
        rel = _helper_first_crossing(biases, y - float(np.mean(y[biases <= 1.15 + 1e-9])), lev - ref_db)
        # the absolute contour bias in V, nan if not reached - the detail adds the relative crossing and drop.
        return (
            _helper_first_crossing(biases, y, lev),
            {
"t_c": tc, "reloma_db_at_1v": float(y[0]), "reloma_db_min": float(np.nanmin(y)),
"reloma_db_at_3p75v": float(np.interp(3.75, biases, y)),
"contour_bias_relative_to_low_bias_level_v": rel, "relative_drop_db": lev - ref_db,
"infeasible_points": int(np.sum(~mp["feasible"]))},
        )
    # CAL-14 (relOMA level) - the mean over its bias and temperature window (`level_db`).
    if output == "level_db":
        bw = a.get("bias_v", [1.0, 1.15])
        tw = a.get("t_c", [0.0, 105.0])
        # a single bias is a window of zero width.
        bw = [bw, bw] if isinstance(bw, (int, float)) else bw
        # a single temperature is a window of zero width.
        tw = [tw, tw] if isinstance(tw, (int, float)) else tw
        # four biases across the bias window.
        biases = np.linspace(float(bw[0]), float(bw[1]), 4)
        # the map temperatures inside the window.
        temps = t_axis_c[(t_axis_c >= tw[0] - 1e-9) & (t_axis_c <= tw[1] + 1e-9)]
        # the map at those biases and temperatures, converted to K.
        mp = _physics_lock_map(r, biases, temps + T0_K, p_in_w=p_w, mode=md)
        # y is relOMA in dB.
        y = _physics_decibels(mp["reloma"])
        # the mean over the window in dB, ignoring the NaN of infeasible points.
        return (
            float(np.nanmean(y)),
            {"min_db": float(np.nanmin(y)), "max_db": float(np.nanmax(y)),
             "infeasible_points": int(np.sum(~mp["feasible"])),
             "biases_v": biases.tolist(), "temps_c": temps.tolist()},
        )
    # VAL-4c and BND-4 use the full map.
    if output in ("spread_db", "max_variation_over_t_at_fixed_bias_db"):
        # the full map, temperatures converted to K.
        mp = _physics_lock_map(r, bias_axis, t_axis_c + T0_K, p_in_w=p_w, mode=md)
        # y is relOMA in dB.
        y = _physics_decibels(mp["reloma"])
        # the map's extremes in dB and its infeasible point count.
        info = {"max_db": float(np.nanmax(y)), "min_db": float(np.nanmin(y)),
                "infeasible_points": int(np.sum(~mp["feasible"]))}
        # VAL-4c (map spread) - `spread_db`, max - min over the map.
        if output == "spread_db":
            # the spread in dB ignores the NaN of infeasible points.
            return (
                float(np.nanmax(y) - np.nanmin(y)),
                info,
            )
        # BND-4 - per_bias is the variation over temperature in dB at each bias.
        per_bias = np.nanmax(y, axis=1) - np.nanmin(y, axis=1)
        # the bias with the largest variation.
        info["worst_bias_v"] = float(bias_axis[int(np.nanargmax(per_bias))])
        # `max_variation_over_t_at_fixed_bias_db` is the largest variation.
        return (
            float(np.nanmax(per_bias)),
            info,
        )
    # any other name selects no output.
    raise ValueError(f"unknown relOMA_map output {output!r}")


# CAL-14, VAL-4a/b/c, VAL-5, BND-4 - the LIGHTMATTER_2026 relOMA maps (bias 1.0-3.75 V x 0-105 degC, slide 9).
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
    plant: Any,  # plant = device (mixed units) - preset, Config or realized bank to measure - type Any
    target: Target | None = None,  # target = measurement (target units) - registered protocol, measurement conditions and published tolerance, or None - type Target | None
    *,
    ring: int = 0,  # ring = ring (1) - index of the ring under test - type int scalar
    **kw: Any,  # kw = conditions (protocol units) - explicit conditions passed to the named measurement - type Any
) -> ReplicaResult:  # return = map (target units) - relOMA level, spread or variation in dB, contour bias in V, or contour offsets in K - type ReplicaResult
    # a is the target's replica arguments merged with the caller's keywords.
    a = _helper_replica_args(target, kw)
    cfg, pp = assembly_resolved_plant(plant)
    # r is the ring under test.
    r = StaticRing(pp, n=ring)
    mode = a.get("mode", "oracle")
    # cond is the target's measurement conditions.
    cond = dict(getattr(target, "conditions", {}) or {})
    # an explicit `p_in_dbm` argument wins.
    if "p_in_dbm" in a:
        p_dbm = a["p_in_dbm"]
    else:
        # otherwise the target's `p_in_dbm`.
        p_dbm = cond.get("p_in_dbm")
        # a target that does not print the power uses the preset's.
        p_dbm = "preset" if p_dbm is None else p_dbm
    # p_in is the own-line power at the ring in W - the preset's line power, or from dBm with None meaning P_in -> 0.
    p_in = r.p_line_w if p_dbm == "preset" else _physics_dbm_to_w(p_dbm)
    output = a.get("output")
    # without an explicit output, the mode and arguments select it.
    if output is None:
        # `fixed_code` (VAL-5) reports contour offsets from the aligned peak.
        if mode == "fixed_code":
            output = "contour_offsets"
        elif a.get("contour_db") is not None:
            # VAL-4a/b - a contour level asks for the contour bias.
            output = "contour_bias_v"
        else:
            # CAL-14 - otherwise the relOMA level.
            output = "level_db"
    # the map axes - bias 1.0-3.75 V step 0.05, the small margins keep the end points.
    bias_axis = np.round(np.arange(1.0, 3.75 + 1e-9, 0.05), 4)
    # 0-105 degC step 5, the small margin keeping 105.
    t_axis_c = np.arange(0.0, 105.0 + 1e-9, 5.0)

    # physics_evaluate_map_output evaluates this ring's requested output for one map mode and power.
    physics_evaluate_map_output = functools.partial(_physics_evaluate_map_output, r, target, a, cond, output, bias_axis,
                                                    t_axis_c)
    # the primary uses the selected mode at the stated power.
    val, info = physics_evaluate_map_output(mode, p_in)
    # A contour offset measures a temperature interval. Only a contour read along the bias axis gives volts.
    unit = {"contour_bias_v": "v", "contour_offsets": "k"}.get(output, "db")
    out = ReplicaResult("relOMA_map", val, _helper_target_unit(target, unit),
                        target_id=getattr(target, "id", None), detail={"primary": info})
    # the contour bias has a variant relative to the map's own low-bias level.
    if output == "contour_bias_v":
        out.variants["relative_to_low_bias_level"] = info["contour_bias_relative_to_low_bias_level_v"]
        # note when the absolute contour is not reached.
        if not math.isfinite(val):
            out.notes.append(f"the {a['contour_db']} dB contour is not reached between 1.0 and 4.0 V (map from "
                             f"{info['reloma_db_at_1v']:.2f} to {info['reloma_db_min']:.2f} dB); the variant "
                             "'relative_to_low_bias_level' places it the printed 0.9 dB below the map's own "
                             "low-bias level instead")
    # the opposite ambient sweep direction is a variant of the contour offsets.
    if output == "contour_offsets" and a.get("with_variants", True):
        # other is the opposite of the primary direction.
        other = "down" if a.get("direction", "up") == "up" else "up"
        # The opposite sweep must keep the same heater drive to isolate the effect of its temperature history.
        v_o, i_o = _physics_evaluate_map_output(r, target, {**a, "direction": other}, cond, output, bias_axis,
                                                t_axis_c, mode, p_in, fixed_drive=info["u0"])
        out.variants[f"ambient_sweep={other}"] = v_o
        out.detail[f"ambient_sweep={other}"] = i_o
        # same is True when both directions give the same sampled offsets.
        same = np.allclose(np.r_[v_o["below_peak_k"], v_o["above_peak_k"]], np.r_[val["below_peak_k"],
                                                                                   val["above_peak_k"]],
                           equal_nan=True)
        hy = info.get("hysteresis_c")
        # The branch check can compare only ambients where both heat-balance roots were found.
        if hy is None:
            line = "No hysteresis above 0.05 linewidth was resolved at the sampled temperatures."
        else:
            # A gap beyond the branch threshold identifies the sampled temperature range with sweep hysteresis.
            line = (f"The line is hysteretic from {hy[0]:.2f} to {hy[1]:.2f} degC on this grid. "
                    f"The largest ring-temperature difference is {info['max_branch_gap_k']:.2f} K.")
        # Agreement at the sampled contour levels can coexist with a branch difference between samples.
        offsets = "agree" if same else "differ"
        direction = a.get("direction", "up")
        out.notes.append(f"The published sweep direction is unknown. The primary runs {direction}. "
                         f"The reverse sweep holds the same heater drive. {line} The sampled offsets {offsets}.")
    # `alternative_mode` gives a variant unless with_variants is false.
    alt = a.get("alternative_mode") if a.get("with_variants", True) else None
    # the alternative must differ from the primary mode, and fixed_code has none.
    if alt and alt != mode and mode != "fixed_code":
        v2, i2 = physics_evaluate_map_output(alt, p_in)
        out.variants[f"mode={alt}"] = v2
        out.detail[f"mode={alt}"] = i2
    # a variant at the preset's line power when the stated power differs from it by more than a relative 1e-9.
    if a.get("with_variants", True) and p_dbm != "preset" and abs(r.p_line_w - p_in) > 1e-9 * max(p_in, 1e-12):
        v3, i3 = physics_evaluate_map_output(mode, r.p_line_w)
        out.variants["p_in=preset_line_power"] = v3
        out.detail["p_in=preset_line_power"] = i3
    # the conditions record the line wavelength converted from m to nm.
    out.conditions = {**_packing_plant_record(cfg, pp), "ring": ring, "mode": mode, "output": output, "p_in_w": p_in,
                      "line_nm": r.lam_line * 1e9, "swing_pp_v": r.swing_pp_v,
                      "level_convention": {v: k for k, v in electrical.LEVEL_MODES.items()}[r.level_mode],
                      "data_heat": "on (random NRZ)", "rho": 0.5,
                      "reloma": "|T(level 1) - T(level 0)| at the through port (OMA / P_in)",
                      "map_axes": "bias 1.0-3.75 V step 0.05, 0-105 degC step 5 (contours: bias step 0.025 to 4.0 V)"}
    # The fixed-heater protocol follows one bias over ambient. Record the axes that actually generated its samples.
    if output == "contour_offsets":
        out.conditions.update(bias_v=float(a.get("bias_v", 2.25)), direction=a.get("direction", "up"),
                              sample_step_k=float(a.get("sample_step_k", 5.0)),
                              map_axes="ambient 0 to 105 degC at one reverse bias",
                              heater_setting="continuous drive fit to the observed peak temperature")
    return out
