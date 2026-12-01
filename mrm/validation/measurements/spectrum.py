# Sweep laser wavelength and recover the center, depth and width of a resonance.
from __future__ import annotations

import math
from collections.abc import Mapping
import numpy as np
from scipy import optimize
from mrm.units import T0_K

from mrm.validation.measurements.inputs import (
    ReplicaResult, _packing_plant_record, _helper_replica_args, _helper_target_unit, assembly_resolved_plant,
)
from mrm.validation.measurements.static_ring import StaticRing, _physics_fsr_m


# follow a quasi-static thermal branch on the ring-temperature grid t_grid in K.
# g is applied drive minus required drive, u_0 - u(T), at each grid point.
# positive g heats the ring.
# starting at fractional index i0, move with the sign of g to the first sign change.
# interpolate the root.
# return (root temperature in K, fractional grid index, hit_edge).
# hit_edge is true when the walk reaches a grid edge without a root.
# a fixed-drive root is stable where required drive u(T) increases with T.
def _solver_relax(
    t_grid: np.ndarray,
    g: np.ndarray,
    i0: float,
) -> tuple[
    float,
    float,
    bool,
]:
    n = g.size
    i = int(min(max(round(i0), 0), n - 1))
    if g[i] == 0.0:
        return (
            float(t_grid[i]),
            float(i),
            False,
        )
    if g[i] > 0:
        j = i
        while j + 1 < n and g[j + 1] > 0:
            j += 1
        if j + 1 >= n:
            return (
                float(t_grid[-1]),
                float(n - 1),
                True,
            )
        f = g[j] / (g[j] - g[j + 1])
        return (
            float(t_grid[j] + f * (t_grid[j + 1] - t_grid[j])),
            j + f,
            False,
        )
    j = i
    while j - 1 >= 0 and g[j - 1] < 0:
        j -= 1
    if j - 1 < 0:
        return (
            float(t_grid[0]),
            0.0,
            True,
        )
    f = g[j] / (g[j] - g[j - 1])
    return (
        float(t_grid[j] - f * (t_grid[j] - t_grid[j - 1])),
        j - f,
        False,
    )


# Protocol primitives (spectra, sweeps)
# Optical power in W from dBm - None (not printed) means P_in -> 0.
def _physics_dbm_to_w(p_dbm) -> float:
    return 0.0 if p_dbm is None else 1e-3 * 10.0 ** (float(p_dbm) / 10.0)


# (T_ring in K, T_heater in K, P_h in W) at drive u without light or data heat (TCR solved - P_in -> 0).
def _physics_ring_temps_from_drive(
    ring: StaticRing,
    u: float,
    t_base: float,  # t_base = t_base (K) - base (stage) temperature - type float scalar
) -> tuple[
    float,
    float,
    float,
]:
    p_h = float(ring.physics_power_from_u([u], t_base)[0])
    return (
        t_base + ring.z["hr"] * p_h,
        t_base + ring.z["hh"] * p_h,
        p_h,
    )


# measure one low-power through notch with no optical self-heating.
# t_ring and t_heater are ring and heater-resistor temperatures in K.
# sample n wavelengths across lam_guess +- half_window in m.
# the default half_window is FSR/2, which includes the anti-resonance.
# refine the notch minimum with bounded scalar minimization.
# return lam_min in m and linear transmissions t_min and t_max.
# er_db is 10 log10(t_max / t_min).
# fwhm_m is full width at half depth.
# fwhm_3db_m is width at T = t_max / 2, or 3 dB below the maximum.
# both widths are in m.
# q = lam_min / fwhm_m.
def _physics_notch(
    ring: StaticRing,
    *,
    t_ring: float,
    t_heater: float,
    v: float,  # v = v (V) - reverse bias - type float scalar
    lam_guess: float,
    half_window: float | None = None,
    n: int = 4001,
) -> dict:
    half = 0.5 * _physics_fsr_m(ring) if half_window is None else float(half_window)
    lam = np.linspace(lam_guess - half, lam_guess + half, int(n))
    thru = ring.physics_optics(lam, [t_ring], [t_heater], v)["thru0"][0]
    i = int(np.argmin(thru))

    # through transmission (fraction, level 0) at laser wavelength x (m).
    def physics_through_at(x) -> float:
        return float(ring.physics_optics([x], [t_ring], [t_heater], v)["thru0"][0, 0])
    lo, hi = lam[max(i - 2, 0)], lam[min(i + 2, lam.size - 1)]
    res = optimize.minimize_scalar(physics_through_at, bounds=(lo, hi), method="bounded",
                                   options={"xatol": 1e-17, "maxiter": 200})
    lam_min, t_min = (float(res.x), float(res.fun)) if res.fun <= thru[i] else (float(lam[i]), float(thru[i]))
    t_max = float(thru.max())

    # Full width (m) of the notch at through transmission `level` - nan when the level is not crossed.
    def physics_notch_width(level):
        if not t_min < level < t_max:
            return math.nan
        left = np.flatnonzero((thru >= level) & (lam < lam_min))
        right = np.flatnonzero((thru >= level) & (lam > lam_min))
        if left.size == 0 or right.size == 0:
            return math.nan
        a = optimize.brentq(lambda x: physics_through_at(x) - level, lam[left[-1]], lam_min, xtol=1e-17)
        b = optimize.brentq(lambda x: physics_through_at(x) - level, lam_min, lam[right[0]], xtol=1e-17)
        return b - a
    fwhm = physics_notch_width(0.5 * (t_max + t_min))
    return {"lam_min": lam_min, "t_min": t_min, "t_max": t_max,
            "er_db": 10.0 * math.log10(t_max / t_min) if t_min > 0 else math.inf,
            "fwhm_m": fwhm, "fwhm_3db_m": physics_notch_width(0.5 * t_max), "q": lam_min / fwhm if fwhm > 0 else math.nan}


# sweep laser wavelength at fixed heater drive u0 with quasi-static optical self-heating.
# lam_grid has shape (L,) in m.
# t_grid is the ring-temperature grid in K.
# direction='up' increases
# wavelength, as in a red sweep through a thermal triangle.
# 'down' decreases wavelength.
# start='cold' or 'hot' starts at the lower or upper temperature edge.
# i_start overrides that choice
# with a fractional grid index.
# state can supply a precomputed StaticRing.physics_state_grid result.
# return wavelength lam in sweep order, temperature t_ring in K, through and drop fractions per input power, fractional grid index idx and boolean hit_edge.
# each output has shape (L,).
def _physics_laser_sweep(
    ring: StaticRing,
    lam_grid,
    t_grid,
    *,
    u0: float,
    t_base: float,
    p_in_w: float,
    v_lo: float = 0.0,
    v_hi: float | None = None,
    rho: float = 0.5,
    direction: str = "up",
    start: str = "cold",
    state: dict | None = None,
    i_start: float | None = None,
) -> dict:
    lam_grid = np.asarray(lam_grid, dtype=float)
    tg = np.asarray(t_grid, dtype=float)
    grid_state = state if state is not None else ring.physics_state_grid(lam_grid, tg, t_base=t_base, p_in_w=p_in_w,
                                                                 v_lo=v_lo, v_hi=v_hi, rho=rho)
    drive_excess = u0 - grid_state["u"]                 # u_0 - u(T) - the ring heats where it is positive
    order = np.arange(lam_grid.size) if direction == "up" else np.arange(lam_grid.size)[::-1]
    i_prev = (0.0 if start == "cold" else float(tg.size - 1)) if i_start is None else float(i_start)
    out = {k: np.zeros(lam_grid.size) for k in ("t_ring", "thru", "drop", "idx")}
    edge = np.zeros(lam_grid.size, bool)
    idx = np.arange(tg.size, dtype=float)
    for j, col in enumerate(order):
        t, i_prev, edge_hit = _solver_relax(tg, drive_excess[:, col], i_prev)
        out["t_ring"][j] = t
        out["idx"][j] = i_prev
        out["thru"][j] = np.interp(i_prev, idx, grid_state["thru_avg"][:, col])
        out["drop"][j] = np.interp(i_prev, idx, grid_state["drop_avg"][:, col])
        edge[j] = edge_hit
    out["lam"] = lam_grid[order]
    out["hit_edge"] = edge
    return out


# Position of the through minimum of a swept spectrum at power p_in_w (W) - the thermal triangle.
# a coarse sweep (steps of coarse_pm, pm) covers the whole dragged notch.
# a fine sweep (steps of fine_pm, pm) around the minimum then continues from the coarse state.
# returns lam_min (m), t_min (through per unit power), t_ring_at_min (K), the coarse sweep, the edge flag and lam_cold (the cold notch position, m).
def _physics_dip_at_power(
    ring: StaticRing,
    *,
    u0: float,
    t_base: float,
    p_in_w: float,
    v: float,
    direction: str = "up",
    coarse_pm: float = 4.0,
    fine_pm: float = 0.1,
) -> dict:
    t_cold, t_heater_cold, _ = _physics_ring_temps_from_drive(ring, u0, t_base)
    lam0 = ring.lam_res + float(ring.physics_thermal_shift_m(t_cold)) + float(ring.physics_junction_shift_m(v)[0])
    fwhm_m = ring.lam_res / ring.q_loaded
    width_k = ring.physics_linewidth_k(t_cold)
    rise_max_k = ring.z["or"] * p_in_w                       # absorbed fraction <= 1
    drag_m = float(ring.physics_s_at(t_cold + rise_max_k)) * rise_max_k
    lam = np.arange(lam0 - 4 * fwhm_m, lam0 + drag_m + 4 * fwhm_m, coarse_pm * 1e-12)
    if direction == "down":
        lam = lam[::-1]
    step_k = width_k / 80.0
    tg = np.arange(t_cold - 3 * width_k, t_cold + rise_max_k + 3 * width_k, step_k)
    lam_sorted = np.sort(lam)
    coarse = _physics_laser_sweep(ring, lam_sorted, tg, u0=u0, t_base=t_base, p_in_w=p_in_w, v_lo=v, direction=direction)
    j = int(np.argmin(coarse["thru"]))
    j0 = max(j - 3, 0)
    lam_a, lam_b = coarse["lam"][j0], coarse["lam"][min(j + 3, coarse["lam"].size - 1)]
    lam_fine = np.arange(min(lam_a, lam_b), max(lam_a, lam_b) + 0.5 * fine_pm * 1e-12, fine_pm * 1e-12)
    t_at_min = coarse["t_ring"][j]
    tg_fine = np.arange(min(t_at_min, coarse["t_ring"][j0]) - 1.5 * width_k,
                        max(t_at_min, coarse["t_ring"][j0]) + 1.5 * width_k, width_k / 400.0)
    i_start = float(np.interp(coarse["t_ring"][j0], tg_fine, np.arange(tg_fine.size)))
    fine = _physics_laser_sweep(ring, lam_fine, tg_fine, u0=u0, t_base=t_base, p_in_w=p_in_w, v_lo=v, direction=direction,
                        i_start=i_start)
    k = int(np.argmin(fine["thru"]))
    return {"lam_min": float(fine["lam"][k]), "t_min": float(fine["thru"][k]),
            "t_ring_at_min": float(fine["t_ring"][k]), "coarse": coarse,
            "hit_edge": bool(np.any(coarse["hit_edge"]) or np.any(fine["hit_edge"])), "lam_cold": lam0}


# Measured resonance position - the through minimum of a laser sweep at P_in (W) - P_in -> 0 gives the cold notch (`_physics_notch`), a positive P_in the swept thermal triangle (`_physics_dip_at_power`).
def _physics_resonance_position(
    ring: StaticRing,
    *,
    u0: float,
    t_base: float,
    v: float,
    p_in_w: float,
    direction: str = "up",
) -> dict:
    if p_in_w <= 0.0:
        t_r, t_h, p_h = _physics_ring_temps_from_drive(ring, u0, t_base)
        guess = ring.lam_res + float(ring.physics_thermal_shift_m(t_r)) + float(ring.physics_junction_shift_m(v)[0])
        notch = _physics_notch(ring, t_ring=t_r, t_heater=t_h, v=v, lam_guess=guess)
        notch.update(t_ring=t_r, t_heater=t_h, p_heater_w=p_h)
        return notch
    return _physics_dip_at_power(ring, u0=u0, t_base=t_base, p_in_w=p_in_w, v=v, direction=direction)


# Base (stage) temperature (K) - args['t_c'] (degC) when it is a number, else the reference temperature of the cold resonance (optics.t_ref_k - the replicas assume the bench measured at the reference temperature).
def _helper_t_base_k(
    args: Mapping,
    ring: StaticRing,
) -> float:
    t = args.get("t_c")
    if isinstance(t, (int, float)) and not isinstance(t, bool):
        return float(t) + T0_K
    return ring.t_ref


# the topologies a replica evaluates - args['topology'] (one name or a list), else `ring_default`.
def _helper_topologies(
    args: Mapping,
    ring_default: str,
) -> list[str]:
    t = args.get("topology")
    if t is None:
        return [ring_default]
    return [t] if isinstance(t, str) else list(t)


# the realized topology of ring n - `add_drop` when it has a drop coupler, else `all_pass`.
def _helper_plant_topology(
    pp,
    n: int = 0,
) -> str:
    return "add_drop" if float(np.asarray(pp.optics.kappa2_drop)[0, n]) > 0 else "all_pass"


# Replicas - G25 bench protocols (laser sweeps at P_in -> 0 unless stated)
# CAL-1 (loaded Q) - a low-power laser sweep through the notch, Q_L = lambda_min / FWHM.
# FWHM is the full width at half depth of the through notch (linear).
# Conditions as the target assumes ("low power, cold, 0 V") - P_in -> 0 unless `p_in_dbm` is given (then the swept triangle is read the same way), heater `heater_v` (default 0 V, bench voltage source), bias `bias_v` (default 0 V), stage at the reference temperature.
# the primary topology is the plant's own - the other topology is a variant.
# Variant `3db_below_max` -
# the width where T = T_max / 2.
def physics_loaded_q_from_3db_width(
    plant,
    target=None,
    *,
    ring: int = 0,
    **kw,
) -> ReplicaResult:
    a = _helper_replica_args(target, kw)
    cfg, pp = assembly_resolved_plant(plant)
    own = _helper_plant_topology(pp, ring)
    topos = list(dict.fromkeys([own] + _helper_topologies(a, own) + ["all_pass", "add_drop"]))
    v_h = float(a.get("heater_v") or 0.0)
    bias = float(a.get("bias_v") or 0.0)
    p_in = _physics_dbm_to_w(a.get("p_in_dbm"))
    res = {}
    for tp in topos:
        r = StaticRing(pp, n=ring, topology=tp, driver_law="bench_voltage")
        tb = _helper_t_base_k(a, r)
        if p_in <= 0:
            t_r, t_h, _ = _physics_ring_temps_from_drive(r, v_h, tb)
            guess = r.lam_res + float(r.physics_thermal_shift_m(t_r)) + float(r.physics_junction_shift_m(bias)[0])
            nt = _physics_notch(r, t_ring=t_r, t_heater=t_h, v=bias, lam_guess=guess)
            res[tp] = {"q": nt["q"], "q_3db": nt["lam_min"] / nt["fwhm_3db_m"], "er_db": nt["er_db"],
                       "fwhm_pm": nt["fwhm_m"] * 1e12, "lam_min_nm": nt["lam_min"] * 1e9}
        else:
            d = _physics_dip_at_power(r, u0=v_h, t_base=tb, p_in_w=p_in, v=bias)
            sw = d["coarse"]
            tmin, tmax = float(np.min(sw["thru"])), float(np.max(sw["thru"]))
            lev = 0.5 * (tmin + tmax)
            below = sw["lam"][sw["thru"] <= lev]
            fw = float(below.max() - below.min()) if below.size else math.nan
            res[tp] = {"q": d["lam_min"] / fw, "q_3db": math.nan, "fwhm_pm": fw * 1e12,
                       "lam_min_nm": d["lam_min"] * 1e9}
    out = ReplicaResult("loaded_q_from_3db_width", float(res[own]["q"]), _helper_target_unit(target, "1"),
                        target_id=getattr(target, "id", None))
    out.variants = {f"topology={tp}": float(v["q"]) for tp, v in res.items() if tp != own}
    out.variants["width=3db_below_max"] = float(res[own]["q_3db"])
    out.detail = res
    out.conditions = {**_packing_plant_record(cfg, pp), "ring": ring, "topology": own, "heater_v": v_h, "bias_v": bias,
                      "p_in_w": p_in, "t_base_c": _helper_t_base_k(a, StaticRing(pp, n=ring)) - T0_K,
                      "readout": "full width at half depth (linear) of the through notch; Q = lambda_min / FWHM",
                      "assumption": "P_in -> 0, heater 0 V, bias 0 V (not printed; the calibration target reads it as "
                                    "low power, cold, 0 V)"
                      if p_in <= 0 else "swept at the stated power (thermal triangle)"}
    return out
