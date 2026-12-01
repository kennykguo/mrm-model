# Sweep laser wavelength and recover the center, depth and width of a resonance.
from __future__ import annotations

import functools
import math
from collections.abc import Mapping
from typing import Any
import numpy as np
from numpy.typing import ArrayLike
from scipy import optimize
from mrm.params.realization.properties import PlantParams
from mrm.units import T0_K
from mrm.validation.target_measurements.types import Target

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
# axes - M = ring-temperature grid points.
def _solver_relax(
    t_grid: np.ndarray,  # t_grid = T_grid (K) - ascending ring-temperature grid - type float64 ndarray, shape (M,)
    g: np.ndarray,  # g = g (drive units) - applied drive minus required drive u_0 - u(T) at each grid point - type float64 ndarray, shape (M,)
    i0: float,  # i0 = i_0 (samples) - fractional grid index where the walk starts - type float scalar
) -> tuple[
    float,  # return[0] = T_root (K) - ring temperature of the root - type float scalar
    float,  # return[1] = index (samples) - fractional grid index of the root - type float scalar
    bool,  # return[2] = hit_edge (1) - the walk reached a grid edge without a root - type bool scalar
]:
    n = g.size
    # start at the nearest grid index inside the grid.
    i = int(min(max(round(i0), 0), n - 1))
    # the starting point is already a root.
    if g[i] == 0.0:
        return (
            float(t_grid[i]),
            float(i),
            False,
        )
    # positive g heats the ring, so walk towards hotter grid points.
    if g[i] > 0:
        j = i
        # advance while the next point still heats the ring.
        while j + 1 < n and g[j + 1] > 0:
            j += 1
        # the walk reached the hot edge without a root.
        if j + 1 >= n:
            return (
                float(t_grid[-1]),
                float(n - 1),
                True,
            )
        # interpolate the root linearly between the last heating point and the next.
        f = g[j] / (g[j] - g[j + 1])
        # the interpolated root lies inside the grid.
        return (
            float(t_grid[j] + f * (t_grid[j + 1] - t_grid[j])),
            j + f,
            False,
        )
    # negative g cools the ring, so walk towards colder grid points.
    j = i
    # retreat while the previous point still cools the ring.
    while j - 1 >= 0 and g[j - 1] < 0:
        j -= 1
    # the walk reached the cold edge without a root.
    if j - 1 < 0:
        return (
            float(t_grid[0]),
            0.0,
            True,
        )
    # interpolate the root linearly between the last cooling point and the previous one.
    f = g[j] / (g[j] - g[j - 1])
    return (
        float(t_grid[j] - f * (t_grid[j] - t_grid[j - 1])),
        j - f,
        False,
    )


# Protocol primitives (spectra, sweeps)
# Optical power in W from dBm - None (not printed) means P_in -> 0.
def _physics_dbm_to_w(
    p_dbm: float | None,  # p_dbm = P_dBm (dBm) - optical power, or None when it is not printed - type float | None
) -> float:  # return = P (W) - optical power - type float scalar
    # None means P_in -> 0 - otherwise P = 1 mW x 10^(P_dBm / 10).
    return 0.0 if p_dbm is None else 1e-3 * 10.0 ** (float(p_dbm) / 10.0)


# (T_ring in K, T_heater in K, P_h in W) at drive u without light or data heat (TCR solved - P_in -> 0).
def _physics_ring_temps_from_drive(
    ring: StaticRing,  # ring = ring (mixed units) - selected ring with its heater driver and DC thermal gains - type StaticRing
    u: float,  # u = u (drive units) - heater drive, normalized or in V for bench_voltage - type float scalar
    t_base: float,  # t_base = t_base (K) - base (stage) temperature - type float scalar
) -> tuple[
    float,  # return[0] = T_ring (K) - ring temperature - type float scalar
    float,  # return[1] = T_heater (K) - heater-resistor temperature - type float scalar
    float,  # return[2] = P_h (W) - heater power - type float scalar
]:
    # heater power at this drive with the TCR solved.
    p_h = float(ring.physics_power_from_u([u], t_base)[0])
    # without light or data heat, T_ring = T_base + Z_hr P_h and T_heater = T_base + Z_hh P_h.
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
    ring: StaticRing,  # ring = ring (mixed units) - selected ring whose through port is swept - type StaticRing
    *,
    t_ring: float,  # t_ring = T_ring (K) - ring temperature held during the sweep - type float scalar
    t_heater: float,  # t_heater = T_heater (K) - heater-resistor temperature held during the sweep - type float scalar
    v: float,  # v = v (V) - reverse bias - type float scalar
    lam_guess: float,  # lam_guess = lambda_guess (m) - expected notch wavelength at the window center - type float scalar
    half_window: float | None = None,  # half_window = half (m) - half width of the sampled window, or None for FSR/2 - type float | None
    n: int = 4001,  # n = samples (1) - number of sampled wavelengths - type int scalar
) -> dict:  # return = notch (mixed units) - lam_min, fwhm_m and fwhm_3db_m in m, t_min and t_max linear, er_db in dB and q - type dict
    # the default half window FSR/2 includes the anti-resonance.
    half = 0.5 * _physics_fsr_m(ring) if half_window is None else float(half_window)
    # sample n wavelengths across lam_guess +- half_window.
    lam = np.linspace(lam_guess - half, lam_guess + half, int(n))
    thru = ring.physics_optics(lam, [t_ring], [t_heater], v)["thru0"][0]
    # i is the index of the sampled through minimum.
    i = int(np.argmin(thru))
    # optics_args are the ring, temperatures and bias held fixed while the wavelength varies.
    optics_args = (ring, t_ring, t_heater, v)
    # bracket the sampled minimum by two samples on each side.
    lo, hi = lam[max(i - 2, 0)], lam[min(i + 2, lam.size - 1)]
    # refine the notch minimum with bounded scalar minimization.
    res = optimize.minimize_scalar(_physics_through_at, bounds=(lo, hi), args=optics_args, method="bounded",
                                   options={"xatol": 1e-17, "maxiter": 200})
    # keep the sampled minimum when the refinement finds nothing lower.
    lam_min, t_min = (float(res.x), float(res.fun)) if res.fun <= thru[i] else (float(lam[i]), float(thru[i]))
    # t_max is the largest sampled transmission.
    t_max = float(thru.max())
    # physics_notch_width measures this sampled notch at one through level.
    physics_notch_width = functools.partial(_physics_notch_width, lam, thru, lam_min, t_min, t_max, optics_args)
    # fwhm_m is the full width at half depth.
    fwhm = physics_notch_width(0.5 * (t_max + t_min))
    # er_db = 10 log10(t_max / t_min), fwhm_3db_m is the width at T = t_max / 2 and q = lam_min / fwhm_m - a zero minimum or width gives inf or nan.
    return {"lam_min": lam_min, "t_min": t_min, "t_max": t_max,
            "er_db": 10.0 * math.log10(t_max / t_min) if t_min > 0 else math.inf,
            "fwhm_m": fwhm, "fwhm_3db_m": physics_notch_width(0.5 * t_max), "q": lam_min / fwhm if fwhm > 0 else math.nan}


# through transmission (fraction, level 0) at laser wavelength x (m).
# _physics_notch refines and measures its notch with this single-wavelength evaluation.
def _physics_through_at(
    x: float,  # x = lambda (m) - laser wavelength - type float scalar
    ring: StaticRing,  # ring = ring (mixed units) - selected ring whose through port is swept - type StaticRing
    t_ring: float,  # t_ring = T_ring (K) - ring temperature held during the sweep - type float scalar
    t_heater: float,  # t_heater = T_heater (K) - heater-resistor temperature held during the sweep - type float scalar
    v: float,  # v = v (V) - reverse bias - type float scalar
) -> float:  # return = T (1) - level-0 through transmission - type float scalar
    # the single wavelength and temperature give one level-0 through fraction.
    return float(ring.physics_optics([x], [t_ring], [t_heater], v)["thru0"][0, 0])


# level-0 through transmission at laser wavelength x (m) minus the level `level`.
# its roots are the two crossings that set a notch width in _physics_notch_width.
def _physics_through_minus_level(
    x: float,  # x = lambda (m) - laser wavelength - type float scalar
    ring: StaticRing,  # ring = ring (mixed units) - selected ring whose through port is swept - type StaticRing
    t_ring: float,  # t_ring = T_ring (K) - ring temperature held during the sweep - type float scalar
    t_heater: float,  # t_heater = T_heater (K) - heater-resistor temperature held during the sweep - type float scalar
    v: float,  # v = v (V) - reverse bias - type float scalar
    level: float,  # level = T_level (1) - through transmission at which the width is measured - type float scalar
) -> float:  # return = error (1) - T(x) - level - type float scalar
    # T(x) - level vanishes where the notch crosses the level.
    return _physics_through_at(x, ring, t_ring, t_heater, v) - level


# Full width (m) of the notch at through transmission `level` - nan when the level is not crossed.
# axes - L = sampled wavelengths.
def _physics_notch_width(
    lam: np.ndarray,  # lam = lambda (m) - sampled wavelengths across the window - type float64 ndarray, shape (L,)
    thru: np.ndarray,  # thru = T (1) - level-0 through transmission at each sampled wavelength - type float64 ndarray, shape (L,)
    lam_min: float,  # lam_min = lambda_min (m) - refined notch minimum - type float scalar
    t_min: float,  # t_min = T_min (1) - through transmission at the notch minimum - type float scalar
    t_max: float,  # t_max = T_max (1) - largest sampled through transmission - type float scalar
    optics_args: tuple,  # optics_args = held (mixed units) - ring, ring temperature in K, heater temperature in K and bias in V passed to _physics_through_at - type tuple[StaticRing, float, float, float]
    level: float,  # level = T_level (1) - through transmission at which the width is measured - type float scalar
) -> float:  # return = width (m) - full width of the notch at that level, or nan - type float scalar
    # a level outside the notch is not crossed.
    if not t_min < level < t_max:
        return math.nan
    # samples at or above the level on the short-wavelength side of the minimum.
    left = np.flatnonzero((thru >= level) & (lam < lam_min))
    # samples at or above the level on the long-wavelength side of the minimum.
    right = np.flatnonzero((thru >= level) & (lam > lam_min))
    # without a crossing on both sides the width is undefined.
    if left.size == 0 or right.size == 0:
        return math.nan
    # a is the short-wavelength crossing of the level, between the last sample above it and the minimum.
    a = optimize.brentq(_physics_through_minus_level, lam[left[-1]], lam_min, args=(*optics_args, level), xtol=1e-17)
    # b is the long-wavelength crossing of the level, between the minimum and the first sample above it.
    b = optimize.brentq(_physics_through_minus_level, lam_min, lam[right[0]], args=(*optics_args, level), xtol=1e-17)
    # the full width is the distance between the two crossings.
    return b - a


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
# axes - L = swept wavelengths, M = ring-temperature grid points.
def _physics_laser_sweep(
    ring: StaticRing,  # ring = ring (mixed units) - selected ring whose through and drop ports are swept - type StaticRing
    lam_grid: ArrayLike,  # lam_grid = lambda (m) - swept laser wavelengths in ascending order - type array-like, shape (L,)
    t_grid: ArrayLike,  # t_grid = T_grid (K) - ascending ring-temperature grid - type array-like, shape (M,)
    *,
    u0: float,  # u0 = u_0 (drive units) - fixed heater drive, normalized or in V for bench_voltage - type float scalar
    t_base: float,  # t_base = T_base (K) - stage temperature - type float scalar
    p_in_w: float,  # p_in_w = P_in (W) - probe-line power at the ring - type float scalar
    v_lo: float = 0.0,  # v_lo = V_0 (V) - level-0 reverse bias - type float scalar
    v_hi: float | None = None,  # v_hi = V_1 (V) - level-1 reverse bias, or None for CW at v_lo - type float | None
    rho: float = 0.5,  # rho = rho (1) - probability of NRZ level 1 - type float scalar
    direction: str = "up",  # direction = direction (1) - up for increasing wavelength, down for decreasing - type str scalar
    start: str = "cold",  # start = edge (1) - cold or hot temperature edge where the sweep starts - type str scalar
    state: dict | None = None,  # state = grid_state (mixed units) - precomputed StaticRing.physics_state_grid result, or None - type dict | None
    i_start: float | None = None,  # i_start = i_0 (samples) - fractional grid index overriding start, or None - type float | None
) -> dict:  # return = sweep (mixed units) - lam (m), t_ring (K), thru and drop fractions per input power, idx (samples) and hit_edge, each shape (L,) - type dict
    lam_grid = np.asarray(lam_grid, dtype=float)
    tg = np.asarray(t_grid, dtype=float)
    # state can supply a precomputed StaticRing.physics_state_grid result.
    grid_state = state if state is not None else ring.physics_state_grid(lam_grid, tg, t_base=t_base, p_in_w=p_in_w,
                                                                 v_lo=v_lo, v_hi=v_hi, rho=rho)
    drive_excess = u0 - grid_state["u"]                 # u_0 - u(T) - the ring heats where it is positive
    # direction='up' increases wavelength - 'down' decreases it.
    order = np.arange(lam_grid.size) if direction == "up" else np.arange(lam_grid.size)[::-1]
    # start at the cold or hot temperature edge unless i_start gives a fractional grid index.
    i_prev = (0.0 if start == "cold" else float(tg.size - 1)) if i_start is None else float(i_start)
    out = {k: np.zeros(lam_grid.size) for k in ("t_ring", "thru", "drop", "idx")}
    edge = np.zeros(lam_grid.size, bool)
    idx = np.arange(tg.size, dtype=float)
    # relax along the quasi-static thermal branch, starting from the previous wavelength's state.
    for j, col in enumerate(order):
        # t is the root ring temperature in K at this wavelength.
        t, i_prev, edge_hit = _solver_relax(tg, drive_excess[:, col], i_prev)
        out["t_ring"][j] = t
        out["idx"][j] = i_prev
        # interpolate the level-averaged through fraction at the fractional grid index.
        out["thru"][j] = np.interp(i_prev, idx, grid_state["thru_avg"][:, col])
        # interpolate the level-averaged drop fraction at the same index.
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
    ring: StaticRing,  # ring = ring (mixed units) - selected ring whose through port is swept - type StaticRing
    *,
    u0: float,  # u0 = u_0 (drive units) - fixed heater drive, normalized or in V for bench_voltage - type float scalar
    t_base: float,  # t_base = T_base (K) - stage temperature - type float scalar
    p_in_w: float,  # p_in_w = P_in (W) - probe-line power at the ring - type float scalar
    v: float,  # v = v (V) - reverse bias - type float scalar
    direction: str = "up",  # direction = direction (1) - up for increasing wavelength, down for decreasing - type str scalar
    coarse_pm: float = 4.0,  # coarse_pm = step (pm) - wavelength step of the coarse sweep - type float scalar
    fine_pm: float = 0.1,  # fine_pm = step (pm) - wavelength step of the fine sweep - type float scalar
) -> dict:  # return = dip (mixed units) - lam_min (m), t_min, t_ring_at_min (K), coarse sweep, hit_edge and lam_cold (m) - type dict
    # the ring and heater temperatures at this drive without light.
    t_cold, t_heater_cold, _ = _physics_ring_temps_from_drive(ring, u0, t_base)
    # lam_cold is the cold notch position - the cold resonance plus its thermal and junction shifts.
    lam0 = ring.lam_res + float(ring.physics_thermal_shift_m(t_cold)) + float(ring.physics_junction_shift_m(v)[0])
    # loaded linewidth lambda / Q_L in m.
    fwhm_m = ring.lam_res / ring.q_loaded
    width_k = ring.physics_linewidth_k(t_cold)
    # the largest optical rise is Z_or P_in, because the absorbed fraction is at most 1.
    rise_max_k = ring.z["or"] * p_in_w                       # absorbed fraction <= 1
    # drag_m estimates the notch drag as the slope at the hottest ring temperature times that rise.
    drag_m = float(ring.physics_s_at(t_cold + rise_max_k)) * rise_max_k
    # a coarse sweep in steps of coarse_pm covers the whole dragged notch with four linewidths of margin.
    lam = np.arange(lam0 - 4 * fwhm_m, lam0 + drag_m + 4 * fwhm_m, coarse_pm * 1e-12)
    # a down sweep runs from long to short wavelengths.
    if direction == "down":
        lam = lam[::-1]
    # the temperature grid resolves one linewidth in 80 steps.
    step_k = width_k / 80.0
    # the temperature grid spans the cold ring to the largest rise with three linewidths of margin.
    tg = np.arange(t_cold - 3 * width_k, t_cold + rise_max_k + 3 * width_k, step_k)
    lam_sorted = np.sort(lam)
    coarse = _physics_laser_sweep(ring, lam_sorted, tg, u0=u0, t_base=t_base, p_in_w=p_in_w, v_lo=v, direction=direction)
    # j is the coarse sample of the through minimum.
    j = int(np.argmin(coarse["thru"]))
    # j0 is three samples before the minimum in sweep order, where the fine sweep starts.
    j0 = max(j - 3, 0)
    # the fine sweep spans three coarse samples on each side of the minimum.
    lam_a, lam_b = coarse["lam"][j0], coarse["lam"][min(j + 3, coarse["lam"].size - 1)]
    # a fine sweep in steps of fine_pm - the extra half step includes the end point.
    lam_fine = np.arange(min(lam_a, lam_b), max(lam_a, lam_b) + 0.5 * fine_pm * 1e-12, fine_pm * 1e-12)
    t_at_min = coarse["t_ring"][j]
    # a finer temperature grid, 400 steps per linewidth, around the coarse states with 1.5 linewidths of margin.
    tg_fine = np.arange(min(t_at_min, coarse["t_ring"][j0]) - 1.5 * width_k,
                        max(t_at_min, coarse["t_ring"][j0]) + 1.5 * width_k, width_k / 400.0)
    # the fine sweep continues from the coarse state at j0.
    i_start = float(np.interp(coarse["t_ring"][j0], tg_fine, np.arange(tg_fine.size)))
    fine = _physics_laser_sweep(ring, lam_fine, tg_fine, u0=u0, t_base=t_base, p_in_w=p_in_w, v_lo=v, direction=direction,
                        i_start=i_start)
    # k is the fine sample of the through minimum.
    k = int(np.argmin(fine["thru"]))
    return {"lam_min": float(fine["lam"][k]), "t_min": float(fine["thru"][k]),
            "t_ring_at_min": float(fine["t_ring"][k]), "coarse": coarse,
            "hit_edge": bool(np.any(coarse["hit_edge"]) or np.any(fine["hit_edge"])), "lam_cold": lam0}


# Measured resonance position - the through minimum of a laser sweep at P_in (W) - P_in -> 0 gives the cold notch (`_physics_notch`), a positive P_in the swept thermal triangle (`_physics_dip_at_power`).
def _physics_resonance_position(
    ring: StaticRing,  # ring = ring (mixed units) - selected ring whose through port is swept - type StaticRing
    *,
    u0: float,  # u0 = u_0 (drive units) - fixed heater drive, normalized or in V for bench_voltage - type float scalar
    t_base: float,  # t_base = T_base (K) - stage temperature - type float scalar
    v: float,  # v = v (V) - reverse bias - type float scalar
    p_in_w: float,  # p_in_w = P_in (W) - probe-line power at the ring - type float scalar
    direction: str = "up",  # direction = direction (1) - up for increasing wavelength, down for decreasing - type str scalar
) -> dict:  # return = position (mixed units) - through minimum lam_min (m) with the notch or dip read-outs - type dict
    # P_in -> 0 gives the cold notch.
    if p_in_w <= 0.0:
        t_r, t_h, p_h = _physics_ring_temps_from_drive(ring, u0, t_base)
        # guess the notch at the cold resonance plus its thermal and junction shifts.
        guess = ring.lam_res + float(ring.physics_thermal_shift_m(t_r)) + float(ring.physics_junction_shift_m(v)[0])
        notch = _physics_notch(ring, t_ring=t_r, t_heater=t_h, v=v, lam_guess=guess)
        notch.update(t_ring=t_r, t_heater=t_h, p_heater_w=p_h)
        # the cold notch also records the ring and heater temperatures and the heater power.
        return notch
    # a positive P_in reads the swept thermal triangle.
    return _physics_dip_at_power(ring, u0=u0, t_base=t_base, p_in_w=p_in_w, v=v, direction=direction)


# Base (stage) temperature (K) - args['t_c'] (degC) when it is a number, else the reference temperature of the cold resonance (optics.t_ref_k - the replicas assume the bench measured at the reference temperature).
def _helper_t_base_k(
    args: Mapping,  # args = args (protocol units) - merged replica arguments that may give t_c in degC - type Mapping
    ring: StaticRing,  # ring = ring (mixed units) - selected ring whose cold resonance reference temperature is the fallback - type StaticRing
) -> float:  # return = T_base (K) - stage temperature - type float scalar
    t = args.get("t_c")
    # a numeric t_c in degC converts to K.
    if isinstance(t, (int, float)) and not isinstance(t, bool):
        return float(t) + T0_K
    return ring.t_ref


# the topologies a replica evaluates - args['topology'] (one name or a list), else `ring_default`.
def _helper_topologies(
    args: Mapping,  # args = args (protocol units) - merged replica arguments that may name topologies - type Mapping
    ring_default: str,  # ring_default = topology (1) - topology used when the arguments name none - type str scalar
) -> list[str]:  # return = topologies (1) - add_drop or all_pass names to evaluate - type list[str]
    t = args.get("topology")
    # without a topology argument the default topology is used.
    if t is None:
        return [ring_default]
    # the argument holds one name or a list of names.
    return [t] if isinstance(t, str) else list(t)


# the realized topology of ring n - `add_drop` when it has a drop coupler, else `all_pass`.
def _helper_plant_topology(
    pp: PlantParams,  # pp = bank (mixed units) - realized optics with the drop coupling of each ring - type PlantParams
    n: int = 0,  # n = ring (1) - index of the ring - type int scalar
) -> str:  # return = topology (1) - add_drop or all_pass - type str scalar
    # a positive drop coupling makes the ring add_drop.
    return "add_drop" if float(np.asarray(pp.optics.kappa2_drop)[0, n]) > 0 else "all_pass"


# Replicas - G25 bench protocols (laser sweeps at P_in -> 0 unless stated)
# CAL-1 (loaded Q) - a low-power laser sweep through the notch, Q_L = lambda_min / FWHM.
# FWHM is the full width at half depth of the through notch (linear).
# Conditions as the target assumes ("low power, cold, 0 V") - P_in -> 0 unless `p_in_dbm` is given (then the swept triangle is read the same way), heater `heater_v` (default 0 V, bench voltage source), bias `bias_v` (default 0 V), stage at the reference temperature.
# the primary topology is the plant's own - the other topology is a variant.
# Variant `3db_below_max` -
# the width where T = T_max / 2.
def physics_loaded_q_from_3db_width(
    plant: Any,  # plant = device (mixed units) - preset, Config or realized bank to measure - type Any
    target: Target | None = None,  # target = measurement (target units) - registered protocol, measurement conditions and published tolerance, or None - type Target | None
    *,
    ring: int = 0,  # ring = n (1) - index of the ring under test - type int scalar
    **kw: Any,  # kw = conditions (protocol units) - explicit conditions passed to the named measurement - type Any
) -> ReplicaResult:  # return = prediction (1) - loaded Q of the plant's own topology with topology and width variants - type ReplicaResult
    # a is the target's replica arguments merged with the caller's keywords.
    a = _helper_replica_args(target, kw)
    cfg, pp = assembly_resolved_plant(plant)
    own = _helper_plant_topology(pp, ring)
    # the plant's own topology first, then the listed ones and both standard topologies, without repeats.
    topos = list(dict.fromkeys([own] + _helper_topologies(a, own) + ["all_pass", "add_drop"]))
    v_h = float(a.get("heater_v") or 0.0)
    bias = float(a.get("bias_v") or 0.0)
    p_in = _physics_dbm_to_w(a.get("p_in_dbm"))
    res = {}
    # measure the notch on each topology with a bench voltage source on the heater.
    for tp in topos:
        # r is the ring on this topology.
        r = StaticRing(pp, n=ring, topology=tp, driver_law="bench_voltage")
        tb = _helper_t_base_k(a, r)
        # P_in -> 0 reads the cold notch.
        if p_in <= 0:
            t_r, t_h, _ = _physics_ring_temps_from_drive(r, v_h, tb)
            # guess the notch at the cold resonance plus its thermal and junction shifts.
            guess = r.lam_res + float(r.physics_thermal_shift_m(t_r)) + float(r.physics_junction_shift_m(bias)[0])
            nt = _physics_notch(r, t_ring=t_r, t_heater=t_h, v=bias, lam_guess=guess)
            # Q_L = lambda_min / FWHM with the 3 dB width as a variant - widths in pm and wavelengths in nm.
            res[tp] = {"q": nt["q"], "q_3db": nt["lam_min"] / nt["fwhm_3db_m"], "er_db": nt["er_db"],
                       "fwhm_pm": nt["fwhm_m"] * 1e12, "lam_min_nm": nt["lam_min"] * 1e9}
        else:
            # a stated power reads the swept thermal triangle the same way.
            # d is the swept dip at that power.
            d = _physics_dip_at_power(r, u0=v_h, t_base=tb, p_in_w=p_in, v=bias)
            sw = d["coarse"]
            # the extremes of the coarse sweep's through transmission.
            tmin, tmax = float(np.min(sw["thru"])), float(np.max(sw["thru"]))
            # half depth of the swept notch.
            lev = 0.5 * (tmin + tmax)
            below = sw["lam"][sw["thru"] <= lev]
            # full width of the samples at or below half depth - nan without any.
            fw = float(below.max() - below.min()) if below.size else math.nan
            # Q_L = lambda_min / FWHM - the 3 dB width is not read on the swept triangle.
            res[tp] = {"q": d["lam_min"] / fw, "q_3db": math.nan, "fwhm_pm": fw * 1e12,
                       "lam_min_nm": d["lam_min"] * 1e9}
    out = ReplicaResult("loaded_q_from_3db_width", float(res[own]["q"]), _helper_target_unit(target, "1"),
                        target_id=getattr(target, "id", None))
    out.variants = {f"topology={tp}": float(v["q"]) for tp, v in res.items() if tp != own}
    out.variants["width=3db_below_max"] = float(res[own]["q_3db"])
    out.detail = res
    # record the conditions with the base temperature in degC and the power assumption.
    out.conditions = {**_packing_plant_record(cfg, pp), "ring": ring, "topology": own, "heater_v": v_h, "bias_v": bias,
                      "p_in_w": p_in, "t_base_c": _helper_t_base_k(a, StaticRing(pp, n=ring)) - T0_K,
                      "readout": "full width at half depth (linear) of the through notch; Q = lambda_min / FWHM",
                      "assumption": "P_in -> 0, heater 0 V, bias 0 V (not printed; the calibration target reads it as "
                                    "low power, cold, 0 V)"
                      if p_in <= 0 else "swept at the stated power (thermal triangle)"}
    return out
