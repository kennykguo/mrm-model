# Find the stable operating detuning for the current optical power.
from __future__ import annotations

import math
from functools import partial
from mrm.params.realization.properties import PlantParams

import numpy as np

from mrm.control.design_models.conditions import (
    Conditions,
    OperatingPoint,
    _physics_data_heat,
    _cache_phase_parameters,
    _solver_ring_temperature_for_detuning,
    physics_bank_optics,
    assembly_conditions_from_config,
)
from mrm.control.design_models.knowledge import (
    _FD_TEMP_STEP_K,
)


# DC thermal gains of world b, (observers, sources) in K/W.
def _physics_world_thermal_dc_gain(
    pp,
    b,
):
    from mrm.plant.thermal import physics_thermal_dc_gain
    thermal_system = pp.thermal.system
    return physics_thermal_dc_gain(thermal_system)[b if thermal_system.helper_world_count > 1 else 0]          # (O, S) K/W


# Heater powers (N,) and the observer temperatures (O,) that put every ring observer at t_ring (DC).
def _solver_heater_powers(
    pp,
    b,
    cond: Conditions,
    t_ring,
    p_abs,
    pj,
    pd,
    t_heater_guess=None,
):
    thermal_system = pp.thermal.system
    thermal_dc_gain_k_per_w = _physics_world_thermal_dc_gain(pp, b)
    source_count = thermal_system.helper_source_count
    source_power_w = np.zeros(source_count)
    source_power_w[thermal_system.wg_src] = p_abs
    source_power_w[thermal_system.junction_src] = pj
    if thermal_system.driver_src.size:
        source_power_w[thermal_system.driver_src] = pd[: thermal_system.driver_src.size]
    if thermal_system.aggressor_src.size and cond.aggressor_w is not None:
        source_power_w[thermal_system.aggressor_src] = cond.aggressor_w
    extra_observer_k = (
        np.zeros(thermal_system.helper_observer_count)
        if cond.t_extra_obs_k is None
        else np.asarray(cond.t_extra_obs_k, float)
    )
    required_ring_rise_k = (
        np.asarray(t_ring, float)
        - cond.t_base_k
        - extra_observer_k[thermal_system.ring_obs]
        - thermal_dc_gain_k_per_w[thermal_system.ring_obs] @ source_power_w
    )
    heater_power_w = np.linalg.solve(
        thermal_dc_gain_k_per_w[np.ix_(thermal_system.ring_obs, thermal_system.heater_src)],
        required_ring_rise_k,
    )
    source_power_w[thermal_system.heater_src] = heater_power_w
    observer_temp_k = cond.t_base_k + extra_observer_k + thermal_dc_gain_k_per_w @ source_power_w
    return (
        heater_power_w,
        observer_temp_k,
    )


# Heater-resistor temperatures (N,) of the static point with the rings at t_ring (N,) K.
# they matter to the optics only through d ln alpha / dT_heater (the `heater_t_loss` hypothesis for the extinction-ratio droop - the round-trip loss depends on the heater temperature) - when that coefficient is 0 in world b the ring temperature is returned (no solve).
# Otherwise a few fixed-point passes of the static heater solve (as `static_point`).
def _solver_heater_temperatures(
    pp,
    b: int,
    t_ring,
    cond: Conditions,
    n_iter: int = 3,
) -> np.ndarray:
    from mrm.plant import phase

    t_ring = np.ascontiguousarray(t_ring, dtype=float)
    if not np.any(_cache_phase_parameters(pp).ring[b][:, phase.RING_PARAMETER_COLUMN_LOG_LOSS_HEATER_TEMPERATURE_DERIVATIVE] != 0.0):
        return t_ring
    thermal_system = pp.thermal.system
    heater_temp_k = t_ring.copy()
    for _ in range(n_iter):
        optical_response, junction_series_resistance_ohm, effective_junction_capacitance_f = physics_bank_optics(
            pp, b, t_ring, heater_temp_k, cond
        )
        junction_heat_w, driver_heat_w = _physics_data_heat(
            pp, b, cond, junction_series_resistance_ohm, effective_junction_capacitance_f
        )
        _, observer_temp_k = _solver_heater_powers(
            pp, b, cond, t_ring, optical_response.abs_sum, junction_heat_w, driver_heat_w
        )
        heater_temp_k = np.ascontiguousarray(observer_temp_k[thermal_system.heater_obs])
    return heater_temp_k


# OMA and open-loop stability of every ring over a grid of detunings.
# return detunings (D,), oma_w, loop_gain, p_drop_w, and p_abs_w (D,N).
# at each detuning, hold every ring at that offset and solve the required heater power.
# loop_gain = Z_opt(0)*dP_abs/dT_R (1).
# with heater power held, the local thermal equilibrium is stable when loop_gain < 1.
# the optics of every ring is evaluated with the other rings at the same detuning of their own lines, at the heater temperatures of that static point when the loss depends on them (`_solver_heater_temperatures`).
def physics_oma_curve(
    pp,
    b: int = 0,
    detunings_m=None,
    *,
    cond: Conditions | None = None,
    cfg=None,
    op: OperatingPoint | None = None,
):
    cond = assembly_conditions_from_config(pp, b, cfg=cfg, op=op) if cond is None else cond
    N = int(pp.n_rings)
    if detunings_m is None:
        fwhm = float(np.max(np.asarray(pp.optics.fwhm_hz, float)[b if np.ndim(pp.optics.fwhm_hz) > 1 else 0]))
        lam = float(np.mean(cond.lam_m))
        fwhm_m = lam * lam * fwhm / 299792458.0            # FWHM linewidth in wavelength, m
        detunings_m = np.linspace(-1.2 * fwhm_m, 1.5 * fwhm_m, 109)
    d = np.asarray(detunings_m, float)
    sysm = pp.thermal.system
    z_opt = _physics_world_thermal_dc_gain(pp, b)[sysm.ring_obs, sysm.wg_src]
    line = np.asarray(pp.layout.ring_to_line, np.int64).reshape(-1)
    idx = np.arange(N)
    oma = np.zeros((d.size, N))
    lg = np.zeros((d.size, N))
    pdrop = np.zeros((d.size, N))
    pabs = np.zeros((d.size, N))
    t_prev = None
    for i, x in enumerate(d):
        t = _solver_ring_temperature_for_detuning(pp, b, np.full(N, x), cond, t0=t_prev)
        t_prev = t
        th = _solver_heater_temperatures(pp, b, t, cond)
        res = physics_bank_optics(pp, b, t, th, cond)[0]
        ru = physics_bank_optics(pp, b, t + _FD_TEMP_STEP_K, th, cond)[0]
        rd = physics_bank_optics(pp, b, t - _FD_TEMP_STEP_K, th, cond)[0]
        oma[i] = np.abs(res.pout1[idx, line] - res.pout0[idx, line])
        lg[i] = z_opt * (ru.abs_sum - rd.abs_sum) / (2 * _FD_TEMP_STEP_K)
        pdrop[i] = res.drop_sum
        pabs[i] = res.abs_sum
    return (
        d,
        oma,
        lg,
        pdrop,
        pabs,
    )


# evaluate each ring's optical modulation amplitude where its thermal feedback meets the stability margin.
def _physics_stable_oma(
    pp: PlantParams,  # pp = device (mixed units) - realized bank optical and thermal parameters - type PlantParams
    world: int,  # world = b (1) - selected parameter realization - type int scalar
    cond: Conditions,  # cond = conditions (mixed units) - fixed laser inputs and electrical operating conditions - type Conditions
    thermal_gain: np.ndarray,  # thermal_gain = Z (K/W) - thermal DC gain from each waveguide source to its ring - type ndarray of length ring count
    rings: np.ndarray,  # rings = ring index (1) - row indices in physical ring order - type ndarray of length ring count
    lines: np.ndarray,  # lines = line index (1) - laser line assigned to each ring - type ndarray of length ring count
    margin: float,  # margin = margin (1) - required distance below unit open-loop thermal gain - type float scalar
    detuning: np.ndarray,  # detuning = delta (m) - requested ring resonance minus assigned laser wavelength - type ndarray of length ring count
) -> np.ndarray:  # return = amplitude (W) - absolute NRZ output power difference or negative infinity for an excluded candidate - type ndarray of length ring count
    ring_temp = _solver_ring_temperature_for_detuning(pp, world, detuning, cond)
    heater_temp = _solver_heater_temperatures(pp, world, ring_temp, cond)
    nominal = physics_bank_optics(pp, world, ring_temp, heater_temp, cond)[0]
    # hold heaters fixed while perturbing every ring upward by the temperature probe step.
    upper = physics_bank_optics(pp, world, ring_temp + _FD_TEMP_STEP_K, heater_temp, cond)[0]
    # the matching lower probe brackets the operating temperature symmetrically.
    lower = physics_bank_optics(pp, world, ring_temp - _FD_TEMP_STEP_K, heater_temp, cond)[0]
    # multiply the absorbed-power slope in W/K by the DC thermal gain in K/W for dimensionless feedback.
    gain = thermal_gain * (upper.abs_sum - lower.abs_sum) / (2 * _FD_TEMP_STEP_K)
    # optical modulation amplitude is the magnitude of the assigned line's output-power swing.
    amplitude = np.abs(nominal.pout1[rings, lines] - nominal.pout0[rings, lines])
    # negative infinity excludes candidates at or above the allowed feedback gain during maximization.
    return np.where(gain < 1.0 - margin, amplitude, -np.inf)


# OMA-optimal open-loop-stable detuning of every ring (also the target of the oracle).
# returns (delta_opt (N,) m, oma_opt (N,) W, oma_unrestricted (N,) W, delta_unrestricted (N,) m).
# Stable means Z_opt(0) dP_abs/dT_R < 1 - stable_margin.
# the grid optimum is refined by golden-section search on the stable interval around it.
def solver_oma_optimal_detuning(
    pp,
    b: int = 0,
    *,
    cond: Conditions | None = None,
    cfg=None,
    op: OperatingPoint | None = None,
    stable_margin: float = 0.0,
    refine: bool = True,
):
    cond = assembly_conditions_from_config(pp, b, cfg=cfg, op=op) if cond is None else cond
    d, oma, lg, _, _ = physics_oma_curve(pp, b, cond=cond)
    N = oma.shape[1]
    stable = lg < 1.0 - stable_margin
    om = np.where(stable, oma, -np.inf)
    i_s = np.argmax(om, axis=0)
    i_u = np.argmax(oma, axis=0)
    best = d[i_s].copy()
    best_oma = oma[i_s, np.arange(N)].copy()
    if refine:
        step = d[1] - d[0]
        sysm = pp.thermal.system
        z_opt = _physics_world_thermal_dc_gain(pp, b)[sysm.ring_obs, sysm.wg_src]
        line = np.asarray(pp.layout.ring_to_line, np.int64).reshape(-1)
        idx = np.arange(N)

        stable_oma = partial(_physics_stable_oma, pp, b, cond, z_opt, idx, line, stable_margin)
        # golden-section search for the largest OMA on [best - step, best + step]
        lo = best - step
        hi = best + step
        gr = (math.sqrt(5.0) - 1.0) / 2.0
        c = hi - gr * (hi - lo)
        e = lo + gr * (hi - lo)
        fc, fe = stable_oma(c), stable_oma(e)
        for _ in range(30):
            left = fc >= fe
            hi = np.where(left, e, hi)
            lo = np.where(left, lo, c)
            c_new = hi - gr * (hi - lo)
            e_new = lo + gr * (hi - lo)
            c, e = c_new, e_new
            fc, fe = stable_oma(c), stable_oma(e)
        x = 0.5 * (lo + hi)
        fx = stable_oma(x)
        better = fx > best_oma
        best = np.where(better, x, best)
        best_oma = np.where(better, fx, best_oma)
    ou, du = oma[i_u, np.arange(N)], d[i_u]
    use = best_oma >= ou                        # the refined stable optimum may beat the unrefined unrestricted grid
    return (
        best,
        best_oma,
        np.where(use, best_oma, ou),
        np.where(use, best, du),
    )
