"""TLC priors from the nominal LIGHTMATTER_2026 design (spec 2.3-3 and 2.3-4; Phase 3).

The TLC core models its plant with the ECE496 ``PlantParams`` (Lorentzian drop lineshape with an NRZ shift, a
two-pole heater, optical self-heating, a single-pole thermal crosstalk). On LIGHTMATTER_2026 those numbers must come from what
the controller may know: the nominal design released by the ``model_nominal`` token (``spec.nominal``), the same
tier as the model-based baselines (spec 6, Q7). Nothing here sees a sampled world or Truth.

How each prior is obtained (all from ``mrm.control.models`` on the nominal design):

- kappa (GHz/K): the resonance tuning slope at the OMA-optimal static point, converted with lambda^2 / c.
- mod_shift (GHz): half the resonance difference between the two NRZ drive levels at the operating point
  (``nrz_resonance_shift_m``; LIGHTMATTER_2026 nominal: about 5.7 GHz, 33 pm).
- hwhm (GHz) and the drop peak: a least-squares fit of the source's ``drop_avg`` lineshape (with that
  mod_shift) to the nominal static drop power over detuning (``oma_curve``), within 1.5 half widths of the peak
  (the lock region; the LIGHTMATTER_2026 tails sit above a Lorentzian, so a wider span biases the width). The absorbed-power
  peak comes from the same shape.
- laser power: the nominal input power at each ring (mW); abs_frac = absorbed peak / input power.
- PD scale: the source's DC level is p = laser_power * depth / pd_full_scale_mw with depth the source's dip
  depth; pd_full_scale_mw is set so that p equals the nominal drop-peak monitor level (codes per watt, 65535
  codes full scale), averaged over rings (the spread is in ``derivation``; B4's DC-scale state absorbs it).
- heater: full-scale power from the static point (voltage DAC: P = P_fs u); the ring's own heater residues split
  by pole into the source's fast and slow paths. The ~5 % package tail (ms) has no slot in the source model; it
  is added to the slow path and B10's efficiency estimate absorbs the difference.
- self-heating: the optical-source residues, split the same way.
- crosstalk: DC fractions of the nearest rings and a residue-weighted single time constant.
- unheated offset: the detuning the static point would have with no heater and no absorbed power.

Monitor noise: the LIGHTMATTER_2026 per-sample sigma, with the source's Johnson / shot terms (its own TIA assumptions) off.

Controller parameters for LIGHTMATTER_2026: n_rings from the spec, the 8-ring tone plan (tone_plan.py), the 250 kS/s monitor
(no decimation; FIR cutoff 60 kHz keeps every tone and 2nd harmonic within 0.1 % of unity gain, as the source's
150 kHz at 1 MS/s does), and, only when B6 finds no setpoint, the R13 ER floor dropped (``_helper_apply_r13_er_floor``);
everything else at the source defaults.
"""
from __future__ import annotations

import dataclasses
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from mrm.control import models as M
from mrm.control.api import ControllerSpec
from mrm.control.tlc.core.b6_setpoints import B6Setpoints
from mrm.control.tlc.core.b10_calibration import B10Calibration
from mrm.control.tlc.core.optics import physics_data_averaged_drop, physics_extinction_ratio_db, solver_drop_inflection
from mrm.control.tlc.core.params import ControllerParams, PlantParams
from mrm.control.tlc.tone_plan import EIGHT_RING_BINS, helper_bins_to_hz, solver_collision_free_tone_plan
from mrm.control.tlc.units import physics_pm_per_ghz
from mrm.params.realization.properties import PlantParams as DevicePlantParams

PD_RATE_HZ_FALLBACK = 250e3
FIR_CUTOFF_HZ = 60e3          # 250 kS/s: gain within 0.1 % of 1 at every LIGHTMATTER_2026 tone and 2nd harmonic (<= 27 kHz)
TAIL_TAU_S = 1e-3             # poles at or above this are the package tail (LIGHTMATTER_2026: 4 ms), not ring paths
FIT_SPAN_HWHM = 1.5           # lineshape fit over |delta| <= 1.5 half widths: the lock region (rms misfit 0.5 %)


@dataclass(frozen=True)
class TlcPriors:
    """The core's parameters for one ControllerSpec, and the derivation numbers for the report."""
    pp: PlantParams
    cp: ControllerParams
    derivation: dict


# build the core's PlantParams and ControllerParams from spec.nominal - needs the model_nominal token.
# axes - N = rings.
def assembly_lightmatter_2026_priors(
    spec: ControllerSpec,  # spec = spec (mixed units) - controller hardware facts and released nominal design - type ControllerSpec
) -> TlcPriors:  # return = priors (mixed units) - core plant and controller parameters with their derivation numbers - type TlcPriors
    # only the nominal design may inform the priors, so the knowledge tokens are checked first.
    M.validation_knowledge_tokens(spec.knowledge, who="tlc")
    cfg = spec.nominal.assembly_nominal_model_config()
    pp_nom = M.assembly_nominal_plant_params(cfg)
    n = int(spec.n_rings)
    ppg = _physics_ring_pm_per_ghz(spec)
    # the OMA-optimal static point of world 0 is the operating point every prior is read at.
    d_opt = M.solver_oma_optimal_detuning(pp_nom, 0, cfg=cfg)[0]
    sp = M.solver_static_point(pp_nom, 0, detuning_m=d_opt, cfg=cfg)

    # kappa (GHz/K) - tuning slope in m/K, times 1e12 pm/m, divided by pm/GHz at each ring's line.
    kappa = np.asarray(sp.s_m_per_k) * 1e12 / ppg                       # GHz/K per ring
    cond = M.assembly_conditions_from_config(pp_nom, 0, cfg=cfg)
    # Evaluate each drive level separately at the same temperature and laser wavelength.
    sh = [M.physics_resonance_detuning_m(pp_nom, 0, sp.t_ring_k, dataclasses.replace(cond, v_lo=v, v_hi=v))
          for v in (cond.v_lo, cond.v_hi)]
    # mod_shift (GHz) is half the resonance difference between the two NRZ levels, converted from m to GHz.
    mod_ghz = np.abs(sh[1] - sh[0]) / 2 * 1e12 / ppg
    shape = _solver_fit_drop_lineshape(pp_nom, cfg, ppg, mod_ghz)
    heater = _assembly_fast_slow_heat_paths(pp_nom, "heater_src")
    selfh = _assembly_fast_slow_heat_paths(pp_nom, "wg_src")
    xt_frac, tau_x = _assembly_crosstalk_heat_path(pp_nom)

    # voltage DAC - u = (code / code_max)^2, so full-scale power P_fs = P / u at the static point.
    u_op = (np.asarray(sp.heater_code) / spec.heater_dac.code_max) ** 2
    p_fs_w = float(np.mean(np.asarray(sp.heater_power_w) / u_op))
    depth = float(np.mean(PlantParams().depth))
    codes_per_w = float(np.mean(sp.codes_per_w))
    full_scale = float(spec.adc.full_scale_codes)
    # unheated offset - operating detuning minus the heater and self-heating rises, kappa (R_h P_h + R_sh P_abs).
    d_op_ghz = np.asarray(d_opt) * 1e12 / ppg
    unheated = d_op_ghz - kappa * (heater["r_total"] * np.asarray(sp.heater_power_w)
                                   + selfh["r_total"] * np.asarray(sp.p_abs_w))

    # laser power in mW, and the PD full scale that makes laser_power * depth / pd_full_scale the drop-peak level.
    laser_mw = np.asarray(sp.p_in_w) * 1e3
    peak_level = shape["drop_peak_w"] * codes_per_w / full_scale            # nominal drop peak, fraction of FS
    pd_fs_ring = laser_mw * depth / peak_level
    pp = dataclasses.replace(
        PlantParams(),
        kappa=float(np.mean(kappa)),
        # channel spacing (GHz) from the line grid, or the source's 400 GHz without one.
        channel_spacing=float(np.mean(np.diff(spec.line_grid_hz))) / 1e9 if spec.line_grid_hz else 400.0,
        fsr=float(spec.nominal.helper_value_in_si("ring.optics.fsr_thz")) / 1e9,
        p_heater_max=p_fs_w,
        r_hf=heater["r_fast"], tau_hf=heater["tau_fast"], r_hs=heater["r_slow"], tau_hs=heater["tau_slow"],
        coupling=tuple(xt_frac), tau_x=tau_x,
        r_shf=selfh["r_fast"], tau_shf=selfh["tau_fast"], r_shs=selfh["r_slow"], tau_shs=selfh["tau_slow"],
        # abs_frac = absorbed peak / input power, both in watts.
        abs_frac=float(np.mean(shape["abs_peak_w"] / (laser_mw * 1e-3))),
        hwhm=tuple(shape["hwhm_ghz"]), depth=(depth,) * n, mod_shift=float(np.mean(mod_ghz)),
        laser_power=tuple(laser_mw),
        pd_rate=float(spec.adc.rate_hz) or PD_RATE_HZ_FALLBACK, pd_bits=int(spec.adc.bits),
        pd_full_scale_mw=float(np.mean(pd_fs_ring)),
        pd_noise_fs=float(np.mean(sp.y_sigma_codes)) / full_scale,
        # the source's monitor noise model (ae9556b) adds Johnson and shot terms from its own TIA assumptions; the
        # LIGHTMATTER_2026 sigma above already is the whole monitor noise, so they are off and the squelch floor (B5,
        # noise_floor_fs) stays pd_noise_fs. The per-ring DC offsets are plant-only.
        pd_shot=False, pd_johnson=False, pd_offset_fs=(0.0,) * n, pd_offset_drift_fs_per_s=(0.0,) * n,
        unheated_offset=tuple(unheated), heater_eff_scale=(1.0,) * n,
    )
    cp = dataclasses.replace(ControllerParams(), n_rings=n, tone_freqs=_helper_select_tone_plan_hz(n), decim=1,
                             fir_cutoff=FIR_CUTOFF_HZ)
    cp, r13 = _helper_apply_r13_er_floor(pp, cp)

    # the derivation numbers go to the report - detunings in pm, so the m values are scaled by 1e12.
    derivation = {"oma_optimal_detuning_pm": (np.asarray(d_opt) * 1e12).tolist(),
                  "kappa_ghz_per_k": kappa.tolist(), "heater_u_op": u_op.tolist(),
                  "lineshape_fit_rms_rel": shape["fit_rms_rel"].tolist(),
                  "mod_shift_ghz": mod_ghz.tolist(), "heater_paths": heater,
                  "selfheat_paths": selfh, "crosstalk_frac": list(xt_frac), "tau_x_s": tau_x,
                  "drop_peak_level_fs": peak_level.tolist(),
                  "pd_full_scale_spread_rel": float(np.ptp(pd_fs_ring) / np.mean(pd_fs_ring)),
                  "r13_er_floor": r13}
    return TlcPriors(pp=pp, cp=cp, derivation=derivation)


# B6 places each setpoint where ER >= er_min_db (R13, 3.5 dB) over +/- 2 GHz.
# with the LIGHTMATTER_2026 lineshape and NRZ swing no shift inside W-OP reaches it, and the source B6 then raises.
# R13 is an ECE496 link requirement, not plant knowledge, so on LIGHTMATTER_2026 the floor is dropped to 0 dB.
# B6 keeps its OMA balancing - the report carries the ER the LIGHTMATTER_2026 lineshape gives at the inflection point.
def _helper_apply_r13_er_floor(
    pp: PlantParams,  # pp = plant (mixed units) - the core's plant parameters from the nominal design - type PlantParams
    cp: ControllerParams,  # cp = controller (mixed units) - the core's controller parameters with the source ER floor - type ControllerParams
) -> tuple[
    ControllerParams,  # return[0] = controller (mixed units) - cp, with er_min_db 0 when B6 finds no setpoint - type ControllerParams
    dict,  # return[1] = info (dB) - source floor, ER at each ring's inflection point and the applied floor - type dict
]:
    infl = [solver_drop_inflection(h, pp.mod_shift) for h in pp.hwhm]
    er_at = [float(physics_extinction_ratio_db(x, h, d, pp.mod_shift)) for x, h, d in zip(infl, pp.hwhm, pp.depth)]
    info = {"source_db": cp.er_min_db, "er_at_inflection_db": er_at, "applied_db": cp.er_min_db}
    # building B6 is the test - it raises ValueError when no setpoint meets the floor.
    try:
        # B6 builds an all-NaN OMA map before it raises, so its RuntimeWarning is expected here.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)       # B6's all-NaN OMA map before it raises
            B6Setpoints(B10Calibration(pp, cp), cp)
    except ValueError:
        # no setpoint meets R13 on this lineshape, so the floor is dropped and B6 balances OMA alone.
        cp = dataclasses.replace(cp, er_min_db=0.0)
        info["applied_db"] = 0.0
    return (
        cp,
        info,
    )


# -- pieces ---------------------------------------------------------------------------------------------------------
# wavelength step per GHz at the laser line of each ring.
# axes - N = rings.
def _physics_ring_pm_per_ghz(
    spec: ControllerSpec,  # spec = spec (mixed units) - controller facts with the line grid and ring-to-line map - type ControllerSpec
) -> np.ndarray:  # return = dlambda_df (pm/GHz) - lambda^2 / c at each ring's line, shape (N,) - type float64 ndarray
    # without the line_grid token the ring wavelengths, and so the unit law, are unknown.
    if spec.line_grid_hz is None:
        raise ValueError("tlc priors need the line_grid knowledge token")
    grid = np.asarray(spec.line_grid_hz, dtype=float)
    # with no released ring-to-line map, ring n is taken to sit on line n.
    r2l = np.asarray(spec.ring_to_line if spec.ring_to_line is not None else np.arange(spec.n_rings))
    return physics_pm_per_ghz(grid[r2l])


# dither tones (Hz) for n rings - the stored LIGHTMATTER_2026 plan for 8 rings, otherwise a fresh search.
def _helper_select_tone_plan_hz(
    n: int,  # n = N (1) - number of rings - type int
) -> tuple[float, ...]:  # return = tones (Hz) - collision-free dither tone of each ring - type tuple of float, length N
    # the 8-ring search takes 26 s, so its stored result is used whenever it applies.
    return helper_bins_to_hz(EIGHT_RING_BINS) if n == len(EIGHT_RING_BINS) else helper_bins_to_hz(
        solver_collision_free_tone_plan(n))


# residual of the scaled drop lineshape against the nominal drop power over the fit window.
# axes - D = detunings in the fit window.
def _physics_drop_lineshape_residual(
    x: np.ndarray,  # x = (hwhm, peak, offset) (GHz, W, GHz) - half width, drop peak and detuning offset - type float ndarray, shape (3,)
    delta_ghz: np.ndarray,  # delta_ghz = delta (GHz) - detuning of each fit point, shape (D,) - type float ndarray
    mod_ghz: float,  # mod_ghz = mod_shift (GHz) - NRZ resonance shift of the ring - type float
    p_drop_w: np.ndarray,  # p_drop_w = P_drop (W) - nominal static drop power at each fit point, shape (D,) - type float ndarray
) -> np.ndarray:  # return = residual (W) - model minus nominal drop power, shape (D,) - type float64 ndarray
    # model drop power - peak * physics_data_averaged_drop(delta - offset; hwhm, mod_shift), minus the nominal value.
    return x[1] * physics_data_averaged_drop(delta_ghz - x[2], x[0], mod_ghz) - p_drop_w


# per ring, fit peak * physics_data_averaged_drop(delta - offset; hwhm, mod_shift) to the nominal static drop power.
# the fit keeps the physical mod_shift fixed - the absorbed-power peak comes from the same shape.
# axes - N = rings.
def _solver_fit_drop_lineshape(
    pp_nom: DevicePlantParams,  # pp_nom = device (SI units) - nominal realized device, one world - type PlantParams
    cfg: Any,  # cfg = design (mixed units) - nominal model configuration for default conditions - type NominalView or Config
    ppg: np.ndarray,  # ppg = dlambda_df (pm/GHz) - wavelength step per GHz at each ring's line, shape (N,) - type float ndarray
    mod_ghz: np.ndarray,  # mod_ghz = mod_shift (GHz) - NRZ resonance shift of each ring, shape (N,) - type float ndarray
) -> dict:  # return = fit (mixed units) - hwhm_ghz (GHz), drop_peak_w (W), abs_peak_w (W) and fit_rms_rel (1), each shape (N,) - type dict of float64 ndarray
    d_m, _, _, p_drop, p_abs = M.physics_oma_curve(pp_nom, 0, cfg=cfg)
    n = p_drop.shape[1]
    out = {k: np.zeros(n) for k in ("hwhm_ghz", "drop_peak_w", "abs_peak_w", "fit_rms_rel")}
    # each ring has its own line, so its own detuning axis and fit.
    for i in range(n):
        # detuning in GHz - m times 1e12 pm/m divided by the ring's pm/GHz.
        d, y, mod = d_m * 1e12 / ppg[i], p_drop[:, i], float(mod_ghz[i])
        # start from the half width at half maximum of the curve, at least 1 GHz.
        above = d[y >= y.max() / 2]
        hw0 = max(0.5 * (above.max() - above.min()), 1.0)
        keep = np.abs(d - d[np.argmax(y)]) <= FIT_SPAN_HWHM * hw0
        res = least_squares(_physics_drop_lineshape_residual, x0=[hw0, y.max(), 0.0],
                            bounds=([1.0, 0.0, -50.0], [500.0, 1.0, 50.0]), args=(d[keep], mod, y[keep]))
        hw, peak, off = res.x
        # absorbed peak - least-squares scale of the fitted unit shape g onto the absorbed power, (g . P_abs) / (g . g).
        g = physics_data_averaged_drop(d[keep] - off, hw, mod)
        out["hwhm_ghz"][i], out["drop_peak_w"][i] = hw, peak
        out["abs_peak_w"][i] = float(np.dot(g, p_abs[keep, i]) / np.dot(g, g))
        # rms misfit relative to the drop peak.
        out["fit_rms_rel"][i] = float(np.sqrt(np.mean(res.fun ** 2)) / y.max())
    return out


# time constants and residues of the lags from one heat source to one observer.
# axes - K = selected lags.
def _helper_select_lags(
    pp_nom: DevicePlantParams,  # pp_nom = device (SI units) - nominal realized device, one world - type PlantParams
    obs: int,  # obs = o (1) - thermal observer index - type int
    src: int,  # src = s (1) - thermal heat-source index - type int
) -> tuple[
    np.ndarray,  # return[0] = tau (s) - time constant of each selected lag, shape (K,) - type float64 ndarray
    np.ndarray,  # return[1] = r (K/W) - residue of each selected lag, shape (K,) - type float64 ndarray
]:
    sysm = pp_nom.thermal.system
    m = [k for k in range(sysm.helper_lag_count) if int(sysm.lag_obs[k]) == obs and int(sysm.lag_src[k]) == src]
    # the nominal device has one world, so world row 0 holds its lags.
    return (
        np.asarray(sysm.taus_s[0, m]),
        np.asarray(sysm.res_k_per_w[0, m]),
    )


# ring ring's own path from source (heater_src | wg_src), split into the source model's fast and slow paths.
# the fastest sub-ms pole is the fast path, the other sub-ms poles the slow path.
# the ms package tail has no slot in the source model, so its gain joins the slow path but its time constant does not.
def _assembly_fast_slow_heat_paths(
    pp_nom: DevicePlantParams,  # pp_nom = device (SI units) - nominal realized device, one world - type PlantParams
    source: str,  # source = name (1) - per-ring source map, heater_src or wg_src - type str
    ring: int = 0,  # ring = n (1) - ring whose own path is split - type int
) -> dict:  # return = paths (mixed units) - r_fast, r_slow, r_total (K/W), tau_fast, tau_slow (s) and tail_share (1) - type dict of float
    sysm = pp_nom.thermal.system
    tau, res = _helper_select_lags(pp_nom, int(sysm.ring_obs[ring]), int(getattr(sysm, source)[ring]))
    # poles below TAIL_TAU_S belong to the ring - the fast path is the smallest of them.
    sub_ms = tau < TAIL_TAU_S
    fast = sub_ms & np.isclose(tau, tau[sub_ms].min(), rtol=1e-9)
    slow_core = sub_ms & ~fast
    # path gains are residue sums - the slow gain includes the package tail.
    r_f, r_s = float(res[fast].sum()), float(res[~fast].sum())
    # each time constant is the residue-weighted mean of its poles.
    t_f = float(np.dot(res[fast], tau[fast]) / r_f)
    # with no sub-ms slow pole, the slow path takes the fast time constant.
    t_s = float(np.dot(res[slow_core], tau[slow_core]) / res[slow_core].sum()) if slow_core.any() else t_f
    # tail_share is the package tail's part of the total gain r_f + r_s.
    return {"r_fast": r_f, "tau_fast": t_f, "r_slow": r_s, "tau_slow": t_s, "r_total": r_f + r_s,
            "tail_share": float(res[~sub_ms].sum() / (r_f + r_s))}


# DC fraction of a heater's own-ring rise seen 1..max_distance rings away, and one residue-weighted tau.
def _assembly_crosstalk_heat_path(
    pp_nom: DevicePlantParams,  # pp_nom = device (SI units) - nominal realized device, one world - type PlantParams
    ring: int = 0,  # ring = n (1) - ring whose observer sees its neighbours' heaters - type int
    max_distance: int = 3,  # max_distance = d_max (rings) - farthest neighbour included - type int
) -> tuple[
    tuple[float, ...],  # return[0] = coupling (1) - DC rise from the heater d rings away over the own heater's - type tuple of float, length at most max_distance
    float,  # return[1] = tau_x (s) - residue-weighted crosstalk time constant - type float
]:
    sysm = pp_nom.thermal.system
    obs = int(sysm.ring_obs[ring])
    _, own = _helper_select_lags(pp_nom, obs, int(sysm.heater_src[ring]))
    fracs, taus, weights = [], [], []
    # visit the neighbours on the higher-index side, nearest first.
    for d in range(1, max_distance + 1):
        # the bank ends before max_distance, so there are no farther neighbours.
        if ring + d >= int(len(sysm.ring_obs)):
            break
        # the neighbour ring + d's heater, seen at this ring's observer.
        tau, res = _helper_select_lags(pp_nom, obs, int(sysm.heater_src[ring + d]))
        # DC gain is the residue sum, so the fraction is the neighbour's sum over the own heater's.
        fracs.append(float(res.sum() / own.sum()))
        # the neighbour's tau is its residue-weighted mean, 0 when it has no gain.
        taus.append(float(np.dot(res, tau) / res.sum()) if res.sum() else 0.0)
        weights.append(float(res.sum()))
    # one tau for all neighbours, weighted by their DC gains, or 1 ms when none couples.
    tau_x = float(np.dot(weights, taus) / sum(weights)) if sum(weights) else 1e-3
    return (
        tuple(fracs),
        tau_x,
    )
