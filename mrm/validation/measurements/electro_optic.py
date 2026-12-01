# Measure the modulation bandwidth, detector response and laser-line statistics.
from __future__ import annotations

import functools
import math
from typing import Any
import numpy as np
from scipy import optimize
from mrm.params.realization.properties import PlantParams
from mrm.plant import optics
from mrm.units import C0
from mrm.validation.target_measurements.types import Target

from mrm.validation.measurements.inputs import (
    ReplicaResult, _packing_plant_record, _helper_replica_args, _helper_target_unit, assembly_resolved_plant,
)
from mrm.validation.measurements.static_ring import StaticRing


# Replica - electro-optic bandwidth (small-signal TCMT x junction RC)
# through transmission (fraction) of the TCMT notch at detuning D (rad/s).
# _physics_eo_response places the laser on this notch with its detuning rule.
def _physics_tcmt_through(
    D: float,  # D = D (rad/s) - detuning omega_laser - omega_res - type float scalar
    ke: float,  # ke = ke (rad/s) - bus (through) coupling rate - type float scalar
    kap: float,  # kap = k (rad/s) - total decay rate ki + ke + kd - type float scalar
) -> float:  # return = T (1) - through power transmission |t0|^2 - type float scalar
    # t0 = 1 - j sqrt(ke) A0 = 1 - ke / (j D + k/2), and T = |t0|^2.
    return np.abs(1.0 - ke / (1j * D + 0.5 * kap)) ** 2


# negative central-difference slope -|dT/dD| of the TCMT notch at detuning x (rad/s), step 1e-6 k.
# minimizing it finds the max_slope detuning of _physics_eo_response.
def _physics_negative_tcmt_through_slope(
    x: float,  # x = D (rad/s) - detuning omega_laser - omega_res - type float scalar
    ke: float,  # ke = ke (rad/s) - bus (through) coupling rate - type float scalar
    kap: float,  # kap = k (rad/s) - total decay rate ki + ke + kd - type float scalar
) -> float:  # return = slope (s/rad) - minus the magnitude of the central-difference dT/dD - type float scalar
    # -|T(D + 1e-6 k) - T(D - 1e-6 k)| / (2e-6 k).
    return -abs((_physics_tcmt_through(x + 1e-6 * kap, ke, kap) - _physics_tcmt_through(x - 1e-6 * kap, ke, kap)) / (2e-6 * kap))


# through transmission of the TCMT notch at detuning x (rad/s) minus the level lev.
# its root is the half_depth detuning of _physics_eo_response.
def _physics_tcmt_through_minus_level(
    x: float,  # x = D (rad/s) - detuning omega_laser - omega_res - type float scalar
    ke: float,  # ke = ke (rad/s) - bus (through) coupling rate - type float scalar
    kap: float,  # kap = k (rad/s) - total decay rate ki + ke + kd - type float scalar
    lev: float,  # lev = T_level (1) - target through transmission - type float scalar
) -> float:  # return = error (1) - T(D) - lev - type float scalar
    # T(D) - lev vanishes at the requested transmission.
    return _physics_tcmt_through(x, ke, kap) - lev


# Small-signal EO response of the through port at reverse bias `bias_v` (V) - linearized TCMT x junction RC.
# the ring is described by temporal coupled-mode theory (TCMT) with the rates from optics.physics_exact_ring_to_coupled_mode_parameters at the line, linearized in the resonance frequency.
# the result is multiplied by the junction RC low-pass 1 / (1 + j 2 pi f (R_s + R_source) C_j), with C_j and R_s from the junction table at the bias.
# Symbols (rad/s) - k = ki + ke + kd the total decay rate, ke the bus (through) coupling rate, D = omega_laser - omega_res the detuning (D > 0 - laser blue of the resonance), W = 2 pi f the modulation frequency.
# TCMT in the frame of the laser, with input amplitude 1 -
# A0 = -j sqrt(ke) / (j D + k/2),   through t0 = 1 - j sqrt(ke) A0.
# a modulation d omega = Re{d e^{j W t}} gives A+- = j (d/2) A0 / (+-j W + j D + k/2), and the e^{j W t} part of the output power is P_W = 2 [conj(t0) (-j sqrt(ke)) A+ + conj(conj(t0) (-j sqrt(ke)) A-)].
# `detuning` - `max_slope` (the D > 0 of maximum |dT/dD|), `hwhm` (D = k/2) or `half_depth` (T = (T(0) + 1)/2).
# returns |H(f)/H(0)| and the 3 dB bandwidth (EO S21 - 20 log10 |H/H0| = -3 dB), in Hz.
# axes - F = modulation frequencies.
def _physics_eo_response(
    r: StaticRing,  # r = ring (mixed units) - selected ring with its line, optics and junction tables - type StaticRing
    bias_v: float,  # bias_v = V_bias (V) - reverse junction bias - type float scalar
    f_hz: np.ndarray,  # f_hz = f (Hz) - modulation frequencies, the first one the low-frequency reference H0 - type float64 ndarray, shape (F,)
    *,
    detuning: str = "max_slope",  # detuning = rule (1) - max_slope, hwhm or half_depth laser detuning rule - type str scalar
    r_source_ohm: float = 0.0,  # r_source_ohm = R_source (ohm) - source resistance in series with R_s - type float scalar
) -> dict:  # return = response (mixed units) - bw_hz (Hz), mag (1) and complex h, h_opt shape (F,), decay rates in 1/s and bandwidths in Hz, rc_hz, c_j_f (F), r_s_ohm (ohm), peaking_db (dB) - type dict
    # lam is the ring's own line wavelength in m.
    lam = r.lam_line
    # t_r is the ring temperature in K that puts the resonance on the line at this bias.
    t_r = r.solver_t_res(lam, bias_v)
    # o is the ring optics at the line, at that temperature and bias.
    o = r.physics_optics(lam, [t_r], None, bias_v)
    # The energy decay rates ki, ke and kd (1/s) describe intrinsic loss, bus coupling and drop coupling.
    ki, ke, kd = optics.physics_exact_ring_to_coupled_mode_parameters(o["k2t"][0, 0], o["k2d"][0, 0], o["a0"][0, 0], o["trt"][0, 0])
    # The total energy decay rate kappa = ki + ke + kd (1/s) gives the linewidth kappa/(2 pi) in Hz.
    kap = float(ki + ke + kd)
    ke = float(ke)
    # `max_slope` - the D > 0 of maximum |dT/dD|.
    if detuning == "max_slope":
        # maximize the central-difference slope |dT/dD|, step 1e-6 k, over D from 1e-3 k to 2 k.
        D = optimize.minimize_scalar(_physics_negative_tcmt_through_slope, bounds=(1e-3 * kap, 2.0 * kap),
                                     args=(ke, kap), method="bounded").x
    elif detuning == "hwhm":
        # `hwhm` - D = k/2.
        D = 0.5 * kap
    elif detuning == "half_depth":
        # `half_depth` - T = (T(0) + 1)/2.
        lev = 0.5 * (_physics_tcmt_through(0.0, ke, kap) + 1.0)
        # solve T(D) = lev for D between 1e-6 k and 50 k.
        D = optimize.brentq(_physics_tcmt_through_minus_level, 1e-6 * kap, 50 * kap, args=(ke, kap, lev))
    else:
        # any other name selects no detuning rule.
        raise ValueError(f"unknown detuning rule {detuning!r}")
    # W = 2 pi f the modulation frequency in rad/s.
    W = 2.0 * np.pi * np.asarray(f_hz, dtype=float)
    # A0 = -j sqrt(ke) / (j D + k/2), the steady mode amplitude for input amplitude 1.
    A0 = -1j * math.sqrt(ke) / (1j * D + 0.5 * kap)
    # through t0 = 1 - j sqrt(ke) A0.
    t0 = 1.0 - 1j * math.sqrt(ke) * A0
    # A+ = j (d/2) A0 / (+j W + j D + k/2), per unit modulation d.
    Ap = 1j * 0.5 * A0 / (1j * W + 1j * D + 0.5 * kap)
    # A- = j (d/2) A0 / (-j W + j D + k/2), per unit modulation d.
    Am = 1j * 0.5 * A0 / (-1j * W + 1j * D + 0.5 * kap)
    # c = conj(t0) (-j sqrt(ke)), the factor shared by both sidebands of P_W.
    c = np.conj(t0) * (-1j * math.sqrt(ke))
    # P_W = 2 [c A+ + conj(c A-)], the optical small-signal response per unit d.
    h_opt = 2.0 * (c * Ap + np.conj(c * Am))
    # cj is C_j in F from the junction table at the bias.
    cj = float(o["cj"][0, 0])
    # rs is R_s + R_source in ohm.
    rs = float(o["rs"][0, 0]) + float(r_source_ohm)
    # h is the EO response - multiply by the junction RC low-pass 1 / (1 + j 2 pi f (R_s + R_source) C_j).
    h = h_opt / (1.0 + 1j * W * rs * cj)
    # mag is |H(f)/H0|, with the first frequency as the low-frequency reference.
    mag = np.abs(h) / np.abs(h[0])
    # EO S21 - 20 log10 |H/H0| in dB.
    db = 20.0 * np.log10(mag)
    # k is the indices of the frequencies at or below -3 dB.
    k = np.flatnonzero(db <= -3.0)
    # the bandwidth stays NaN when the response never falls to -3 dB after the first frequency.
    bw = math.nan
    # a crossing after the first frequency brackets -3 dB between samples i - 1 and i.
    if k.size and k[0] > 0:
        # i is the first frequency index at or below -3 dB.
        i = int(k[0])
        # interpolate the frequency linearly in dB between the two samples.
        bw = float(np.interp(-3.0, [db[i], db[i - 1]], [f_hz[i], f_hz[i - 1]]))
    # rates are also reported in Hz as kappa / (2 pi) and D / (2 pi), and the RC pole as 1 / (2 pi R C).
    return {"bw_hz": bw, "mag": mag, "h": h, "h_opt": h_opt, "kappa_rad_per_s": kap, "ke_rad_per_s": ke,
            "detuning_rad_per_s": float(D), "kappa_hz": kap / (2 * np.pi), "detuning_hz": D / (2 * np.pi),
            "rc_hz": 1.0 / (2 * np.pi * rs * cj), "c_j_f": cj, "r_s_ohm": rs, "peaking_db": float(np.max(db))}


# laser detuning rules of the EO protocol as x = 2 Delta / kappa (Lorentzian notch - maximum static slope at 1/sqrt(3) - the half width and the half depth both at x = 1)
_EO_DETUNING_X = {"max_slope": 1.0 / math.sqrt(3.0), "hwhm": 1.0, "half_depth": 1.0}


# EO small-signal response in waveform mode (mrm.waveform).
# mrm.waveform gives the exact TCMT linearization with index and loss modulation, the junction C_j(V), and R_s driven through the driver output resistance.
# rule - a key of `_EO_DETUNING_X`.
# r_drv_ohm None - the plant's datapath.driver_output_resistance_ohm.
# returns the 3 dB bandwidth (Hz) and the other read-outs.
def _physics_eo_waveform(
    pp: PlantParams,  # pp = bank (mixed units) - realized device parameters of the ring, junction and driver - type PlantParams
    b: int,  # b = world (1) - device realization of the ring - type int scalar
    n: int,  # n = ring (1) - index of the ring under test - type int scalar
    bias_v: float,  # bias_v = V_bias (V) - reverse junction bias - type float scalar
    rule: str,  # rule = rule (1) - laser detuning rule, a key of _EO_DETUNING_X - type str scalar
    r_drv_ohm: float | None,  # r_drv_ohm = R_drv (ohm) - driver output resistance, or None for the plant's datapath.driver_output_resistance_ohm - type float | None
    loss_modulation: bool = True,  # loss_modulation = loss (1) - include free-carrier loss modulation with the index modulation - type bool scalar
) -> dict:  # return = response (mixed units) - bw_hz, fwhm_hz and rc_pole_hz (Hz), peaking_db (dB), x_bias (1), r_s_ohm and r_drv_ohm (ohm), c_j_f (F) - type dict
    from mrm.waveform import DriverJunction, RingTCMT, physics_eo_bandwidth
    # ring is the TCMT model of this ring at the bias, with the laser at x = 2 Delta / kappa of the rule.
    ring = RingTCMT.assembly_from_plant_params(pp, b, n, v_bias=float(bias_v), x_bias=_EO_DETUNING_X[rule])
    # dj is the same ring's driver and junction with zero rise time and driver resistance r_drv_ohm.
    dj = DriverJunction.assembly_from_plant_params(pp, b, n, rise_time_s=0.0, r_drv_ohm=r_drv_ohm)
    res = physics_eo_bandwidth(ring, dj, float(bias_v), loss_modulation=loss_modulation)
    # R_s and C_j are read from the junction at the bias.
    return {"bw_hz": float(res["f3db_hz"]), "peaking_db": float(res["peaking_db"]), "fwhm_hz": float(res["fwhm_hz"]),
            "rc_pole_hz": float(res["rc_pole_hz"]), "x_bias": float(res["x_bias"]), "r_s_ohm": float(dj.physics_series_resistance(bias_v)),
            "r_drv_ohm": float(dj.r_drv_ohm), "c_j_f": float(dj.physics_junction_capacitance(bias_v))}


# EO response row (bw_hz, peaking_db, ...) at bias v (V) with detuning rule `rule_`.
# how `waveform` - mrm.waveform.physics_eo_bandwidth with driver resistance r_drv_ (ohm) and loss modulation `loss` - otherwise the replica's own index-only TCMT (`_physics_eo_response`).
# axes - F = modulation frequencies.
def _physics_bias_response_row(
    pp: PlantParams,  # pp = bank (mixed units) - realized device parameters of the ring, junction and driver - type PlantParams
    r: StaticRing,  # r = ring (mixed units) - ring under test with its world and ring indices - type StaticRing
    f: np.ndarray,  # f = f (Hz) - modulation grid, the first one the low-frequency reference - type float64 ndarray, shape (F,)
    v: float,  # v = V_bias (V) - reverse junction bias - type float scalar
    rule_: str,  # rule_ = rule (1) - laser detuning rule - type str scalar
    how: str,  # how = method (1) - waveform for mrm.waveform.physics_eo_bandwidth, any other value for the index-only TCMT - type str scalar
    r_drv_: float | None,  # r_drv_ = R_drv (ohm) - driver or source resistance, or None for the plant's driver resistance or zero source resistance - type float | None
    loss: bool = True,  # loss = loss (1) - include loss modulation in the waveform method - type bool scalar
) -> dict:  # return = row (mixed units) - bw_hz, fwhm_hz and rc_pole_hz (Hz), peaking_db (dB), x_bias (1), r_s_ohm (ohm), c_j_f (F) - type dict
    # `waveform` - mrm.waveform.physics_eo_bandwidth with driver resistance r_drv_ and loss modulation `loss`.
    if how == "waveform":
        return _physics_eo_waveform(pp, r.b, r.n, v, rule_, r_drv_, loss_modulation=loss)
    # otherwise the replica's own index-only TCMT, with r_drv_ as source resistance and 0 ohm when None.
    rr = _physics_eo_response(r, v, f, detuning=rule_, r_source_ohm=0.0 if r_drv_ is None else float(r_drv_))
    # use the waveform row's keys - fwhm is kappa / (2 pi) in Hz and x_bias = 2 D / k.
    return {"bw_hz": rr["bw_hz"], "peaking_db": rr["peaking_db"], "fwhm_hz": rr["kappa_hz"],
            "rc_pole_hz": rr["rc_hz"], "x_bias": 2.0 * rr["detuning_rad_per_s"] / rr["kappa_rad_per_s"],
            "r_s_ohm": rr["r_s_ohm"], "c_j_f": rr["c_j_f"]}


# (value, detail) - the bandwidth (GHz) at the one bias, or the ratio BW(bias[1]) / BW(bias[0]).
# physics_eo_bandwidth_at_bias binds the ring, grid and biases and varies the rule, method and resistance.
# axes - F = modulation frequencies.
def _physics_predicted_bandwidth(
    pp: PlantParams,  # pp = bank (mixed units) - realized device parameters of the ring, junction and driver - type PlantParams
    r: StaticRing,  # r = ring (mixed units) - ring under test with its world and ring indices - type StaticRing
    f: np.ndarray,  # f = f (Hz) - modulation grid, the first one the low-frequency reference - type float64 ndarray, shape (F,)
    biases: list[float],  # biases = V_bias (V) - reverse biases to evaluate, one or two - type list[float]
    ratio: bool,  # ratio = ratio (1) - report BW(bias[1]) / BW(bias[0]) rather than one bandwidth - type bool scalar
    rule_: str,  # rule_ = rule (1) - laser detuning rule - type str scalar
    how: str,  # how = method (1) - waveform or the index-only linearized TCMT - type str scalar
    r_drv_: float | None,  # r_drv_ = R_drv (ohm) - driver or source resistance, or None for the method's default - type float | None
    loss: bool = True,  # loss = loss (1) - include loss modulation in the waveform method - type bool scalar
) -> tuple[
    float,  # return[0] = value (GHz) - bandwidth at the one bias, or the dimensionless ratio BW(bias[1]) / BW(bias[0]) - type float scalar
    dict,  # return[1] = detail (mixed units) - the response row, or bandwidths in GHz and the rows of both biases - type dict
]:
    # rows holds one response row per bias.
    rows = [_physics_bias_response_row(pp, r, f, v, rule_, how, r_drv_, loss) for v in biases]
    # the ratio BW(bias[1]) / BW(bias[0]), with each bandwidth converted from Hz to GHz in the detail.
    if ratio:
        # BW(bias[1]) / BW(bias[0]) is dimensionless.
        return (
            rows[1]["bw_hz"] / rows[0]["bw_hz"],
            {"bw_ghz": [x["bw_hz"] / 1e9 for x in rows], "rows": rows},
        )
    # the bandwidth at the one bias, converted from Hz to GHz.
    return (
        rows[0]["bw_hz"] / 1e9,
        rows[0],
    )


# CAL-10 and VAL-3a/b - measure small-signal EO 3 dB bandwidth at reverse bias bias_v in V.
# the waveform method uses mrm.waveform.physics_eo_bandwidth to find |H(f)/H(0)|^2 = 1/2.
# its TCMT linearization
# includes index and free-carrier-loss modulation, junction C_j(V), and series resistance R_s.
# r_drv_ohm adds driver output resistance in ohm.
# None uses datapath.driver_output_resistance_ohm, which is 50 ohm in the presets, as for a 50 ohm VNA port.
# re-center the laser at each bias with the same detuning rule.
# detuning='hypothesis' gives max_slope
# as primary, with x = 2 Delta/kappa = 1/sqrt(3), and hwhm as a variant, with x = 1.
# for a Lorentzian notch, hwhm and half depth coincide.
# further variants use zero driver resistance, no loss modulation, or the index-only _physics_eo_response with zero source resistance.
# return bandwidth in GHz.
# output='ratio' with two biases returns BW(bias[1]) / BW(bias[0]) for VAL-3b.
def physics_eo_bandwidth_at_bias(
    plant: Any,  # plant = device (mixed units) - preset, Config or realized bank to measure - type Any
    target: Target | None = None,  # target = measurement (target units) - registered protocol, measurement conditions and published tolerance, or None - type Target | None
    *,
    ring: int = 0,  # ring = ring (1) - index of the ring under test - type int scalar
    **kw: Any,  # kw = conditions (protocol units) - explicit conditions passed to the named measurement - type Any
) -> ReplicaResult:  # return = bandwidth (GHz) - EO 3 dB bandwidth, or the dimensionless ratio BW(bias[1]) / BW(bias[0]), with variants - type ReplicaResult
    # a is the target's replica arguments merged with the caller's keywords.
    a = _helper_replica_args(target, kw)
    cfg, pp = assembly_resolved_plant(plant)
    # r is the ring under test.
    r = StaticRing(pp, n=ring)
    bias = a.get("bias_v", 1.0)
    rule = a.get("detuning", "hypothesis")
    # detuning='hypothesis' gives max_slope as primary and hwhm as a variant.
    rules = ["max_slope", "hwhm"] if rule == "hypothesis" else [rule]
    r_drv = a.get("r_drv_ohm")
    method = a.get("method", "waveform")
    # f is the modulation grid in Hz - 1 MHz as the low-frequency reference, then 4001 log-spaced points from 100 MHz to 1 THz.
    f = np.concatenate([[1e6], np.geomspace(1e8, 1e12, 4001)])
    # output='ratio' or a list of biases returns BW(bias[1]) / BW(bias[0]) for VAL-3b.
    ratio = a.get("output") == "ratio" or isinstance(bias, (list, tuple))
    # biases are the reverse biases in V to evaluate.
    biases = [float(x) for x in bias] if ratio else [float(bias)]
    # physics_predicted_bandwidth evaluates this ring, modulation grid and bias list for one rule, method and resistance.
    physics_predicted_bandwidth = functools.partial(_physics_predicted_bandwidth, pp, r, f, biases, ratio)
    # the primary uses the first rule with the selected method and driver resistance.
    val, info = physics_predicted_bandwidth(rules[0], method, r_drv)
    # the unit is 1 for the ratio and GHz otherwise.
    out = ReplicaResult("eo_bandwidth_at_bias", float(val), _helper_target_unit(target, "1" if ratio else "ghz"),
                        target_id=getattr(target, "id", None), detail={rules[0]: info})
    # each further detuning rule is a variant.
    for rl in rules[1:]:
        # v is the variant value and i is its detail.
        v, i = physics_predicted_bandwidth(rl, method, r_drv)
        out.variants[f"detuning={rl}"] = float(v)
        out.detail[rl] = i
    # further variants unless with_variants is false.
    if a.get("with_variants", True):
        # further variants use zero driver resistance, no loss modulation, or the index-only _physics_eo_response with zero source resistance.
        if method == "waveform":
            # a zero driver resistance is a variant only when the primary uses a nonzero one.
            if r_drv is None or float(r_drv) != 0.0:
                out.variants["r_drv_ohm=0"] = float(physics_predicted_bandwidth(rules[0], "waveform", 0.0)[0])
            out.variants["loss_modulation=off"] = float(physics_predicted_bandwidth(rules[0], "waveform", r_drv, loss=False)[0])
            v, i = physics_predicted_bandwidth(rules[0], "linearized", None)
            out.variants["method=linearized_index_only_r_source_0"] = float(v)
            out.detail["method=linearized_index_only_r_source_0"] = i
        else:
            # the linearized method's variant adds a 50 ohm source resistance.
            out.variants["r_source_ohm=50"] = float(physics_predicted_bandwidth(rules[0], "linearized", 50.0)[0])
    # record the first bias row's driver resistance for the ratio, and the response model of the selected method.
    out.conditions = {**_packing_plant_record(cfg, pp), "ring": ring, "bias_v": bias, "detuning": rules[0],
                      "x_bias": _EO_DETUNING_X[rules[0]], "method": method,
                      "r_drv_ohm": info["rows"][0].get("r_drv_ohm") if ratio else info.get("r_drv_ohm", r_drv),
                      "response": ("mrm.waveform.physics_eo_bandwidth: TCMT with index + loss modulation, C_j(V), R_s, "
                                   "driver output resistance" if method == "waveform" else
                                   "linearized TCMT (index only) x junction RC (small signal)"),
                      "laser": "re-centred at each bias to the detuning rule (ring temperature set accordingly)"}
    # VAL-3b compares two biases under one detuning rule.
    if ratio:
        out.notes.append("VAL-3b: both biases at the same detuning rule (laser re-tuned at each bias)")
    # the waveform method replaced the earlier index-only primary at the 2026-10-09 review.
    if method == "waveform":
        out.notes.append("method changed at the 2026-10-09 review: the primary was the replica's own linearized "
                         "index-only TCMT with R_source = 0 (variant 'method=linearized_index_only_r_source_0') while "
                         "mrm.waveform did not exist; it is now the README's waveform mode with the plant's driver "
                         "output resistance and the loss modulation. The change was made after the earlier "
                         "predictions had been compared with CAL-10 / VAL-3 (50.1 GHz, 51.3 GHz, ratio 1.025: all "
                         "failed); report both")
    return out


# Replicas - populations (responsivity, laser lines)
# CAL-11 (PD responsivity) - [min, max] of the sampled monitor-PD responsivity (A/W).
# Taken over `batch` worlds x rings, with the uncertainty and the device variation sampled (seeds 0).
def physics_pd_responsivity(
    plant: Any,  # plant = device (mixed units) - preset, Config or realized bank to measure - type Any
    target: Target | None = None,  # target = measurement (target units) - registered protocol, measurement conditions and published tolerance, or None - type Target | None
    **kw: Any,  # kw = conditions (protocol units) - explicit conditions passed to the named measurement - type Any
) -> ReplicaResult:  # return = range (A/W) - [min, max] of the sampled monitor-PD responsivity - type ReplicaResult
    # a is the target's replica arguments merged with the caller's keywords.
    a = _helper_replica_args(target, kw)
    # B is the number of sampled worlds, 256 by default.
    B = int(a.get("batch", 256))
    # sample the uncertainty and the device variation.
    cfg, pp = assembly_resolved_plant(plant, batch=B, uncertainty="sample", variation="sample")
    # x is the responsivity in A/W of every world and ring.
    x = np.asarray(pp.monitor.responsivity_a_per_w, dtype=float).ravel()
    # the value is [min, max] - the detail adds the sample count and the 1, 25, 50, 75 and 99 percent quantiles.
    out = ReplicaResult("pd_responsivity", [float(x.min()), float(x.max())], _helper_target_unit(target, "a_per_w"),
                        target_id=getattr(target, "id", None),
                        detail={"n": int(x.size), "quantiles": np.quantile(x, [0.01, 0.25, 0.5, 0.75, 0.99]).tolist()})
    out.conditions = {**_packing_plant_record(cfg, pp), "uncertainty": "sample", "variation": "sample", "statistic": "range"}
    return out


# CAL-12a-d (laser line statistics) - the static line error and the 24 h drift of the laser lines.
# static error - line frequency minus grid (GHz), over `batch` worlds with the per-die and per-line variation.
# Drift - the `laser_drift` scenario of mrm.scenarios (`drift_mode` linear, the default worst case, or random_walk over `batch` worlds), rendered every 60 s over 24 h.
# `output` - `max_abs_static_error_ghz` | `static_error_quartiles_ghz` ({median, q25, q75}) | `max_abs_drift_24h_nm` | `max_abs_power_drift_24h_pct`.
def physics_laser_line_statistics(
    plant: Any,  # plant = device (mixed units) - preset, Config or realized bank to measure - type Any
    target: Target | None = None,  # target = measurement (target units) - registered protocol, measurement conditions and published tolerance, or None - type Target | None
    **kw: Any,  # kw = conditions (protocol units) - explicit conditions passed to the named measurement - type Any
) -> ReplicaResult:  # return = statistic (output units) - static line error in GHz, its quartiles in GHz, 24 h wavelength drift in nm or power drift in percent - type ReplicaResult
    # a is the target's replica arguments merged with the caller's keywords.
    a = _helper_replica_args(target, kw)
    output = a.get("output", "max_abs_static_error_ghz")
    # B is the number of sampled worlds, 256 by default.
    B = int(a.get("batch", 256))
    # static error - line frequency minus grid (GHz), over `batch` worlds with the per-die and per-line variation.
    if output in ("max_abs_static_error_ghz", "static_error_quartiles_ghz"):
        cfg, pp = assembly_resolved_plant(plant, batch=B, uncertainty="sample", variation="sample")
        # tx marks the TX lines - without line directions every line counts as TX.
        tx = np.array([d == "tx" for d in pp.laser.direction]) if len(pp.laser.direction) else \
            np.ones(pp.n_lines, bool)
        # err is each world's TX line frequency minus its grid frequency, converted from Hz to GHz.
        err = (np.asarray(pp.laser.line_freq_hz) - np.asarray(pp.laser.line_freq_grid_hz)[None, :])[:, tx] / 1e9
        # e is the pooled error in GHz of every world and line.
        e = err.ravel()
        # `max_abs_static_error_ghz` is the largest absolute error.
        if output == "max_abs_static_error_ghz":
            # max |e| in GHz.
            val = float(np.max(np.abs(e)))
        else:
            # `static_error_quartiles_ghz` is the median, q25 and q75 - q is those three quantiles in GHz.
            q = np.quantile(e, [0.25, 0.5, 0.75])
            val = {"median": float(q[1]), "q25": float(q[0]), "q75": float(q[2])}
        # the detail adds the standard deviation and the fraction beyond 15 GHz.
        out = ReplicaResult("laser_line_statistics", val, _helper_target_unit(target, "ghz"),
                            target_id=getattr(target, "id", None),
                            detail={"n": int(e.size), "sigma_ghz": float(np.std(e)),
                                    "fraction_outside_15ghz": float(np.mean(np.abs(e) > 15.0))})
        out.conditions = {**_packing_plant_record(cfg, pp), "sign": "line frequency minus grid", "lines": "tx"}
        # a Guide target is compared with the preset's own line error population.
        if a.get("generation") == "Guide":
            out.notes.append("the model's line error population is variation.laser.line_offset_ghz of the preset "
                             "(die and line sigma, clipped at the +-20 GHz requirement); no separate Guide model")
        # the static outputs are complete without the drift scenario.
        return out
    # Drift - the `laser_drift` scenario of mrm.scenarios, rendered every 60 s over 24 h.
    from mrm.scenarios import library
    # `drift_mode` linear, the default worst case, or random_walk.
    mode = a.get("drift_mode", "linear")
    sc = library.assembly_laser_drift(mode=mode)
    # the linear mode renders one world, random_walk renders `batch` worlds.
    nb = 1 if mode == "linear" else B
    cfg, pp = assembly_resolved_plant(plant)
    # L is the number of laser lines.
    L = pp.n_lines
    # 24 x 60 + 1 ticks of 60 s cover 24 h, both ends included.
    fr = sc.assembly_scenario_record(dt_s=60.0, n_ticks=24 * 60 + 1, n_lines=L, batch=nb, seed=0)
    # `max_abs_drift_24h_nm` - the largest line wavelength drift.
    if output == "max_abs_drift_24h_nm":
        # df is the line frequency drift in Hz.
        df = np.asarray(fr.signals["laser.dfreq_hz"])
        # lam is each grid line's wavelength in m, lambda = c / f.
        lam = C0 / np.asarray(pp.laser.line_freq_grid_hz)
        # dl = |df| lambda^2 / c is the wavelength drift in m.
        dl = np.abs(df) * (lam[None, None, :] ** 2) / C0
        # the largest drift, converted from m to nm.
        val = float(np.max(dl) * 1e9)
        unit = "nm"
    elif output == "max_abs_power_drift_24h_pct":
        # db is the line power change in dB.
        db = np.asarray(fr.signals["laser.power_delta_db"])
        # |10^(dB/10) - 1| is the fractional power change, converted to percent.
        val = float(np.max(np.abs(10.0 ** (db / 10.0) - 1.0)) * 100.0)
        unit = "pct"
    else:
        # any other name selects no statistic.
        raise ValueError(f"unknown output {output!r}")
    out = ReplicaResult("laser_line_statistics", val, _helper_target_unit(target, unit), target_id=getattr(target, "id", None))
    out.conditions = {**_packing_plant_record(cfg, pp), "scenario": f"laser_drift({mode})", "window_s": 86400.0,
                      "render_step_s": 60.0, "worlds": nb}
    return out
