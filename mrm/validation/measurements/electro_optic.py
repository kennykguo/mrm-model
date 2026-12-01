# Measure the modulation bandwidth, detector response and laser-line statistics.
from __future__ import annotations

import math
import numpy as np
from scipy import optimize
from mrm.plant import optics
from mrm.units import C0

from mrm.validation.measurements.inputs import (
    ReplicaResult, _packing_plant_record, _helper_replica_args, _helper_target_unit, assembly_resolved_plant,
)
from mrm.validation.measurements.static_ring import StaticRing


# Replica - electro-optic bandwidth (small-signal TCMT x junction RC)
# Small-signal EO response of the through port at reverse bias `bias_v` (V) - linearized TCMT x junction RC.
# the ring is described by temporal coupled-mode theory (TCMT) with the rates from optics.physics_exact_ring_to_coupled_mode_parameters at the line, linearized in the resonance frequency.
# the result is multiplied by the junction RC low-pass 1 / (1 + j 2 pi f (R_s + R_source) C_j), with C_j and R_s from the junction table at the bias.
# Symbols (rad/s) - k = ki + ke + kd the total decay rate, ke the bus (through) coupling rate, D = omega_laser - omega_res the detuning (D > 0 - laser blue of the resonance), W = 2 pi f the modulation frequency.
# TCMT in the frame of the laser, with input amplitude 1 -
# A0 = -j sqrt(ke) / (j D + k/2),   through t0 = 1 - j sqrt(ke) A0.
# a modulation d omega = Re{d e^{j W t}} gives A+- = j (d/2) A0 / (+-j W + j D + k/2), and the e^{j W t} part of the output power is P_W = 2 [conj(t0) (-j sqrt(ke)) A+ + conj(conj(t0) (-j sqrt(ke)) A-)].
# `detuning` - `max_slope` (the D > 0 of maximum |dT/dD|), `hwhm` (D = k/2) or `half_depth` (T = (T(0) + 1)/2).
# returns |H(f)/H(0)| and the 3 dB bandwidth (EO S21 - 20 log10 |H/H0| = -3 dB), in Hz.
def _physics_eo_response(
    r: StaticRing,
    bias_v: float,
    f_hz: np.ndarray,
    *,
    detuning: str = "max_slope",
    r_source_ohm: float = 0.0,
) -> dict:
    lam = r.lam_line
    t_r = r.solver_t_res(lam, bias_v)
    o = r.physics_optics(lam, [t_r], None, bias_v)
    ki, ke, kd = optics.physics_exact_ring_to_coupled_mode_parameters(o["k2t"][0, 0], o["k2d"][0, 0], o["a0"][0, 0], o["trt"][0, 0])
    kap = float(ki + ke + kd)
    ke = float(ke)

    # through transmission (fraction) of the TCMT notch at detuning D (rad/s).
    def physics_tcmt_through(D):
        return np.abs(1.0 - ke / (1j * D + 0.5 * kap)) ** 2
    if detuning == "max_slope":
        D = optimize.minimize_scalar(lambda x: -abs((physics_tcmt_through(x + 1e-6 * kap) - physics_tcmt_through(x - 1e-6 * kap)) / (2e-6 * kap)),
                                     bounds=(1e-3 * kap, 2.0 * kap), method="bounded").x
    elif detuning == "hwhm":
        D = 0.5 * kap
    elif detuning == "half_depth":
        lev = 0.5 * (physics_tcmt_through(0.0) + 1.0)
        D = optimize.brentq(lambda x: physics_tcmt_through(x) - lev, 1e-6 * kap, 50 * kap)
    else:
        raise ValueError(f"unknown detuning rule {detuning!r}")
    W = 2.0 * np.pi * np.asarray(f_hz, dtype=float)
    A0 = -1j * math.sqrt(ke) / (1j * D + 0.5 * kap)
    t0 = 1.0 - 1j * math.sqrt(ke) * A0
    Ap = 1j * 0.5 * A0 / (1j * W + 1j * D + 0.5 * kap)
    Am = 1j * 0.5 * A0 / (-1j * W + 1j * D + 0.5 * kap)
    c = np.conj(t0) * (-1j * math.sqrt(ke))
    h_opt = 2.0 * (c * Ap + np.conj(c * Am))
    cj = float(o["cj"][0, 0])
    rs = float(o["rs"][0, 0]) + float(r_source_ohm)
    h = h_opt / (1.0 + 1j * W * rs * cj)
    mag = np.abs(h) / np.abs(h[0])
    db = 20.0 * np.log10(mag)
    k = np.flatnonzero(db <= -3.0)
    bw = math.nan
    if k.size and k[0] > 0:
        i = int(k[0])
        bw = float(np.interp(-3.0, [db[i], db[i - 1]], [f_hz[i], f_hz[i - 1]]))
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
    pp,
    b: int,
    n: int,
    bias_v: float,
    rule: str,
    r_drv_ohm: float | None,
    loss_modulation: bool = True,
) -> dict:
    from mrm.waveform import DriverJunction, RingTCMT, eo_bandwidth
    ring = RingTCMT.from_plant_params(pp, b, n, v_bias=float(bias_v), x_bias=_EO_DETUNING_X[rule])
    dj = DriverJunction.from_plant_params(pp, b, n, rise_time_s=0.0, r_drv_ohm=r_drv_ohm)
    res = eo_bandwidth(ring, dj, float(bias_v), loss_modulation=loss_modulation)
    return {"bw_hz": float(res["f3db_hz"]), "peaking_db": float(res["peaking_db"]), "fwhm_hz": float(res["fwhm_hz"]),
            "rc_pole_hz": float(res["rc_pole_hz"]), "x_bias": float(res["x_bias"]), "r_s_ohm": float(dj.r_s(bias_v)),
            "r_drv_ohm": float(dj.r_drv_ohm), "c_j_f": float(dj.c_j(bias_v))}


# CAL-10 and VAL-3a/b - measure small-signal EO 3 dB bandwidth at reverse bias bias_v in V.
# the waveform method uses mrm.waveform.eo_bandwidth to find |H(f)/H(0)|^2 = 1/2.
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
    plant,
    target=None,
    *,
    ring: int = 0,
    **kw,
) -> ReplicaResult:
    a = _helper_replica_args(target, kw)
    cfg, pp = assembly_resolved_plant(plant)
    r = StaticRing(pp, n=ring)
    bias = a.get("bias_v", 1.0)
    rule = a.get("detuning", "hypothesis")
    rules = ["max_slope", "hwhm"] if rule == "hypothesis" else [rule]
    r_drv = a.get("r_drv_ohm")
    method = a.get("method", "waveform")
    f = np.concatenate([[1e6], np.geomspace(1e8, 1e12, 4001)])
    ratio = a.get("output") == "ratio" or isinstance(bias, (list, tuple))
    biases = [float(x) for x in bias] if ratio else [float(bias)]

    # EO response row (bw_hz, peaking_db, ...) at bias v (V) with detuning rule `rule_`.
    # how `waveform` - mrm.waveform.eo_bandwidth with driver resistance r_drv_ (ohm) and loss modulation `loss` - otherwise the replica's own index-only TCMT (`_physics_eo_response`).
    def physics_bias_response_row(
        v,
        rule_,
        how,
        r_drv_,
        loss=True,
    ):
        if how == "waveform":
            return _physics_eo_waveform(pp, r.b, r.n, v, rule_, r_drv_, loss_modulation=loss)
        rr = _physics_eo_response(r, v, f, detuning=rule_, r_source_ohm=0.0 if r_drv_ is None else float(r_drv_))
        return {"bw_hz": rr["bw_hz"], "peaking_db": rr["peaking_db"], "fwhm_hz": rr["kappa_hz"],
                "rc_pole_hz": rr["rc_hz"], "x_bias": 2.0 * rr["detuning_rad_per_s"] / rr["kappa_rad_per_s"],
                "r_s_ohm": rr["r_s_ohm"], "c_j_f": rr["c_j_f"]}

    # (value, detail) - the bandwidth (GHz) at the one bias, or the ratio BW(bias[1]) / BW(bias[0]).
    def physics_predicted_bandwidth(
        rule_,
        how,
        r_drv_,
        loss=True,
    ):
        rows = [physics_bias_response_row(v, rule_, how, r_drv_, loss) for v in biases]
        if ratio:
            return (
                rows[1]["bw_hz"] / rows[0]["bw_hz"],
                {"bw_ghz": [x["bw_hz"] / 1e9 for x in rows], "rows": rows},
            )
        return (
            rows[0]["bw_hz"] / 1e9,
            rows[0],
        )
    val, info = physics_predicted_bandwidth(rules[0], method, r_drv)
    out = ReplicaResult("eo_bandwidth_at_bias", float(val), _helper_target_unit(target, "1" if ratio else "ghz"),
                        target_id=getattr(target, "id", None), detail={rules[0]: info})
    for rl in rules[1:]:
        v, i = physics_predicted_bandwidth(rl, method, r_drv)
        out.variants[f"detuning={rl}"] = float(v)
        out.detail[rl] = i
    if a.get("with_variants", True):
        if method == "waveform":
            if r_drv is None or float(r_drv) != 0.0:
                out.variants["r_drv_ohm=0"] = float(physics_predicted_bandwidth(rules[0], "waveform", 0.0)[0])
            out.variants["loss_modulation=off"] = float(physics_predicted_bandwidth(rules[0], "waveform", r_drv, loss=False)[0])
            v, i = physics_predicted_bandwidth(rules[0], "linearized", None)
            out.variants["method=linearized_index_only_r_source_0"] = float(v)
            out.detail["method=linearized_index_only_r_source_0"] = i
        else:
            out.variants["r_source_ohm=50"] = float(physics_predicted_bandwidth(rules[0], "linearized", 50.0)[0])
    out.conditions = {**_packing_plant_record(cfg, pp), "ring": ring, "bias_v": bias, "detuning": rules[0],
                      "x_bias": _EO_DETUNING_X[rules[0]], "method": method,
                      "r_drv_ohm": info["rows"][0].get("r_drv_ohm") if ratio else info.get("r_drv_ohm", r_drv),
                      "response": ("mrm.waveform.eo_bandwidth: TCMT with index + loss modulation, C_j(V), R_s, "
                                   "driver output resistance" if method == "waveform" else
                                   "linearized TCMT (index only) x junction RC (small signal)"),
                      "laser": "re-centred at each bias to the detuning rule (ring temperature set accordingly)"}
    if ratio:
        out.notes.append("VAL-3b: both biases at the same detuning rule (laser re-tuned at each bias)")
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
    plant,
    target=None,
    **kw,
) -> ReplicaResult:
    a = _helper_replica_args(target, kw)
    B = int(a.get("batch", 256))
    cfg, pp = assembly_resolved_plant(plant, batch=B, uncertainty="sample", variation="sample")
    x = np.asarray(pp.monitor.responsivity_a_per_w, dtype=float).ravel()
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
    plant,
    target=None,
    **kw,
) -> ReplicaResult:
    a = _helper_replica_args(target, kw)
    output = a.get("output", "max_abs_static_error_ghz")
    B = int(a.get("batch", 256))
    if output in ("max_abs_static_error_ghz", "static_error_quartiles_ghz"):
        cfg, pp = assembly_resolved_plant(plant, batch=B, uncertainty="sample", variation="sample")
        tx = np.array([d == "tx" for d in pp.laser.direction]) if len(pp.laser.direction) else \
            np.ones(pp.n_lines, bool)
        err = (np.asarray(pp.laser.line_freq_hz) - np.asarray(pp.laser.line_freq_grid_hz)[None, :])[:, tx] / 1e9
        e = err.ravel()
        if output == "max_abs_static_error_ghz":
            val = float(np.max(np.abs(e)))
        else:
            q = np.quantile(e, [0.25, 0.5, 0.75])
            val = {"median": float(q[1]), "q25": float(q[0]), "q75": float(q[2])}
        out = ReplicaResult("laser_line_statistics", val, _helper_target_unit(target, "ghz"),
                            target_id=getattr(target, "id", None),
                            detail={"n": int(e.size), "sigma_ghz": float(np.std(e)),
                                    "fraction_outside_15ghz": float(np.mean(np.abs(e) > 15.0))})
        out.conditions = {**_packing_plant_record(cfg, pp), "sign": "line frequency minus grid", "lines": "tx"}
        if a.get("generation") == "Guide":
            out.notes.append("the model's line error population is variation.laser.line_offset_ghz of the preset "
                             "(die and line sigma, clipped at the +-20 GHz requirement); no separate Guide model")
        return out
    from mrm.scenarios import library
    mode = a.get("drift_mode", "linear")
    sc = library.assembly_laser_drift(mode=mode)
    nb = 1 if mode == "linear" else B
    cfg, pp = assembly_resolved_plant(plant)
    L = pp.n_lines
    fr = sc.assembly_scenario_record(dt_s=60.0, n_ticks=24 * 60 + 1, n_lines=L, batch=nb, seed=0)
    if output == "max_abs_drift_24h_nm":
        df = np.asarray(fr.signals["laser.dfreq_hz"])
        lam = C0 / np.asarray(pp.laser.line_freq_grid_hz)
        dl = np.abs(df) * (lam[None, None, :] ** 2) / C0
        val = float(np.max(dl) * 1e9)
        unit = "nm"
    elif output == "max_abs_power_drift_24h_pct":
        db = np.asarray(fr.signals["laser.power_delta_db"])
        val = float(np.max(np.abs(10.0 ** (db / 10.0) - 1.0)) * 100.0)
        unit = "pct"
    else:
        raise ValueError(f"unknown output {output!r}")
    out = ReplicaResult("laser_line_statistics", val, _helper_target_unit(target, unit), target_id=getattr(target, "id", None))
    out.conditions = {**_packing_plant_record(cfg, pp), "scenario": f"laser_drift({mode})", "window_s": 86400.0,
                      "render_step_s": 60.0, "worlds": nb}
    return out
