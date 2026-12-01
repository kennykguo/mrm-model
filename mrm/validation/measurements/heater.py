# Repeat wavelength and heater-power measurements with the published drive protocol.
from __future__ import annotations

import math
import numpy as np
from scipy import optimize
from mrm.units import T0_K

from mrm.validation.measurements.inputs import (
    ReplicaResult, _packing_plant_record, _helper_replica_args, _helper_target_unit, assembly_resolved_plant,
)
from mrm.validation.measurements.spectrum import (
    _physics_dbm_to_w, _physics_dip_at_power, _physics_notch, _helper_plant_topology, _physics_resonance_position, _physics_ring_temps_from_drive,
    _helper_t_base_k, _helper_topologies,
)
from mrm.validation.measurements.static_ring import StaticRing, _physics_fsr_m


# Heater voltages (V) and whether the target is a curve - the curve's x of the target, else args['heater_v'].
def _helper_heater_v_list(
    target,
    a,
) -> tuple[
    list[float],
    bool,
]:
    if target is not None and getattr(target, "kind", None) == "curve" and \
            getattr(target, "value", {}).get("x_name") == "heater_v":
        return (
            [float(x) for x in target.value["x"]],
            True,
        )
    v = a.get("heater_v")
    if isinstance(v, (list, tuple)):
        return (
            [float(x) for x in v],
            True,
        )
    return (
        [float(v if v is not None else 0.0)],
        False,
    )


# CAL-2, VAL-2a/b (notch depth against heater voltage) - a low-power laser sweep at each bench heater voltage.
# Notch depth = 10 log10(T_max / T_min) of the through port over one FSR around the shifted resonance (dB).
# the heater is a voltage source whose resistance follows its temperature (TCR, solved self-consistently).
# P_in -> 0 unless `p_in_dbm` is given (the G25 sweep power is not printed) - bias 0 V - stage at the reference temperature.
# Topologies - `add_drop` is the realized ring - `all_pass` removes the drop coupler (K^2_drop = 0) and keeps every other parameter.
# the G25 TX topology is ambiguous, so the targets list both topologies (`topology` in replica_args).
# the primary prediction uses the plant's own topology - the other listed ones are variants.
def physics_notch_er_vs_heater_v(
    plant,
    target=None,
    *,
    ring: int = 0,
    **kw,
) -> ReplicaResult:
    a = _helper_replica_args(target, kw)
    cfg, pp = assembly_resolved_plant(plant)
    own = _helper_plant_topology(pp, ring)
    topos = list(dict.fromkeys([own] + _helper_topologies(a, own)))
    vs, is_list = _helper_heater_v_list(target, a)
    bias = float(a.get("bias_v") or 0.0)
    p_in = _physics_dbm_to_w(a.get("p_in_dbm"))
    res, det = {}, {}
    for tp in topos:
        r = StaticRing(pp, n=ring, topology=tp, driver_law="bench_voltage")
        tb = _helper_t_base_k(a, r)
        ers, rows = [], []
        for v in vs:
            t_r, t_h, p_h = _physics_ring_temps_from_drive(r, v, tb)
            guess = r.lam_res + float(r.physics_thermal_shift_m(t_r)) + float(r.physics_junction_shift_m(bias)[0])
            if p_in <= 0:
                nt = _physics_notch(r, t_ring=t_r, t_heater=t_h, v=bias, lam_guess=guess)
                er = nt["er_db"]
            else:
                d = _physics_dip_at_power(r, u0=v, t_base=tb, p_in_w=p_in, v=bias)
                er = 10.0 * math.log10(float(np.max(d["coarse"]["thru"])) / d["t_min"])
                nt = {"lam_min": d["lam_min"]}
            ers.append(float(er))
            rows.append({"heater_v": v, "p_heater_mw": p_h * 1e3, "t_ring_c": t_r - T0_K, "er_db": er,
                         "lam_min_nm": nt["lam_min"] * 1e9})
        res[tp] = ers if is_list else ers[0]
        det[tp] = rows
    out = ReplicaResult("notch_er_vs_heater_v", res[own], _helper_target_unit(target, "db"),
                        target_id=getattr(target, "id", None),
                        variants={f"topology={tp}": res[tp] for tp in topos if tp != own}, detail=det)
    out.conditions = {**_packing_plant_record(cfg, pp), "ring": ring, "topology": own, "heater_v": vs, "bias_v": bias,
                      "p_in_w": p_in, "port": "through", "heater_drive": "bench voltage source, TCR solved",
                      "t_base_c": _helper_t_base_k(a, StaticRing(pp, n=ring)) - T0_K,
                      "assumption": "P_in -> 0 (sweep power not printed)" if p_in <= 0 else "swept at power"}
    return out


# resonance positions at the heater voltages `vs` (V) relative to the position at `rel_v` (V).
# returns (shifts (m), detail rows, reference position (m), base temperature (K)).
def _physics_resonance_shift_curve(
    pp,
    a,
    vs,
    *,
    ring: int,
    p_in: float,
    bias: float,
    rel_v: float,
):
    r = StaticRing(pp, n=ring, driver_law="bench_voltage")
    tb = _helper_t_base_k(a, r)
    ref = _physics_resonance_position(r, u0=rel_v, t_base=tb, v=bias, p_in_w=p_in)["lam_min"]
    rows, shifts = [], []
    for v in vs:
        pos = _physics_resonance_position(r, u0=v, t_base=tb, v=bias, p_in_w=p_in)
        shifts.append(pos["lam_min"] - ref)
        rows.append({"heater_v": v, "lam_min_nm": pos["lam_min"] * 1e9, "shift_nm": (pos["lam_min"] - ref) * 1e9})
    return (
        np.array(shifts),
        rows,
        ref,
        tb,
    )


# CAL-4 (resonance against heater voltage) - the through minimum of a low-power laser sweep at each bench heater voltage, relative to the position at `relative_to_v` (0 V), in nm.
# Voltage source with the TCR solved - bias 0 V - P_in -> 0 unless `p_in_dbm` - stage at the reference temperature.
def physics_resonance_vs_heater_v(
    plant,
    target=None,
    *,
    ring: int = 0,
    **kw,
) -> ReplicaResult:
    a = _helper_replica_args(target, kw)
    cfg, pp = assembly_resolved_plant(plant)
    vs, is_list = _helper_heater_v_list(target, a)
    rel = float(a.get("relative_to_v") or 0.0)
    p_in = _physics_dbm_to_w(a.get("p_in_dbm"))
    bias = float(a.get("bias_v") or 0.0)
    sh, rows, ref, tb = _physics_resonance_shift_curve(pp, a, vs, ring=ring, p_in=p_in, bias=bias, rel_v=rel)
    val = (sh * 1e9).tolist() if is_list else float(sh[0] * 1e9)
    out = ReplicaResult("resonance_vs_heater_v", val, _helper_target_unit(target, "nm"), target_id=getattr(target, "id", None),
                        detail={"rows": rows, "position_at_ref_v_nm": ref * 1e9})
    out.conditions = {**_packing_plant_record(cfg, pp), "ring": ring, "heater_v": vs, "relative_to_v": rel, "bias_v": bias,
                      "p_in_w": p_in, "t_base_c": tb - T0_K, "heater_drive": "bench voltage source, TCR solved",
                      "readout": "through minimum of the swept spectrum"}
    return out


# VAL-1 (tuning range) - the resonance shift at `heater_v` (1.5 V) relative to `relative_to_v` (0 V), in nm.
# same protocol as physics_resonance_vs_heater_v - low-power sweep, bench voltage source with the TCR, bias 0 V.
def physics_tuning_range_at_v(
    plant,
    target=None,
    *,
    ring: int = 0,
    **kw,
) -> ReplicaResult:
    a = _helper_replica_args(target, kw)
    cfg, pp = assembly_resolved_plant(plant)
    v = float(a.get("heater_v", 1.5))
    rel = float(a.get("relative_to_v") or 0.0)
    p_in = _physics_dbm_to_w(a.get("p_in_dbm"))
    bias = float(a.get("bias_v") or 0.0)
    sh, rows, ref, tb = _physics_resonance_shift_curve(pp, a, [v], ring=ring, p_in=p_in, bias=bias, rel_v=rel)
    r = StaticRing(pp, n=ring, driver_law="bench_voltage")
    p_h = float(r.physics_power_from_u([v], tb)[0])
    out = ReplicaResult("tuning_range_at_v", float(sh[0] * 1e9), _helper_target_unit(target, "nm"),
                        target_id=getattr(target, "id", None),
                        detail={"rows": rows, "p_heater_mw": p_h * 1e3, "fsr_nm": _physics_fsr_m(r) * 1e9})
    out.conditions = {**_packing_plant_record(cfg, pp), "ring": ring, "heater_v": v, "relative_to_v": rel, "bias_v": bias,
                      "p_in_w": p_in, "t_base_c": tb - T0_K, "heater_drive": "bench voltage source, TCR solved"}
    return out


# CAL-7 (cold resonance offset) - the operating line minus the measured resonance at `heater_v` (0 V), in nm.
# positive means the resonance is blue of the line.
# Low-power sweep (cold cavity) unless `p_in_dbm` - bias `bias_v` (default 0 V) - stage at the reference temperature, because the temperature of the 0 V spectrum is unknown.
# Variant (at P_in -> 0 only) - the same read-out (same heater and bias) on a red sweep at the preset's line power.
def physics_cold_resonance_offset(
    plant,
    target=None,
    *,
    ring: int = 0,
    **kw,
) -> ReplicaResult:
    a = _helper_replica_args(target, kw)
    cfg, pp = assembly_resolved_plant(plant)
    r = StaticRing(pp, n=ring, driver_law="bench_voltage")
    tb = _helper_t_base_k(a, r)
    p_in = _physics_dbm_to_w(a.get("p_in_dbm"))
    v_h = float(a.get("heater_v") or 0.0)
    bias = float(a.get("bias_v") or 0.0)
    pos = _physics_resonance_position(r, u0=v_h, t_base=tb, v=bias, p_in_w=p_in)
    off = (r.lam_line - pos["lam_min"]) * 1e9
    out = ReplicaResult("cold_resonance_offset", float(off), _helper_target_unit(target, "nm"),
                        target_id=getattr(target, "id", None),
                        detail={"line_nm": r.lam_line * 1e9, "resonance_nm": pos["lam_min"] * 1e9})
    if p_in <= 0:
        d = _physics_dip_at_power(r, u0=v_h, t_base=tb, p_in_w=r.p_line_w, v=bias)
        out.variants["at_preset_power_red_sweep"] = float((r.lam_line - d["lam_min"]) * 1e9)
    out.conditions = {**_packing_plant_record(cfg, pp), "ring": ring, "heater_v": v_h, "p_in_w": p_in, "t_base_c": tb - T0_K,
                      "line": r.line, "readout": "line minus through minimum"}
    return out


# CAL-3a/b (heater power per FSR) - the heater power (mW) that moves the resonance by one FSR, or with `output: voltage` the voltage (V).
# the sweep starts at the stage temperature (target t_c, 25 degC).
# Protocol - the low-power spectrum gives the cold resonance lambda_m and the next order red of it, lambda_{m-1}.
# a bench voltage sweep (TCR solved) finds the voltage at which the order-m minimum reaches lambda_{m-1}.
# `statistic` (default median) is taken over the realized worlds and rings - with the default single nominal world it is that device.
def physics_heater_power_per_fsr(
    plant,
    target=None,
    *,
    ring: int | None = None,
    **kw,
) -> ReplicaResult:
    a = _helper_replica_args(target, kw)
    batch = int(a.get("batch", 1))
    unc = a.get("uncertainty", "nominal")
    var = a.get("variation", "off")
    cfg, pp = assembly_resolved_plant(plant, batch=batch, uncertainty=unc, variation=var)
    if target is not None and isinstance(getattr(target, "conditions", {}).get("t_c"), (int, float)):
        a.setdefault("t_c", target.conditions["t_c"])
    rings = range(pp.n_rings) if ring is None else [int(ring)]
    p_list, v_list, rows = [], [], []
    for b in range(pp.batch):
        for n in rings:
            r = StaticRing(pp, b=b, n=n, driver_law="bench_voltage")
            tb = _helper_t_base_k(a, r)
            n0 = _physics_notch(r, t_ring=tb, t_heater=tb, v=0.0, lam_guess=r.lam_res + float(r.physics_thermal_shift_m(tb)))
            fsr = _physics_fsr_m(r)
            n1 = _physics_notch(r, t_ring=tb, t_heater=tb, v=0.0, lam_guess=n0["lam_min"] + fsr, half_window=0.3 * fsr)
            target_lam = n1["lam_min"]

            def physics_notch_position(v):
                t_r, t_h, _ = _physics_ring_temps_from_drive(r, v, tb)
                g = r.lam_res + float(r.physics_thermal_shift_m(t_r))
                return _physics_notch(r, t_ring=t_r, t_heater=t_h, v=0.0, lam_guess=g, half_window=0.3 * fsr)["lam_min"]
            v_fsr = optimize.brentq(lambda v: physics_notch_position(v) - target_lam, 0.0, 5.0, xtol=1e-7)
            p_fsr = float(r.physics_power_from_u([v_fsr], tb)[0])
            p_list.append(p_fsr)
            v_list.append(v_fsr)
            rows.append({"b": b, "n": n, "p_fsr_mw": p_fsr * 1e3, "v_fsr_v": v_fsr, "fsr_nm": (target_lam -
                         n0["lam_min"]) * 1e9, "preset_p_fsr_mw": float(np.asarray(pp.heater.p_fsr_w)[b, n]) * 1e3})
    stat = a.get("statistic", "median")
    agg = {"median": np.median, "mean": np.mean}.get(stat, np.median)
    want_v = a.get("output") == "voltage"
    val = float(agg(v_list)) if want_v else float(agg(p_list) * 1e3)
    out = ReplicaResult("heater_power_per_fsr", val, _helper_target_unit(target, "v" if want_v else "mw"),
                        target_id=getattr(target, "id", None), detail={"rows": rows})
    out.variants = {"voltage_v" if not want_v else "power_mw": float(agg(p_list) * 1e3) if want_v
                    else float(agg(v_list))}
    out.conditions = {**_packing_plant_record(cfg, pp), "statistic": stat, "rings": list(rings),
                      "t_base_c": _helper_t_base_k(a, StaticRing(pp)) - T0_K, "p_in_w": 0.0, "bias_v": 0.0,
                      "heater_drive": "bench voltage source, TCR solved",
                      "fsr_definition": "spacing of the cold order m and the next order red of it at the stage "
                                        "temperature (the spectrum repeats after this shift)"}
    pre = float(np.median([r_["preset_p_fsr_mw"] for r_ in rows]))
    where = ("ring.heater.p_fsr_ref_wavelength_nm" if "ring.heater.p_fsr_ref_wavelength_nm" in pp.values
             else "the ring's line")
    out.notes.append(f"ring.heater.p_fsr_mw ({pre:.4g} mW) is anchored by R2 with the FSR at {where} "
                     "(mrm.params.relations derived.heater.p_fsr_span_m); this protocol measures the FSR between the "
                     "cold order and the next order red of it, so the two differ by the lambda^2 scaling of the FSR "
                     f"({(float(agg(p_list)) * 1e3 / pre - 1) * 100:+.2f} % here)")
    return out


# CAL-5 (resonance shift against bias) - the DC resonance shift against reverse bias relative to 0 V, in pm.
# the shift is read from the through minimum of a laser sweep at each bias, heater 0 V, stage at the reference temperature.
# `p_in_dbm` lists the optical powers.
# at measurement power the shift includes the self-heating relief - the absorbed power changes with bias, so the ring temperature changes too.
# P_in -> 0 removes it.
# the primary prediction is at the measurement power (the first non-null entry, the G25 printed +4 dBm at the ring), because the protocol measured at power - P_in -> 0 is the variant without the relief.
# at power the minimum is read on a red (increasing wavelength) sweep.
def physics_resonance_shift_vs_bias(
    plant,
    target=None,
    *,
    ring: int = 0,
    **kw,
) -> ReplicaResult:
    a = _helper_replica_args(target, kw)
    cfg, pp = assembly_resolved_plant(plant)
    if target is not None and getattr(target, "kind", None) == "curve":
        xs, is_list = [float(x) for x in target.value["x"]], True
    else:
        bv = a.get("bias_v", 1.0)
        xs, is_list = ([float(x) for x in bv], True) if isinstance(bv, (list, tuple)) else ([float(bv)], False)
    pins = a.get("p_in_dbm", [None])
    pins = list(pins) if isinstance(pins, (list, tuple)) else [pins]
    primary = next((p for p in pins if p is not None), None)
    r = StaticRing(pp, n=ring, driver_law="bench_voltage")
    tb = _helper_t_base_k(a, r)
    direction = a.get("direction", "up")
    res, det = {}, {}
    for p_dbm in dict.fromkeys(pins):
        p_w = _physics_dbm_to_w(p_dbm)
        ref = _physics_resonance_position(r, u0=0.0, t_base=tb, v=0.0, p_in_w=p_w, direction=direction)["lam_min"]
        sh = []
        for v in xs:
            sh.append((_physics_resonance_position(r, u0=0.0, t_base=tb, v=v, p_in_w=p_w, direction=direction)["lam_min"]
                       - ref) * 1e12)
        res[p_dbm] = sh if is_list else sh[0]
        det[str(p_dbm)] = {"position_0v_nm": ref * 1e9, "shift_pm": sh}
    out = ReplicaResult("resonance_shift_vs_bias", res[primary], _helper_target_unit(target, "pm"),
                        target_id=getattr(target, "id", None),
                        variants={f"p_in_dbm={p}": res[p] for p in res if p != primary}, detail=det)
    out.conditions = {**_packing_plant_record(cfg, pp), "ring": ring, "bias_v": xs, "heater_v": 0.0, "t_base_c": tb - T0_K,
                      "p_in_dbm": primary, "sweep_direction": direction,
                      "self_heating_relief": "included (measurement power)" if primary is not None else "removed",
                      "junction_shift_only_pm": [float((r.physics_junction_shift_m(v)[0] - r.physics_junction_shift_m(0.0)[0])
                                                       * 1e12) for v in xs]}
    return out
