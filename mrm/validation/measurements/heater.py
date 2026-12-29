# Repeat wavelength and heater-power measurements with the published drive protocol.
from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any
import numpy as np
from scipy import optimize
from mrm.params.realization.properties import PlantParams
from mrm.units import T0_K
from mrm.validation.target_measurements.types import Target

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
    target: Target | None,  # target = measurement (target units) - target that may be a curve over heater_v, or None - type Target | None
    a: Mapping,  # a = args (protocol units) - merged replica arguments that may give heater_v - type Mapping
) -> tuple[
    list[float],  # return[0] = V_h (V) - bench heater voltages - type list[float]
    bool,  # return[1] = is_curve (1) - whether the prediction is a curve over the voltages - type bool scalar
]:
    # a curve target over heater_v supplies its x values.
    if target is not None and getattr(target, "kind", None) == "curve" and \
            getattr(target, "value", {}).get("x_name") == "heater_v":
        return (
            [float(x) for x in target.value["x"]],
            True,
        )
    v = a.get("heater_v")
    # a list of heater voltages is also a curve.
    if isinstance(v, (list, tuple)):
        return (
            [float(x) for x in v],
            True,
        )
    # one voltage, 0 V when absent, is a single point.
    return (
        [float(v if v is not None else 0.0)],
        False,
    )


# CAL-2, VAL-2a/b (notch depth against heater voltage) - a low-power laser sweep at each bench heater voltage.
# Notch depth = 10 log10(T_max / T_min) of the through port over one FSR around the shifted resonance (dB).
# the heater is a voltage source whose resistance follows its temperature (TCR, solved self-consistently).
# P_in -> 0 unless `p_in_dbm` is given (the LIGHTMATTER_2025 sweep power is not printed) - bias 0 V - stage at the reference temperature.
# Topologies - `add_drop` is the realized ring - `all_pass` removes the drop coupler (K^2_drop = 0) and keeps every other parameter.
# the LIGHTMATTER_2025 TX topology is ambiguous, so the targets list both topologies (`topology` in replica_args).
# the primary prediction uses the plant's own topology - the other listed ones are variants.
def physics_notch_er_vs_heater_v(
    plant: Any,  # plant = device (mixed units) - preset, Config or realized bank to measure - type Any
    target: Target | None = None,  # target = measurement (target units) - registered protocol, measurement conditions and published tolerance, or None - type Target | None
    *,
    ring: int = 0,  # ring = n (1) - index of the ring under test - type int scalar
    **kw: Any,  # kw = conditions (protocol units) - explicit conditions passed to the named measurement - type Any
) -> ReplicaResult:  # return = prediction (dB) - notch depth at each heater voltage on the plant's own topology, with topology variants - type ReplicaResult
    # a is the target's replica arguments merged with the caller's keywords.
    a = _helper_replica_args(target, kw)
    cfg, pp = assembly_resolved_plant(plant)
    own = _helper_plant_topology(pp, ring)
    # the plant's own topology first, then the listed ones, without repeats.
    topos = list(dict.fromkeys([own] + _helper_topologies(a, own)))
    vs, is_list = _helper_heater_v_list(target, a)
    bias = float(a.get("bias_v") or 0.0)
    p_in = _physics_dbm_to_w(a.get("p_in_dbm"))
    res, det = {}, {}
    # measure each topology with a bench voltage source on the heater.
    for tp in topos:
        # r is the ring on this topology.
        r = StaticRing(pp, n=ring, topology=tp, driver_law="bench_voltage")
        tb = _helper_t_base_k(a, r)
        ers, rows = [], []
        # a laser sweep at each bench heater voltage.
        for v in vs:
            t_r, t_h, p_h = _physics_ring_temps_from_drive(r, v, tb)
            # guess the notch at the cold resonance plus its thermal and junction shifts.
            guess = r.lam_res + float(r.physics_thermal_shift_m(t_r)) + float(r.physics_junction_shift_m(bias)[0])
            # P_in -> 0 reads the depth of the cold notch.
            if p_in <= 0:
                nt = _physics_notch(r, t_ring=t_r, t_heater=t_h, v=bias, lam_guess=guess)
                er = nt["er_db"]
            else:
                # at power the depth is read on the swept thermal triangle.
                # d is the swept dip at that power.
                d = _physics_dip_at_power(r, u0=v, t_base=tb, p_in_w=p_in, v=bias)
                # notch depth 10 log10(T_max / T_min) with T_max from the coarse sweep.
                er = 10.0 * math.log10(float(np.max(d["coarse"]["thru"])) / d["t_min"])
                nt = {"lam_min": d["lam_min"]}
            ers.append(float(er))
            # detail in mW, degC, dB and nm.
            rows.append({"heater_v": v, "p_heater_mw": p_h * 1e3, "t_ring_c": t_r - T0_K, "er_db": er,
                         "lam_min_nm": nt["lam_min"] * 1e9})
        # a curve reports the list and a single voltage its value.
        res[tp] = ers if is_list else ers[0]
        det[tp] = rows
    out = ReplicaResult("notch_er_vs_heater_v", res[own], _helper_target_unit(target, "db"),
                        target_id=getattr(target, "id", None),
                        variants={f"topology={tp}": res[tp] for tp in topos if tp != own}, detail=det)
    # record the conditions with the base temperature in degC and the power assumption.
    out.conditions = {**_packing_plant_record(cfg, pp), "ring": ring, "topology": own, "heater_v": vs, "bias_v": bias,
                      "p_in_w": p_in, "port": "through", "heater_drive": "bench voltage source, TCR solved",
                      "t_base_c": _helper_t_base_k(a, StaticRing(pp, n=ring)) - T0_K,
                      "assumption": "P_in -> 0 (sweep power not printed)" if p_in <= 0 else "swept at power"}
    return out


# resonance positions at the heater voltages `vs` (V) relative to the position at `rel_v` (V).
# returns (shifts (m), detail rows, reference position (m), base temperature (K)).
# axes - V = heater voltages.
def _physics_resonance_shift_curve(
    pp: PlantParams,  # pp = bank (mixed units) - realized device containing the ring under test - type PlantParams
    a: Mapping,  # a = args (protocol units) - merged replica arguments that may give t_c in degC - type Mapping
    vs: list[float],  # vs = V_h (V) - bench heater voltages - type list[float]
    *,
    ring: int,  # ring = n (1) - index of the ring under test - type int scalar
    p_in: float,  # p_in = P_in (W) - probe-line power at the ring - type float scalar
    bias: float,  # bias = bias (V) - reverse bias - type float scalar
    rel_v: float,  # rel_v = V_ref (V) - heater voltage of the reference position - type float scalar
) -> tuple[
    np.ndarray,  # return[0] = shift (m) - resonance position at each voltage minus the reference position - type float64 ndarray, shape (V,)
    list[dict],  # return[1] = rows (mixed units) - heater voltage, position and shift in nm at each voltage - type list[dict]
    float,  # return[2] = lambda_ref (m) - resonance position at rel_v - type float scalar
    float,  # return[3] = T_base (K) - stage temperature - type float scalar
]:
    # r is the ring under a bench voltage source.
    r = StaticRing(pp, n=ring, driver_law="bench_voltage")
    tb = _helper_t_base_k(a, r)
    # the position at rel_v is the reference.
    ref = _physics_resonance_position(r, u0=rel_v, t_base=tb, v=bias, p_in_w=p_in)["lam_min"]
    rows, shifts = [], []
    # each heater voltage gives a position relative to the reference.
    for v in vs:
        pos = _physics_resonance_position(r, u0=v, t_base=tb, v=bias, p_in_w=p_in)
        # the shift is the position minus the reference position.
        shifts.append(pos["lam_min"] - ref)
        # detail in nm.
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
    plant: Any,  # plant = device (mixed units) - preset, Config or realized bank to measure - type Any
    target: Target | None = None,  # target = measurement (target units) - registered protocol, measurement conditions and published tolerance, or None - type Target | None
    *,
    ring: int = 0,  # ring = n (1) - index of the ring under test - type int scalar
    **kw: Any,  # kw = conditions (protocol units) - explicit conditions passed to the named measurement - type Any
) -> ReplicaResult:  # return = prediction (nm) - resonance shift at each heater voltage relative to relative_to_v - type ReplicaResult
    # a is the target's replica arguments merged with the caller's keywords.
    a = _helper_replica_args(target, kw)
    cfg, pp = assembly_resolved_plant(plant)
    vs, is_list = _helper_heater_v_list(target, a)
    rel = float(a.get("relative_to_v") or 0.0)
    p_in = _physics_dbm_to_w(a.get("p_in_dbm"))
    bias = float(a.get("bias_v") or 0.0)
    # positions at every heater voltage relative to the one at relative_to_v.
    sh, rows, ref, tb = _physics_resonance_shift_curve(pp, a, vs, ring=ring, p_in=p_in, bias=bias, rel_v=rel)
    # report the shifts in nm - a list for a curve.
    val = (sh * 1e9).tolist() if is_list else float(sh[0] * 1e9)
    # the reference position is recorded in nm.
    out = ReplicaResult("resonance_vs_heater_v", val, _helper_target_unit(target, "nm"), target_id=getattr(target, "id", None),
                        detail={"rows": rows, "position_at_ref_v_nm": ref * 1e9})
    # record the conditions with the base temperature in degC.
    out.conditions = {**_packing_plant_record(cfg, pp), "ring": ring, "heater_v": vs, "relative_to_v": rel, "bias_v": bias,
                      "p_in_w": p_in, "t_base_c": tb - T0_K, "heater_drive": "bench voltage source, TCR solved",
                      "readout": "through minimum of the swept spectrum"}
    return out


# VAL-1 (tuning range) - the resonance shift at `heater_v` (1.5 V) relative to `relative_to_v` (0 V), in nm.
# same protocol as physics_resonance_vs_heater_v - low-power sweep, bench voltage source with the TCR, bias 0 V.
def physics_tuning_range_at_v(
    plant: Any,  # plant = device (mixed units) - preset, Config or realized bank to measure - type Any
    target: Target | None = None,  # target = measurement (target units) - registered protocol, measurement conditions and published tolerance, or None - type Target | None
    *,
    ring: int = 0,  # ring = n (1) - index of the ring under test - type int scalar
    **kw: Any,  # kw = conditions (protocol units) - explicit conditions passed to the named measurement - type Any
) -> ReplicaResult:  # return = prediction (nm) - resonance shift at heater_v relative to relative_to_v - type ReplicaResult
    # a is the target's replica arguments merged with the caller's keywords.
    a = _helper_replica_args(target, kw)
    cfg, pp = assembly_resolved_plant(plant)
    # v is the heater voltage in V, default 1.5 V.
    v = float(a.get("heater_v", 1.5))
    rel = float(a.get("relative_to_v") or 0.0)
    p_in = _physics_dbm_to_w(a.get("p_in_dbm"))
    bias = float(a.get("bias_v") or 0.0)
    sh, rows, ref, tb = _physics_resonance_shift_curve(pp, a, [v], ring=ring, p_in=p_in, bias=bias, rel_v=rel)
    # r is the ring under a bench voltage source.
    r = StaticRing(pp, n=ring, driver_law="bench_voltage")
    p_h = float(r.physics_power_from_u([v], tb)[0])
    # report the shift in nm, with the heater power in mW and the FSR in nm.
    out = ReplicaResult("tuning_range_at_v", float(sh[0] * 1e9), _helper_target_unit(target, "nm"),
                        target_id=getattr(target, "id", None),
                        detail={"rows": rows, "p_heater_mw": p_h * 1e3, "fsr_nm": _physics_fsr_m(r) * 1e9})
    # record the conditions with the base temperature in degC.
    out.conditions = {**_packing_plant_record(cfg, pp), "ring": ring, "heater_v": v, "relative_to_v": rel, "bias_v": bias,
                      "p_in_w": p_in, "t_base_c": tb - T0_K, "heater_drive": "bench voltage source, TCR solved"}
    return out


# CAL-7 (cold resonance offset) - the operating line minus the measured resonance at `heater_v` (0 V), in nm.
# positive means the resonance is blue of the line.
# Low-power sweep (cold cavity) unless `p_in_dbm` - bias `bias_v` (default 0 V) - stage at the reference temperature, because the temperature of the 0 V spectrum is unknown.
# Variant (at P_in -> 0 only) - the same read-out (same heater and bias) on a red sweep at the preset's line power.
def physics_cold_resonance_offset(
    plant: Any,  # plant = device (mixed units) - preset, Config or realized bank to measure - type Any
    target: Target | None = None,  # target = measurement (target units) - registered protocol, measurement conditions and published tolerance, or None - type Target | None
    *,
    ring: int = 0,  # ring = n (1) - index of the ring under test - type int scalar
    **kw: Any,  # kw = conditions (protocol units) - explicit conditions passed to the named measurement - type Any
) -> ReplicaResult:  # return = prediction (nm) - operating line minus the measured resonance, positive when the resonance is blue of the line - type ReplicaResult
    # a is the target's replica arguments merged with the caller's keywords.
    a = _helper_replica_args(target, kw)
    cfg, pp = assembly_resolved_plant(plant)
    # r is the ring under a bench voltage source.
    r = StaticRing(pp, n=ring, driver_law="bench_voltage")
    tb = _helper_t_base_k(a, r)
    p_in = _physics_dbm_to_w(a.get("p_in_dbm"))
    v_h = float(a.get("heater_v") or 0.0)
    bias = float(a.get("bias_v") or 0.0)
    pos = _physics_resonance_position(r, u0=v_h, t_base=tb, v=bias, p_in_w=p_in)
    # the operating line minus the measured resonance in nm - positive means the resonance is blue of the line.
    off = (r.lam_line - pos["lam_min"]) * 1e9
    # detail in nm.
    out = ReplicaResult("cold_resonance_offset", float(off), _helper_target_unit(target, "nm"),
                        target_id=getattr(target, "id", None),
                        detail={"line_nm": r.lam_line * 1e9, "resonance_nm": pos["lam_min"] * 1e9})
    # at P_in -> 0 the variant reads the same position on a red sweep at the preset's line power.
    if p_in <= 0:
        # d is the swept dip at the preset's line power.
        d = _physics_dip_at_power(r, u0=v_h, t_base=tb, p_in_w=r.p_line_w, v=bias)
        # the variant offset in nm.
        out.variants["at_preset_power_red_sweep"] = float((r.lam_line - d["lam_min"]) * 1e9)
    # record the conditions with the base temperature in degC.
    out.conditions = {**_packing_plant_record(cfg, pp), "ring": ring, "heater_v": v_h, "p_in_w": p_in, "t_base_c": tb - T0_K,
                      "line": r.line, "readout": "line minus through minimum"}
    return out


# Wavelength (m) of the order-m through minimum at bench heater voltage v (V), at low power.
def _physics_notch_position(
    v: float,  # v = V_h (V) - bench heater voltage - type float scalar
    r: StaticRing,  # r = ring (mixed units) - ring under a bench voltage source - type StaticRing
    tb: float,  # tb = T_base (K) - stage temperature at which the sweep starts - type float scalar
    fsr: float,  # fsr = FSR (m) - free spectral range in wavelength at the cold resonance - type float scalar
) -> float:  # return = lambda_min (m) - order-m through minimum - type float scalar
    t_r, t_h, _ = _physics_ring_temps_from_drive(r, v, tb)
    # g is the guess - the cold resonance plus its thermal shift.
    g = r.lam_res + float(r.physics_thermal_shift_m(t_r))
    # the order-m minimum within 0.3 FSR of the guess.
    return _physics_notch(r, t_ring=t_r, t_heater=t_h, v=0.0, lam_guess=g, half_window=0.3 * fsr)["lam_min"]


# order-m through minimum (m) at bench heater voltage v (V) minus the next order's cold position target_lam (m).
# its root is the voltage that moves the resonance by one FSR in physics_heater_power_per_fsr.
def _physics_notch_position_minus_target(
    v: float,  # v = V_h (V) - bench heater voltage - type float scalar
    r: StaticRing,  # r = ring (mixed units) - ring under a bench voltage source - type StaticRing
    tb: float,  # tb = T_base (K) - stage temperature at which the sweep starts - type float scalar
    fsr: float,  # fsr = FSR (m) - free spectral range in wavelength at the cold resonance - type float scalar
    target_lam: float,  # target_lam = lambda_{m-1} (m) - cold position of the next order red of the resonance - type float scalar
) -> float:  # return = error (m) - order-m minimum minus lambda_{m-1} - type float scalar
    # the error vanishes when the order-m minimum reaches lambda_{m-1}.
    return _physics_notch_position(v, r, tb, fsr) - target_lam


# CAL-3a/b (heater power per FSR) - the heater power (mW) that moves the resonance by one FSR, or with `output: voltage` the voltage (V).
# the sweep starts at the stage temperature (target t_c, 25 degC).
# Protocol - the low-power spectrum gives the cold resonance lambda_m and the next order red of it, lambda_{m-1}.
# a bench voltage sweep (TCR solved) finds the voltage at which the order-m minimum reaches lambda_{m-1}.
# `statistic` (default median) is taken over the realized worlds and rings - with the default single nominal world it is that device.
def physics_heater_power_per_fsr(
    plant: Any,  # plant = device (mixed units) - preset, Config or realized bank to measure - type Any
    target: Target | None = None,  # target = measurement (target units) - registered protocol, measurement conditions and published tolerance, or None - type Target | None
    *,
    ring: int | None = None,  # ring = n (1) - index of the ring under test, or None for every ring - type int | None
    **kw: Any,  # kw = conditions (protocol units) - explicit conditions passed to the named measurement - type Any
) -> ReplicaResult:  # return = prediction (mW or V) - statistic of the heater power or voltage per FSR over worlds and rings - type ReplicaResult
    # a is the target's replica arguments merged with the caller's keywords.
    a = _helper_replica_args(target, kw)
    batch = int(a.get("batch", 1))
    unc = a.get("uncertainty", "nominal")
    var = a.get("variation", "off")
    cfg, pp = assembly_resolved_plant(plant, batch=batch, uncertainty=unc, variation=var)
    # the sweep starts at the target's stage temperature t_c.
    if target is not None and isinstance(getattr(target, "conditions", {}).get("t_c"), (int, float)):
        a.setdefault("t_c", target.conditions["t_c"])
    # without a ring every ring is measured.
    rings = range(pp.n_rings) if ring is None else [int(ring)]
    p_list, v_list, rows = [], [], []
    # measure the selected rings of every realized world.
    for b in range(pp.batch):
        # each ring is driven by a bench voltage source with the TCR solved.
        for n in rings:
            # r is the ring under a bench voltage source.
            r = StaticRing(pp, b=b, n=n, driver_law="bench_voltage")
            tb = _helper_t_base_k(a, r)
            # the low-power spectrum gives the cold order-m resonance lambda_m.
            n0 = _physics_notch(r, t_ring=tb, t_heater=tb, v=0.0, lam_guess=r.lam_res + float(r.physics_thermal_shift_m(tb)))
            fsr = _physics_fsr_m(r)
            # and the next order red of it, lambda_{m-1}, about one FSR away within 0.3 FSR.
            n1 = _physics_notch(r, t_ring=tb, t_heater=tb, v=0.0, lam_guess=n0["lam_min"] + fsr, half_window=0.3 * fsr)
            target_lam = n1["lam_min"]
            # a bench voltage sweep between 0 and 5 V finds the voltage at which the order-m minimum reaches lambda_{m-1}.
            v_fsr = optimize.brentq(_physics_notch_position_minus_target, 0.0, 5.0, args=(r, tb, fsr, target_lam),
                                    xtol=1e-7)
            # heater power at that voltage with the TCR solved.
            p_fsr = float(r.physics_power_from_u([v_fsr], tb)[0])
            p_list.append(p_fsr)
            v_list.append(v_fsr)
            # detail in mW and nm, with the preset's p_fsr for comparison.
            rows.append({"b": b, "n": n, "p_fsr_mw": p_fsr * 1e3, "v_fsr_v": v_fsr, "fsr_nm": (target_lam -
                         n0["lam_min"]) * 1e9, "preset_p_fsr_mw": float(np.asarray(pp.heater.p_fsr_w)[b, n]) * 1e3})
    stat = a.get("statistic", "median")
    # statistic is the median or the mean, with the median as default.
    agg = {"median": np.median, "mean": np.mean}.get(stat, np.median)
    want_v = a.get("output") == "voltage"
    # output voltage reports V, otherwise the power in mW.
    val = float(agg(v_list)) if want_v else float(agg(p_list) * 1e3)
    # the default unit follows the output.
    out = ReplicaResult("heater_power_per_fsr", val, _helper_target_unit(target, "v" if want_v else "mw"),
                        target_id=getattr(target, "id", None), detail={"rows": rows})
    # the other quantity is the variant.
    out.variants = {"voltage_v" if not want_v else "power_mw": float(agg(p_list) * 1e3) if want_v
                    else float(agg(v_list))}
    # record the conditions with the base temperature in degC.
    out.conditions = {**_packing_plant_record(cfg, pp), "statistic": stat, "rings": list(rings),
                      "t_base_c": _helper_t_base_k(a, StaticRing(pp)) - T0_K, "p_in_w": 0.0, "bias_v": 0.0,
                      "heater_drive": "bench voltage source, TCR solved",
                      "fsr_definition": "spacing of the cold order m and the next order red of it at the stage "
                                        "temperature (the spectrum repeats after this shift)"}
    pre = float(np.median([r_["preset_p_fsr_mw"] for r_ in rows]))
    # the preset anchors p_fsr at its stated reference wavelength, else at the ring's line.
    where = ("ring.heater.p_fsr_ref_wavelength_nm" if "ring.heater.p_fsr_ref_wavelength_nm" in pp.values
             else "the ring's line")
    # the note gives the relative difference from the preset's p_fsr in percent.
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
# the primary prediction is at the measurement power (the first non-null entry, the LIGHTMATTER_2025 printed +4 dBm at the ring), because the protocol measured at power - P_in -> 0 is the variant without the relief.
# at power the minimum is read on a red (increasing wavelength) sweep.
def physics_resonance_shift_vs_bias(
    plant: Any,  # plant = device (mixed units) - preset, Config or realized bank to measure - type Any
    target: Target | None = None,  # target = measurement (target units) - registered protocol, measurement conditions and published tolerance, or None - type Target | None
    *,
    ring: int = 0,  # ring = n (1) - index of the ring under test - type int scalar
    **kw: Any,  # kw = conditions (protocol units) - explicit conditions passed to the named measurement - type Any
) -> ReplicaResult:  # return = prediction (pm) - resonance shift at each bias relative to 0 V at the primary power, with power variants - type ReplicaResult
    # a is the target's replica arguments merged with the caller's keywords.
    a = _helper_replica_args(target, kw)
    cfg, pp = assembly_resolved_plant(plant)
    # a curve target supplies its bias values.
    if target is not None and getattr(target, "kind", None) == "curve":
        xs, is_list = [float(x) for x in target.value["x"]], True
    else:
        # otherwise bias_v gives one bias or a list, default 1 V.
        bv = a.get("bias_v", 1.0)
        # a list of biases is a curve.
        xs, is_list = ([float(x) for x in bv], True) if isinstance(bv, (list, tuple)) else ([float(bv)], False)
    pins = a.get("p_in_dbm", [None])
    # the argument holds one power or a list of powers.
    pins = list(pins) if isinstance(pins, (list, tuple)) else [pins]
    # the primary prediction is at the first non-null measurement power.
    primary = next((p for p in pins if p is not None), None)
    # r is the ring under a bench voltage source.
    r = StaticRing(pp, n=ring, driver_law="bench_voltage")
    tb = _helper_t_base_k(a, r)
    direction = a.get("direction", "up")
    res, det = {}, {}
    # read the shift at each optical power - at power it includes the self-heating relief.
    for p_dbm in dict.fromkeys(pins):
        p_w = _physics_dbm_to_w(p_dbm)
        # the position at 0 V, heater 0 V, is the reference.
        ref = _physics_resonance_position(r, u0=0.0, t_base=tb, v=0.0, p_in_w=p_w, direction=direction)["lam_min"]
        sh = []
        # read the through minimum at each bias with the heater at 0 V.
        for v in xs:
            # shift relative to 0 V in pm.
            sh.append((_physics_resonance_position(r, u0=0.0, t_base=tb, v=v, p_in_w=p_w, direction=direction)["lam_min"]
                       - ref) * 1e12)
        # a curve reports the list and a single bias its value.
        res[p_dbm] = sh if is_list else sh[0]
        # detail in nm and pm.
        det[str(p_dbm)] = {"position_0v_nm": ref * 1e9, "shift_pm": sh}
    out = ReplicaResult("resonance_shift_vs_bias", res[primary], _helper_target_unit(target, "pm"),
                        target_id=getattr(target, "id", None),
                        variants={f"p_in_dbm={p}": res[p] for p in res if p != primary}, detail=det)
    # record the conditions - the relief is included at measurement power and removed at P_in -> 0 - and the junction-only shift in pm.
    out.conditions = {**_packing_plant_record(cfg, pp), "ring": ring, "bias_v": xs, "heater_v": 0.0, "t_base_c": tb - T0_K,
                      "p_in_dbm": primary, "sweep_direction": direction,
                      "self_heating_relief": "included (measurement power)" if primary is not None else "removed",
                      "junction_shift_only_pm": [float((r.physics_junction_shift_m(v)[0] - r.physics_junction_shift_m(0.0)[0])
                                                       * 1e12) for v in xs]}
    return out
