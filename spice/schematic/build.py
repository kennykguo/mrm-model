# draw the microring model as LTspice schematics made of ordinary circuit parts.
# run `.venv/bin/python spice/schematic/build.py` from the repository root.
# one_ring.asc     one ring as a closed loop - heater, heat ladder, resonance, monitor.
# ring_tank.asc    the resonance alone as a tuned RLC circuit, for an AC sweep.
# bank.asc         all eight rings - eight `ring` blocks joined by eight `crosstalk` blocks.
# ring.asc and crosstalk.asc are the sheets behind those blocks.
# every value comes from the same realized bank as the netlists in spice/.
# spice/schematic/check.py simulates the schematics and compares them with that reference.

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import asc  # noqa: E402
import generate  # noqa: E402

STEP_S = generate.HEATER_STEP_TICK * 1e-6     # time of the heater step in the transient runs (s)
STEP_CODES = generate.HEATER_STEP_CODES       # size of the heater step (codes)
STEP_RING = generate.HEATER_STEP_RING         # ring that steps in the eight-ring sheet
MONITOR_LOAD_OHM = 25e3                       # monitor load - 40 uA full scale reads 1 V
MONITOR_WINDOW_S = 2e-6                       # averaging time of the monitor load (s)
TANK_F0_HZ = 1e6                              # centre frequency of the scaled resonance sheet (Hz)
TANK_L_H = 1e-3                               # inductor of the scaled resonance sheet (H)


# format a number with an SI suffix that LTspice reads, to six significant digits.
def eng(value: float) -> str:
    if value == 0:
        return "0"
    if 0.01 <= abs(value) < 1e4:
        return f"{value:.6g}"
    for scale, suffix in ((1e6, "Meg"), (1e3, "k"), (1.0, ""), (1e-3, "m"), (1e-6, "u"), (1e-9, "n"), (1e-12, "p"),
                          (1e-15, "f")):
        if abs(value) >= scale:
            return f"{value / scale:.6g}{suffix}"
    return f"{value:.6g}"


# exact through, drop and heat fractions of ring n for laser wavelength lam_m (m) at ring temperature t_k (K)
# and junction voltage v (V). these are the equations of the mrm_ring cell in spice/mrm_cells.lib.
def ring_fractions(bank: generate.Bank, n: int, t_k: float, v: float, lam_m: float) -> tuple[float, float, float]:
    r = {name: values[n] for name, values in bank.ring.items()}
    depletion = math.sqrt(v + r["vbi"]) ** (2 * r["mj"]) - r["vbi"] ** r["mj"] - r["depref"]
    rise_k = t_k - r["tref"]
    shift_m = r["s0"] * (rise_k + 0.5 * r["beta"] * ((t_k - r["t0"]) ** 2 - (r["tref"] - r["t0"]) ** 2)) + r["kj"] * depletion
    loss_per_m = r["alpha"] - r["ka"] * depletion
    amplitude = math.exp(-0.5 * loss_per_m * r["len"])
    x = lam_m - shift_m
    d = x - r["lamres"]
    index = r["neff"] + (r["neff"] - r["ng"]) * d / r["lamres"] - 0.5 * r["dng"] * d * d / r["lamres"]
    cos_phase = math.cos(2 * math.pi * index * r["len"] / x)
    k_thru = r["k2t"] * math.exp(r["dk2t"] * (lam_m - r["lamres"]))
    k_drop = r["k2d"] * math.exp(r["dk2d"] * (lam_m - r["lamres"]))
    rho = math.sqrt((1 - k_thru) * (1 - k_drop)) * amplitude
    denominator = 1 - 2 * rho * cos_phase + rho * rho
    through = ((1 - k_thru) - 2 * rho * cos_phase + (1 - k_drop) * amplitude ** 2) / denominator
    drop = k_thru * k_drop * amplitude / denominator
    return through, drop, (1 - r["anh"] / loss_per_m) * (1 - through - drop)


# the resonance of ring n on its own line as a Lorentzian, for junction voltage v (V).
# near resonance every fraction is peak/(1 + (detuning/hw)^2).
# returns hw (pm), the peak drop, heat and dip fractions, the heat share of the lost light, and the junction shift (pm).
def lorentzian(bank: generate.Bank, n: int, v: float) -> dict[str, float]:
    r = {name: values[n] for name, values in bank.ring.items()}
    lam_m = bank.line_wavelength_m[bank.ring_to_line[n]]
    depletion = (v + r["vbi"]) ** r["mj"] - r["vbi"] ** r["mj"] - r["depref"]
    loss_per_m = r["alpha"] - r["ka"] * depletion
    amplitude = math.exp(-0.5 * loss_per_m * r["len"])
    k_thru = r["k2t"] * math.exp(r["dk2t"] * (lam_m - r["lamres"]))
    k_drop = r["k2d"] * math.exp(r["dk2d"] * (lam_m - r["lamres"]))
    rho = math.sqrt((1 - k_thru) * (1 - k_drop)) * amplitude
    # phase per metre of resonance shift, 2*pi*n_g*L/lambda^2, turns the half width in phase into a wavelength.
    phase_per_m = 2 * math.pi * r["ng"] * r["len"] / r["lamres"] ** 2
    drop = k_thru * k_drop * amplitude / (1 - rho) ** 2
    dip = k_thru * (1 - (1 - k_drop) * amplitude ** 2) / (1 - rho) ** 2
    heat_share = 1 - r["anh"] / loss_per_m
    return {"hw": (1 - rho) / math.sqrt(rho) / phase_per_m * 1e12, "drop": drop, "dip": dip,
            "heat": heat_share * (dip - drop), "heat_share": heat_share, "jct": r["kj"] * depletion * 1e12}


# true when two lists of heat-path cells hold the same (gain, time constant) pairs, to rounding.
def _same_cells(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> bool:
    return len(a) == len(b) and bool(np.allclose(sorted(a), sorted(b), rtol=1e-9))


# true when a list of heat-path cells holds one with this gain and time constant, to rounding.
def _has_cell(cells: list[tuple[float, float]], cell: tuple[float, float]) -> bool:
    return any(np.allclose(cell, other, rtol=1e-9) for other in cells)


# every value of the schematics, from the bank record.
# returns (shared, rings) - values common to all rings, and one dict per ring.
def schematic_values(bank: generate.Bank) -> tuple[dict, list[dict]]:
    n_rings = bank.n_rings
    v_lo = [bank.bias_v[n] - (1 - 0.5 * bank.driver["centered"][n]) * bank.swing_v for n in range(n_rings)]
    v_hi = [bank.bias_v[n] + 0.5 * bank.driver["centered"][n] * bank.swing_v for n in range(n_rings)]
    junction_heat_w = [bank.driver["kq"][n] * ((1 + v_hi[n] / bank.driver["vbi"][n]) ** bank.driver["mq"][n]
                                               - (1 + v_lo[n] / bank.driver["vbi"][n]) ** bank.driver["mq"][n])
                       * (v_hi[n] - v_lo[n]) for n in range(n_rings)]

    # heat paths, keyed by (source node, observer node) - a list of (gain K/W, time constant s)
    paths: dict[tuple[str, str], list[tuple[float, float]]] = {}
    for source, observer, gain, tau in zip(bank.lag_source_node, bank.lag_observer_node, bank.lag_gain_k_per_w,
                                           bank.lag_tau_s):
        paths.setdefault((source, observer), []).append((float(gain), float(tau)))

    # the ladder of one ring - three cells shared by every heat source of the ring, one more toward each readout
    heater_to_ring = paths[("p_heater0", "t_ring0")]
    light_to_ring = paths[("p_abs0", "t_ring0")]
    heater_to_heater = paths[("p_heater0", "t_heater0")]
    shared_cells = sorted(heater_to_ring, key=lambda cell: -cell[1])
    ring_cell = [cell for cell in light_to_ring if not _has_cell(heater_to_ring, cell)]
    heater_cell = [cell for cell in heater_to_heater if not _has_cell(heater_to_ring, cell)]
    driver_cell = paths[("p_driver0", "t_ring0")]
    if not (len(shared_cells) == 3 and len(ring_cell) == len(heater_cell) == len(driver_cell) == 1):
        raise NotImplementedError("the heat paths of a ring no longer form the ladder that the schematic draws")
    for n in range(n_rings):
        same = (_same_cells(paths[(f"p_heater{n}", f"t_ring{n}")], heater_to_ring)
                and _same_cells(paths[(f"p_abs{n}", f"t_ring{n}")], light_to_ring)
                and _same_cells(paths[(f"p_junction{n}", f"t_ring{n}")], light_to_ring)
                and _same_cells(paths[(f"p_heater{n}", f"t_heater{n}")], heater_to_heater)
                and _same_cells(paths[(f"p_abs{n}", f"t_heater{n}")], heater_to_ring)
                and _same_cells(paths[(f"p_driver{n}", f"t_ring{n}")], driver_cell)
                and _same_cells(paths[(f"p_driver{n}", f"t_heater{n}")], driver_cell))
        if not same:
            raise NotImplementedError(f"ring {n} does not share the heat ladder of ring 0")

    # walk the bus at the lock point to find the light of every line at every ring
    line_power_w = np.array(bank.line_power_w, float)
    rings: list[dict] = [{} for _ in range(n_rings)]
    for n in bank.bus_order:
        own = bank.ring_to_line[n]
        t_k = bank.lock["t_ring_k"][n]
        line_power_w = line_power_w * bank.ring["tin"][n]
        other_drop_w = other_heat_w = 0.0
        passed = np.zeros(bank.n_lines)
        for l in range(bank.n_lines):
            lo = ring_fractions(bank, n, t_k, v_lo[n], bank.line_wavelength_m[l])
            hi = ring_fractions(bank, n, t_k, v_hi[n], bank.line_wavelength_m[l])
            mean = [(1 - bank.ones_density) * a + bank.ones_density * b for a, b in zip(lo, hi)]
            passed[l] = mean[0]
            if l != own:
                other_drop_w += line_power_w[l] * mean[1]
                other_heat_w += line_power_w[l] * mean[2]
        level0, level1 = lorentzian(bank, n, v_lo[n]), lorentzian(bank, n, v_hi[n])
        gap_pm = (bank.line_wavelength_m[own] - bank.ring["lamres"][n]) * 1e12
        dark_a = bank.monitor["idark"][n] * math.exp(-bank.monitor["eak"][n] * (
            1 / bank.lock["t_pd_k"][n] - 1 / bank.monitor["tdark"][n]))

        # heat from the other rings - their drivers run at constant power, so that part is a fixed rise
        cross = []
        other_driver_k = 0.0
        for j in range(n_rings):
            if j == n:
                continue
            (gain, tau), = paths[(f"p_heater{j}", f"t_ring{n}")]
            if not all(_same_cells(paths[key], [(gain, tau)]) for key in (
                    (f"p_abs{j}", f"t_ring{n}"), (f"p_junction{j}", f"t_ring{n}"), (f"p_heater{j}", f"t_heater{n}"))):
                raise NotImplementedError(f"heat from ring {j} reaches ring {n} by more than one kind of path")
            cross.append({"from": j, "r": gain, "tau": tau})
            other_driver_k += sum(g for g, _ in paths[(f"p_driver{j}", f"t_ring{n}")]) * bank.driver["pdrv"][j]
        ring_heat_w = [bank.lock["p_heater_w"][j] + bank.lock["p_abs_w"][j] + junction_heat_w[j] for j in range(n_rings)]
        rings[n] = {
            "code": bank.heater_codes[n], "pin": line_power_w[own], "gap": gap_pm,
            "jct0": level0["jct"], "jct1": level1["jct"], "hw0": level0["hw"], "hw1": level1["hw"],
            "drop0": level0["drop"], "drop1": level1["drop"], "heat0": level0["heat"], "heat1": level1["heat"],
            "dip0": level0["dip"], "dip1": level1["dip"], "drop_other": other_drop_w, "heat_other": other_heat_w,
            "p_jct": junction_heat_w[n], "idark": dark_a, "resp": bank.monitor["resp"][n],
            "cross": cross, "other_driver_k": other_driver_k,
            "neighbours_k": other_driver_k + sum(c["r"] * ring_heat_w[c["from"]] for c in cross),
            "tank": lorentzian(bank, n, bank.bias_v[n]),
        }
        line_power_w = line_power_w * passed

    shared = {
        "tamb": bank.base_temperature_k, "tref": bank.ring["tref"][0], "r0": bank.heater["r0"][0],
        "tcr": bank.heater["tcr"][0], "vfs": bank.heater["vfs"][0], "full": bank.heater["full"][0],
        "s0": bank.ring["s0"][0] * 1e12, "beta": bank.ring["beta"][0], "rho": bank.ones_density,
        "p_drv": bank.driver["pdrv"][0], "shared_cells": shared_cells, "ring_cell": ring_cell[0],
        "heater_cell": heater_cell[0], "driver_cell": driver_cell[0],
        "lambda_m": bank.line_wavelength_m[0],
    }
    for name in ("tref", "r0", "tcr", "vfs", "full", "s0", "beta"):
        source = bank.heater if name in ("r0", "tcr", "vfs", "full") else bank.ring
        if name != "tref" and np.ptp(source[name]) != 0:
            raise NotImplementedError(f"{name} differs between rings - the ring block assumes one value")
    if bank.heater["tref"][0] != bank.ring["tref"][0] or np.ptp(bank.ring["t0"]) != 0 or bank.ring["t0"][0] != bank.ring["tref"][0]:
        raise NotImplementedError("heater and tuning reference temperatures differ - the ring block uses one")
    return shared, rings


# draw one RC cell between an upper and a lower rail - a resistor at x and a capacitor at x + 112.
def rc_cell(sheet: asc.Sheet, x: int, y_top: int, tag: str, gain: str, capacitance: str) -> None:
    top, bottom = sheet.symbol("res", x - 16, y_top, f"R{tag}", gain)
    sheet.wire((x, y_top), top)
    sheet.wire(bottom, (x, y_top + 112))
    top, bottom = sheet.symbol("cap", x + 96, y_top + 24, f"C{tag}", capacitance)
    sheet.wire((x + 112, y_top), top)
    sheet.wire(bottom, (x + 112, y_top + 112))


# draw a horizontal rail through the given x positions, one wire between each neighbouring pair.
def rail(sheet: asc.Sheet, y: int, *xs: int) -> None:
    ordered = sorted(xs)
    sheet.wire(*[(x, y) for x in ordered])


# draw a source from a named net into a rail - the arrow points down into the rail at (x, y_rail).
def heat_source(sheet: asc.Sheet, kind: str, x: int, y_rail: int, name: str, value: str, returns_to: str) -> None:
    top, bottom = sheet.symbol(kind, x, y_rail - 96, name, value)
    sheet.label(top, returns_to)
    sheet.wire(bottom, (x, y_rail))


# draw a behavioral voltage source that computes one signal, with its output labelled.
def signal_source(sheet: asc.Sheet, x: int, y: int, name: str, net: str, value: str, kind: str = "bv") -> None:
    plus, minus = sheet.symbol(kind, x, y, name, value)
    sheet.wire(plus, (x - 64, plus[1]))
    sheet.label((x - 64, plus[1]), net)
    sheet.ground(minus)


# draw one ring.
# standalone - a complete sheet with its own heater DAC, laser, ambient and a fixed rise for the other seven rings.
# otherwise - the sheet behind the `ring` block. heat, pin and tbase come in through ports and the
# per-ring values come in as block parameters.
def draw_ring(shared: dict, ring: dict, standalone: bool) -> asc.Sheet:
    sheet = asc.Sheet()
    cell_value = lambda cell: (eng(cell[0]), eng(cell[1] / cell[0]))  # noqa: E731

    sheet.comment(48, 32, "One microring as a circuit" if standalone else "Sheet behind the ring block", 4)
    sheet.comment(48, 80, "Node voltages in the heat section are temperatures in kelvin. Currents there are heat in watts.\n"
                          "Signal nodes x0, x1, p_drop, p_abs, p_thru carry one number as a voltage.")

    # heater - a voltage across a resistor that rises with its own temperature
    sheet.comment(48, 432, "HEATER  real volts and amps", 3)
    sheet.comment(48, 464, "The DAC sets a voltage. The resistor rises 0.14 % per kelvin.")
    heat_top, heat_bottom = sheet.symbol("res", 464, 496, "R1", "R=rheater(V(t_heater))")
    sheet.ground(heat_bottom)
    if standalone:
        dac_top, dac_bottom = sheet.symbol("voltage", 96, 496, "V1", f"PULSE({{v_before}} {{v_after}} {eng(STEP_S)} 1n 1n 1 2)")
        sheet.ground(dac_bottom)
        sheet.wire(dac_top, (240, 512), heat_top)
    else:
        sheet.wire((240, 512), heat_top)
    sheet.label((240, 512), "heat")

    # heat ladder
    sheet.comment(688, 144, "HEAT FLOW  volts are kelvin, amps are watts", 3)
    sheet.comment(688, 176, "Each source pours its watts into a node. The current returns through the RC cells below that node.")
    y_top, y_mid, y_base, y_base0 = 320, 432, 768, 880
    rc_cell(sheet, 560, y_top, "6", *cell_value(shared["heater_cell"]))
    rc_cell(sheet, 1040, y_top, "7", *cell_value(shared["ring_cell"]))
    for index, cell in enumerate(reversed(shared["shared_cells"])):
        rc_cell(sheet, 800, y_mid + 112 * index, str(5 - index), *cell_value(cell))
        if index:
            rail(sheet, y_mid + 112 * index, 800, 912)
    rc_cell(sheet, 800, y_base, "2", *cell_value(shared["driver_cell"]))
    rail(sheet, y_top, 320, 400, 560, 672)
    sheet.label((320, y_top), "t_heater")
    rail(sheet, y_top, 1040, 1152, 1296, 1472, 1632)
    sheet.label((1632, y_top), "t_ring")
    rail(sheet, y_mid, 480, 560, 672, 800, 912, 1040, 1152)
    sheet.label((480, y_mid), "mid")
    rail(sheet, y_base, 640, 800, 912, 1008)
    sheet.label((1008, y_base), "base")
    rail(sheet, y_base0, 800, 912, 1008)
    heat_source(sheet, "bi", 400, y_top, "B1", "I=V(heat)*V(heat)/rheater(V(t_heater))", "base")
    heat_source(sheet, "bi", 1296, y_top, "B2", "I=V(p_abs)", "base")
    heat_source(sheet, "current", 1472, y_top, "I2", "{p_jct}", "base")
    heat_source(sheet, "current", 640, y_base, "I1", eng(shared["p_drv"]), "tbase")
    sheet.comment(304, 192, "heater power")
    sheet.comment(1200, 192, "absorbed light")
    sheet.comment(1424, 192, "junction heat")
    sheet.comment(432, 720, "data driver heat")
    sheet.label((1008, y_base0), "tbase")
    if standalone:
        plus, minus = sheet.symbol("voltage", 800, y_base0, "V3", "{neighbours}")
        sheet.wire((800, y_base0), plus)
        plus2, minus2 = sheet.symbol("voltage", 800, y_base0 + 144, "V2", "{tamb}")
        sheet.wire(minus, plus2)
        sheet.ground(minus2)
        sheet.comment(944, y_base0 + 64, "heat arriving from the other seven rings, held fixed (K)")
        sheet.comment(944, y_base0 + 208, "ambient (K)")

    # resonance - the one part that is a formula
    x_sig = 1904
    sheet.comment(x_sig - 96, 144, "RING RESONANCE  formulas, not parts", 3)
    sheet.comment(x_sig - 96, 176, "x0 and x1 are the detuning at data level 0 and 1, in half linewidths.\n"
                                   "Each power is a Lorentzian, peak/(1+x*x). ring_tank.asc shows the same curve from an RLC circuit.")
    if standalone:
        signal_source(sheet, x_sig, 272, "V4", "pin", eng(ring["pin"]), kind="voltage")
        sheet.comment(x_sig + 48, 320, "laser power reaching the ring (W)")
    else:
        sheet.wire((x_sig - 64, 288), (x_sig, 288))
        sheet.label((x_sig - 64, 288), "pin")
        sheet.comment(x_sig + 48, 288, "laser power reaching the ring (W), from the sheet above")
    signal_source(sheet, x_sig, 416, "B3", "x0", "V=(shift(V(t_ring))+jct0-gap)/hw0")
    signal_source(sheet, x_sig, 560, "B4", "x1", "V=(shift(V(t_ring))+jct1-gap)/hw1")
    signal_source(sheet, x_sig, 704, "B5", "p_drop",
                  "V=V(pin)*((1-rho)*drop0*lor(V(x0))+rho*drop1*lor(V(x1)))+drop_other")
    signal_source(sheet, x_sig, 848, "B6", "p_abs",
                  "V=V(pin)*((1-rho)*heat0*lor(V(x0))+rho*heat1*lor(V(x1)))+heat_other")
    signal_source(sheet, x_sig, 992, "B7", "p_thru",
                  "V=V(pin)*(1-(1-rho)*dip0*lor(V(x0))-rho*dip1*lor(V(x1)))")
    signal_source(sheet, x_sig, 1136, "B8", "q", "V=V(heat)*V(heat)/rheater(V(t_heater))+V(p_abs)+p_jct")
    sheet.comment(x_sig - 96, 1280, "q is the total heat of this ring (W). the eight-ring sheet sends it to the other rings.")

    # monitor
    sheet.comment(48, 1072, "MONITOR  real volts and amps", 3)
    sheet.comment(48, 1104, "The photodiode turns drop light into current. 40 uA full scale reads 1 V on mon.")
    y_mon = 1296
    plus, minus = sheet.symbol("voltage", 96, 1200, "V5", "1")
    sheet.label(plus, "vpd")
    sheet.ground(minus)
    heat_source(sheet, "bi", 256, y_mon, "B9", "I=resp*V(p_drop)", "vpd")
    heat_source(sheet, "current", 496, y_mon, "I3", "{idark}", "vpd")
    top, bottom = sheet.symbol("res", 608, y_mon, "R8", eng(MONITOR_LOAD_OHM))
    sheet.wire((624, y_mon), top)
    sheet.ground(bottom)
    top, bottom = sheet.symbol("cap", 720, y_mon + 16, "C8", eng(MONITOR_WINDOW_S / MONITOR_LOAD_OHM))
    sheet.wire((736, y_mon), top)
    sheet.ground(bottom)
    rail(sheet, y_mon, 256, 496, 624, 736, 816)
    sheet.label((816, y_mon), "mon")
    sheet.comment(176, 1168, "photodiode")
    sheet.comment(432, 1168, "dark current")

    # directives
    functions = (".func rheater(t) {r0*(1+tcr*(t-tref))}\n"
                 ".func shift(t) {s0*((t-tref)+0.5*beta*(t-tref)*(t-tref))}\n"
                 ".func lor(x) {1/(1+x*x)}\n"
                 f".param r0={eng(shared['r0'])} tcr={eng(shared['tcr'])} tref={eng(shared['tref'])}\n"
                 f".param s0={eng(shared['s0'])} beta={eng(shared['beta'])} rho={eng(shared['rho'])}")
    sheet.comment(x_sig - 96, 1328, "shared by every ring - heater resistance (ohm), resonance shift (pm), Lorentzian")
    sheet.directive(x_sig - 96, 1360, functions)
    if standalone:
        names = ("pin", "gap", "jct0", "jct1", "hw0", "hw1", "drop0", "drop1", "heat0", "heat1", "dip0",
                 "dip1", "drop_other", "heat_other", "p_jct", "idark", "resp")
        per_ring = f".param code={ring['code']:.0f}\n" + "\n".join(
            ".param " + " ".join(f"{name}={eng(ring[name])}" for name in names[i:i + 4]) for i in range(0, len(names), 4))
        sheet.comment(x_sig - 96, 1504, "this ring - gap, jct and hw in pm, powers in W, the rest are fractions of the laser power")
        sheet.directive(x_sig - 96, 1536, per_ring + f"\n.param dcode={STEP_CODES} neighbours={eng(ring['neighbours_k'])}"
                        f" tamb={eng(shared['tamb'])}\n.func vdac(c) {{{eng(shared['vfs'])}*c/{shared['full']:.0f}}}\n"
                        ".param v_before={vdac(code)} v_after={vdac(code+dcode)}")
        sheet.comment(48, 1488, "the heater code steps by dcode at 101 us. plot V(t_ring), V(x0), V(p_drop), V(mon).")
        sheet.directive(48, 1520, f".tran 0 20m 0 5u\n.options reltol=1e-5 vntol=1e-9 abstol=1e-13\n"
                                  f".nodeset V(t_ring)={ring['t_lock']:.1f} V(t_heater)={ring['t_lock'] + 3:.1f}")
        sheet.comment(48, 1616, "the ring has a second, cold resting state. the .nodeset line starts it on the locked one.")
    return sheet


# draw the resonance of one ring as a tuned circuit, scaled from 227 THz down to 1 MHz.
# power in each resistor is where the light goes. the three E sources scale those voltages for plotting.
def draw_tank(shared: dict, ring: dict) -> asc.Sheet:
    sheet = asc.Sheet()
    tank = ring["tank"]
    quality = shared["lambda_m"] * 1e12 / (2 * tank["hw"])
    total_ohm = 2 * math.pi * TANK_F0_HZ * TANK_L_H / quality
    coupler_ohm = 0.5 * total_ohm * (1 - math.sqrt(1 - tank["dip"]))
    drop_ohm = tank["drop"] * total_ohm ** 2 / (4 * coupler_ohm)
    loss_ohm = total_ohm - coupler_ohm - drop_ohm
    heat_ohm, scatter_ohm = tank["heat_share"] * loss_ohm, (1 - tank["heat_share"]) * loss_ohm
    capacitance = 1 / ((2 * math.pi * TANK_F0_HZ) ** 2 * TANK_L_H)
    # the resonance moves faster when hot - use the slope at the lock temperature (pm/K)
    slope_pm_per_k = shared["s0"] * (1 + shared["beta"] * (ring["t_lock"] - shared["tref"]))
    tuning_per_k = slope_pm_per_k / (shared["lambda_m"] * 1e12)

    sheet.comment(48, 32, "The ring resonance as a tuned circuit", 4)
    sheet.comment(48, 80, "The light is a 227 THz carrier. This sheet scales it to 1 MHz and keeps the same Q and the same power split.\n"
                          "The source resistance R1 is the bus coupler. Power that does not enter the tank goes on down the bus.\n"
                          "Warming the ring by dT lowers its resonance, here as a larger C1.")
    source_top, source_bottom = sheet.symbol("voltage", 96, 256, "V1", "0", value2="AC 2")
    sheet.ground(source_bottom)
    right, left = sheet.symbol("res", 304, 256, "R1", eng(coupler_ohm), rotation="R90")
    sheet.wire(source_top, (176, 272), left)
    sheet.label((176, 272), "laser")
    right_l, left_l = sheet.symbol("ind", 496, 256, "L1", eng(TANK_L_H), rotation="R90")
    sheet.wire(right, (336, 272), left_l)
    sheet.label((336, 272), "in")
    right_c, left_c = sheet.symbol("cap", 656, 256, "C1", "{c0*(1+2*tune*dT)}", rotation="R90")
    sheet.wire(right_l, left_c)
    top, bottom = sheet.symbol("res", 752, 288, "R2", eng(heat_ohm))
    sheet.wire(right_c, (768, 272), top)
    sheet.label((768, 272), "a")
    top2, bottom2 = sheet.symbol("res", 752, 400, "R3", eng(scatter_ohm))
    sheet.wire(bottom, top2)
    sheet.label(bottom, "b")
    top3, bottom3 = sheet.symbol("res", 752, 512, "R4", eng(drop_ohm))
    sheet.wire(bottom2, top3)
    sheet.label(bottom2, "c")
    sheet.ground(bottom3)
    sheet.comment(928, 352, "absorbed, becomes heat")
    sheet.comment(928, 464, "scattered out of the ring")
    sheet.comment(928, 576, "drop port, to the monitor")
    sheet.comment(256, 208, "bus coupler")

    half_top, half_bottom = sheet.symbol("voltage", 96, 464, "V2", "0", value2="AC 1")
    sheet.label(half_top, "half")
    sheet.ground(half_bottom)
    sheet.comment(48, 592, "half the source voltage - the wave that an\nempty bus would pass")

    sheet.comment(1200, 208, "READOUTS  plot these three in dB", 3)
    sheet.comment(1200, 240, "each one reads a fraction of the laser power - 0 dB is all of it")
    for index, (name, net, control, gain) in enumerate((
            ("E1", "through", ("in", "half"), "1"),
            ("E2", "absorbed", ("a", "b"), "{sqrt(rcoupler/rheat)}"),
            ("E3", "dropped", ("c", "0"), "{sqrt(rcoupler/rdrop)}"))):
        y = 288 + 144 * index
        plus, minus, control_plus, control_minus = sheet.symbol("e", 1328, y, name, gain)
        sheet.wire(plus, (1328, y - 16), (1440, y - 16))
        sheet.label((1440, y - 16), net)
        sheet.ground(minus)
        sheet.label(control_plus, control[0])
        sheet.label(control_minus, control[1])
    sheet.directive(48, 720, f".param c0={eng(capacitance)} tune={eng(tuning_per_k)} dT=0\n"
                             f".param rcoupler={eng(coupler_ohm)} rheat={eng(heat_ohm)} rdrop={eng(drop_ohm)}\n"
                             f".step param dT list 0 2 4\n"
                             f".ac lin 1601 {eng(TANK_F0_HZ * (1 - 4 / quality))} {eng(TANK_F0_HZ * (1 + 4 / quality))}")
    sheet.comment(48, 848, f"Q = {quality:.0f}. one linewidth is {TANK_F0_HZ / quality:.0f} Hz here and {2 * tank['hw']:.0f} pm of wavelength in the ring.\n"
                           f"near the lock point each kelvin moves the dip by {TANK_F0_HZ * tuning_per_k:.1f} Hz here and {slope_pm_per_k:.0f} pm in the ring.\n"
                           "on resonance about 83 % of the light becomes heat and 1.5 % reaches the monitor.")
    return sheet


# draw the sheet behind the `crosstalk` block - seven RC cells in series between lo and hi.
# cell k carries the heat of one other ring, q<k>, through its own gain r<k> and time constant tau<k>.
def draw_crosstalk(count: int) -> asc.Sheet:
    sheet = asc.Sheet()
    sheet.comment(48, 32, "Sheet behind the crosstalk block", 4)
    sheet.comment(48, 80, "Heat from the other rings warms this ring slowly. Each cell is one other ring.\n"
                          "The G source turns that ring's heat q (W, as a voltage) into a current. hi is this ring's base temperature.")
    y_top, y_bottom = 288, 400
    for k in range(count):
        x = 208 + 400 * k
        out_plus, out_minus, control_plus, control_minus = sheet.symbol("g", x, y_top, f"G{k + 1}", "1")
        sheet.wire((x, y_top), out_minus)
        sheet.wire(out_plus, (x, y_bottom))
        sheet.label(control_plus, f"q{k + 1}")
        sheet.ground(control_minus)
        rc_cell(sheet, x + 96, y_top, f"{k + 1}", f"{{r{k + 1}}}", f"{{tau{k + 1}/r{k + 1}}}")
        rail(sheet, y_top, x, x + 96, x + 208)
        rail(sheet, y_bottom, x, x + 96, x + 208)
        if k == 0:
            sheet.wire((x - 96, y_bottom), (x, y_bottom))
            sheet.label((x - 96, y_bottom), "lo")
        if k < count - 1:
            sheet.wire((x + 208, y_top), (x + 320, y_top), (x + 320, y_bottom), (x + 400, y_bottom))
        else:
            sheet.wire((x + 208, y_top), (x + 304, y_top))
            sheet.label((x + 304, y_top), "hi")
    return sheet


# draw all eight rings - a `ring` block and a `crosstalk` block per ring, joined by net names.
def draw_bank(shared: dict, rings: list[dict], ring_pins: tuple, crosstalk_pins: tuple) -> asc.Sheet:
    sheet = asc.Sheet(block_pins={"ring": ring_pins, "crosstalk": crosstalk_pins})
    sheet.comment(48, 32, "Eight microrings on one bus", 4)
    sheet.comment(48, 80, "Each column is one ring - its heater DAC, its ring block and its crosstalk block. Open a block to see its circuit.\n"
                          "Rings share heat through the crosstalk blocks. Net names q0..q7 carry each ring's heat to the others.\n"
                          "Light is not shared here - the small loss of each line in the rings before its own is folded into pin.")
    parameter_names = ("gap", "jct0", "jct1", "hw0", "hw1", "drop0", "drop1", "heat0", "heat1", "dip0", "dip1",
                       "drop_other", "heat_other", "p_jct", "idark", "resp")
    for n, ring in enumerate(rings):
        cx, cy = 624 + 880 * (n % 4), 384 + 960 * (n // 4)
        sheet.comment(cx - 96, cy - 160, f"ring {n}", 3)
        pins = sheet.symbol("ring", cx, cy, f"U{n}", spice_line=" ".join(
            f"{name}={eng(ring[name])}" for name in parameter_names))
        heat, pin, tbase, t_ring, mon, p_thru, q = pins
        code = f"{{vdac({ring['code']:.0f})}}"
        if n == STEP_RING:
            code = f"PULSE({{v_before}} {{v_after}} {eng(STEP_S)} 1n 1n 1 2)"
        plus, minus = sheet.symbol("voltage", cx - 448, heat[1] - 16, f"V{n}", code)
        sheet.wire(plus, (cx - 288, heat[1]), heat)
        sheet.label((cx - 288, heat[1]), f"heat{n}")
        sheet.ground(minus)
        sheet.wire(pin, (cx - 176, pin[1]))
        sheet.label((cx - 176, pin[1]), f"pin{n}")
        sheet.wire(tbase, (cx - 176, tbase[1]))
        sheet.label((cx - 176, tbase[1]), f"base{n}")
        for point, net in ((t_ring, "t_ring"), (mon, "mon"), (p_thru, "p_thru"), (q, "q")):
            sheet.wire(point, (cx + 176, point[1]))
            sheet.label((cx + 176, point[1]), f"{net}{n}")

        xy = cy + 416
        others = ring["cross"]
        pins = sheet.symbol("crosstalk", cx, xy, f"X{n}", spice_line=" ".join(
            f"r{k + 1}={eng(c['r'])} tau{k + 1}={eng(c['tau'])}" for k, c in enumerate(others)))
        for point, c in zip(pins[:len(others)], others):
            sheet.wire(point, (cx - 176, point[1]))
            sheet.label((cx - 176, point[1]), f"q{c['from']}")
        hi, lo = pins[len(others)], pins[len(others) + 1]
        sheet.wire(hi, (cx + 176, hi[1]))
        sheet.label((cx + 176, hi[1]), f"base{n}")
        plus, minus = sheet.symbol("voltage", cx + 240, lo[1] - 16, f"VD{n}", eng(ring["other_driver_k"]))
        sheet.wire(lo, plus)
        sheet.wire(minus, (minus[0], minus[1] + 48))
        sheet.label((minus[0], minus[1] + 48), "amb")
        plus, minus = sheet.symbol("voltage", cx - 448, cy + 144, f"VP{n}", eng(ring["pin"]))
        sheet.label(plus, f"pin{n}")
        sheet.ground(minus)
    plus, minus = sheet.symbol("voltage", 96, 1984, "VAMB", eng(shared["tamb"]))
    sheet.label(plus, "amb")
    sheet.ground(minus)
    sheet.comment(144, 2048, "ambient (K)")
    sheet.comment(48, 2176, "V0..V7 heater DAC voltage.  VP0..VP7 laser power reaching each ring (W).  VD0..VD7 fixed rise from the other rings' data drivers (K).\n"
                            f"ring {STEP_RING}'s heater code steps by {STEP_CODES} at 101 us. plot V(t_ring{STEP_RING}), V(t_ring{STEP_RING - 1}), V(mon{STEP_RING}).")
    step_code = rings[STEP_RING]["code"]
    sheet.directive(48, 2256, f".func vdac(c) {{{eng(shared['vfs'])}*c/{shared['full']:.0f}}}\n"
                              f".param v_before={{vdac({step_code:.0f})}} v_after={{vdac({step_code + STEP_CODES:.0f})}}\n"
                              ".tran 0 20m 0 5u\n.options reltol=1e-5 vntol=1e-9 abstol=1e-13\n"
                              ".nodeset " + " ".join(f"V(t_ring{n})={ring['t_lock']:.1f}" for n, ring in enumerate(rings)))
    return sheet


# write every schematic and block symbol into spice/schematic/.
def main() -> None:
    bank = generate.load_bank()
    shared, rings = schematic_values(bank)
    for n, ring in enumerate(rings):
        ring["t_lock"] = float(bank.lock["t_ring_k"][n])
    ring_pins = asc.block_symbol(HERE / "ring.asy", ["heat", "pin", "tbase"], ["t_ring", "mon", "p_thru", "q"])
    count = len(rings[0]["cross"])
    crosstalk_pins = asc.block_symbol(HERE / "crosstalk.asy", [f"q{k + 1}" for k in range(count)], ["hi", "lo"])
    sheets = {
        "one_ring.asc": draw_ring(shared, rings[0], standalone=True),
        "ring_tank.asc": draw_tank(shared, rings[0]),
        "ring.asc": draw_ring(shared, rings[0], standalone=False),
        "crosstalk.asc": draw_crosstalk(count),
        "bank.asc": draw_bank(shared, rings, ring_pins, crosstalk_pins),
    }
    for name, sheet in sheets.items():
        (HERE / name).write_text(sheet.text())
        print(f"wrote spice/schematic/{name}")


if __name__ == "__main__":
    main()
