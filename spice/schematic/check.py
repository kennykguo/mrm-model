# simulate the schematics and compare them with the full netlist model in spice/.
# run `.venv/bin/python spice/schematic/check.py` from the repository root. it needs LTspice.
# each schematic is first read back into a netlist from its wires (asc.netlist_from_asc).
# a wiring mistake on a sheet therefore shows up here as a wrong number.
# the reference is the eight-ring netlist bank, which spice/verify.py checks against the Python engine.

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPICE_DIR = HERE.parent
sys.path.insert(0, str(SPICE_DIR))
sys.path.insert(0, str(HERE))

import asc  # noqa: E402
import build  # noqa: E402
import generate  # noqa: E402
import ltspice  # noqa: E402

DETUNING_LIMIT_PM = 1.0        # largest allowed detuning difference from the reference (pm)
POWER_LIMIT = 0.005            # largest allowed relative difference of a power or a current
TANK_LIMIT = 0.004             # largest allowed difference of a tank power fraction (fraction of the laser power)
EXTRA_OPTIONS = ".options plotwinsize=0 numdgt=15"   # keep every point and full precision in the waveform file


# read a schematic back into a netlist, simulate it, and return its waveforms.
def simulate_schematic(name: str) -> dict[str, np.ndarray]:
    netlist = asc.netlist_from_asc(HERE / f"{name}.asc").replace("\n.end\n", f"\n{EXTRA_OPTIONS}\n.end\n")
    path = HERE / f"{name}.net"
    path.write_text(netlist)
    return read_waveforms(ltspice.run_netlist(path))


# read a waveform file. an AC file holds complex values, which ltspice.read_raw does not read.
def read_waveforms(raw_path: Path) -> dict[str, np.ndarray]:
    data = raw_path.read_bytes()
    marker = "Binary:\n".encode("utf-16-le")
    header = data[:data.find(marker)].decode("utf-16-le")
    if "complex" not in header.split("Flags:")[1].splitlines()[0]:
        return ltspice.read_raw(raw_path)
    names = [line.split("\t")[2].lower() for line in header.split("Variables:\n")[1].splitlines() if line.strip()]
    table = np.frombuffer(data[data.find(marker) + len(marker):], dtype="<c16").reshape(-1, len(names))
    return {name: table[:, i] for i, name in enumerate(names)}


# simulate a testbench of the reference bank and return its waveforms.
# extra holds testbench lines that replace the ones after the two .include lines.
def simulate_reference(testbench: str, extra: str | None = None) -> dict[str, np.ndarray]:
    path = SPICE_DIR / testbench
    if extra is None:
        return ltspice.read_raw(ltspice.run_netlist(path))
    path.write_text(f"* reference run for spice/schematic/check.py\n.include {generate.BANK}_bank.lib\n"
                    f".include {generate.BANK}_inputs.inc\n{extra}\n.end\n")
    try:
        return ltspice.read_raw(ltspice.run_netlist(path))
    finally:
        for suffix in (".cir", ".raw", ".log", ".op.raw"):
            path.with_suffix(suffix).unlink(missing_ok=True)


# mean detuning of the two data levels (pm) from the x0 and x1 signals of a ring.
def detuning_pm(waveforms: dict[str, np.ndarray], ring: dict, suffix: str = "") -> np.ndarray:
    return 0.5 * (waveforms[f"v(x0{suffix})"] * ring["hw0"] + waveforms[f"v(x1{suffix})"] * ring["hw1"])


# print one comparison row and return whether it is inside its limit.
def report(label: str, value: float, reference: float, unit: str, limit: float, relative: bool) -> bool:
    difference = abs(value - reference) / abs(reference) if relative else abs(value - reference)
    ok = difference <= limit
    shown = f"{100 * difference:.3f} %" if relative else f"{difference:.3f} {unit}"
    print(f"  {label:<34} {value:>11.5g} {reference:>11.5g} {unit:<4} difference {shown:<12} {'ok' if ok else 'FAIL'}")
    return ok


# one_ring.asc against ring 0 of the reference bank - settled state, then a heater step on ring 0.
def check_one_ring(rings: list[dict]) -> bool:
    print("one_ring.asc against ring 0 of the eight-ring netlist")
    step = (f"Vstep d_code0 0 PULSE(0 {build.STEP_CODES} {build.STEP_S} 1n 1n 1 2)\n"
            ".save V(t_ring0) V(t_heater0) V(p_abs0) V(p_drop0) V(i_mon0) V(det_pm0) V(p_heater0)\n.tran 0 20m 0 5u")
    reference = simulate_reference("tb_check_ring0_step.cir", step)
    schematic = simulate_schematic("one_ring")
    ring = rings[0]
    ok = True
    print("  settled state                        schematic   reference")
    for label, signal, name, scale, unit in (
            ("ring temperature", schematic["v(t_ring)"], "v(t_ring0)", 1, "K"),
            ("heater temperature", schematic["v(t_heater)"], "v(t_heater0)", 1, "K"),
            ("detuning", detuning_pm(schematic, ring), "v(det_pm0)", 1, "pm")):
        ok &= report(label, signal[0] * scale, reference[name][0], unit, DETUNING_LIMIT_PM if unit == "pm" else 0.02, False)
    for label, signal, name, scale, unit in (
            ("absorbed light", schematic["v(p_abs)"], "v(p_abs0)", 1e6, "uW"),
            ("drop light", schematic["v(p_drop)"], "v(p_drop0)", 1e6, "uW"),
            ("monitor current", schematic["v(mon)"] / build.MONITOR_LOAD_OHM, "v(i_mon0)", 1e6, "uA")):
        ok &= report(label, signal[0] * scale, reference[name][0] * scale, unit, POWER_LIMIT, True)
    grid_s = np.linspace(0.0, 0.02, 20001)
    detuning = np.interp(grid_s, schematic["time"], detuning_pm(schematic, ring))
    detuning_reference = np.interp(grid_s, reference["time"], reference["v(det_pm0)"])
    print(f"  heater step of {build.STEP_CODES} codes - detuning moves {detuning_reference[-1] - detuning_reference[0]:.2f} pm in the reference")
    ok &= report("largest detuning difference", float(np.max(np.abs(detuning - detuning_reference))), 0.0, "pm",
                 DETUNING_LIMIT_PM, False)
    return ok


# ring_tank.asc against the exact ring equations - through, absorbed and dropped fractions across the resonance.
def check_tank(bank: generate.Bank, shared: dict, rings: list[dict]) -> bool:
    print("ring_tank.asc against the exact ring equations of ring 0")
    waveforms = simulate_schematic("ring_tank")
    frequency = waveforms["frequency"].real
    starts = np.flatnonzero(np.diff(frequency) < 0) + 1
    ok = True
    t_lock = float(bank.lock["t_ring_k"][0])
    for run, rise_k in zip(np.split(np.arange(frequency.size), starts), (0.0, 2.0, 4.0)):
        offset = frequency[run] / build.TANK_F0_HZ - 1.0
        # a laser that sits a fraction u above the tank resonance sits u*lambda below the ring resonance.
        ring = {name: values[0] for name, values in bank.ring.items()}
        rise = t_lock - ring["tref"]
        resonance_m = ring["lamres"] + ring["s0"] * (rise + 0.5 * ring["beta"] * rise * rise) + rings[0]["tank"]["jct"] * 1e-12
        exact = np.array([build.ring_fractions(bank, 0, t_lock + rise_k, bank.bias_v[0], resonance_m * (1.0 - u))
                          for u in offset])
        worst = 0.0
        for column, net in enumerate(("through", "dropped", "absorbed")):
            worst = max(worst, float(np.max(np.abs(np.abs(waveforms[f"v({net})"][run]) ** 2 - exact[:, column]))))
        ok &= report(f"worst fraction error, dT = {rise_k:g} K", worst, 0.0, "", TANK_LIMIT, False)
    return ok


# bank.asc against the reference bank - settled state of every ring, then the heater step of tb_heater_step.cir.
# LTspice saves only the top-level nets of a schematic with blocks, so detuning comes from each ring temperature
# through the same shift law as the ring sheet, and drop light comes from the monitor voltage.
def check_bank(shared: dict, rings: list[dict]) -> bool:
    print("bank.asc against the eight-ring netlist")
    reference = simulate_reference("tb_heater_step.cir")
    schematic = simulate_schematic("bank")
    grid_s = np.linspace(0.0, 0.02, 20001)
    worst = {"ring temperature (K)": 0.0, "detuning (pm)": 0.0, "monitor current (%)": 0.0,
             "detuning during the step (pm)": 0.0}
    for n, ring in enumerate(rings):
        rise_k = schematic[f"v(t_ring{n})"] - shared["tref"]
        detuning = (shared["s0"] * (rise_k + 0.5 * shared["beta"] * rise_k * rise_k)
                    + 0.5 * (ring["jct0"] + ring["jct1"]) - ring["gap"])
        worst["ring temperature (K)"] = max(worst["ring temperature (K)"],
                                            abs(schematic[f"v(t_ring{n})"][0] - reference[f"v(t_ring{n})"][0]))
        worst["detuning (pm)"] = max(worst["detuning (pm)"], abs(detuning[0] - reference[f"v(det_pm{n})"][0]))
        current, expected = schematic[f"v(mon{n})"][0] / build.MONITOR_LOAD_OHM, reference[f"v(i_mon{n})"][0]
        worst["monitor current (%)"] = max(worst["monitor current (%)"], 100 * abs(current - expected) / expected)
        difference = (np.interp(grid_s, schematic["time"], detuning)
                      - np.interp(grid_s, reference["time"], reference[f"v(det_pm{n})"]))
        worst["detuning during the step (pm)"] = max(worst["detuning during the step (pm)"], float(np.max(np.abs(difference))))
    limits = {"ring temperature (K)": 0.02, "detuning (pm)": DETUNING_LIMIT_PM, "monitor current (%)": 100 * POWER_LIMIT,
              "detuning during the step (pm)": DETUNING_LIMIT_PM}
    ok = True
    for label, value in worst.items():
        inside = value <= limits[label]
        ok &= inside
        print(f"  largest difference over eight rings, {label:<32} {value:8.3f}   {'ok' if inside else 'FAIL'}")
    moved = reference[f"v(det_pm{build.STEP_RING})"][-1] - reference[f"v(det_pm{build.STEP_RING})"][0]
    neighbour = reference[f"v(det_pm{build.STEP_RING - 1})"][-1] - reference[f"v(det_pm{build.STEP_RING - 1})"][0]
    print(f"  in the reference the step moves ring {build.STEP_RING} by {moved:.2f} pm and its neighbour by {neighbour:.2f} pm")
    return ok


# run every check and return a process exit code.
def main() -> int:
    bank = generate.load_bank()
    shared, rings = build.schematic_values(bank)
    results = [check_one_ring(rings), check_tank(bank, shared, rings), check_bank(shared, rings)]
    print("all schematics agree with the reference" if all(results) else "at least one schematic is outside its limit")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
