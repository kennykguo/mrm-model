# check the drawn circuit against the Python engine.
# run `.venv/bin/python spice/circuit/check.py` from the repository root. it takes about one minute.
# LTspice on macOS cannot turn a schematic into a netlist from the command line.
# so this script reads the .asc files back by geometry (asc.netlist_from_schematic) and simulates that netlist.
# case 1 - tx8.asc at rest, against the settled state of the mrm engine.
# case 2 - tx8.asc after the heater step, against the engine's open-loop traces.
# case 3 - study_modulator.asc, against the model's formula for switching heat.
# case 4 - study_ring_rlc.asc, against the exact ring response that tap.asc uses.
# case 5 - study_heat.asc, one ring on one sheet, against the same ring of the engine at rest and after the heater step.
# the script prints one table per case and exits with code 1 when a difference exceeds its limit.

from __future__ import annotations

import functools
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

CIRCUIT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CIRCUIT_DIR))
sys.path.insert(0, str(CIRCUIT_DIR.parent))

import build  # noqa: E402
import generate  # noqa: E402
import ltspice  # noqa: E402
import verify  # noqa: E402
from asc import netlist_from_schematic  # noqa: E402

LIGHT_SPEED_M_PER_S = 299792458.0


# simulate one drawn sheet and return (waveforms, log text).
# edit changes the netlist text first - the checks ask for full precision and fewer saved signals than the sheet does.
def simulate(sheet: str, work_dir: Path, edit=lambda text: text) -> tuple[dict[str, np.ndarray], str]:
    netlist = work_dir / (Path(sheet).stem + ".net")
    netlist.write_text(edit(netlist_from_schematic(CIRCUIT_DIR / sheet)))
    waveforms = ltspice.read_raw(ltspice.run_netlist(netlist))
    return waveforms, ltspice.read_log(netlist)


# the engine's open-loop traces of the heater step. two cases use them, so they are computed once.
@functools.cache
def engine_step_traces() -> dict[str, np.ndarray]:
    return verify.python_traces(verify.STEP_CASES[0])


# print one row and return whether the difference is inside the limit.
def row(label: str, reference: float, circuit: float, difference: float, limit: float) -> bool:
    ok = difference <= limit
    print(f"  {label:34s}{reference:16.6g}{circuit:16.6g}{difference:14.2e}{limit:10.1e}  {'ok' if ok else 'FAIL'}")
    return ok


# cases 1 and 2 - the bank at rest and after the heater step of ring build.STEP_RING.
def check_bank(bank: generate.Bank, work_dir: Path) -> bool:
    def precise(text: str) -> str:
        return re.sub(r"^\.save.*$", ".save V(*) I(V*)\n.options numdgt=15 plotwinsize=0", text, flags=re.M)

    waveforms, _ = simulate("tx8.asc", work_dir, precise)
    time_s = waveforms["time"]
    n_rings = bank.n_rings

    def at_rest(name: str) -> np.ndarray:
        return np.array([waveforms[name.format(n)][0] for n in range(n_rings)])

    print("\ntx8.asc at rest - all eight rings at the warm-start heater codes")
    print(f"  {'quantity':34s}{'python (ring 0)':>16s}{'circuit (ring 0)':>16s}{'largest diff':>14s}{'limit':>10s}")
    lock = bank.lock
    heat_w = lock["p_heater_w"] + lock["p_abs_w"] + build.model_junction_heat_w(bank)
    # the monitor holds its first conversion after one period, well before the heater step
    held = int(np.searchsorted(time_s, 0.9 * build.STEP_S))
    monitor_code = np.array([waveforms[f"v(mon{n})"][held] for n in range(n_rings)])
    passed = True
    for label, reference, circuit, limit in (
            ("ring temperature (K)", lock["t_ring_k"], at_rest("v(t_ring{})"), 0.01),
            ("detuning (pm)", lock["detuning_m"] * 1e12, at_rest("v(detune{})"), 0.3),
            ("heat leaving each ring (mW)", heat_w * 1e3, at_rest("i(vheat{})") * 1e3, 0.01),
            ("power at the bus output (uW)", lock["p_out_w"] * 1e6, at_rest("i(vout{})") * 1e6, 1.0),
            ("monitor code", lock["i_monitor_a"] / bank.monitor["lsb"], monitor_code, 60.0)):
        passed &= row(label, reference[0], circuit[0], float(np.max(np.abs(circuit - reference))), limit)

    python = engine_step_traces()
    n_ticks = int(round(build.RUN_STOP_S / verify.TICK_S))
    tick_end_s = (np.arange(n_ticks) + 1) * verify.TICK_S
    edge = (tick_end_s > build.STEP_S - verify.TICK_S) & (tick_end_s <= build.STEP_S + verify.EDGE_WINDOW_S)
    print(f"\ntx8.asc after the heater step of ring {build.STEP_RING} - {n_ticks} engine ticks, {time_s.size} circuit points")
    print(f"  {'quantity':34s}{'largest change':>16s}{'':16s}{'largest diff':>14s}{'limit':>10s}{'':6s}{'at the edge':>12s}")
    for label, stem, truth, scale, floor in (("ring temperature (K)", "v(t_ring{})", "t_ring_k", 1.0, 0.01),
                                             ("detuning (pm)", "v(detune{})", "detuning_m", 1e12, 0.3)):
        circuit = np.stack([np.interp(tick_end_s, time_s, waveforms[stem.format(n)]) for n in range(n_rings)], axis=1)
        reference = python[truth][:n_ticks] * scale
        change = float(np.max(np.abs(reference - reference[0])))
        error = np.abs(circuit - reference)
        limit = verify.TRACE_LIMIT_FRACTION * change + floor
        ok = float(np.max(error[~edge])) <= limit
        passed &= ok
        print(f"  {label:34s}{change:16.4f}{'':16s}{float(np.max(error[~edge])):14.2e}{limit:10.1e}"
              f"  {'ok  ' if ok else 'FAIL'}{float(np.max(error[edge])):12.2e}")
    # the monitor code of the stepped ring, one conversion before the end, against the engine's drop power in that window
    ring = build.STEP_RING
    sample_s = build.RUN_STOP_S - 2 * build.ADC_PERIOD_S
    window = (tick_end_s > sample_s - build.ADC_WINDOW_S - 1e-9) & (tick_end_s <= sample_s + 1e-9)
    dark_a = lock["i_monitor_a"][ring] - bank.monitor["resp"][ring] * lock["p_drop_w"][ring]
    expected = (bank.monitor["resp"][ring] * float(np.mean(python["p_drop_w"][:n_ticks][window, ring])) + dark_a) \
        / bank.monitor["lsb"][ring]
    measured = float(np.interp(sample_s + 0.5 * build.ADC_PERIOD_S, time_s, waveforms[f"v(mon{ring})"]))
    print(f"  {'quantity':34s}{'python':>16s}{'circuit':>16s}{'diff':>14s}{'limit':>10s}")
    passed &= row(f"monitor code of ring {ring} at the end", expected, measured, abs(measured - expected), 60.0)
    return passed


# case 3 - heat in the junction series resistance, measured on the diode at the bit rate.
def check_modulator(bank: generate.Bank, work_dir: Path) -> bool:
    _, log = simulate("study_modulator.asc", work_dir)
    measured = {name: float(value) for name, value in re.findall(r"^(p_rseries|p_rdriver): [^=]*=([-+0-9.eE]+)", log, flags=re.M)}
    model_w = build.model_junction_heat_w(bank)
    share = bank.junction["driver_resistance_ohm"] / bank.junction["series_resistance_ohm"]
    print("\nstudy_modulator.asc - switching heat, measured on the diode with a 1010 pattern")
    print(f"  {'quantity':34s}{'model formula':>16s}{'circuit':>16s}{'diff':>14s}{'limit':>10s}")
    # a 1010 pattern has twice the transitions of random data, so half its heat is the model's number
    passed = row("heat in Rseries, random data (uW)", model_w * 1e6, 0.5 * measured["p_rseries"] * 1e6,
                 abs(0.5 * measured["p_rseries"] - model_w) * 1e6, 0.03 * model_w * 1e6)
    passed &= row("heat in Rdriver over Rseries", share, measured["p_rdriver"] / measured["p_rseries"],
                  abs(measured["p_rdriver"] / measured["p_rseries"] - share), 0.01)
    return passed


# case 4 - the RLC tank against the exact add-drop ring, within one linewidth of the resonance.
def check_rlc(bank: generate.Bank, work_dir: Path) -> bool:
    shared, per_ring = build.split_ring_parameters(bank)
    values = {**shared, **per_ring[0]}
    lam = float(bank.line_wavelength_m[bank.ring_to_line[0]])
    rise_k = round(float(bank.lock["t_ring_k"][0] - shared["tref"]), 2)

    def one_temperature(text: str) -> str:
        return re.sub(r"^\.step.*$", f".param dT={rise_k}", text, flags=re.M)

    waveforms, _ = simulate("study_ring_rlc.asc", work_dir, one_temperature)
    frequency_hz = waveforms["frequency"].real
    shift_m = values["s0"] * (rise_k + 0.5 * values["beta"] * rise_k ** 2) + build.mean_junction_shift_m(bank, values)
    amplitude = build.mean_round_trip_amplitude(bank, values)
    kt = values["k2t"] * np.exp(values["dk2t"] * (lam - values["lamres"]))
    kd = values["k2d"] * np.exp(values["dk2d"] * (lam - values["lamres"]))
    # the exact ring at each swept frequency, with the same weights as tap.asc
    cold_m = LIGHT_SPEED_M_PER_S / frequency_hz - shift_m
    offset_m = cold_m - values["lamres"]
    index = values["neff"] + (values["neff"] - values["ng"]) * offset_m / values["lamres"] \
        - 0.5 * values["dng"] * offset_m ** 2 / values["lamres"]
    phase = 2 * np.pi * index * values["len"] / cold_m
    t1, t2 = np.sqrt(1 - kt), np.sqrt(1 - kd)
    weights = {"thru": (t1 - t2 * amplitude) ** 2 + 4 * t1 * t2 * amplitude * np.sin(0.5 * phase) ** 2,
               "drop": np.full_like(phase, kt * kd * amplitude),
               "lost": np.full_like(phase, kt * (1 - t2 ** 2 * amplitude ** 2 - kd * amplitude))}
    total = sum(weights.values())
    resonance_hz = LIGHT_SPEED_M_PER_S / (values["lamres"] + shift_m)
    near = np.abs(frequency_hz - resonance_hz) < build.values_q(values, lam) ** -1 * resonance_hz
    print(f"\nstudy_ring_rlc.asc - the tank against the exact ring, within one linewidth of the resonance, at {rise_k} K")
    print(f"  {'power fraction at the port':34s}{'exact, on res.':>16s}{'tank, on res.':>16s}{'largest diff':>14s}{'limit':>10s}")
    passed = True
    on_resonance = int(np.argmin(np.abs(frequency_hz - resonance_hz)))
    for port in ("thru", "drop", "lost"):
        exact = weights[port] / total
        tank = np.abs(waveforms[f"v({port})"]) ** 2
        passed &= row(port, exact[on_resonance], tank[on_resonance], float(np.max(np.abs(tank - exact)[near])), 0.02)
    return passed


# case 5 - the flat sheet of ring build.STEP_RING. the rest of the bank is fixed on it at the locked state.
def check_heat(bank: generate.Bank, work_dir: Path) -> bool:
    def precise(text: str) -> str:
        return text.replace(".tran", ".options numdgt=15 plotwinsize=0\n.tran", 1)

    waveforms, _ = simulate("study_heat.asc", work_dir, precise)
    time_s = waveforms["time"]
    ring, lock = build.STEP_RING, bank.lock
    circuit = {"t_ring_k": waveforms["v(t_ring)"], "detuning_m": waveforms["v(detune)"] * 1e-12,
               "p_abs_w": waveforms["i(vabsorb)"], "p_heater_w": waveforms["v(v_heater)"] * waveforms["i(vheater_i)"]}
    print(f"\nstudy_heat.asc at rest - ring {ring} alone, with the rest of the bank fixed")
    print(f"  {'quantity':34s}{'python':>16s}{'circuit':>16s}{'diff':>14s}{'limit':>10s}")
    passed = True
    for label, name, scale, limit in (("ring temperature (K)", "t_ring_k", 1.0, 0.01),
                                      ("heater power (mW)", "p_heater_w", 1e3, 0.005),
                                      ("absorbed light (uW)", "p_abs_w", 1e6, 1.0),
                                      ("detuning (pm)", "detuning_m", 1e12, 0.3)):
        reference, value = float(lock[name][ring]) * scale, float(circuit[name][0]) * scale
        passed &= row(label, reference, value, abs(value - reference), limit)

    python = engine_step_traces()
    n_ticks = int(round(build.RUN_STOP_S / verify.TICK_S))
    tick_end_s = (np.arange(n_ticks) + 1) * verify.TICK_S
    edge = (tick_end_s > build.STEP_S - verify.TICK_S) & (tick_end_s <= build.STEP_S + verify.EDGE_WINDOW_S)
    print(f"\nstudy_heat.asc after the heater step - {n_ticks} engine ticks, {time_s.size} circuit points")
    print(f"  {'quantity':34s}{'largest change':>16s}{'':16s}{'largest diff':>14s}{'limit':>10s}{'':6s}{'at the edge':>12s}")
    for label, name, scale, floor in (("ring temperature (K)", "t_ring_k", 1.0, 0.01),
                                      ("absorbed light (uW)", "p_abs_w", 1e6, 1.0),
                                      ("detuning (pm)", "detuning_m", 1e12, 0.3)):
        traced = np.interp(tick_end_s, time_s, circuit[name]) * scale
        reference = python[name][:n_ticks, ring] * scale
        change = float(np.max(np.abs(reference - reference[0])))
        error = np.abs(traced - reference)
        limit = verify.TRACE_LIMIT_FRACTION * change + floor
        ok = float(np.max(error[~edge])) <= limit
        passed &= ok
        print(f"  {label:34s}{change:16.4f}{'':16s}{float(np.max(error[~edge])):14.2e}{limit:10.1e}"
              f"  {'ok  ' if ok else 'FAIL'}{float(np.max(error[edge])):12.2e}")
    return passed


# run every case and report.
def main() -> int:
    bank = generate.load_bank()
    with tempfile.TemporaryDirectory() as folder:
        results = [check(bank, Path(folder)) for check in (check_bank, check_modulator, check_rlc, check_heat)]
    print("\n" + ("all cases agree" if all(results) else "some cases disagree"))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
