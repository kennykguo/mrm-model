# cross-check the SPICE netlists against the Python engine.
# run `.venv/bin/python spice/verify.py` from the repository root.
# add `--plot` to save comparison figures and two figures of the demonstration testbenches in spice/plots/.
# each case simulates one testbench in LTspice and applies the same event to the mrm engine.
# the operating point compares the settled state of every ring.
# the step cases compare open-loop traces at the end of every 1 us plant tick.
# the first 20 us after an abrupt step are reported apart - there the engine's 1 us tick lags the continuous solution.
# the script prints one table per case and exits with code 1 when a difference exceeds its limit.

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

SPICE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SPICE_DIR))
sys.path.insert(0, str(SPICE_DIR.parent))

import generate  # noqa: E402
import ltspice  # noqa: E402
from mrm import params  # noqa: E402
from mrm.control.api import BaseController  # noqa: E402
from mrm.scenarios import generators, library, registry  # noqa: E402
from mrm.sim import runner  # noqa: E402
from mrm.sim.metrics import RecordSpec  # noqa: E402

TICK_S = 1.0e-6   # plant tick of the Python engine (s)


# one compared quantity.
# spice is the netlist node stem and truth the Python Truth field, both per ring or per line.
# scale converts the SPICE value to the Python unit. show converts both to the printed unit.
# abs_limit is the allowed difference at the operating point, in the printed unit.
@dataclass(frozen=True)
class Signal:
    label: str
    spice: str
    truth: str
    scale: float
    show: float
    unit: str
    abs_limit: float


SIGNALS = (
    Signal("ring temperature", "t_ring", "t_ring_k", 1.0, 1.0, "K", 0.01),
    Signal("heater temperature", "t_heater", "t_heater_k", 1.0, 1.0, "K", 0.01),
    Signal("photodiode temperature", "t_pd", "t_pd_k", 1.0, 1.0, "K", 0.01),
    Signal("heater power", "p_heater", "p_heater_w", 1.0, 1e3, "mW", 0.005),
    Signal("absorbed power", "p_abs", "p_abs_w", 1.0, 1e6, "uW", 1.0),
    Signal("drop power", "p_drop", "p_drop_w", 1.0, 1e6, "uW", 0.02),
    Signal("monitor current", "i_mon", "i_monitor_a", 1.0, 1e6, "uA", 0.02),
    Signal("detuning", "det_pm", "detuning_m", 1e-12, 1e12, "pm", 0.2),
    Signal("modulation depth", "reloma", "reloma", 1.0, 1.0, "", 2e-4),
    Signal("bus output power", "pout", "p_out_w", 1.0, 1e6, "uW", 1.0),
)
TRACE_SIGNALS = tuple(s for s in SIGNALS if s.truth in ("t_ring_k", "detuning_m", "p_drop_w", "p_abs_w"))

# a step case passes when every trace stays within this share of the largest Python excursion of that quantity,
# plus the operating-point limit that covers noise in the Python engine.
TRACE_LIMIT_FRACTION = 0.02
# ticks this soon after an abrupt step do not count toward pass or fail (s).
# the engine holds absorbed power constant inside a tick, so it trails a fast edge by a fraction of a tick.
# a 0.1 us engine tick closes most of that gap.
EDGE_WINDOW_S = 2.0e-5


# hold the warm-start heater codes, then add the testbench step to one ring.
# the engine latches a command one tick after the controller edge, so the edge before the step tick issues it.
class HeaterStepController(BaseController):
    name = "spice_heater_step"

    def reset(self, spec) -> None:
        super().reset(spec)
        self.held_codes = None

    def step(self, obs) -> dict[str, np.ndarray]:
        if self.held_codes is None:
            self.held_codes = np.asarray(obs["tx.heater.applied"]).astype(np.int64).copy()
        codes = self.held_codes.copy()
        if obs.tick >= generate.HEATER_STEP_TICK - 1:
            codes[:, generate.HEATER_STEP_RING] += generate.HEATER_STEP_CODES
        return {"tx.heater": codes}


# one step testbench and the matching Python event.
# event_s is the time of the step (s).
# scenario builds the disturbance to stack on the experiment's own scenario, or None.
# controller builds the open-loop controller, or None to hold the warm-start codes.
@dataclass(frozen=True)
class StepCase:
    testbench: str
    event_s: float
    scenario: Callable[[], generators.Scenario] | None = None
    controller: Callable[[], BaseController] | None = None


STEP_CASES = (
    StepCase("tb_heater_step.cir", generate.HEATER_STEP_TICK * TICK_S, controller=HeaterStepController),
    StepCase("tb_aggressor_step.cir", generate.AGGRESSOR_STEP_S, scenario=lambda: library.assembly_aggressor_direct(
        waveform="const", power_w=generate.AGGRESSOR_STEP_W, t0_s=generate.AGGRESSOR_STEP_S)),
    StepCase("tb_bias_step.cir", generate.BIAS_STEP_S, scenario=lambda: library.assembly_bias_step(
        t_s=generate.BIAS_STEP_S, delta_v=generate.BIAS_STEP_V)),
    StepCase("tb_input_loss_step.cir", generate.LOSS_STEP_S, scenario=lambda: library.assembly_fibre_loss_step(
        t_s=generate.LOSS_STEP_S, delta_db=generate.LOSS_STEP_DB)),
)


# run the Python engine open loop for one step case.
# returns {Truth field: array (ticks, rings)} sampled at the end of every tick.
def python_traces(case: StepCase) -> dict[str, np.ndarray]:
    cfg = params.io_load_device(generate.EXPERIMENT)
    scenario = registry.assembly_scenario_from_config(cfg)
    if case.scenario is not None:
        # keep the experiment's signal defaults, such as the 1.05 V bias, under the added disturbance.
        scenario = generators.assembly_scenario_stack([scenario, case.scenario()]).assembly_scenario_variant(defaults=dict(scenario.defaults))
    record = [RecordSpec(signal.truth, 1, "last") for signal in TRACE_SIGNALS]
    result = runner.physics_run_scenario(cfg, controller=case.controller() if case.controller else None, scenario=scenario,
                        duration_s=generate.TRANSIENT_STOP_S, heater_code="locked_steady_state", settle=True,
                        uncertainty="nominal", variation="off", seeds=0, record=record)
    return {signal.truth: np.asarray(result.trace[f"{signal.truth}@1:last"]["value"])[:, 0, :]
            for signal in TRACE_SIGNALS}


# per-ring (or per-line) values of one node stem at every saved point, as an array (points, count).
def spice_columns(waveforms: dict[str, np.ndarray], stem: str, count: int) -> np.ndarray:
    return np.stack([waveforms[f"v({stem}{n})"] for n in range(count)], axis=1)


# compare the settled state of every ring. returns True when every signal is inside its limit.
def check_operating_point(bank: generate.Bank) -> bool:
    waveforms = ltspice.read_raw(ltspice.run_netlist(SPICE_DIR / "tb_operating_point.cir"))
    print("\noperating point - all eight rings at the warm-start heater codes")
    print(f"  {'quantity':24s}{'python (ring 0)':>18s}{'spice (ring 0)':>18s}{'largest diff':>16s}{'limit':>10s}")
    passed = True
    for signal in SIGNALS:
        python_values = bank.lock[signal.truth] * signal.show
        spice_values = spice_columns(waveforms, signal.spice, python_values.size)[0] * signal.scale * signal.show
        difference = float(np.max(np.abs(spice_values - python_values)))
        ok = difference <= signal.abs_limit
        passed &= ok
        print(f"  {signal.label + ' (' + signal.unit + ')':24s}{python_values[0]:18.6f}{spice_values[0]:18.6f}"
              f"{difference:16.2e}{signal.abs_limit:10.1e}  {'ok' if ok else 'FAIL'}")
    return passed


# compare open-loop traces of one step case. returns True when every signal is inside its limit.
# plot_dir, when given, receives one figure of the most disturbed ring.
def check_step(case: StepCase, plot_dir: Path | None) -> bool:
    waveforms = ltspice.read_raw(ltspice.run_netlist(SPICE_DIR / case.testbench))
    python = python_traces(case)
    n_ticks, n_rings = python["t_ring_k"].shape
    tick_end_s = (np.arange(n_ticks) + 1) * TICK_S
    edge = (tick_end_s > case.event_s - TICK_S) & (tick_end_s <= case.event_s + EDGE_WINDOW_S)
    print(f"\n{case.testbench} - {n_ticks} ticks, {waveforms['time'].size} SPICE points")
    print(f"  {'quantity':24s}{'largest change':>16s}{'largest diff':>16s}{'limit':>10s}{'':6s}{'diff at the edge':>18s}")
    passed = True
    figure_data = {}
    for signal in TRACE_SIGNALS:
        spice_trace = np.stack([np.interp(tick_end_s, waveforms["time"], column) for column in
                                spice_columns(waveforms, signal.spice, n_rings).T], axis=1) * signal.scale * signal.show
        python_trace = python[signal.truth] * signal.show
        change = float(np.max(np.abs(python_trace - python_trace[0])))
        error = np.abs(spice_trace - python_trace)
        difference = float(np.max(error[~edge]))
        limit = TRACE_LIMIT_FRACTION * change + signal.abs_limit
        ok = difference <= limit
        passed &= ok
        print(f"  {signal.label + ' (' + signal.unit + ')':24s}{change:16.4f}{difference:16.2e}{limit:10.1e}"
              f"  {'ok  ' if ok else 'FAIL'}{float(np.max(error[edge])):18.2e}")
        figure_data[signal] = (python_trace, spice_trace)
    if plot_dir is not None:
        save_figure(case, tick_end_s, figure_data, plot_dir)
    return passed


# save python and SPICE traces of the most disturbed ring, one panel per signal, on a log time axis.
def save_figure(case: StepCase, time_s: np.ndarray, figure_data: dict, plot_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    detuning = next(traces for signal, traces in figure_data.items() if signal.truth == "detuning_m")[0]
    ring = int(np.argmax(np.max(np.abs(detuning - detuning[0]), axis=0)))
    figure, axes = plt.subplots(len(figure_data), 1, figsize=(7, 8), sharex=True)
    for axis, (signal, (python_trace, spice_trace)) in zip(axes, figure_data.items()):
        axis.plot(time_s * 1e3, python_trace[:, ring], color="0.6", linewidth=3, label="mrm engine")
        axis.plot(time_s * 1e3, spice_trace[:, ring], color="C3", linewidth=1, label="LTspice")
        axis.set_ylabel(f"{signal.label}\n({signal.unit})")
        axis.set_xscale("log")
        axis.grid(alpha=0.3)
    axes[0].legend(loc="best")
    axes[0].set_title(f"{case.testbench} - ring {ring}")
    axes[-1].set_xlabel("time (ms)")
    figure.tight_layout()
    plot_dir.mkdir(exist_ok=True)
    figure.savefig(plot_dir / (Path(case.testbench).stem + ".png"), dpi=130)
    plt.close(figure)


# save two figures of the demonstration testbenches - the bistable heater sweep and the closed loop.
# these have no Python counterpart. they show what the netlist is for.
def save_demo_figures(plot_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir.mkdir(exist_ok=True)
    sweep = ltspice.read_raw(ltspice.run_netlist(SPICE_DIR / "tb_heater_sweep.cir"))
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for axis, node, label in ((axes[0], "v(det_pm0)", "detuning of ring 0 (pm)"),
                              (axes[1], "v(p_drop0)", "drop power of ring 0 (uW)")):
        axis.plot(sweep["v(code0)"], sweep[node] * (1e6 if "p_drop" in node else 1.0), color="C3", linewidth=1)
        axis.set_xlabel("heater code of ring 0")
        axis.set_ylabel(label)
        axis.grid(alpha=0.3)
    figure.suptitle("tb_heater_sweep.cir - two stable states between the two jumps")
    figure.tight_layout()
    figure.savefig(plot_dir / "tb_heater_sweep.png", dpi=130)
    plt.close(figure)

    open_loop = ltspice.read_raw(SPICE_DIR / "tb_aggressor_step.raw")
    closed_loop = ltspice.read_raw(ltspice.run_netlist(SPICE_DIR / "tb_closed_loop.cir"))
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    axes[0].plot((open_loop["time"] + 2e-3 - generate.AGGRESSOR_STEP_S) * 1e3, open_loop["v(det_pm0)"],
                 color="0.6", label="open loop, aggressor stays on")
    axes[0].plot(closed_loop["time"] * 1e3, closed_loop["v(det_pm0)"], color="C3", label="PI lock")
    axes[0].set_ylabel("detuning of ring 0 (pm)")
    axes[0].legend(loc="best")
    axes[1].plot(closed_loop["time"] * 1e3, closed_loop["v(code0)"], color="C3")
    axes[1].set_ylabel("heater code of ring 0")
    for axis in axes:
        axis.set_xlabel("time (ms)")
        axis.grid(alpha=0.3)
    figure.suptitle("tb_closed_loop.cir - 20 mW aggressor on from 2 ms to 12 ms")
    figure.tight_layout()
    figure.savefig(plot_dir / "tb_closed_loop.png", dpi=130)
    plt.close(figure)


# run every case and report.
def main() -> int:
    plot_dir = SPICE_DIR / "plots" if "--plot" in sys.argv[1:] else None
    bank = generate.load_bank()
    results = [check_operating_point(bank)] + [check_step(case, plot_dir) for case in STEP_CASES]
    if plot_dir is not None:
        save_demo_figures(plot_dir)
    print("\n" + ("all cases agree" if all(results) else "some cases disagree"))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
