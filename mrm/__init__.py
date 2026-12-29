# simulate a bank of silicon microring modulators and its lock controller.
# the plant combines ring optics, heat flow, heaters, converters, laser lines, and disturbances.
# the controller receives measured converter codes and returns actuator codes.
# true temperature, detuning, and power are reserved for scoring.
# run an experiment from the repository root —
# .venv/bin/python tools/memguard.py -- .venv/bin/mrm run experiments/study-steady-pi-lock.yaml
# or call `mrm.io_run_experiment('experiments/study-steady-pi-lock.yaml')`.
# terms used throughout the package —
# world — one sampled device.
# B worlds run in a batch.
# lightmatter_2026_eight_ring_transmitter — the default eight-ring O-band preset.
# LIGHTMATTER_2025 and LIGHTMATTER_2026 name generations.
# tick — the integer plant time step, 1 us by default.
# substep — one thermal and optical update per tick for experiments.
# edge — a tick when the controller runs.
# Truth — the actual plant state, hidden from ordinary controllers.
# relOMA — optical modulation amplitude divided by input power.
# oracle — an ideal stable operating point used as a performance reference.
# units.py and materials.py define physical inputs.
# params/ loads presets and samples device arrays.
# plant/ supplies physics.
# core/ defines timing, I/O, and random streams.
# scenarios/ supplies disturbances.
# control/ defines the controller API and baselines.
# sim/ runs experiments and calculates metrics.
# waveform/ resolves short data-bit dynamics.
# validation/ compares measurements.
# calibration/ fits declared targets.
# params/extraction/ generates offline physics data.
# data/ stores those inputs.
# cli.py connects the commands.
# for the physical signal path, start with control/api.py, plant/optics.py, plant/phase.py, plant/selfheat.py and thermal.py, then sensing.py.
# sim/kernel_ref.py shows one tick in NumPy.
# sim/runner.py closes the loop.
# docs/learn/6-A-WORKED-EXPERIMENT.md follows a saved trace back to its inputs.
from __future__ import annotations

from collections.abc import Callable

__version__ = "0.1.0"
__all__ = ["io_run_experiment", "__version__"]


# Load the experiment engine when Python first requests the public run function.
def __getattr__(
    name: str,  # name = attribute (1) - missing name requested from the mrm package - type str scalar
) -> Callable:  # return = run (1) - the experiment entry point - type callable
    # Most imports only need one part of the model. Running an experiment needs the planner and its writers.
    if name == "io_run_experiment":
        from mrm.sim.experiment import io_run_experiment
        # Return the function itself so both import paths have the same signature and implementation.
        return io_run_experiment
    # AttributeError lets Python continue looking for a package submodule or report the unknown attribute.
    raise AttributeError(f"module 'mrm' has no attribute {name!r}")
