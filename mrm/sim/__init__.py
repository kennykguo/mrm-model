# run the plant in time and organize experiments around those runs.
# start with runner.physics_run_scenario for one batch run or a static locked-state survey.
# kernel_ref.ReferenceEngine.physics_advance_one_tick shows one tick in readable NumPy code.
# state_spec defines packed arrays and row meanings.
# kernel._physics_advance_world_steps is the compiled tick loop.
# metrics tracks performance without full traces.
# experiment loads YAML cases and writes results.
# manifest handles provenance, stored arrays, and reproduction checks.
# cli exposes the experiment commands.
# vectors records controller I/O for exact replay.
# bridge connects an external controller at control edges.
# submodules load on use.
# io_save_vectors is a lazy export so importing this package does not load the recorder and its dependencies.
# see docs/reference/HOW-A-RUN-WORKS.md for the engine guide.


from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from types import ModuleType

__all__ = ["io_save_vectors"]


# expose the vector writer on first access so simulations can start without loading file exporters.
def __getattr__(
    name: str,  # name = attribute (1) - missing attribute requested from mrm.sim - type str scalar
) -> Callable[..., dict[str, Path]] | ModuleType:  # return = export (1) - experiment API module or vector writer - type callable or module
    # the public run signature names experiment types without loading the engine until it is needed.
    if name == "experiment":
        return import_module("mrm.sim.experiment")
    # the recorder has an independent on-demand import.
    if name == "io_save_vectors":
        from mrm.sim.vectors import io_save_vectors
        # hand the caller the original writer, including its keyword arguments.
        return io_save_vectors
    # AttributeError preserves Python's normal module lookup behavior.
    raise AttributeError(f"module 'mrm.sim' has no attribute {name!r}")
