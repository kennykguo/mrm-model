# run the plant in time and organize experiments around those runs.
# start with runner.run for one batch run or a static locked-state survey.
# kernel_ref.ReferenceEngine.step shows one tick in readable NumPy code.
# state_spec defines packed arrays and row meanings.
# kernel._physics_advance_world_steps is the compiled tick loop.
# metrics tracks performance without full traces.
# experiment loads YAML cases and writes results.
# manifest handles provenance, stored arrays, and reproduction checks.
# cli exposes the experiment commands.
# vectors records controller I/O for exact replay.
# bridge connects an external controller at control edges.
# submodules load on use.
# record_vectors is a lazy export so importing this package does not load the recorder and its dependencies.
# see docs/ENGINE.md for the engine guide.


from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from types import ModuleType

__all__ = ["record_vectors"]


# expose the vector writer on first access so simulations can start without loading file exporters.
def __getattr__(
    name: str,  # name = attribute (1) - missing attribute requested from mrm.sim - type str scalar
) -> Callable[..., dict[str, Path]] | ModuleType:  # return = export (1) - experiment API module or vector writer - type callable or module
    # the public run signature names experiment types without loading the engine until it is needed.
    if name == "experiment":
        return import_module("mrm.sim.experiment")
    # the recorder has an independent on-demand import.
    if name == "record_vectors":
        from mrm.sim.vectors import record_vectors
        # hand the caller the original writer, including its keyword arguments.
        return record_vectors
    # AttributeError preserves Python's normal module lookup behavior.
    raise AttributeError(f"module 'mrm.sim' has no attribute {name!r}")
