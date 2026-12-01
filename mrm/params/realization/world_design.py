# Build the probability ranks for a Latin-hypercube experiment or a prescribed sensitivity study.
from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np
from numpy.typing import NDArray
from scipy.stats import qmc

LHS_CLIP = 1e-12
_DESIGN: ContextVar[NDArray[np.float64] | None] = ContextVar("mrm_world_design", default=None)


# Use specified probability ranks while the calling experiment constructs its worlds.
# axes - B = number of worlds, D = number of uncertainty entries in sorted name order.
@contextmanager
def assembly_use_world_design(
    ranks: NDArray[np.float64],  # ranks = U (1) - requested probability for each world and uncertainty entry - type float64 ndarray, shape (B, D)
) -> Iterator[None]:  # return = context (1) - supply this design to device draws in the current execution context - type Iterator[None]
    # Copy the design so later edits to the caller's array cannot alter a running experiment.
    design = np.array(ranks, dtype=float, copy=True)
    # Rows identify worlds and columns identify physical uncertainty entries.
    if design.ndim != 2:
        raise ValueError("world design must have shape (worlds, uncertainty entries)")
    # Each entry is a percentile of its physical distribution, including the limiting endpoints.
    if not np.all(np.isfinite(design) & (design >= 0) & (design <= 1)):
        raise ValueError("world design probabilities must be finite and lie in [0, 1]")
    token = _DESIGN.set(design)
    # A nested study can replace its parent's design without changing an independent experiment.
    try:
        yield
    finally:
        # Restore the enclosing design even when a simulation or its validation fails.
        _DESIGN.reset(token)


# Assign one stratified probability column to each named uncertainty entry in the experiment.
def assembly_latin_hypercube_columns(
    names: Sequence[str],  # names = entries (1) - ordered device uncertainties for the columns of the design - type Sequence[str]
    worlds: int,  # worlds = B (worlds) - number of devices evaluated together - type int scalar
    seed: int,  # seed = first (1) - uncertainty seed of the first world in this design - type int scalar
) -> dict[str, NDArray[np.float64]]:  # return = columns (1) - one vector of probability ranks of length worlds per entry - type dict
    design = _DESIGN.get()
    # Ordinary Latin hypercube experiments stratify each input over all worlds in this batch.
    if design is None:
        design = qmc.LatinHypercube(d=len(names), seed=seed).random(worlds)
    # Matching both axes prevents a sensitivity study from assigning a parameter's ranks to the wrong worlds.
    elif design.shape != (worlds, len(names)):
        raise RuntimeError(f"world design has {design.shape[0]} rows and {design.shape[1]} columns, "
                           f"this batch needs {worlds} rows and {len(names)} columns")
    # Inverse distribution functions can be infinite at a boundary. Apply the same interior ranks during validation.
    ranks = np.clip(design, LHS_CLIP, 1 - LHS_CLIP)
    return {name: ranks[:, index] for index, name in enumerate(names)}
