# Prepare reusable input arrays for steady-state bench measurements.
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mrm.params.realization.properties import PlantParams
from mrm.plant import electrical, phase, thermal
from mrm.plant.sensing import MonitorHw


# Give a compiled bench kernel a writable C-contiguous copy with the requested shape.
def _helper_writeable_full(
    x: ArrayLike,  # x = values (input units) - scalar or array to repeat across measurement points - type ArrayLike
    shape: tuple[int, ...],  # shape = extents (entries) - target dimensions for the compiled kernel - type tuple[int, ...]
) -> NDArray[np.float64]:  # return = buffer (input units) - independent writable array with the requested shape - type float64 ndarray, broadcast input shape
    # Broadcast views can share memory or be read-only. Copy after broadcasting so every output entry owns a slot.
    return np.array(np.broadcast_to(np.asarray(x, dtype=float), shape), dtype=np.float64, order="C")


# Locate a smooth peak between equally spaced samples using a parabola through the largest sample and its neighbors.
# axes - M = samples along the sweep.
def _helper_refine_argmax(
    y: NDArray[np.float64],  # y = response (response units) - measured response on a uniformly spaced sweep - type float64 ndarray, shape (M,)
    i: int,  # i = peak (samples) - integer index of the sampled maximum - type int scalar
) -> float:  # return = location (samples) - peak position in fractional sample indices - type float scalar
    # Interpolation needs a finite neighbor on each side of the maximum.
    if i <= 0 or i >= len(y) - 1 or not np.all(np.isfinite(y[i - 1:i + 2])):
        return float(i)
    # Treat the neighboring samples as positions minus one and plus one relative to the center.
    y0, y1, y2 = y[i - 1], y[i], y[i + 1]
    # The second difference is twice the quadratic coefficient when the sample spacing is one index.
    den = y0 - 2.0 * y1 + y2
    # A flat or convex fit has no unique maximum between these samples.
    if den >= 0:
        return float(i)
    # The vertex is the center index minus the centered first difference divided by the second difference.
    return float(i + 0.5 * (y0 - y2) / den)


# Pack a realized bank once so each ring and voltage point reads the same physical device.
def _cache_plant(
    pp: PlantParams,  # pp = bank (mixed units) - realized device parameters shared by the bench sweep - type PlantParams
) -> dict:  # return = cache (mixed units) - optical phase tables, DC thermal gains, heater and monitor hardware - type dict
    existing = getattr(pp, "_replica_cache", None)
    # The parameter bank identifies the realization, including any random draws made for it.
    if existing is not None:
        return existing
    # The steady-state bench uses the plant's optical tables and the sum of its thermal lag gains in K/W.
    cache = {"phase": phase.PhaseParams.packing_ring_phase_parameters(pp), "dc": thermal.physics_thermal_dc_gain(pp.thermal.system),
             "heater": electrical.HeaterDriverParams.assembly_driver_from_plant(pp), "monitor": MonitorHw.assembly_monitor_from_plant(pp)}
    # The bank is a frozen record. The cache stores only quantities computed from its existing inputs.
    try:
        object.__setattr__(pp, "_replica_cache", cache)
    except (AttributeError, TypeError):
        # A slotted bank can still supply the computed inputs for this measurement.
        return cache
    return cache
