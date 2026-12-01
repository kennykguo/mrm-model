# Cache the physical inputs and prepare arrays for repeated single-ring measurements.
from __future__ import annotations

import numpy as np
from mrm.plant import electrical
from mrm.plant import phase
from mrm.plant import thermal


# a writeable C-contiguous float64 copy of x broadcast to shape.
def _helper_writeable_full(
    x,
    shape,
) -> np.ndarray:
    return np.array(np.broadcast_to(np.asarray(x, dtype=float), shape), dtype=np.float64, order="C")


# Fractional index of the maximum by a parabola through the three samples around i.
def _helper_refine_argmax(
    x,
    y,
    i,
) -> float:
    if i <= 0 or i >= len(y) - 1 or not np.all(np.isfinite(y[i - 1:i + 2])):
        return float(i)
    y0, y1, y2 = y[i - 1], y[i], y[i + 1]
    den = y0 - 2.0 * y1 + y2
    if den >= 0:
        return float(i)
    return float(i + 0.5 * (y0 - y2) / den)


# cache plant objects on pp for reuse by StaticRing instances.
# phase holds PhaseParams rows.
# dc holds thermal gains (B, O, S) in K/W, with axes for world, observer and source.
# heater holds HeaterDriverParams.
# monitor holds MonitorHw.
def _cache_plant(pp) -> dict:
    cache = getattr(pp, "_replica_cache", None)
    if cache is not None:
        return cache
    from mrm.plant.sensing import MonitorHw
    cache = {"phase": phase.PhaseParams.packing_ring_phase_parameters(pp), "dc": thermal.physics_thermal_dc_gain(pp.thermal.system),
             "heater": electrical.HeaterDriverParams.assembly_driver_from_plant(pp), "monitor": MonitorHw.assembly_monitor_from_plant(pp)}
    try:
        object.__setattr__(pp, "_replica_cache", cache)
    except Exception:                                    # pragma: no cover - frozen without __dict__
        pass
    return cache
