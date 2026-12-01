# Share ring parameters, combine bank heating and propagate the probe through the optical bus.
from __future__ import annotations

import math
import numpy as np

from mrm.validation.measurements.buffers import _cache_plant
from mrm.validation.measurements.static_ring import StaticRing


# return N x N DC thermal gain matrices for world b in K/W.
# Keys use source then observer, as in StaticRing.z.
# sources are h for heater, o for waveguide absorption, j for junction and d for driver.
# observers are r for ring, h for heater resistor and p for monitor PD.
# the PD matrices are zero if the system has no PD observer.
# Element [i, j] maps source ring j to observer ring i.
# off-diagonal elements are crosstalk.
def physics_bank_gains(
    pp,
    b: int = 0,
) -> dict:
    sysm = pp.thermal.system
    G = _cache_plant(pp)["dc"][b]
    N = int(pp.n_rings)
    obs = {"r": sysm.ring_obs, "h": sysm.heater_obs, "p": sysm.pd_obs}
    src = {"h": sysm.heater_src, "o": sysm.wg_src, "j": sysm.junction_src, "d": sysm.driver_src}
    out = {}
    for src_key, src_idx in src.items():
        for obs_key, obs_idx in obs.items():
            m = np.zeros((N, N))
            if src_idx.size and obs_idx.size:
                for i in range(N):
                    for j in range(N):
                        if obs_idx[i] >= 0 and src_idx[j] >= 0:
                            m[i, j] = G[obs_idx[i], src_idx[j]]
            out[src_key + obs_key] = m
    return out


# power transmission of the bus segment between consecutive rings - exp(-bus_loss x spacing).
# bus_loss in 1/m (laser.bus_loss_per_m), spacing in m (layout.ring_spacing_on_bus_m).
# the plant's bus walk uses the same factor (phase.physics_bus_segment_power_transmission).
# returns 1 when the spacing is not given.
def _physics_bus_segment_t2(
    pp,
    b: int = 0,
) -> float:
    spacing_m = getattr(pp.layout, "ring_spacing_on_bus_m", None)
    if spacing_m is None:
        return 1.0
    spacing_m = float(np.asarray(spacing_m, dtype=float).reshape(-1)[0])
    loss_per_m = np.asarray(pp.laser.bus_loss_per_m, dtype=float).reshape(-1)
    loss_per_m = float(loss_per_m[b if loss_per_m.size > 1 else 0])
    return (float(math.exp(-loss_per_m * spacing_m)) if math.isfinite(spacing_m) and math.isfinite(loss_per_m)
            else 1.0)


# Line powers (W) at the input of every ring of world b, (N, L).
# a single forward pass along `layout.bus_order`, with no reflections, as the plant's bus pass.
# it starts from the chip-input powers (`p_chip_w` (L,) or the preset's).
# each upstream ring multiplies the lines by its level-averaged through transmission at its temperature `t_ring_k` (N,) in K, and each bus segment by its loss.
# Junction levels - (v_lo, v_hi) per ring (N,) in V, or the NRZ levels at `bias_v` - v_hi None everywhere is CW.
def physics_bus_line_powers(
    pp,
    b: int,
    t_ring_k,
    *,
    bias_v: float | None = None,
    v_lo=None,
    v_hi=None,
    rho: float = 0.5,  # rho = rho (1) - probability of a one - type float scalar
    p_chip_w=None,
) -> np.ndarray:
    N = int(pp.n_rings)
    t = np.asarray(t_ring_k, dtype=float).reshape(-1)
    rings = [StaticRing(pp, b=b, n=n) for n in range(N)]
    p_at = (rings[0].p_lines_w.copy() if p_chip_w is None else
            np.array(np.broadcast_to(np.asarray(p_chip_w, dtype=float), rings[0].p_lines_w.shape)))
    seg_t2 = _physics_bus_segment_t2(pp, b)
    out = np.zeros((N, p_at.size))
    for q, n in enumerate(np.asarray(pp.layout.bus_order, dtype=np.int64).reshape(-1)):
        if q > 0:
            p_at = p_at * seg_t2
        out[n] = p_at
        ring = rings[n]
        if bias_v is not None:
            lo, hi = ring.physics_nrz_levels(bias_v)
        else:
            lo = 0.0 if v_lo is None else float(np.asarray(v_lo, dtype=float).reshape(-1)[n])
            hi = None if v_hi is None else float(np.asarray(v_hi, dtype=float).reshape(-1)[n])
        o = ring.physics_optics(ring.lam_lines, [t[n]], None, lo, hi)
        rho_ = 0.0 if hi is None else float(rho)
        p_at = p_at * (rho_ * o["thru1"][0] + (1.0 - rho_) * o["thru0"][0])
    return out
