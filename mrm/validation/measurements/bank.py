# Share ring parameters, combine bank heating and propagate the probe through the optical bus.
from __future__ import annotations

import math
import numpy as np
from numpy.typing import ArrayLike
from mrm.params.realization.properties import PlantParams

from mrm.validation.measurements.buffers import _cache_plant
from mrm.validation.measurements.static_ring import StaticRing


# return N x N DC thermal gain matrices for world b in K/W.
# Keys use source then observer, as in StaticRing.z.
# sources are h for heater, o for waveguide absorption, j for junction and d for driver.
# observers are r for ring, h for heater resistor and p for monitor PD.
# the PD matrices are zero if the system has no PD observer.
# Element [i, j] maps source ring j to observer ring i.
# off-diagonal elements are crosstalk.
# axes - N = rings.
def physics_bank_gains(
    pp: PlantParams,  # pp = bank (mixed units) - realized device parameters whose thermal system couples the rings - type PlantParams
    b: int = 0,  # b = world (1) - device realization selected for the gains - type int scalar
) -> dict:  # return = Z (K/W) - DC gain matrices keyed by source then observer letter - type dict of float64 ndarray, each shape (N, N)
    sysm = pp.thermal.system
    # G is world b's DC thermal gain matrix in K/W, with observers as rows and sources as columns.
    G = _cache_plant(pp)["dc"][b]
    N = int(pp.n_rings)
    obs = {"r": sysm.ring_obs, "h": sysm.heater_obs, "p": sysm.pd_obs}
    src = {"h": sysm.heater_src, "o": sysm.wg_src, "j": sysm.junction_src, "d": sysm.driver_src}
    out = {}
    # every source and observer pair gives one ring-to-ring matrix.
    for src_key, src_idx in src.items():
        # each observer reads the same source through a different row of the gain matrix.
        for obs_key, obs_idx in obs.items():
            # m is the ring-to-ring gain matrix in K/W for this source and observer pair.
            m = np.zeros((N, N))
            # a system without this source or observer keeps a zero matrix.
            if src_idx.size and obs_idx.size:
                # element [i, j] maps source ring j to observer ring i.
                for i in range(N):
                    # off-diagonal elements are crosstalk between rings.
                    for j in range(N):
                        # a negative index marks an absent terminal, which has no modeled path and keeps zero gain.
                        if obs_idx[i] >= 0 and src_idx[j] >= 0:
                            m[i, j] = G[obs_idx[i], src_idx[j]]
            # the key joins the source letter and the observer letter, as in StaticRing.z.
            out[src_key + obs_key] = m
    return out


# power transmission of the bus segment between consecutive rings - exp(-bus_loss x spacing).
# bus_loss in 1/m (laser.bus_loss_per_m), spacing in m (layout.ring_spacing_on_bus_m).
# the plant's bus walk uses the same factor (phase.physics_bus_segment_power_transmission).
# returns 1 when the spacing is not given.
def _physics_bus_segment_t2(
    pp: PlantParams,  # pp = bank (mixed units) - realized layout spacing and laser bus loss - type PlantParams
    b: int = 0,  # b = world (1) - device realization whose bus loss is used - type int scalar
) -> float:  # return = T2 (1) - power transmission of one bus segment between consecutive rings - type float scalar
    spacing_m = getattr(pp.layout, "ring_spacing_on_bus_m", None)
    # without a spacing the segment transmits all power.
    if spacing_m is None:
        return 1.0
    spacing_m = float(np.asarray(spacing_m, dtype=float).reshape(-1)[0])
    loss_per_m = np.asarray(pp.laser.bus_loss_per_m, dtype=float).reshape(-1)
    # a single loss value is shared by every world.
    loss_per_m = float(loss_per_m[b if loss_per_m.size > 1 else 0])
    # power transmission exp(-bus_loss x spacing) - a non-finite spacing or loss is treated as not given and returns 1.
    return (float(math.exp(-loss_per_m * spacing_m)) if math.isfinite(spacing_m) and math.isfinite(loss_per_m)
            else 1.0)


# Line powers (W) at the input of every ring of world b, (N, L).
# a single forward pass along `layout.bus_order`, with no reflections, as the plant's bus pass.
# it starts from the chip-input powers (`p_chip_w` (L,) or the preset's).
# each upstream ring multiplies the lines by its level-averaged through transmission at its temperature `t_ring_k` (N,) in K, and each bus segment by its loss.
# Junction levels - (v_lo, v_hi) per ring (N,) in V, or the NRZ levels at `bias_v` - v_hi None everywhere is CW.
# axes - N = rings, L = laser lines.
def physics_bus_line_powers(
    pp: PlantParams,  # pp = bank (mixed units) - realized rings, layout and laser lines - type PlantParams
    b: int,  # b = world (1) - device realization whose bus is walked - type int scalar
    t_ring_k: ArrayLike,  # t_ring_k = T_ring (K) - temperature of each ring - type array-like, shape (N,)
    *,
    bias_v: float | None = None,  # bias_v = V_bias (V) - DC bias whose NRZ levels drive every ring, or None to use v_lo and v_hi - type float | None
    v_lo: ArrayLike | None = None,  # v_lo = V_0 (V) - level-0 reverse bias of each ring, or None for 0 V - type array-like, shape (N,), or None
    v_hi: ArrayLike | None = None,  # v_hi = V_1 (V) - level-1 reverse bias of each ring, or None everywhere for CW - type array-like, shape (N,), or None
    rho: float = 0.5,  # rho = rho (1) - probability of a one - type float scalar
    p_chip_w: ArrayLike | None = None,  # p_chip_w = P_chip (W) - chip-input power of each line, or None for the preset's - type array-like, shape (L,), or None
) -> np.ndarray:  # return = P_lines (W) - line powers at the input of every ring - type float64 ndarray, shape (N, L)
    N = int(pp.n_rings)
    # t is the temperature of each ring in K.
    t = np.asarray(t_ring_k, dtype=float).reshape(-1)
    rings = [StaticRing(pp, b=b, n=n) for n in range(N)]
    # start from the chip-input powers - the preset's unless p_chip_w is given.
    p_at = (rings[0].p_lines_w.copy() if p_chip_w is None else
            np.array(np.broadcast_to(np.asarray(p_chip_w, dtype=float), rings[0].p_lines_w.shape)))
    seg_t2 = _physics_bus_segment_t2(pp, b)
    out = np.zeros((N, p_at.size))
    # a single forward pass along layout.bus_order, with no reflections.
    for q, n in enumerate(np.asarray(pp.layout.bus_order, dtype=np.int64).reshape(-1)):
        # the first ring on the bus sees the chip-input powers.
        if q > 0:
            # each later bus segment multiplies the line powers by its transmission.
            p_at = p_at * seg_t2
        out[n] = p_at
        ring = rings[n]
        # a bias selects the NRZ levels at that bias.
        if bias_v is not None:
            lo, hi = ring.physics_nrz_levels(bias_v)
        else:
            # otherwise use the given level-0 bias of this ring - None means 0 V.
            lo = 0.0 if v_lo is None else float(np.asarray(v_lo, dtype=float).reshape(-1)[n])
            # v_hi None everywhere is CW.
            hi = None if v_hi is None else float(np.asarray(v_hi, dtype=float).reshape(-1)[n])
        # o is this ring's optics for every line at its temperature and junction levels.
        o = ring.physics_optics(ring.lam_lines, [t[n]], None, lo, hi)
        # CW has no level 1, so its probability is zero.
        rho_ = 0.0 if hi is None else float(rho)
        # the ring multiplies the lines by its level-averaged through transmission rho T1 + (1 - rho) T0.
        p_at = p_at * (rho_ * o["thru1"][0] + (1.0 - rho_) * o["thru0"][0])
    return out
