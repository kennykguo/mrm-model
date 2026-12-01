# Integrate the junction capacitance over the two drive voltages.
from __future__ import annotations

import numpy as np
from numba import njit

from mrm.plant import electrical
from mrm.sim.tick.layout import (
    _as_unsigned_array_index,
)


# write each ring's charge-equivalent NRZ swing capacitance (F) into out_c_eff (N,).
# C_eff = f L (Q(V_hi) - Q(V_lo)) / (V_hi - V_lo)
# f is the junction fill fraction (1).
# L is the ring length (m).
# V_lo and V_hi are reverse voltages (V).
# Q(V) (C/m) integrates capacitance per length c'(V) (F/m) from grid[0] to V.
# c' is piecewise linear on the bias grid and constant beyond its ends.
# cum_q (G,) holds Q at the grid nodes from `cumulative_capacitance`.
# for |V_hi - V_lo| <= 1e-9 V, use f L c'(mid).
# this computes the quantity in electrical.physics_effective_swing_capacitance_row through two charge lookups.
# the segment-walking implementation agrees to 1e-12 relative.
@njit(cache=True, _nrt=False)
def swing_capacitance_row(v_lo, v_hi, grid, c_col, cum_q, fill, length_m, out_c_eff):
    g = grid.shape[0]
    for n in range(out_c_eff.shape[0]):
        lo = v_lo[n]
        hi = v_hi[n]
        fl = fill[electrical.helper_shared_axis_index(fill, n)] * length_m[electrical.helper_shared_axis_index(length_m, n)]
        if abs(hi - lo) > 1e-9:
            out_c_eff[n] = fl * (_charge_at(hi, grid, c_col, cum_q, g)
                                 - _charge_at(lo, grid, c_col, cum_q, g)) / (hi - lo)
        else:
            cp, _ = electrical.helper_interpolate_voltage_column(0.5 * (lo + hi), grid, c_col)
            out_c_eff[n] = fl * cp


# return integrated charge Q(x) (C/m) from grid[0] to reverse bias x (V).
# col (G,) holds piecewise-linear capacitance per length (F/m).
# cum (G,) holds charge at the grid nodes.
# outside the grid, hold the endpoint capacitance constant.
@njit(cache=True, inline="always")
def _charge_at(x, grid, col, cum, g):
    if x <= grid[0]:
        return col[0] * (x - grid[0])
    if x >= grid[g - 1]:
        return cum[g - 1] + col[g - 1] * (x - grid[g - 1])
    j = _as_unsigned_array_index(
        electrical.helper_voltage_interval_index(x, grid)
    )  # np.searchsorted(grid, x) - 1, without the binary search
    gj = grid[j]
    h = grid[j + _as_unsigned_array_index(1)] - gj
    d = x - gj
    cj = col[j]
    return cum[j] + d * (cj + 0.5 * (d / h) * (col[j + _as_unsigned_array_index(1)] - cj))


# return integrated charge cum_q (Bt, G) (C/m) at each bias-grid node.
# c_tab (Bt, G) holds capacitance per length (F/m), linear between grid nodes (V).
# integrate from grid[0] with the trapezoid rule, which is exact for each linear segment.
def cumulative_capacitance(grid, c_tab):
    c = np.asarray(c_tab, float)
    g = np.asarray(grid, float)
    seg = 0.5 * (c[:, 1:] + c[:, :-1]) * np.diff(g)[None, :]
    out = np.zeros_like(c)
    out[:, 1:] = np.cumsum(seg, axis=1)
    return np.ascontiguousarray(out)
