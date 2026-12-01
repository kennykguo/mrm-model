# Integrate the junction capacitance over the two drive voltages.
from __future__ import annotations

import numpy as np
from numba import njit
from numpy.typing import ArrayLike, NDArray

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
# cum_q (G,) holds Q at the grid nodes from `physics_integrated_charge_table`.
# for |V_hi - V_lo| <= 1e-9 V, use f L c'(mid).
# this computes the quantity in electrical.physics_effective_swing_capacitance_row through two charge lookups.
# the segment-walking implementation agrees to 1e-12 relative.
# axes - N = rings, G = voltage grid nodes.
@njit(cache=True, _nrt=False)
def physics_swing_capacitance_row(
    v_lo: NDArray[np.float64],  # v_lo = V_lo (V) - low drive reverse bias - type float64 ndarray, shape (N,)
    v_hi: NDArray[np.float64],  # v_hi = V_hi (V) - high drive reverse bias - type float64 ndarray, shape (N,)
    grid: NDArray[np.float64],  # grid = V_g (V) - reverse-bias grid nodes - type float64 ndarray, shape (G,)
    c_col: NDArray[np.float64],  # c_col = c (F/m) - junction capacitance per unit active length - type float64 ndarray, shape (G,)
    cum_q: NDArray[np.float64],  # cum_q = Q (C/m) - integrated charge per length at the bias nodes - type float64 ndarray, shape (G,)
    fill: NDArray[np.float64],  # fill = f (1) - junction coverage fraction - type float64 ndarray, length one or N
    length_m: NDArray[np.float64],  # length_m = L (m) - ring circumference - type float64 ndarray, length one or N
    out_c_eff: NDArray[np.float64],  # out_c_eff = C_eff (F) - destination for charge-equivalent swing capacitance - type float64 ndarray, shape (N,)
) -> None:  # return = None (1) - writes one capacitance per ring - type None
    # g counts nodes in the shared voltage grid.
    g = grid.shape[0]
    # integrate each ring over its own voltage swing.
    for n in range(out_c_eff.shape[0]):
        lo = v_lo[n]
        hi = v_hi[n]
        # junction fill fraction times circumference gives the active length in metres.
        fl = fill[electrical.helper_shared_axis_index(fill, n)] * length_m[electrical.helper_shared_axis_index(length_m, n)]
        # a resolved voltage swing measures average capacitance as transferred charge divided by voltage change.
        if abs(hi - lo) > 1e-9:
            # scale charge per metre by active length and divide by the signed swing.
            out_c_eff[n] = fl * (_physics_charge_at_voltage(hi, grid, c_col, cum_q, g)
                                 - _physics_charge_at_voltage(lo, grid, c_col, cum_q, g)) / (hi - lo)
        # a vanishing swing approaches the local differential capacitance.
        else:
            # sample the midpoint to avoid subtracting nearly identical integrated charges.
            cp, _ = electrical.helper_interpolate_voltage_column(0.5 * (lo + hi), grid, c_col)
            # multiply the differential capacitance per metre by the active junction length.
            out_c_eff[n] = fl * cp


# return integrated charge Q(x) (C/m) from grid[0] to reverse bias x (V).
# col (G,) holds piecewise-linear capacitance per length (F/m).
# cum (G,) holds charge at the grid nodes.
# outside the grid, hold the endpoint capacitance constant.
# axes - G = voltage grid nodes.
@njit(cache=True, inline="always")
def _physics_charge_at_voltage(
    x: float,  # x = x (V) - requested reverse voltage - type float
    grid: NDArray[np.float64],  # grid = V_g (V) - reverse-bias grid nodes - type float64 ndarray, shape (G,)
    col: NDArray[np.float64],  # col = c (F/m) - capacitance per unit length at each node - type float64 ndarray, shape (G,)
    cum: NDArray[np.float64],  # cum = Q (C/m) - integrated charge per length at each node - type float64 ndarray, shape (G,)
    g: int,  # g = g (1) - grid node count - type int
) -> float:  # return = Q(x) (C/m) - integrated charge per active length relative to the first grid voltage - type float
    # below the first node, the constant endpoint capacitance makes charge linear in voltage.
    if x <= grid[0]:
        # the first grid node defines zero integrated charge.
        return col[0] * (x - grid[0])
    # above the last node, retain its accumulated charge and extend with its endpoint capacitance.
    if x >= grid[g - 1]:
        # the last capacitance sets the additional charge per volt.
        return cum[g - 1] + col[g - 1] * (x - grid[g - 1])
    # j is the left index of the interval containing the requested voltage.
    j = _as_unsigned_array_index(
        electrical.helper_voltage_interval_index(x, grid)
    )  # np.searchsorted(grid, x) - 1, without the binary search
    gj = grid[j]
    # h is the full interval width in volts.
    h = grid[j + _as_unsigned_array_index(1)] - gj
    # d is the voltage span from the left node to the requested voltage.
    d = x - gj
    cj = col[j]
    # the partial trapezoid adds voltage span times mean capacitance to the left-node charge.
    return cum[j] + d * (cj + 0.5 * (d / h) * (col[j + _as_unsigned_array_index(1)] - cj))


# return integrated charge cum_q (Bt, G) (C/m) at each bias-grid node.
# c_tab (Bt, G) holds capacitance per length (F/m), linear between grid nodes (V).
# integrate from grid[0] with the trapezoid rule, which is exact for each linear segment.
# axes - B = capacitance tables, G = reverse-bias grid nodes.
def physics_integrated_charge_table(
    grid: ArrayLike,  # grid = V_g (V) - reverse-bias grid - type array-like, shape (G,)
    c_tab: ArrayLike,  # c_tab = c (F/m) - tabulated junction capacitance per active length - type array-like, shape (B, G)
) -> NDArray[np.float64]:  # return = Q (C/m) - charge per unit length relative to the first voltage - type float64 ndarray, shape (B, G)
    # c is capacitance per metre and g is the voltage grid.
    c = np.asarray(c_tab, float)
    g = np.asarray(grid, float)
    # the exact integral on a linear segment is its voltage width times its mean endpoint capacitance.
    seg = 0.5 * (c[:, 1:] + c[:, :-1]) * np.diff(g)[None, :]
    out = np.zeros_like(c)
    # sum segment charges from the first grid voltage, where integrated charge is zero.
    out[:, 1:] = np.cumsum(seg, axis=1)
    return np.ascontiguousarray(out)
