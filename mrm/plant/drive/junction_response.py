# Evaluate both data levels, the junction capacitance and the heat caused by switching.
from __future__ import annotations

from numpy.typing import NDArray
import math
from numba import njit
import numpy as np
from mrm.plant.drive.constants import (
    FLAG_FORWARD_CLIP, FLAG_GRID_CLIP, LEVELS_ONE_SIDED, _as_unsigned_array_index,
)
from mrm.plant.drive.registers import (
    helper_shared_axis_index,
)


# NRZ levels
# Junction reverse voltage of the two NRZ levels for one world (forward bias is negative).
# mode LEVELS_CENTERED -  V_lo = V_bias - Vpp/2, V_hi = V_bias + Vpp/2
# mode LEVELS_ONE_SIDED - V_lo = V_bias - Vpp,   V_hi = V_bias           (bias on one terminal, rail-to-rail driver 0..Vpp on the other)
# Levels below v_floor (the forward end of the junction grid, -0.5 V) are clamped there with FLAG_FORWARD_CLIP - the depletion law excludes forward conduction.
# Levels above v_ceil are clamped with FLAG_GRID_CLIP.
# units V.
# v_bias, swing_vpp (Nx,) - outputs (N,) - flags OR-ed into out_flags.
# axes - N = rings or lanes.
@njit(cache=True, _nrt=False)
def physics_binary_voltage_levels_row(
    v_bias: NDArray[np.float64],  # v_bias = V_bias (V) - DC reverse bias - type float64 ndarray, shape (1|N,)
    swing_vpp: NDArray[np.float64],  # swing_vpp = V_pp (V) - peak-to-peak data swing - type float64 ndarray, shape (1|N,)
    mode: int,  # mode = mode (1) - centered or one-sided voltage levels - type int scalar
    v_floor: float,  # v_floor = V_rail (V) - permitted junction voltage rail - type float scalar
    v_ceil: float,  # v_ceil = V_rail (V) - permitted junction voltage rail - type float scalar
    out_lo: NDArray[np.float64],  # out_lo = V_0 (V) - low reverse-bias data voltage - type float64 ndarray, shape (N,)
    out_hi: NDArray[np.float64],  # out_hi = V_1 (V) - high reverse-bias data voltage - type float64 ndarray, shape (N,)
    out_flags: NDArray[np.int8],  # out_flags = flags (1) - per-ring hardware limit or clipping bits - type int8 ndarray, shape (N,)
) -> (
    None  # return = None - write both data voltages and rail flags - type None
):
    # each ring has its own bias and modulation swing.
    for n in range(out_lo.shape[0]):
        bias_v = v_bias[helper_shared_axis_index(v_bias, n)]
        swing_v = swing_vpp[helper_shared_axis_index(swing_vpp, n)]
        if mode == LEVELS_ONE_SIDED:
            # one-sided drive places the high data level at the bias voltage.
            low_voltage_v = bias_v - swing_v
            high_voltage_v = bias_v
        else:
            # symmetric drive places its two levels half a swing on either side of the bias.
            low_voltage_v = bias_v - 0.5 * swing_v
            # level one sits half the peak-to-peak swing above the bias voltage.
            high_voltage_v = bias_v + 0.5 * swing_v
        level_flags = 0
        # clipping the lower data level marks an unreachable requested junction voltage.
        if low_voltage_v < v_floor:
            low_voltage_v = v_floor
            # retain the flag for a level limited by the forward-voltage boundary.
            level_flags |= FLAG_FORWARD_CLIP
        # a bias far below the rail can also clip the nominal high level.
        if high_voltage_v < v_floor:
            high_voltage_v = v_floor
            # retain the flag for a level limited by the forward-voltage boundary.
            level_flags |= FLAG_FORWARD_CLIP
        # bound the high data state at the junction voltage ceiling.
        if high_voltage_v > v_ceil:
            high_voltage_v = v_ceil
            # retain the flag for a level limited by the voltage table boundary.
            level_flags |= FLAG_GRID_CLIP
        # a bias above the ceiling can also clip the lower data level.
        if low_voltage_v > v_ceil:
            low_voltage_v = v_ceil
            # retain the flag for a level limited by the voltage table boundary.
            level_flags |= FLAG_GRID_CLIP
        out_lo[n] = low_voltage_v
        out_hi[n] = high_voltage_v
        # preserve earlier flags when adding voltage rail events.
        out_flags[n] = out_flags[n] | level_flags


# Batched nrz_levels_row - v_bias and swing_vpp (Bx, Nx), outputs (B, N).
# axes - B = simulated worlds, N = rings or lanes.
@njit(cache=True)
def physics_binary_voltage_levels(
    v_bias: NDArray[np.float64],  # v_bias = V_bias (V) - DC reverse bias - type float64 ndarray, shape (1|B,1|N)
    swing_vpp: NDArray[np.float64],  # swing_vpp = V_pp (V) - peak-to-peak data swing - type float64 ndarray, shape (1|B,1|N)
    mode: int,  # mode = mode (1) - centered or one-sided voltage levels - type int scalar
    v_floor: float,  # v_floor = V_rail (V) - permitted junction voltage rail - type float scalar
    v_ceil: float,  # v_ceil = V_rail (V) - permitted junction voltage rail - type float scalar
    out_lo: NDArray[np.float64],  # out_lo = V_0 (V) - low reverse-bias data voltage - type float64 ndarray, shape (B,N)
    out_hi: NDArray[np.float64],  # out_hi = V_1 (V) - high reverse-bias data voltage - type float64 ndarray, shape (B,N)
    out_flags: NDArray[np.int8],  # out_flags = flags (1) - per-ring hardware limit or clipping bits - type int8 ndarray, shape (B,N)
) -> (
    None  # return = None - write both data voltages and rail flags for all devices - type None
):
    # emit both junction levels for each realized device.
    for b in range(out_lo.shape[0]):
        physics_binary_voltage_levels_row(v_bias[helper_shared_axis_index(v_bias, b)], swing_vpp[helper_shared_axis_index(swing_vpp, b)], mode, v_floor, v_ceil,
                       out_lo[b], out_hi[b], out_flags[b])


# junction runtime
# np.searchsorted(grid, x) - 1 for grid[0] < x < grid[-1] on a non-decreasing grid.
# That is the unique j with grid[j] < x <= grid[j + 1].
# the index is guessed from the mean spacing and confirmed by that test (or one step either side) - only if all three fail does it fall back to the binary search.
# on the uniform 10 mV junction grid this gives the same index without the ~9-step search.
# axes - G = voltage grid points.
@njit(cache=True, inline="always")
def helper_voltage_interval_index(
    x: float,  # x = V (V) - junction voltage being evaluated - type float scalar
    grid: NDArray[np.float64],  # grid = V_g (V) - strictly increasing reverse-bias voltage grid - type float64 ndarray, shape (G,)
) -> (
    int  # return = j (1) - lower index of the enclosing voltage interval - type int scalar
):
    g = grid.shape[0]
    # the grid span converts a physical voltage into an initial equally spaced index estimate.
    span = grid[_as_unsigned_array_index(g - 1)] - grid[0]
    j = np.int64(0)
    # only a positive grid span supports that estimate.
    if span > 0.0:
        # scale distance from the first voltage by the inverse average grid spacing.
        u = (x - grid[0]) * ((g - 1) / span)
        # inputs below the first point keep interval zero as the starting guess.
        if u > 0.0:
            # leave room for the upper neighbor of the candidate interval.
            j = np.int64(u) if u < g - 2 else np.int64(g - 2)
    # j >= 0 here, so the unsigned casts below are safe (see _as_unsigned_array_index)
    if grid[_as_unsigned_array_index(j)] < x and x <= grid[_as_unsigned_array_index(j + 1)]:
        return j
    # a slightly compressed cell can put the true bracket one position above the estimate.
    if j + 2 < g and grid[_as_unsigned_array_index(j + 1)] < x and x <= grid[_as_unsigned_array_index(j + 2)]:
        return j + 1
    # a slightly expanded cell can put the true bracket one position below the estimate.
    if j >= 1 and grid[_as_unsigned_array_index(j - 1)] < x and x <= grid[_as_unsigned_array_index(j)]:
        return j - 1
    # binary search handles irregular grids when the nearby candidates do not bracket the voltage.
    return np.int64(np.searchsorted(grid, x) - 1)


# Linear interpolation on an increasing grid - outside it the end value is held.
# returns (value, clipped).
# a NaN input returns (NaN, True), so it is flagged instead of indexing past the end of the grid.
# axes - G = voltage grid points.
@njit(cache=True, _nrt=False)
def helper_interpolate_voltage_column(
    x: float,  # x = V (V) - junction voltage being evaluated - type float scalar
    grid: NDArray[np.float64],  # grid = V_g (V) - strictly increasing reverse-bias voltage grid - type float64 ndarray, shape (G,)
    col: NDArray[np.float64],  # col = y_g (column units) - sampled material property at each grid voltage - type float64 ndarray, shape (G,)
) -> tuple[
    float,  # return[0] = y (column units) - linear or end-held material response - type float scalar
    bool,  # return[1] = clipped (1) - out-of-grid or nonfinite input flag - type bool scalar
]:
    g = grid.shape[0]
    # NaN has no valid table interval so return a flagged nonfinite sample.
    if x != x:
        return (
            np.nan,
            True,
        )
    # hold the first tabulated value at and below the lower endpoint.
    if x <= grid[0]:
        return (
            col[0],
            x < grid[0],
        )
    # hold the last tabulated value at and above the upper endpoint.
    if x >= grid[g - 1]:
        # equality is a valid endpoint while a voltage beyond it counts as clipping.
        return (
            col[g - 1],
            x > grid[g - 1],
        )
    j = helper_voltage_interval_index(x, grid)
    gj = grid[_as_unsigned_array_index(j)]
    # relative distance between adjacent grid voltages supplies the interpolation weight.
    w = (x - gj) / (grid[_as_unsigned_array_index(j + 1)] - gj)
    cj = col[_as_unsigned_array_index(j)]
    return (
        cj + w * (col[_as_unsigned_array_index(j + 1)] - cj),
        False,
    )


# (j, w, clipped) of `_interp_lin` at x - j = -1 outside the grid interior (end value held) and for NaN.
# axes - G = voltage grid points.
@njit(cache=True, inline="always")
def helper_voltage_interpolation_weights(
    x: float,  # x = V (V) - junction voltage being evaluated - type float scalar
    grid: NDArray[np.float64],  # grid = V_g (V) - strictly increasing reverse-bias voltage grid - type float64 ndarray, shape (G,)
) -> tuple[
    int,  # return[0] = j (1) - lower interval index or minus one outside the interior - type int scalar
    float,  # return[1] = w (1) - fraction of the voltage interval - type float scalar
    bool,  # return[2] = clipped (1) - out-of-grid or nonfinite voltage flag - type bool scalar
]:
    g = grid.shape[0]
    # NaN has no interpolation fraction or usable bracket.
    if x != x:
        return (
            np.int64(-1),
            0.0,
            True,
        )
    # mark lower endpoint lookup so every column uses the same clipped voltage.
    if x <= grid[0]:
        return (
            np.int64(-1),
            0.0,
            x < grid[0],
        )
    # mark upper endpoint lookup so every column uses the same clipped voltage.
    if x >= grid[g - 1]:
        # distinguish a valid endpoint from an excursion outside the table.
        return (
            np.int64(-1),
            0.0,
            x > grid[g - 1],
        )
    j = helper_voltage_interval_index(x, grid)
    gj = grid[_as_unsigned_array_index(j)]
    # the same within-cell fraction can be applied to every junction column.
    return (
        j,
        (x - gj) / (grid[_as_unsigned_array_index(j + 1)] - gj),
        False,
    )


# the value of `_interp_lin` at x from its bracket (j, w) of `_interp_bracket`.
# axes - G = voltage grid points.
@njit(cache=True, inline="always")
def helper_interpolate_bracketed_value(
    x: float,  # x = V (V) - junction voltage being evaluated - type float scalar
    j: int,  # j = j (1) - lower interpolation interval or minus one at a held endpoint - type int scalar
    w: float,  # w = w (1) - fraction of the voltage interval - type float scalar
    grid: NDArray[np.float64],  # grid = V_g (V) - strictly increasing reverse-bias voltage grid - type float64 ndarray, shape (G,)
    col: NDArray[np.float64],  # col = y_g (column units) - sampled material property at each grid voltage - type float64 ndarray, shape (G,)
) -> (
    float  # return = y (column units) - property at the requested voltage - type float scalar
):
    # propagate an undefined voltage through every table column.
    if x != x:
        return np.nan
    # a negative interval index indicates endpoint hold rather than interpolation.
    if j < 0:
        # select the nearer table boundary on the side of the requested voltage.
        return col[0] if x <= grid[0] else col[grid.shape[0] - 1]
    cj = col[_as_unsigned_array_index(j)]
    # move a fraction of the way from the lower tabulated value to the upper one.
    return cj + w * (col[_as_unsigned_array_index(j + 1)] - cj)


# exact integral of the piecewise-linear (end-held) interpolant of col between a and b.
# axes - G = voltage grid points.
@njit(cache=True)
def physics_integrated_voltage_column(
    a: float,  # a = V_a (V) - first voltage endpoint of the signed integral - type float scalar
    b: float,  # b = V_b (V) - second voltage endpoint of the signed integral - type float scalar
    grid: NDArray[np.float64],  # grid = V_g (V) - strictly increasing reverse-bias voltage grid - type float64 ndarray, shape (G,)
    col: NDArray[np.float64],  # col = y_g (column units) - sampled material property at each grid voltage - type float64 ndarray, shape (G,)
) -> (
    float  # return = integral y dV (column units V) - signed area under the end-held piecewise-linear column - type float scalar
):
    sgn = 1.0
    # reversing the integration limits changes the sign of the accumulated charge.
    if b < a:
        a, b = b, a
        sgn = -1.0
    total = 0.0
    # g counts voltage knots in the interpolation grid.
    g = grid.shape[0]
    # below the grid - hold col[0]
    if a < grid[0]:
        # limit the lower extrapolation interval to the requested voltage range.
        hi = b if b < grid[0] else grid[0]
        # outside the grid the interpolated value is held constant.
        total += col[0] * (hi - a)
        a = hi
    # above the grid - hold col[-1]
    if b > grid[g - 1]:
        # start the upper endpoint hold only above the tabulated range.
        lo = a if a > grid[g - 1] else grid[g - 1]
        # extend the final tabulated value over the remaining voltage interval.
        total += col[g - 1] * (b - lo)
        b = lo
    # a positive remaining span requires integration across grid cells.
    if b > a:
        # select the first cell on the right when the lower limit equals a knot.
        # j is the index of the grid interval containing the lower integration endpoint.
        j = np.searchsorted(grid, a, side="right") - 1
        # clamp the first cell index before reading its two endpoints.
        if j < 0:
            j = 0
        x0 = a
        f0, _ = helper_interpolate_voltage_column(x0, grid, col)
        # exact integration of a linear interpolant needs one trapezoid per crossed interval.
        while x0 < b:
            # end the current trapezoid at the next knot or integration endpoint.
            x1 = grid[j + 1] if j + 1 < g else b
            # truncate the last cell to the requested upper voltage.
            if x1 > b:
                x1 = b
            f1, _ = helper_interpolate_voltage_column(x1, grid, col)
            # the trapezoid area is exact for the linearly interpolated material property.
            total += 0.5 * (f0 + f1) * (x1 - x0)
            x0 = x1
            f0 = f1
            # advance to the next grid cell after accumulating the current one.
            j += 1
    # restore the sign of the originally requested integration direction.
    return sgn * total


# Junction table lookup for one world, scaled to the ring (docs/reference/ARCHITECTURE.md 5.4).
# the table describes a junction over the full circumference, on a grid of reverse voltage (V, forward negative) - dneff (relative to 0 V), alpha_fca (1/m, absolute), c' (F/m), r_s' (ohm*m).
# with fill fraction f and ring length L (m) the ring-level quantities are dneff_ring = f * dneff(V)       (round-trip phase 2*pi/lambda * [n_eff L + f L dneff(V)])
# alpha_ring = f * alpha_fca(V)   (ring-averaged free-carrier loss, 1/m - it feeds Q_i(V) and the heat fraction eta(V) through the loss budget)
# C_j        = f * L * c'(V)      (F)
# R_s        = r_s'(V) / (f * L)  (ohm - the junction conducts in parallel along its length)
# Linear interpolation - outside the grid the end value is held and FLAG_GRID_CLIP is set.
# v, fill, length_m (Nx,) - outputs (N,).
# Optional temperature axis - in the depletion approximation every column depends on V + V_bi.
# so a drift of the built-in voltage is applied by evaluating at v + dV_bi/dT * (T_junction - T_ref).
# dV_bi/dT comes from mrm.materials.physics_builtin_voltage_slope - about -1.1 to -1.2 mV/K at 1e17..1e18 cm^-3 (compact-model notes docs/research/03_MRM_COMPACT_MODELS.md, section 5.1 - the design critique quotes about -2 mV/K).
# the caller adds that shift to v (and to both NRZ levels).
# axes - G = voltage grid points, N = rings or lanes.
@njit(cache=True, _nrt=False)
def physics_junction_properties_row(
    v: NDArray[np.float64],  # v = V (V) - voltage at the device - type float64 ndarray, shape (1|N,)
    grid: NDArray[np.float64],  # grid = V_g (V) - strictly increasing reverse-bias voltage grid - type float64 ndarray, shape (G,)
    dneff_col: NDArray[np.float64],  # dneff_col = delta_n (1) - junction index change at each grid voltage - type float64 ndarray, shape (G,)
    alpha_col: NDArray[np.float64],  # alpha_col = alpha_FCA (1/m) - junction absorption at each grid voltage - type float64 ndarray, shape (G,)
    c_col: NDArray[np.float64],  # c_col = C_prime (F/m) - junction capacitance per active length - type float64 ndarray, shape (G,)
    rs_col: NDArray[np.float64],  # rs_col = R_prime (ohm m) - series resistance times active length - type float64 ndarray, shape (G,)
    fill: NDArray[np.float64],  # fill = f (1) - active junction share of the ring circumference - type float64 ndarray, shape (1|N,)
    length_m: NDArray[np.float64],  # length_m = L (m) - ring circumference - type float64 ndarray, shape (1|N,)
    out_dneff: NDArray[np.float64],  # out_dneff = delta_n_ring (1) - ring-averaged effective index change - type float64 ndarray, shape (N,)
    out_alpha: NDArray[np.float64],  # out_alpha = alpha_ring (1/m) - ring-averaged free-carrier absorption - type float64 ndarray, shape (N,)
    out_c_f: NDArray[np.float64],  # out_c_f = C (F) - total junction capacitance - type float64 ndarray, shape (N,)
    out_rs_ohm: NDArray[np.float64],  # out_rs_ohm = R_s (ohm) - total junction series resistance - type float64 ndarray, shape (N,)
    out_flags: NDArray[np.int8],  # out_flags = flags (1) - per-ring hardware limit or clipping bits - type int8 ndarray, shape (N,)
) -> (
    None  # return = None - write index, absorption, capacitance, resistance and clipping flags - type None
):
    # each ring samples the same voltage grid at its own reverse bias.
    for n in range(out_dneff.shape[0]):
        voltage_v = v[helper_shared_axis_index(v, n)]
        fill_fraction = fill[helper_shared_axis_index(fill, n)]
        ring_length_m = length_m[helper_shared_axis_index(length_m, n)]
        # one bracket for the four columns - the same values as four _interp_lin calls
        grid_left, grid_weight, clipped = helper_voltage_interpolation_weights(voltage_v, grid)
        index_change = helper_interpolate_bracketed_value(voltage_v, grid_left, grid_weight, grid, dneff_col)
        loss_per_m = helper_interpolate_bracketed_value(voltage_v, grid_left, grid_weight, grid, alpha_col)
        capacitance_per_m = helper_interpolate_bracketed_value(voltage_v, grid_left, grid_weight, grid, c_col)
        series_resistance_ohm_m = helper_interpolate_bracketed_value(voltage_v, grid_left, grid_weight, grid, rs_col)
        # weight the junction index change by the active fraction of the ring circumference.
        out_dneff[n] = fill_fraction * index_change
        # scale the junction material loss by the fraction of the ring containing the junction.
        out_alpha[n] = fill_fraction * loss_per_m
        # total capacitance equals capacitance per metre times the active junction length.
        out_c_f[n] = fill_fraction * ring_length_m * capacitance_per_m
        junction_length_m = fill_fraction * ring_length_m                       # junction length on the ring, m
        # resistance times length converts to total series resistance by division by active length.
        out_rs_ohm[n] = series_resistance_ohm_m / junction_length_m if junction_length_m > 0.0 else np.inf
        if clipped:
            # retain a flag when an endpoint hold replaced the requested bias.
            out_flags[n] = out_flags[n] | FLAG_GRID_CLIP


# Batched junction_eval_row.
# Table columns (Bt, G) with Bt in {1, B} (one table per cross-section world) - v, fill, length_m (Bx, Nx) - outputs (B, N).
# axes - B = simulated worlds, G = voltage grid points, N = rings or lanes.
@njit(cache=True)
def physics_junction_properties(
    v: NDArray[np.float64],  # v = V (V) - voltage at the device - type float64 ndarray, shape (1|B,1|N)
    grid: NDArray[np.float64],  # grid = V_g (V) - strictly increasing reverse-bias voltage grid - type float64 ndarray, shape (G,)
    dneff_tab: NDArray[np.float64],  # dneff_tab = delta_n (1) - world-specific junction index change on the grid - type float64 ndarray, shape (1|B,G)
    alpha_tab: NDArray[np.float64],  # alpha_tab = alpha_FCA (1/m) - world-specific junction absorption on the grid - type float64 ndarray, shape (1|B,G)
    c_tab: NDArray[np.float64],  # c_tab = C_prime (F/m) - world-specific capacitance per active length - type float64 ndarray, shape (1|B,G)
    rs_tab: NDArray[np.float64],  # rs_tab = R_prime (ohm m) - world-specific series resistance times active length - type float64 ndarray, shape (1|B,G)
    fill: NDArray[np.float64],  # fill = f (1) - active junction share of the ring circumference - type float64 ndarray, shape (1|B,1|N)
    length_m: NDArray[np.float64],  # length_m = L (m) - ring circumference - type float64 ndarray, shape (1|B,1|N)
    out_dneff: NDArray[np.float64],  # out_dneff = delta_n_ring (1) - ring-averaged effective index change - type float64 ndarray, shape (B,N)
    out_alpha: NDArray[np.float64],  # out_alpha = alpha_ring (1/m) - ring-averaged free-carrier absorption - type float64 ndarray, shape (B,N)
    out_c_f: NDArray[np.float64],  # out_c_f = C (F) - total junction capacitance - type float64 ndarray, shape (B,N)
    out_rs_ohm: NDArray[np.float64],  # out_rs_ohm = R_s (ohm) - total junction series resistance - type float64 ndarray, shape (B,N)
    out_flags: NDArray[np.int8],  # out_flags = flags (1) - per-ring hardware limit or clipping bits - type int8 ndarray, shape (B,N)
) -> (
    None  # return = None - write junction response columns and flags for all devices - type None
):
    # select shared or device-specific material tables before evaluating the rings.
    for b in range(out_dneff.shape[0]):
        physics_junction_properties_row(v[helper_shared_axis_index(v, b)], grid, dneff_tab[helper_shared_axis_index(dneff_tab, b)], alpha_tab[helper_shared_axis_index(alpha_tab, b)],
                          c_tab[helper_shared_axis_index(c_tab, b)], rs_tab[helper_shared_axis_index(rs_tab, b)], fill[helper_shared_axis_index(fill, b)],
                          length_m[helper_shared_axis_index(length_m, b)],
                          out_dneff[b], out_alpha[b], out_c_f[b], out_rs_ohm[b], out_flags[b])


# write the charge-equivalent capacitance across each ring's data swing in F.
# C_eff = fill*length_m*integral(c_per_length(V), V_lo, V_hi)/(V_hi - V_lo).
# this equals Delta Q/Vpp.
# averaged over both transition directions, resistor loss per transition is 0.5*Vpp*Delta Q.
# using C_eff therefore preserves the charging energy for a large nonlinear swing.
# for a vanishing swing, use the local capacitance.
# table values are F/m and length_m is in m.
# axes - G = voltage grid points, N = rings or lanes.
@njit(cache=True)
def physics_effective_swing_capacitance_row(
    v_lo: NDArray[np.float64],  # v_lo = V_0 (V) - low reverse-bias data voltage - type float64 ndarray, shape (1|N,)
    v_hi: NDArray[np.float64],  # v_hi = V_1 (V) - high reverse-bias data voltage - type float64 ndarray, shape (1|N,)
    grid: NDArray[np.float64],  # grid = V_g (V) - strictly increasing reverse-bias voltage grid - type float64 ndarray, shape (G,)
    c_col: NDArray[np.float64],  # c_col = C_prime (F/m) - junction capacitance per active length - type float64 ndarray, shape (G,)
    fill: NDArray[np.float64],  # fill = f (1) - active junction share of the ring circumference - type float64 ndarray, shape (1|N,)
    length_m: NDArray[np.float64],  # length_m = L (m) - ring circumference - type float64 ndarray, shape (1|N,)
    out_c_eff: NDArray[np.float64],  # out_c_eff = C_eff (F) - junction capacitance averaged over the data swing - type float64 ndarray, shape (N,)
) -> (
    None  # return = None - write effective junction capacitance for each swing - type None
):
    # one effective capacitance represents each ring’s full electrical data swing.
    for n in range(out_c_eff.shape[0]):
        lo = v_lo[helper_shared_axis_index(v_lo, n)]
        hi = v_hi[helper_shared_axis_index(v_hi, n)]
        # fill fraction times circumference is the active junction length.
        fl = fill[helper_shared_axis_index(fill, n)] * length_m[helper_shared_axis_index(length_m, n)]
        # use a voltage-averaged capacitance when the level separation exceeds the tolerance.
        if abs(hi - lo) > 1e-9:
            # average charge per volt over a finite swing to obtain effective capacitance.
            out_c_eff[n] = fl * physics_integrated_voltage_column(lo, hi, grid, c_col) / (hi - lo)
        else:
            # the vanishing-swing limit is the local capacitance density at the midpoint.
            cp, _ = helper_interpolate_voltage_column(0.5 * (lo + hi), grid, c_col)
            # multiply capacitance per metre by active junction length to get farads.
            out_c_eff[n] = fl * cp


# Batched junction_swing_capacitance_row - c_tab (Bt, G) - other inputs (Bx, Nx) - output (B, N).
# axes - B = simulated worlds, G = voltage grid points, N = rings or lanes.
@njit(cache=True)
def physics_effective_swing_capacitance(
    v_lo: NDArray[np.float64],  # v_lo = V_0 (V) - low reverse-bias data voltage - type float64 ndarray, shape (1|B,1|N)
    v_hi: NDArray[np.float64],  # v_hi = V_1 (V) - high reverse-bias data voltage - type float64 ndarray, shape (1|B,1|N)
    grid: NDArray[np.float64],  # grid = V_g (V) - strictly increasing reverse-bias voltage grid - type float64 ndarray, shape (G,)
    c_tab: NDArray[np.float64],  # c_tab = C_prime (F/m) - world-specific capacitance per active length - type float64 ndarray, shape (1|B,G)
    fill: NDArray[np.float64],  # fill = f (1) - active junction share of the ring circumference - type float64 ndarray, shape (1|B,1|N)
    length_m: NDArray[np.float64],  # length_m = L (m) - ring circumference - type float64 ndarray, shape (1|B,1|N)
    out_c_eff: NDArray[np.float64],  # out_c_eff = C_eff (F) - junction capacitance averaged over the data swing - type float64 ndarray, shape (B,N)
) -> (
    None  # return = None - write effective junction capacitance across devices - type None
):
    # process the appropriate capacitance table for each realized device.
    for b in range(out_c_eff.shape[0]):
        physics_effective_swing_capacitance_row(v_lo[helper_shared_axis_index(v_lo, b)], v_hi[helper_shared_axis_index(v_hi, b)], grid, c_tab[helper_shared_axis_index(c_tab, b)],
                                       fill[helper_shared_axis_index(fill, b)], length_m[helper_shared_axis_index(length_m, b)], out_c_eff[b])


# data-activity heat
# write junction and driver heat in W for one world.
# junction heat is 0.5*C_eff*Vpp^2*bitrate*transition_density times R_s/(R_s + R_drv).
# C_eff comes from junction_swing_capacitance_row.
# use the actual clamped data swing in V.
# driver heat is p_static_w + e_tr_j*bitrate*transition_density.
# enable multiplies both outputs.
# a squelched driver can stay enabled with zero data swing and still dissipate static power.
# add_load_share also puts the R_drv share of charging loss in the driver output.
# leave it off when e_tr_j already includes that load, to avoid counting it twice.
# random NRZ has transition_density 0.5.
# inputs have one entry per ring or one shared entry.
# C_eff uses F, resistances ohm, e_tr_j J, p_static_w W, and bitrate_hz bits/s.
# outputs have N entries.
# source - compact-model notes, section 'heat sources in the ring'.
# axes - N = rings or lanes.
@njit(cache=True, _nrt=False)
def physics_switching_heat_row(
    c_eff: NDArray[np.float64],  # c_eff = C_eff (F) - junction capacitance averaged over the data swing - type float64 ndarray, shape (1|N,)
    swing_vpp: NDArray[np.float64],  # swing_vpp = V_pp (V) - peak-to-peak data swing - type float64 ndarray, shape (1|N,)
    bitrate_hz: float,  # bitrate_hz = R_b (1/s) - data bit rate - type float scalar
    transition_density: NDArray[np.float64],  # transition_density = p_tr (1) - transition probability per bit - type float64 ndarray, shape (1|N,)
    enable: NDArray[np.float64],  # enable = a (1) - data activity multiplier - type float64 ndarray, shape (1|N,)
    r_s: NDArray[np.float64],  # r_s = R_s (ohm) - total junction series resistance - type float64 ndarray, shape (1|N,)
    r_drv: NDArray[np.float64],  # r_drv = R_drv (ohm) - series driver resistance - type float64 ndarray, shape (1|N,)
    p_static_w: NDArray[np.float64],  # p_static_w = P_static (W) - driver static power - type float64 ndarray, shape (1|N,)
    e_tr_j: NDArray[np.float64],  # e_tr_j = E_tr (J) - driver energy per data transition - type float64 ndarray, shape (1|N,)
    add_load_share: int,  # add_load_share = include_driver_share (1) - include the driver fraction of switched-load heat - type int scalar
    out_pj: NDArray[np.float64],  # out_pj = P_J (W) - junction heat from data transitions - type float64 ndarray, shape (N,)
    out_pd: NDArray[np.float64],  # out_pd = P_drv (W) - driver heat - type float64 ndarray, shape (N,)
) -> (
    None  # return = None - write junction and driver heat for one device - type None
):
    # each enabled ring contributes separate driver and junction heat.
    for n in range(out_pj.shape[0]):
        driver_enabled = enable[helper_shared_axis_index(enable, n)]
        data_swing_v = swing_vpp[helper_shared_axis_index(swing_vpp, n)]
        transitions_per_bit = transition_density[helper_shared_axis_index(transition_density, n)]
        junction_resistance_ohm = r_s[helper_shared_axis_index(r_s, n)]
        driver_resistance_ohm = r_drv[helper_shared_axis_index(r_drv, n)]
        # energy per switching event times events per second gives average charging power.
        charging_power_w = 0.5 * c_eff[helper_shared_axis_index(c_eff, n)] * data_swing_v * data_swing_v * bitrate_hz * transitions_per_bit
        # resistors in series dissipate the same current squared times their respective resistances.
        junction_heat_share = (
            junction_resistance_ohm / (junction_resistance_ohm + driver_resistance_ohm)
            if (junction_resistance_ohm + driver_resistance_ohm) > 0.0 else 1.0
        )
        # the junction receives the entire resistive share in the infinite-resistance limit.
        if math.isinf(junction_resistance_ohm):
            junction_heat_share = 1.0
        # disabled data paths deposit no transition heat.
        out_pj[n] = driver_enabled * charging_power_w * junction_heat_share
        # add static driver dissipation to energy per transition times transitions per second.
        driver_power_w = p_static_w[helper_shared_axis_index(p_static_w, n)] + e_tr_j[helper_shared_axis_index(e_tr_j, n)] * bitrate_hz * transitions_per_bit
        # optionally assign the remaining load-charging loss to the driver.
        if add_load_share != 0:
            # the driver dissipates the resistance-weighted complement of the junction share.
            driver_power_w += charging_power_w * (1.0 - junction_heat_share)
        # apply the activity enable to the driver’s static and switching heat.
        out_pd[n] = driver_enabled * driver_power_w


# Batched data_activity_heat_row - inputs (Bx, Nx), outputs (B, N).
# axes - B = simulated worlds, N = rings or lanes.
@njit(cache=True)
def physics_switching_heat(
    c_eff: NDArray[np.float64],  # c_eff = C_eff (F) - junction capacitance averaged over the data swing - type float64 ndarray, shape (1|B,1|N)
    swing_vpp: NDArray[np.float64],  # swing_vpp = V_pp (V) - peak-to-peak data swing - type float64 ndarray, shape (1|B,1|N)
    bitrate_hz: float,  # bitrate_hz = R_b (1/s) - data bit rate - type float scalar
    transition_density: NDArray[np.float64],  # transition_density = p_tr (1) - transition probability per bit - type float64 ndarray, shape (1|B,1|N)
    enable: NDArray[np.float64],  # enable = a (1) - data activity multiplier - type float64 ndarray, shape (1|B,1|N)
    r_s: NDArray[np.float64],  # r_s = R_s (ohm) - total junction series resistance - type float64 ndarray, shape (1|B,1|N)
    r_drv: NDArray[np.float64],  # r_drv = R_drv (ohm) - series driver resistance - type float64 ndarray, shape (1|B,1|N)
    p_static_w: NDArray[np.float64],  # p_static_w = P_static (W) - driver static power - type float64 ndarray, shape (1|B,1|N)
    e_tr_j: NDArray[np.float64],  # e_tr_j = E_tr (J) - driver energy per data transition - type float64 ndarray, shape (1|B,1|N)
    add_load_share: bool,  # add_load_share = include_driver_share (1) - include the driver fraction of switched-load heat - type bool scalar
    out_pj: NDArray[np.float64],  # out_pj = P_J (W) - junction heat from data transitions - type float64 ndarray, shape (B,N)
    out_pd: NDArray[np.float64],  # out_pd = P_drv (W) - driver heat - type float64 ndarray, shape (B,N)
) -> (
    None  # return = None - write junction and driver heat for all devices - type None
):
    # evaluate each world using its realized resistances and traffic.
    for b in range(out_pj.shape[0]):
        physics_switching_heat_row(c_eff[helper_shared_axis_index(c_eff, b)], swing_vpp[helper_shared_axis_index(swing_vpp, b)], bitrate_hz,
                               transition_density[helper_shared_axis_index(transition_density, b)], enable[helper_shared_axis_index(enable, b)],
                               r_s[helper_shared_axis_index(r_s, b)], r_drv[helper_shared_axis_index(r_drv, b)], p_static_w[helper_shared_axis_index(p_static_w, b)],
                               e_tr_j[helper_shared_axis_index(e_tr_j, b)], add_load_share, out_pj[b], out_pd[b])
