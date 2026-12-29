# turn a bit pattern into the junction voltage that drives waveform optics.
# `patterns.helper_prbs_bits` and `patterns.helper_markov_bits` generate cyclic patterns.
# DriverJunction applies a Gaussian source edge, driver resistance, junction series resistance, and voltage-dependent differential capacitance.
# tcmt_time.py converts the resulting voltage to optical fields.
# eye.py connects these stages.
# the Gaussian driver waveform is assumed because no LIGHTMATTER_2025 or LIGHTMATTER_2026 waveform is published.
# its 10-90 percent rise is 2.5631 sigma.
# bit 1 uses the higher reverse voltage.
# the plant's level helper selects centred or one-sided levels.
# without pad capacitance, C_j(V_j) dV_j/dt = (V_src - V_j)/(R_drv + R_s(V_j)).
# with a pad, C_pad dV_pad/dt = (V_src - V_pad)/R_drv - (V_pad - V_j)/R_s(V_j), and C_j(V_j) dV_j/dt = (V_pad - V_j)/R_s(V_j).
# C_j = dQ_j/dV is differential capacitance, so C_j dV_j/dt is charge current.
# voltage is the integration state.
# ring-level C and R tables include active junction fraction and ring length.
# units are V, F, ohm, and s.
# Choose at least ten integration steps per estimated RC time and two per Gaussian edge width sigma.
# `assembly_from_plant_params` builds the electrical model from the same plant tables.
# `solver_junction_waveform` returns voltages on the half-step grid needed by the optical integrator.
# `physics_electrical_response` provides the linearized response.
# `physics_step_rise_times` can measure voltage or charge edges.
# charge rise is the LUT's optical-edge input.
# see docs/research/03_MRM_COMPACT_MODELS.md for the circuit derivation.
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import ArrayLike

__all__ = [
    "physics_gaussian_sigma_from_rise", "physics_gaussian_rise_from_sigma",
    "physics_nrz_source_voltage", "solver_junction_network_voltages", "DriverJunction", "JunctionRun", "MAX_HALF_STEPS",
]

_RISE_10_90_PER_SIGMA = 2.0 * 1.2815515655446004   # 10-90 % width of the standard normal CDF, in units of sigma
# largest half-step grid of one run (DriverJunction.solver_junction_waveform, hence solver_ring_waveform).
# a run through solver_ring_waveform needs about 100 B per half step, so 2.5e7 half steps are about 2.5 GB on the shared 16 GB machine.
# (PRBS15 at 64 samples per bit is 4.2e6 half steps - a full PRBS23 period is not practical - use a segment.)
MAX_HALF_STEPS = 25_000_000


# gaussian edge — sigma (s) from the 10-90 % rise time (s).
def physics_gaussian_sigma_from_rise(
    rise_time_10_90_s: float,  # rise_time_10_90_s = t_r (s) - 10-90 % rise time of the Gaussian edge - type float scalar
) -> float:  # return = sigma (s) - standard deviation of the Gaussian edge - type float scalar
    # the 10-90 % rise of a Gaussian edge is 2.5631 sigma.
    return float(rise_time_10_90_s) / _RISE_10_90_PER_SIGMA


# gaussian edge — 10-90 % rise time (s) from sigma (s).
def physics_gaussian_rise_from_sigma(
    sigma_s: float,  # sigma_s = sigma (s) - standard deviation of the Gaussian edge - type float scalar
) -> float:  # return = t_r (s) - 10-90 % rise time of the Gaussian edge - type float scalar
    # the 10-90 % rise of a Gaussian edge is 2.5631 sigma.
    return float(sigma_s) * _RISE_10_90_PER_SIGMA


# driver source
# phi(z), the standard normal CDF.
@njit(cache=True)
def _helper_standard_normal_cdf(
    z: float,  # z = z (1) - standard normal argument - type float scalar
) -> float:  # return = Phi(z) (1) - standard normal cumulative probability - type float scalar
    # Phi(z) = erfc(-z/sqrt(2))/2.
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


# gaussian-edged NRZ source voltage (V) at time t (s).
# Bit k (cyclic over the pattern) occupies [k t_bit, (k+1) t_bit) before the filter.
# v0, v1 — the voltages of bits 0 and 1 (V).
# sigma (s) is the Gaussian edge.
# sigma = 0 gives the ideal NRZ (right-continuous).
@njit(cache=True)
def physics_nrz_source_voltage(
    t: float,  # t = t (s) - evaluation time - type float scalar
    bits: np.ndarray,  # bits = b_k (1) - cyclic bit pattern of zeros and ones - type uint8 array of length n
    t_bit: float,  # t_bit = T (s) - bit period - type float scalar
    sigma: float,  # sigma = sigma (s) - Gaussian edge standard deviation, 0 for ideal NRZ - type float scalar
    v0: float,  # v0 = V_0 (V) - source voltage of bit 0 - type float scalar
    v1: float,  # v1 = V_1 (V) - source voltage of bit 1 - type float scalar
) -> float:  # return = V_src (V) - source voltage at time t - type float scalar
    # n is the number of bits in the cyclic pattern.
    n = bits.shape[0]
    # j is the bit interval that contains t.
    j = int(math.floor(t / t_bit))
    # sigma = 0 gives the ideal NRZ (right-continuous).
    if sigma <= 0.0:
        # the voltage of the current bit, wrapped cyclically.
        return v0 + (v1 - v0) * bits[j % n]
    # summation by parts - sum_k b_k [Phi_k - Phi_{k+1}] = b_ka + sum_{k = ka+1}^{kb} (b_k - b_{k-1}) Phi_k.
    # this is exact to Phi(-7) ~ 1e-12 when Phi_ka ~ 1 and Phi_{kb+1} ~ 0, and only the edges inside the window cost an erfc.
    n_window = int(math.ceil(7.0 * sigma / t_bit)) + 1
    # ka = j - n_window is the first bit of the summation window.
    ka = j - n_window
    level = float(bits[ka % n])
    prev = bits[ka % n]
    # add one Gaussian-weighted step for each edge inside the window.
    for k in range(ka + 1, j + n_window + 1):
        bk = bits[k % n]  # bit k of the cyclic pattern
        # only a change of bit adds an edge term.
        if bk != prev:
            level += (float(bk) - float(prev)) * _helper_standard_normal_cdf((t - k * t_bit) / sigma)  # (b_k - b_{k-1}) Phi_k
        prev = bk
    # map the smoothed level from [0, 1] to the bit voltages.
    return v0 + (v1 - v0) * level


# junction network
# junction voltage at t0 + j h_half, j = 0 ..
# out_vj.shape[0] - 1 (the network of the module comments).
# Starts in the DC state of the source at t0.
# bits — the (cyclic) pattern.
# t_bit (s).
# sigma (s) — the Gaussian edge.
# v0, v1 — the reverse voltages of bits 0 and 1 (V).
# r_drv (ohm).
# c_pad (F. c_pad <= 0 or r_drv <= 0 gives the one-node network).
# grid (G,) (V) with the ring-level tables c_tab (F) and rs_tab (ohm).
# n_sub RK4 substeps per half step.
# Writes out_vj and out_vsrc (V).
# axes - G = voltage grid points of the ring-level tables
@njit(cache=True)
def solver_junction_network_voltages(
    t0: float,  # t0 = t_0 (s) - time of the first output sample - type float scalar
    h_half: float,  # h_half = h/2 (s) - spacing of the output samples - type float scalar
    bits: np.ndarray,  # bits = b_k (1) - cyclic bit pattern of zeros and ones - type uint8 array of length n
    t_bit: float,  # t_bit = T (s) - bit period - type float scalar
    sigma: float,  # sigma = sigma (s) - Gaussian edge standard deviation, 0 for ideal NRZ - type float scalar
    v0: float,  # v0 = V_0 (V) - reverse source voltage of bit 0 - type float scalar
    v1: float,  # v1 = V_1 (V) - reverse source voltage of bit 1 - type float scalar
    r_drv: float,  # r_drv = R_drv (ohm) - driver output resistance - type float scalar
    c_pad: float,  # c_pad = C_pad (F) - pad and wiring capacitance, <= 0 for the one-node network - type float scalar
    grid: np.ndarray,  # grid = V_grid (V) - increasing reverse junction voltages - type float array of shape (G,)
    c_tab: np.ndarray,  # c_tab = C_j(V_grid) (F) - ring-level differential junction capacitance - type float array of shape (G,)
    rs_tab: np.ndarray,  # rs_tab = R_s(V_grid) (ohm) - ring-level series resistance - type float array of shape (G,)
    n_sub: int,  # n_sub = n_sub (1) - RK4 substeps per half step - type int scalar
    out_vj: np.ndarray,  # out_vj = V_j (V) - destination for the junction voltage at each half-step instant - type float array of length equal to the output samples
    out_vsrc: np.ndarray,  # out_vsrc = V_src (V) - destination for the source voltage at each half-step instant - type float array of length equal to the output samples
) -> None:  # return = effect (1) - fill the junction and source voltages on the half-step grid - type None
    # c_pad <= 0 or r_drv <= 0 gives the one-node network.
    two_node = c_pad > 0.0 and r_drv > 0.0
    # start in the DC state of the source at t0.
    v_src0 = physics_nrz_source_voltage(t0, bits, t_bit, sigma, v0, v1)
    v_pad = v_src0
    v_j = v_src0
    out_vj[0] = v_j
    out_vsrc[0] = v_src0
    # n_sub RK4 substeps per half step.
    h_sub = h_half / n_sub
    src_end = v_src0
    # advance one half step for each output sample.
    for j in range(1, out_vj.shape[0]):
        t_start = t0 + (j - 1) * h_half  # start of half step j
        # take n_sub RK4 substeps across the half step.
        for i in range(n_sub):
            t = t_start + i * h_sub  # start of substep i
            # the source at the start, middle and end of this substep (ideal NRZ, sigma = 0 - the value at the substep midpoint for all three, held over the substep, so a bit edge acts as a step at a substep boundary)
            if sigma <= 0.0:
                src_start = physics_nrz_source_voltage(t + 0.5 * h_sub, bits, t_bit, sigma, v0, v1)  # substep midpoint value
                src_mid = src_start
                src_end = src_start
            else:
                src_start = src_end            # the source at the end of the previous substep
                src_mid = physics_nrz_source_voltage(t + 0.5 * h_sub, bits, t_bit, sigma, v0, v1)
                src_end = physics_nrz_source_voltage(t + h_sub, bits, t_bit, sigma, v0, v1)
            # classical RK4 on (v_pad, v_j) - k<n>p and k<n>j are the stage slopes (V/s) of v_pad and v_j
            k1p, k1j = _physics_network_rhs(src_start, v_pad, v_j, r_drv, c_pad, grid, c_tab, rs_tab, two_node)
            k2p, k2j = _physics_network_rhs(src_mid, v_pad + 0.5 * h_sub * k1p, v_j + 0.5 * h_sub * k1j, r_drv, c_pad,
                                            grid, c_tab, rs_tab, two_node)
            k3p, k3j = _physics_network_rhs(src_mid, v_pad + 0.5 * h_sub * k2p, v_j + 0.5 * h_sub * k2j, r_drv, c_pad,
                                            grid, c_tab, rs_tab, two_node)
            k4p, k4j = _physics_network_rhs(src_end, v_pad + h_sub * k3p, v_j + h_sub * k3j, r_drv, c_pad, grid,
                                            c_tab, rs_tab, two_node)
            # the RK4 update weights the stage slopes 1, 2, 2, 1 over 6.
            v_pad += h_sub * (k1p + 2.0 * k2p + 2.0 * k3p + k4p) / 6.0
            v_j += h_sub * (k1j + 2.0 * k2j + 2.0 * k3j + k4j) / 6.0
            # the one-node network has no separate pad voltage.
            if not two_node:
                v_pad = v_j
        # record both voltages at the end of the half step.
        out_vj[j] = v_j
        out_vsrc[j] = physics_nrz_source_voltage(t0 + j * h_half, bits, t_bit, sigma, v0, v1)


# (dV_pad/dt, dV_j/dt) (V/s) of the junction network (module comments).
# dV_pad/dt = 0 for one node.
# axes - G = voltage grid points of the ring-level tables
@njit(cache=True)
def _physics_network_rhs(
    v_src: float,  # v_src = V_src (V) - source voltage - type float scalar
    v_pad: float,  # v_pad = V_pad (V) - pad node voltage - type float scalar
    v_j: float,  # v_j = V_j (V) - reverse junction voltage - type float scalar
    r_drv: float,  # r_drv = R_drv (ohm) - driver output resistance - type float scalar
    c_pad: float,  # c_pad = C_pad (F) - pad and wiring capacitance - type float scalar
    grid: np.ndarray,  # grid = V_grid (V) - increasing reverse junction voltages - type float array of shape (G,)
    c_tab: np.ndarray,  # c_tab = C_j(V_grid) (F) - ring-level differential junction capacitance - type float array of shape (G,)
    rs_tab: np.ndarray,  # rs_tab = R_s(V_grid) (ohm) - ring-level series resistance - type float array of shape (G,)
    two_node: bool,  # two_node = flag (1) - include the pad node - type bool scalar
) -> tuple[
    float,  # return[0] = dV_pad/dt (V/s) - pad voltage slope, 0 for one node - type float scalar
    float,  # return[1] = dV_j/dt (V/s) - junction voltage slope - type float scalar
]:
    junction_capacitance_f, series_resistance_ohm = _helper_interp_held_pair(v_j, grid, c_tab, rs_tab)
    # the pad node carries its own charging current when present.
    if two_node:
        # C_pad dV_pad/dt = (V_src - V_pad)/R_drv - (V_pad - V_j)/R_s(V_j).
        d_pad_voltage_dt_v_per_s = ((v_src - v_pad) / r_drv - (v_pad - v_j) / series_resistance_ohm) / c_pad
        # C_j(V_j) dV_j/dt = (V_pad - V_j)/R_s(V_j).
        d_junction_voltage_dt_v_per_s = (v_pad - v_j) / (series_resistance_ohm * junction_capacitance_f)
        # both node voltages evolve.
        return (
            d_pad_voltage_dt_v_per_s,
            d_junction_voltage_dt_v_per_s,
        )
    # without pad capacitance, C_j(V_j) dV_j/dt = (V_src - V_j)/(R_drv + R_s(V_j)).
    d_junction_voltage_dt_v_per_s = (v_src - v_j) / ((r_drv + series_resistance_ohm) * junction_capacitance_f)
    # dV_pad/dt = 0 for one node.
    return (
        0.0,
        d_junction_voltage_dt_v_per_s,
    )


# linear interpolation of col on the increasing grid at a scalar x, end values held (by bisection — np.interp on a scalar is several times slower inside numba).
# axes - G = grid points
@njit(cache=True)
def _helper_interp_held(
    x: float,  # x = x (grid units) - interpolation point - type float scalar
    grid: np.ndarray,  # grid = x_grid (grid units) - increasing interpolation points - type float array of shape (G,)
    col: np.ndarray,  # col = y(x_grid) (column units) - tabulated values - type float array of shape (G,)
) -> float:  # return = y(x) (column units) - interpolated value with end values held - type float scalar
    g = grid.shape[0]
    # below the grid the first value is held.
    if x <= grid[0]:
        return col[0]
    # above the grid the last value is held.
    if x >= grid[g - 1]:
        return col[g - 1]
    # bisect for the grid interval [lo, hi] that contains x.
    lo = 0
    hi = g - 1
    # halve the bracket until it spans one grid interval.
    while hi - lo > 1:
        mid = (lo + hi) >> 1  # midpoint index of the bracket
        # keep the half of the bracket that contains x.
        if grid[mid] <= x:
            lo = mid
        else:
            # x lies below the midpoint.
            hi = mid
    # w is the fractional position of x in [grid[lo], grid[hi]].
    w = (x - grid[lo]) / (grid[hi] - grid[lo])
    return col[lo] + w * (col[hi] - col[lo])


# `_helper_interp_held` of two columns that share one bisection.
# axes - G = grid points
@njit(cache=True)
def _helper_interp_held_pair(
    x: float,  # x = x (grid units) - interpolation point - type float scalar
    grid: np.ndarray,  # grid = x_grid (grid units) - increasing interpolation points - type float array of shape (G,)
    col_a: np.ndarray,  # col_a = y_a(x_grid) (column units) - first tabulated column - type float array of shape (G,)
    col_b: np.ndarray,  # col_b = y_b(x_grid) (column units) - second tabulated column - type float array of shape (G,)
) -> tuple[
    float,  # return[0] = y_a(x) (column units) - first column at x with end values held - type float scalar
    float,  # return[1] = y_b(x) (column units) - second column at x with end values held - type float scalar
]:
    g = grid.shape[0]
    # below the grid the first values are held.
    if x <= grid[0]:
        return (
            col_a[0],
            col_b[0],
        )
    # above the grid the last values are held.
    if x >= grid[g - 1]:
        return (
            col_a[g - 1],
            col_b[g - 1],
        )
    # bisect for the grid interval [lo, hi] that contains x.
    lo = 0
    hi = g - 1
    # halve the bracket until it spans one grid interval.
    while hi - lo > 1:
        mid = (lo + hi) >> 1  # midpoint index of the bracket
        # keep the half of the bracket that contains x.
        if grid[mid] <= x:
            lo = mid
        else:
            # x lies below the midpoint.
            hi = mid
    # w is the fractional position of x in [grid[lo], grid[hi]].
    w = (x - grid[lo]) / (grid[hi] - grid[lo])
    # both columns use the same interpolation weight.
    return (
        col_a[lo] + w * (col_a[hi] - col_a[lo]),
        col_b[lo] + w * (col_b[hi] - col_b[lo]),
    )


# Python API
# junction-voltage run on the half-step grid.
# t_s (2K+1,) (s).
# v_src and v_j (V).
# the bit pattern.
# the bit time t_bit_s (s).
# samples_per_bit (grid points per bit. the half-step grid has twice as many).
# n_warm_bits (bits run before t = 0).
# and the NRZ source levels
# (v_lo, v_hi) (V).
@dataclass
class JunctionRun:

    t_s: np.ndarray
    v_src: np.ndarray
    v_j: np.ndarray
    bits: np.ndarray
    t_bit_s: float
    samples_per_bit: int
    n_warm_bits: int
    levels: tuple | None = None


# driver and junction network of one ring (module comments).
# v_grid (G,) — reverse voltage (V).
# c_j_tab (G,) — ring-level differential junction capacitance (F).
# r_s_tab (G,) — ring-level series resistance (ohm).
# r_drv_ohm — driver output resistance (ohm).
# c_pad_f — pad and wiring
# capacitance (F. 0 = none. no schema key — assumed).
# rise_time_s — 10-90 % rise time of the Gaussian driver edge (s. no schema key — assumed, see docs/how-to/RERUN-A-SOLVER-STUDY.md).
# meta — provenance.
@dataclass
class DriverJunction:

    v_grid: np.ndarray
    c_j_tab: np.ndarray
    r_s_tab: np.ndarray
    r_drv_ohm: float
    c_pad_f: float = 0.0
    rise_time_s: float = 0.0
    meta: dict = field(default_factory=dict)

    # convert the junction tables to contiguous float arrays and check the grid, tables and circuit values.
    def __post_init__(
        self: DriverJunction,  # self = driver (mixed units) - junction tables and circuit values given to the constructor - type DriverJunction
    ) -> None:  # return = None - store contiguous float tables and float circuit values or raise ValueError - type None
        self.v_grid = np.ascontiguousarray(np.asarray(self.v_grid, dtype=float))
        # interpolation needs a one-dimensional strictly increasing voltage grid.
        if self.v_grid.ndim != 1 or self.v_grid.size < 2 or np.any(np.diff(self.v_grid) <= 0):
            raise ValueError("v_grid must be strictly increasing")
        # each table is either a constant or one value per grid voltage.
        for name in ("c_j_tab", "r_s_tab"):
            table = np.asarray(getattr(self, name), dtype=float)
            # a scalar table is constant across the grid.
            if table.ndim == 0:
                table = np.full(self.v_grid.shape, float(table))
            # a table must hold one finite value per grid voltage.
            if table.shape != self.v_grid.shape or not np.all(np.isfinite(table)):
                raise ValueError(f"{name} must be finite with the shape of v_grid")
            setattr(self, name, np.ascontiguousarray(table))
        # the junction capacitance must be positive and the series resistance non-negative.
        if np.any(self.c_j_tab <= 0) or np.any(self.r_s_tab < 0):
            raise ValueError("need C_j > 0 and R_s >= 0")
        # the driver resistance must be finite and non-negative, and C_pad and the rise time non-negative.
        if not all(np.isfinite(v) and v >= 0 for v in (self.r_drv_ohm, self.c_pad_f, self.rise_time_s)):
            raise ValueError("need finite r_drv_ohm >= 0, c_pad_f >= 0, rise_time_s >= 0")
        # the one-node RC needs R_drv + R_s > 0 at every grid voltage.
        if self.r_drv_ohm == 0 and np.any(self.r_s_tab == 0):
            raise ValueError("R_drv + R_s must be > 0")
        self.r_drv_ohm = float(self.r_drv_ohm)
        self.c_pad_f = float(self.c_pad_f)
        self.rise_time_s = float(self.rise_time_s)

    # constructors
    # c_j(V) and R_s(V) of ring `ring` in world b on the junction grid, from the plant's phase model.
    # mrm.plant.phase gives them from the junction table scaled to the ring, C_j = f L c'(V) and R_s = r_s'(V)/(f L) (f — fill, L — ring length. from the analytic depletion law).
    # R_drv = pp.datapath.driver_output_resistance_ohm unless `r_drv_ohm` is given.
    # r_s_scale multiplies R_s (for an R_s C fit such as CAL-10, the EO-bandwidth calibration. 1 = the preset).
    @classmethod
    def assembly_from_plant_params(
        cls: type[DriverJunction],  # cls = driver_type (1) - class used to construct the driver - type type[DriverJunction]
        pp: Any,  # pp = parameters (mixed units) - realized optics, thermal, junction, layout, laser and datapath parameters - type PlantParams record
        b: int = 0,  # b = b (1) - world index - type int scalar
        ring: int = 0,  # ring = ring (1) - ring index within the world - type int scalar
        *,
        rise_time_s: float,  # rise_time_s = t_r (s) - 10-90 % rise time of the Gaussian driver edge - type float scalar
        c_pad_f: float = 0.0,  # c_pad_f = C_pad (F) - pad and wiring capacitance, 0 for none - type float scalar
        r_drv_ohm: float | None = None,  # r_drv_ohm = R_drv (ohm) - driver output resistance, or None to read the datapath value - type float scalar or None
        r_s_scale: float = 1.0,  # r_s_scale = scale (1) - factor applied to the series resistance, 1 for the preset - type float scalar
    ) -> "DriverJunction":  # return = driver (mixed units) - driver and junction network of the selected ring - type DriverJunction
        from mrm.plant import phase

        # pack the plant phase-model rows and junction tables of world b.
        phase_params = phase.PhaseParams.packing_ring_phase_parameters(pp)
        ring_rows = phase_params.ring[b]                 # (N, N_RP) - the phase-model parameters of world b
        table_row = phase_params.helper_junction_table_row(b)            # row of the junction table for world b
        n_rings = ring_rows.shape[0]
        grid = phase_params.grid
        # the ring-level tables are filled one grid voltage at a time.
        c_j_tab = np.empty(grid.size)
        r_s_tab = np.empty(grid.size)
        shift, fca_loss, c_j_rings, r_s_rings = (np.zeros(n_rings) for _ in range(4))
        flags = np.zeros(n_rings, np.int8)
        t_ref = np.ascontiguousarray(ring_rows[:, phase.RING_PARAMETER_COLUMN_REFERENCE_TEMPERATURE])
        # evaluate every ring at each grid voltage and keep the selected ring.
        for i, v in enumerate(grid):
            phase.physics_evaluate_ring_resonance_shifts(ring_rows, t_ref, np.full(n_rings, float(v)), phase_params.grid,
                                      phase_params.dneff[table_row], phase_params.alpha_fca[table_row],
                                      phase_params.capacitance[table_row], phase_params.r_series[table_row], shift,
                                      fca_loss, c_j_rings, r_s_rings, flags)
            c_j_tab[i] = c_j_rings[ring]
            r_s_tab[i] = r_s_rings[ring] * float(r_s_scale)  # r_s_scale multiplies R_s
        # R_drv = pp.datapath.driver_output_resistance_ohm unless `r_drv_ohm` is given.
        if r_drv_ohm is None:
            # a per-world resistance is indexed by world, and a single value is shared.
            r_drv_ohm = float(np.asarray(pp.datapath.driver_output_resistance_ohm, float).reshape(-1)[
                b if np.size(pp.datapath.driver_output_resistance_ohm) > 1 else 0])
            # a non-finite datapath value means the resistance is absent.
            if not np.isfinite(r_drv_ohm):
                raise ValueError("driver.output_resistance_ohm is absent; pass r_drv_ohm")
        return cls(grid, c_j_tab, r_s_tab, r_drv_ohm, c_pad_f=c_pad_f, rise_time_s=rise_time_s,
                   meta={"kind": "plant_params", "world": int(b), "ring": int(ring), "r_s_scale": float(r_s_scale),
                         "junction_model": pp.flags.junction_model})

    # static quantities
    # differential junction capacitance (F) at the reverse voltage v (V).
    def physics_junction_capacitance(
        self: DriverJunction,  # self = driver (mixed units) - junction tables of one ring - type DriverJunction
        v: ArrayLike,  # v = V (V) - reverse junction voltage - type ArrayLike scalar or array
    ) -> float | np.ndarray:  # return = C_j (F) - differential junction capacitance at each voltage - type float scalar or float array of the shape of v
        # linear interpolation in the table, holding the end values outside the grid.
        return np.interp(v, self.v_grid, self.c_j_tab)

    # series resistance (ohm) at the reverse voltage v (V).
    def physics_series_resistance(
        self: DriverJunction,  # self = driver (mixed units) - junction tables of one ring - type DriverJunction
        v: ArrayLike,  # v = V (V) - reverse junction voltage - type ArrayLike scalar or array
    ) -> float | np.ndarray:  # return = R_s (ohm) - series resistance at each voltage - type float scalar or float array of the shape of v
        # linear interpolation in the table, holding the end values outside the grid.
        return np.interp(v, self.v_grid, self.r_s_tab)

    # gaussian-edge standard deviation (s).
    @property
    def physics_edge_sigma(
        self: DriverJunction,  # self = driver (mixed units) - driver with its edge rise time - type DriverJunction
    ) -> float:  # return = sigma (s) - standard deviation of the Gaussian driver edge - type float scalar
        # convert the 10-90 % rise time to the Gaussian sigma.
        return physics_gaussian_sigma_from_rise(self.rise_time_s)

    # Write the small-signal RC denominator as 1 + s*tau + beta*(s*tau)^2 at the DC bias.
    def _physics_rc_coefficients(
        self: DriverJunction,  # self = driver (mixed units) - pad and junction network at the chosen bias - type DriverJunction
        v_bias: float,  # v_bias = V_bias (V) - bias at which the junction capacitance and resistance are linearized - type float scalar
    ) -> tuple[
        float,  # return[0] = tau (s) - coefficient of s in the two-node voltage transfer denominator - type float scalar
        float,  # return[1] = beta (1) - coefficient of s squared divided by tau squared - type float scalar
    ]:
        # cj is differential junction capacitance in F. rs is its series resistance in ohms.
        cj = float(self.physics_junction_capacitance(v_bias))
        rs = float(self.physics_series_resistance(v_bias))
        # pad and junction are the separate RC delays in seconds that multiply to give the second-order term.
        pad, junction = self.r_drv_ohm * self.c_pad_f, rs * cj
        # tau also includes the time for the source resistance to charge the junction capacitance.
        tau = pad + (self.r_drv_ohm + rs) * cj
        # beta vanishes for a single RC node. Dividing each delay by tau keeps the product dimensionless.
        return (
            tau,
            (pad / tau) * (junction / tau),
        )

    # small-signal V_j/V_src (complex) at the frequencies f_hz (Hz) and bias v_bias (V) (module comments).
    # with include_driver, it also has the Gaussian driver edge exp(-(2 pi f sigma)^2/2).
    def physics_electrical_response(
        self: DriverJunction,  # self = driver (mixed units) - driver and junction network of one ring - type DriverJunction
        v_bias: float,  # v_bias = V_bias (V) - reverse junction bias - type float scalar
        f_hz: ArrayLike,  # f_hz = f (Hz) - modulation frequencies - type ArrayLike of length n_f
        include_driver: bool = True,  # include_driver = flag (1) - include the Gaussian driver edge - type bool scalar
    ) -> np.ndarray:  # return = V_j/V_src (1) - complex small-signal junction response at each frequency - type complex array of length n_f
        # s = i 2 pi f is the Laplace variable at each frequency.
        s = 2j * math.pi * np.atleast_1d(np.asarray(f_hz, dtype=float))
        tau, beta = self._physics_rc_coefficients(v_bias)
        # z is the dimensionless complex frequency s*tau.
        z = s * tau
        # The two-node voltage divider gives V_j/V_src = 1/(1 + z + beta*z^2).
        response = 1.0 / (1.0 + z + beta * z * z)
        # the Gaussian driver edge multiplies the response by exp(-(2 pi f sigma)^2/2).
        if include_driver and self.rise_time_s > 0:
            response = response * np.exp(-0.5 * (np.abs(s) * self.physics_edge_sigma) ** 2)  # |s| = 2 pi f
        return response

    # 3 dB frequency (Hz) of |V_j/V_src| at bias v_bias (V), without the driver edge.
    def physics_rc_pole_frequency(
        self: DriverJunction,  # self = driver (mixed units) - driver and junction network of one ring - type DriverJunction
        v_bias: float,  # v_bias = V_bias (V) - reverse junction bias - type float scalar
    ) -> float:  # return = f_3dB (Hz) - first half-power frequency of the electrical response - type float scalar
        tau, beta = self._physics_rc_coefficients(v_bias)
        # At half power the denominator has squared magnitude 2. With x = (2 pi f tau)^2 it is (1 - beta*x)^2 + x.
        a = 1.0 - 2.0 * beta  # a is the coefficient of x in the expanded half-power equation
        # The positive root of beta^2 x^2 + a x - 1 = 0 also works at beta = 0, where x equals one.
        x = 2.0 / (a + math.hypot(a, 2.0 * beta))
        # Convert the dimensionless angular frequency sqrt(x) to cycles per second.
        return math.sqrt(x) / (2.0 * math.pi * tau)

    # fastest time constant of the network over the grid (s).
    # it sets the RK4 substep.
    def physics_fastest_time_constant(
        self: DriverJunction,  # self = driver (mixed units) - driver and junction network of one ring - type DriverJunction
    ) -> float:  # return = tau_min (s) - fastest time constant of the network - type float scalar
        # The 0.001 ohm numerical floor keeps a zero tabulated series resistance from forcing a zero time step.
        rs_min = max(float(np.min(self.r_s_tab)), 1e-3)
        cj_min = float(np.min(self.c_j_tab))  # smallest tabulated junction capacitance
        # the pad node adds a second time constant.
        if self.c_pad_f > 0 and self.r_drv_ohm > 0:
            # R_drv R_s/(R_drv + R_s) is the parallel combination of the two resistances.
            r_parallel = self.r_drv_ohm * rs_min / (self.r_drv_ohm + rs_min)
            # the faster of R_s C_j and the parallel resistance times C_pad.
            return min(rs_min * cj_min, r_parallel * self.c_pad_f)
        # one node - the single time constant (R_drv + R_s) C_j.
        return (self.r_drv_ohm + rs_min) * cj_min

    # (V_lo, V_hi, flags) of the NRZ levels by mrm.plant.electrical.physics_binary_voltage_levels_row.
    # v_bias (V) and swing_vpp (V).
    # level_mode 0 centered on the bias, 1 one-sided.
    # the levels are clamped to the -0.5 .. 4.0 V junction grid, and the electrical flags say when.
    def physics_nrz_levels(
        self: DriverJunction,  # self = driver (mixed units) - driver and junction network of one ring - type DriverJunction
        v_bias: float,  # v_bias = V_bias (V) - reverse junction bias - type float scalar
        swing_vpp: float,  # swing_vpp = V_pp (V) - peak-to-peak drive swing - type float scalar
        level_mode: int = 0,  # level_mode = mode (1) - 0 centres the levels on the bias, 1 makes them one-sided - type int scalar
    ) -> tuple[
        float,  # return[0] = V_lo (V) - reverse voltage of bit 0 - type float scalar
        float,  # return[1] = V_hi (V) - reverse voltage of bit 1 - type float scalar
        int,  # return[2] = flags (1) - electrical flags that report clamping - type int scalar
    ]:
        from mrm.plant import electrical
        # the plant level helper writes one row into these length-one buffers.
        v_lo = np.zeros(1)
        v_hi = np.zeros(1)
        flags = np.zeros(1, np.int8)
        electrical.physics_binary_voltage_levels_row(np.array([float(v_bias)]), np.array([float(swing_vpp)]), int(level_mode),
                                  electrical.JUNCTION_GRID_V_MIN, electrical.JUNCTION_GRID_V_MAX, v_lo, v_hi, flags)
        return (
            float(v_lo[0]),
            float(v_hi[0]),
            int(flags[0]),
        )

    # dynamics
    # junction voltage for the cyclic pattern `bits` over [-n_warm_bits t_bit, n_bits t_bit].
    # the grid is the half-step grid h/2 = t_bit/(2 samples_per_bit).
    # the run starts in the DC state at -n_warm_bits t_bit (default — the whole pattern if it has at most 256 bits, else 64 bits. the network settles in a few ps).
    # v_lo, v_hi — the NRZ levels (V).
    # n_sub — RK4 substeps per half step (default from `physics_fastest_time_constant` and the edge).
    def solver_junction_waveform(
        self: DriverJunction,  # self = driver (mixed units) - driver and junction network of one ring - type DriverJunction
        bits: ArrayLike,  # bits = b_k (1) - cyclic bit pattern of zeros and ones - type ArrayLike of length n_bits
        t_bit_s: float,  # t_bit_s = T (s) - bit period - type float scalar
        samples_per_bit: int,  # samples_per_bit = S (1) - full-step grid points per bit - type int scalar
        v_lo: float,  # v_lo = V_lo (V) - reverse source voltage of bit 0 - type float scalar
        v_hi: float,  # v_hi = V_hi (V) - reverse source voltage of bit 1 - type float scalar
        *,
        n_warm_bits: int | None = None,  # n_warm_bits = n_warm (1) - bits run before t = 0, or None for the default warm-up - type int scalar or None
        n_sub: int | None = None,  # n_sub = n_sub (1) - RK4 substeps per half step, or None to derive them from physics_fastest_time_constant and the edge - type int scalar or None
    ) -> JunctionRun:  # return = run (mixed units) - times, source and junction voltages on the half-step grid - type JunctionRun
        bits = np.ascontiguousarray(np.asarray(bits, dtype=np.uint8))
        n_bits = bits.size
        # a run needs at least one bit and two samples per bit.
        if n_bits < 1 or samples_per_bit < 2:
            raise ValueError("need at least one bit and samples_per_bit >= 2")
        # without a warm-up length, choose the default.
        if n_warm_bits is None:
            # the whole pattern if it has at most 256 bits, else 64 bits, since the network settles in a few ps.
            n_warm_bits = n_bits if n_bits <= 256 else 64
        # the half-step grid is h/2 = t_bit/(2 samples_per_bit).
        h_half = t_bit_s / (2 * samples_per_bit)
        # Choose at least ten integration steps per estimated RC time and two per Gaussian edge width sigma.
        if n_sub is None:
            h_sub_max = 0.1 * self.physics_fastest_time_constant()  # a tenth of the fastest time constant
            # a Gaussian edge also limits the substep.
            if self.rise_time_s > 0:
                h_sub_max = min(h_sub_max, 0.5 * self.physics_edge_sigma)  # at most half the edge sigma
            # the fewest substeps that keep each one within h_sub_max.
            n_sub = max(1, int(math.ceil(h_half / h_sub_max)))
        # 2 samples_per_bit half steps for every warm-up and pattern bit.
        n_half = 2 * samples_per_bit * (n_bits + n_warm_bits)
        # a larger grid would exceed the memory budget of one run.
        if n_half > MAX_HALF_STEPS:
            raise ValueError(f"{n_bits + n_warm_bits} bits x {samples_per_bit} samples/bit = {n_half:.3g} half steps "
                             f"exceed MAX_HALF_STEPS = {MAX_HALF_STEPS:.3g} (about 100 B each through solver_ring_waveform): use a "
                             f"pattern segment (helper_prbs_bits(order, n_bits)) or fewer samples per bit")
        # n_half steps give n_half + 1 voltage samples.
        v_j = np.empty(n_half + 1)
        v_src = np.empty(n_half + 1)
        # the run starts at -n_warm_bits t_bit.
        start_time = -n_warm_bits * t_bit_s
        solver_junction_network_voltages(start_time, h_half, bits, float(t_bit_s), self.physics_edge_sigma, float(v_lo), float(v_hi),
                           self.r_drv_ohm, self.c_pad_f, self.v_grid, self.c_j_tab, self.r_s_tab, int(n_sub), v_j,
                           v_src)
        # sample k of the half-step grid sits at start_time + k h/2.
        times = start_time + h_half * np.arange(n_half + 1)
        return JunctionRun(times, v_src, v_j, bits, float(t_bit_s), int(samples_per_bit), int(n_warm_bits),
                           levels=(float(v_lo), float(v_hi)))

    # 10-90 % rise and fall times (s) of the junction response to one long bit (driver edge + RC network).
    # quantity "charge" — of Q_j(t) = int C_j dV.
    # the resonance shift is proportional to the removed charge (compact-model notes, section 5.3), so this is the edge that the optics sees.
    # quantity "voltage" — of V_j(t).
    # returns {"rise", "fall", "mean"} in s, for the rise-time key of the normalized LUT (lut.py).
    def physics_step_rise_times(
        self: DriverJunction,  # self = driver (mixed units) - driver and junction network of one ring - type DriverJunction
        v_lo: float,  # v_lo = V_lo (V) - reverse source voltage of bit 0 - type float scalar
        v_hi: float,  # v_hi = V_hi (V) - reverse source voltage of bit 1 - type float scalar
        t_bit_s: float = 400e-12,  # t_bit_s = T (s) - bit period of the test pattern - type float scalar
        samples_per_bit: int = 4000,  # samples_per_bit = S (1) - full-step grid points per bit - type int scalar
        quantity: str = "charge",  # quantity = quantity (1) - "charge" for Q_j(t) or "voltage" for V_j(t) - type str scalar
    ) -> dict:  # return = times (s) - rise, fall and mean of the 10-90 % edge times - type dict
        # one long bit of three ones between zeros gives one rising and one falling edge.
        bits = np.array([0, 1, 1, 1, 0, 0, 0, 0], np.uint8)
        run = self.solver_junction_waveform(bits, t_bit_s, samples_per_bit, v_lo, v_hi, n_warm_bits=1)
        times, voltage = run.t_s, run.v_j
        # quantity "charge" measures Q_j(t) = int C_j dV, the edge that the optics sees.
        if quantity == "charge":
            # trapezoidal integral of C_j over a fine voltage grid between the two levels.
            v_fine = np.linspace(min(v_lo, v_hi), max(v_lo, v_hi), 2001)
            # Q_j(V) = cumulative sum of (C_j(V_k) + C_j(V_k+1))/2 dV, starting at zero charge.
            charge = np.concatenate([[0.0], np.cumsum(0.5 * (self.physics_junction_capacitance(v_fine[1:]) + self.physics_junction_capacitance(v_fine[:-1]))
                                                      * np.diff(v_fine))])
            # Q_j(t) interpolates the charge table at the junction voltage of each sample.
            response = np.interp(voltage, v_fine, charge)
        # quantity "voltage" measures V_j(t) directly.
        elif quantity == "voltage":
            response = voltage
        else:
            # no other edge quantity is defined.
            raise ValueError("quantity must be 'charge' or 'voltage'")
        # normalize the response between its first and largest values.
        y0, y1 = response[0], response.max()
        edge = (response - y0) / (y1 - y0)                      # edge normalized to the range 0 .. 1

        in_rise = (times >= 0) & (times < 3 * t_bit_s)           # the 0 -> 1 edge at t = t_bit
        in_fall = times >= 3 * t_bit_s                       # the 1 -> 0 edge at t = 4 t_bit
        # each 10-90 % time is the difference of the 0.1 and 0.9 crossings.
        t_rise = _helper_level_crossing_time(times[in_rise], edge[in_rise], 0.9, True) - _helper_level_crossing_time(times[in_rise], edge[in_rise], 0.1, True)
        # the fall time runs from the 0.9 crossing to the 0.1 crossing of the falling edge.
        t_fall = _helper_level_crossing_time(times[in_fall], edge[in_fall], 0.1, False) - _helper_level_crossing_time(times[in_fall], edge[in_fall], 0.9,
            False)
        # the mean of the rise and fall times keys the normalized LUT.
        return {"rise": float(t_rise), "fall": float(t_fall), "mean": 0.5 * float(t_rise + t_fall)}


# time at which the normalized edge seg_e first crosses `level` (linear interpolation).
def _helper_level_crossing_time(
    seg_t: np.ndarray,  # seg_t = t (s) - sample times of the edge segment - type float array of length n_seg
    seg_e: np.ndarray,  # seg_e = e (1) - normalized edge at each sample time - type float array of length n_seg
    level: float,  # level = e_level (1) - normalized crossing level - type float scalar
    rising: bool,  # rising = flag (1) - True for a rising edge, False for a falling edge - type bool scalar
) -> float:  # return = t_cross (s) - interpolated crossing time - type float scalar
    # the first sample at or beyond the level in the edge direction.
    idx = np.nonzero(seg_e >= level)[0] if rising else np.nonzero(seg_e <= level)[0]
    # i is the index of the first sample past the level.
    i = int(idx[0])
    # interpolate between the bracketing samples, ordered so the edge values increase.
    return np.interp(level, [seg_e[i - 1], seg_e[i]] if rising else [seg_e[i], seg_e[i - 1]],
                     [seg_t[i - 1], seg_t[i]] if rising else [seg_t[i], seg_t[i - 1]])
