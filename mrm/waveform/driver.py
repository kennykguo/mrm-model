# turn a bit pattern into the junction voltage that drives waveform optics.
# `prbs` and `markov_bits` generate cyclic patterns.
# DriverJunction applies a Gaussian source edge, driver resistance, junction series resistance, and voltage-dependent differential capacitance.
# tcmt_time.py converts the resulting voltage to optical fields.
# eye.py connects these stages.
# the Gaussian driver waveform is assumed because no G25 or G26 waveform is published.
# its 10-90 percent rise is 2.5631 sigma.
# bit 1 uses the higher reverse voltage.
# the plant's level helper selects centred or one-sided levels.
# without pad capacitance, C_j(V_j) dV_j/dt = (V_src - V_j)/(R_drv + R_s(V_j)).
# with a pad, C_pad dV_pad/dt = (V_src - V_pad)/R_drv - (V_pad - V_j)/R_s(V_j), and C_j(V_j) dV_j/dt = (V_pad - V_j)/R_s(V_j).
# C_j = dQ_j/dV is differential capacitance, so C_j dV_j/dt is charge current.
# voltage is the integration state.
# ring-level C and R tables include active junction fraction and ring length.
# units are V, F, ohm, and s.
# RK4 substeps resolve the fastest RC scale and Gaussian source edge.
# `from_plant_params` builds the electrical model from the same plant tables.
# `run` returns voltages on the half-step grid needed by the optical integrator.
# `h_electrical` provides the linearized response.
# `step_rise_time_s` can measure voltage or charge edges.
# charge rise is the LUT's optical-edge input.
# PRBS uses the same recurrence as the control data path.
# Markov patterns set
# P(1->0) = td/(2 p1) and P(0->1) = td/(2 (1 - p1)), so transition density
# must satisfy td <= 2 min(p1, 1 - p1).
# statistics include the cyclic boundary.
# see docs/research/03_mrm_compact_models.md for the circuit derivation.
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numba import njit

__all__ = [
    "PRBS_TAPS", "prbs", "markov_bits", "pattern_stats", "rise_to_sigma", "sigma_to_rise",
    "nrz_source_nb", "junction_rc_run_nb", "DriverJunction", "JunctionRun", "MAX_HALF_STEPS",
]

# ITU-T O.150 PRBS polynomials x^k + x^t + 1 - k -> t (the same table as mrm.plant.datapath.PRBS_TAPS)
PRBS_TAPS = {7: 6, 9: 5, 15: 14, 23: 18, 31: 28}
_RISE_10_90_PER_SIGMA = 2.0 * 1.2815515655446004   # 10-90 % width of the standard normal CDF, in units of sigma
# largest half-step grid of one run (DriverJunction.run, hence simulate).
# a run through simulate needs about 100 B per half step, so 2.5e7 half steps are about 2.5 GB on the shared 16 GB machine.
# (PRBS15 at 64 samples per bit is 4.2e6 half steps - a full PRBS23 period is not practical - use a segment.)
MAX_HALF_STEPS = 25_000_000


# patterns
# pRBS-`order` bits (uint8) — a_m = a_{m-t} XOR a_{m-k} from the all-ones seed (ITU-T O.150 taps).
# n_bits defaults to one period 2^k - 1 (allowed for k <= 23).
# PRBS31 needs an explicit n_bits (a segment).
def prbs(
    order: int,
    n_bits: int | None = None,
) -> np.ndarray:
    if order not in PRBS_TAPS:
        raise ValueError(f"unknown PRBS order {order}; known {sorted(PRBS_TAPS)}")
    period = (1 << order) - 1
    if n_bits is None:
        if order > 23:
            raise ValueError("give n_bits for PRBS31 (period 2^31 - 1 bits)")
        n_bits = period
    if n_bits < 1:
        raise ValueError("n_bits must be >= 1")
    return _prbs_nb(order, PRBS_TAPS[order], int(n_bits))


# (mark density, cyclic transition density) of a bit pattern.
def pattern_stats(
    bits,
) -> tuple[
    float,
    float,
]:
    pattern = np.asarray(bits, dtype=np.int64)
    if pattern.size == 0:
        raise ValueError("empty pattern")
    return (
        float(pattern.mean()),
        float(np.mean(pattern != np.roll(pattern, 1))),
    )


# select a finite Markov pattern close to requested mark and transition densities.
# try `n_tries` seeds in order and minimize the sum of absolute density errors.
# measure transitions cyclically.
# finite-pattern statistics can differ from the request.
# require positive transition density and both bit levels.
def markov_bits(
    n_bits: int,
    mark_density: float,
    transition_density: float,
    seed: int = 0,
    n_tries: int = 64,
) -> np.ndarray:
    p1 = float(mark_density)
    td = float(transition_density)
    if not 0.0 < p1 < 1.0:
        raise ValueError("mark_density must be in (0, 1)")
    if not 0.0 < td <= 2.0 * min(p1, 1.0 - p1) + 1e-12:
        raise ValueError("transition_density must be in (0, 2 min(p1, 1 - p1)] (a cyclic pattern without "
                         "transitions is constant, so its mark density is 0 or 1)")
    p10 = td / (2.0 * p1)              # P(1 -> 0)
    p01 = td / (2.0 * (1.0 - p1))      # P(0 -> 1)
    best, best_err = None, np.inf
    for trial_seed in range(int(seed), int(seed) + int(n_tries)):
        uniforms = np.random.default_rng(trial_seed).random(int(n_bits))
        pattern = _markov_chain_nb(uniforms, p1, p10, p01)
        actual_marks, actual_transitions = pattern_stats(pattern)
        error = abs(actual_marks - p1) + abs(actual_transitions - td)
        if error < best_err:
            best, best_err = pattern, error
    return best


# gaussian edge — sigma (s) from the 10-90 % rise time (s).
def rise_to_sigma(rise_time_10_90_s: float) -> float:
    return float(rise_time_10_90_s) / _RISE_10_90_PER_SIGMA


# gaussian edge — 10-90 % rise time (s) from sigma (s).
def sigma_to_rise(sigma_s: float) -> float:
    return float(sigma_s) * _RISE_10_90_PER_SIGMA


# n PRBS bits of the polynomial x^k + x^t + 1 from the all-ones seed.
@njit(cache=True)
def _prbs_nb(
    k: int,
    t: int,
    n: int,
) -> np.ndarray:
    a = np.empty(n + k, np.uint8)
    for i in range(k):
        a[i] = 1
    for m in range(k, n + k):
        a[m] = a[m - t] ^ a[m - k]
    return a[:n].copy()


# two-state Markov chain driven by the uniforms u — start 1 with probability p1, then flip 1 -> 0 with p10 and 0 -> 1 with p01.
@njit(cache=True)
def _markov_chain_nb(
    u: np.ndarray,
    p1: float,
    p10: float,
    p01: float,
) -> np.ndarray:
    n = u.shape[0]
    b = np.empty(n, np.uint8)
    b[0] = 1 if u[0] < p1 else 0
    for i in range(1, n):
        if b[i - 1]:
            b[i] = 0 if u[i] < p10 else 1
        else:
            b[i] = 1 if u[i] < p01 else 0
    return b


# driver source
# phi(z), the standard normal CDF.
@njit(cache=True)
def _std_normal_cdf(
    z: float,
) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


# gaussian-edged NRZ source voltage (V) at time t (s).
# Bit k (cyclic over the pattern) occupies [k t_bit, (k+1) t_bit) before the filter.
# v0, v1 — the voltages of bits 0 and 1 (V).
# sigma (s) is the Gaussian edge.
# sigma = 0 gives the ideal NRZ (right-continuous).
@njit(cache=True)
def nrz_source_nb(
    t: float,
    bits: np.ndarray,
    t_bit: float,
    sigma: float,
    v0: float,
    v1: float,
) -> float:
    n = bits.shape[0]
    j = int(math.floor(t / t_bit))
    if sigma <= 0.0:
        return v0 + (v1 - v0) * bits[j % n]
    # summation by parts - sum_k b_k [Phi_k - Phi_{k+1}] = b_ka + sum_{k = ka+1}^{kb} (b_k - b_{k-1}) Phi_k.
    # this is exact to Phi(-7) ~ 1e-12 when Phi_ka ~ 1 and Phi_{kb+1} ~ 0, and only the edges inside the window cost an erfc.
    n_window = int(math.ceil(7.0 * sigma / t_bit)) + 1
    ka = j - n_window
    level = float(bits[ka % n])
    prev = bits[ka % n]
    for k in range(ka + 1, j + n_window + 1):
        bk = bits[k % n]
        if bk != prev:
            level += (float(bk) - float(prev)) * _std_normal_cdf((t - k * t_bit) / sigma)
        prev = bk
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
@njit(cache=True)
def junction_rc_run_nb(
    t0: float,
    h_half: float,
    bits: np.ndarray,
    t_bit: float,
    sigma: float,
    v0: float,
    v1: float,
    r_drv: float,
    c_pad: float,
    grid: np.ndarray,
    c_tab: np.ndarray,
    rs_tab: np.ndarray,
    n_sub: int,
    out_vj: np.ndarray,
    out_vsrc: np.ndarray,
) -> None:
    two_node = c_pad > 0.0 and r_drv > 0.0
    v_src0 = nrz_source_nb(t0, bits, t_bit, sigma, v0, v1)
    v_pad = v_src0
    v_j = v_src0
    out_vj[0] = v_j
    out_vsrc[0] = v_src0
    h_sub = h_half / n_sub
    src_end = v_src0
    for j in range(1, out_vj.shape[0]):
        t_start = t0 + (j - 1) * h_half
        for i in range(n_sub):
            t = t_start + i * h_sub
            # the source at the start, middle and end of this substep (ideal NRZ, sigma = 0 - the value at the substep midpoint for all three, held over the substep, so a bit edge acts as a step at a substep boundary)
            if sigma <= 0.0:
                src_start = nrz_source_nb(t + 0.5 * h_sub, bits, t_bit, sigma, v0, v1)
                src_mid = src_start
                src_end = src_start
            else:
                src_start = src_end            # the source at the end of the previous substep
                src_mid = nrz_source_nb(t + 0.5 * h_sub, bits, t_bit, sigma, v0, v1)
                src_end = nrz_source_nb(t + h_sub, bits, t_bit, sigma, v0, v1)
            # classical RK4 on (v_pad, v_j) - k<n>p and k<n>j are the stage slopes (V/s) of v_pad and v_j
            k1p, k1j = _physics_network_rhs(src_start, v_pad, v_j, r_drv, c_pad, grid, c_tab, rs_tab, two_node)
            k2p, k2j = _physics_network_rhs(src_mid, v_pad + 0.5 * h_sub * k1p, v_j + 0.5 * h_sub * k1j, r_drv, c_pad,
                                            grid, c_tab, rs_tab, two_node)
            k3p, k3j = _physics_network_rhs(src_mid, v_pad + 0.5 * h_sub * k2p, v_j + 0.5 * h_sub * k2j, r_drv, c_pad,
                                            grid, c_tab, rs_tab, two_node)
            k4p, k4j = _physics_network_rhs(src_end, v_pad + h_sub * k3p, v_j + h_sub * k3j, r_drv, c_pad, grid,
                                            c_tab, rs_tab, two_node)
            v_pad += h_sub * (k1p + 2.0 * k2p + 2.0 * k3p + k4p) / 6.0
            v_j += h_sub * (k1j + 2.0 * k2j + 2.0 * k3j + k4j) / 6.0
            if not two_node:
                v_pad = v_j
        out_vj[j] = v_j
        out_vsrc[j] = nrz_source_nb(t0 + j * h_half, bits, t_bit, sigma, v0, v1)


# (dV_pad/dt, dV_j/dt) (V/s) of the junction network (module comments).
# dV_pad/dt = 0 for one node.
@njit(cache=True)
def _physics_network_rhs(
    v_src: float,
    v_pad: float,
    v_j: float,
    r_drv: float,
    c_pad: float,
    grid: np.ndarray,
    c_tab: np.ndarray,
    rs_tab: np.ndarray,
    two_node: bool,
) -> tuple[
    float,
    float,
]:
    junction_capacitance_f, series_resistance_ohm = _helper_interp_held_pair(v_j, grid, c_tab, rs_tab)
    if two_node:
        d_pad_voltage_dt_v_per_s = ((v_src - v_pad) / r_drv - (v_pad - v_j) / series_resistance_ohm) / c_pad
        d_junction_voltage_dt_v_per_s = (v_pad - v_j) / (series_resistance_ohm * junction_capacitance_f)
        return (
            d_pad_voltage_dt_v_per_s,
            d_junction_voltage_dt_v_per_s,
        )
    d_junction_voltage_dt_v_per_s = (v_src - v_j) / ((r_drv + series_resistance_ohm) * junction_capacitance_f)
    return (
        0.0,
        d_junction_voltage_dt_v_per_s,
    )


# linear interpolation of col on the increasing grid at a scalar x, end values held (by bisection — np.interp on a scalar is several times slower inside numba).
@njit(cache=True)
def _helper_interp_held(
    x: float,
    grid: np.ndarray,
    col: np.ndarray,
) -> float:
    g = grid.shape[0]
    if x <= grid[0]:
        return col[0]
    if x >= grid[g - 1]:
        return col[g - 1]
    lo = 0
    hi = g - 1
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if grid[mid] <= x:
            lo = mid
        else:
            hi = mid
    w = (x - grid[lo]) / (grid[hi] - grid[lo])
    return col[lo] + w * (col[hi] - col[lo])


# `_helper_interp_held` of two columns that share one bisection.
@njit(cache=True)
def _helper_interp_held_pair(
    x: float,
    grid: np.ndarray,
    col_a: np.ndarray,
    col_b: np.ndarray,
) -> tuple[
    float,
    float,
]:
    g = grid.shape[0]
    if x <= grid[0]:
        return (
            col_a[0],
            col_b[0],
        )
    if x >= grid[g - 1]:
        return (
            col_a[g - 1],
            col_b[g - 1],
        )
    lo = 0
    hi = g - 1
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if grid[mid] <= x:
            lo = mid
        else:
            hi = mid
    w = (x - grid[lo]) / (grid[hi] - grid[lo])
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
# rise_time_s — 10-90 % rise time of the Gaussian driver edge (s. no schema key — assumed, see docs/handoff/waveform.md).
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

    def __post_init__(
        self: DriverJunction,
    ) -> None:
        self.v_grid = np.ascontiguousarray(np.asarray(self.v_grid, dtype=float))
        if self.v_grid.ndim != 1 or self.v_grid.size < 2 or np.any(np.diff(self.v_grid) <= 0):
            raise ValueError("v_grid must be strictly increasing")
        for name in ("c_j_tab", "r_s_tab"):
            table = np.asarray(getattr(self, name), dtype=float)
            if table.ndim == 0:
                table = np.full(self.v_grid.shape, float(table))
            if table.shape != self.v_grid.shape or not np.all(np.isfinite(table)):
                raise ValueError(f"{name} must be finite with the shape of v_grid")
            setattr(self, name, np.ascontiguousarray(table))
        if np.any(self.c_j_tab <= 0) or np.any(self.r_s_tab < 0):
            raise ValueError("need C_j > 0 and R_s >= 0")
        if not (np.isfinite(self.r_drv_ohm) and self.r_drv_ohm >= 0) or self.c_pad_f < 0 or self.rise_time_s < 0:
            raise ValueError("need finite r_drv_ohm >= 0, c_pad_f >= 0, rise_time_s >= 0")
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
    def from_plant_params(
        cls: type[DriverJunction],
        pp,
        b: int = 0,
        ring: int = 0,
        *,
        rise_time_s: float,
        c_pad_f: float = 0.0,
        r_drv_ohm: float | None = None,
        r_s_scale: float = 1.0,
    ) -> "DriverJunction":
        from mrm.plant import phase

        phase_params = phase.PhaseParams.packing_ring_phase_parameters(pp)
        ring_rows = phase_params.ring[b]                 # (N, N_RP) - the phase-model parameters of world b
        table_row = phase_params.helper_junction_table_row(b)            # row of the junction table for world b
        n_rings = ring_rows.shape[0]
        grid = phase_params.grid
        c_j_tab = np.empty(grid.size)
        r_s_tab = np.empty(grid.size)
        shift, fca_loss, c_j_rings, r_s_rings = (np.zeros(n_rings) for _ in range(4))
        flags = np.zeros(n_rings, np.int8)
        t_ref = np.ascontiguousarray(ring_rows[:, phase.RING_PARAMETER_COLUMN_REFERENCE_TEMPERATURE])
        for i, v in enumerate(grid):
            phase.physics_evaluate_ring_resonance_shifts(ring_rows, t_ref, np.full(n_rings, float(v)), phase_params.grid,
                                      phase_params.dneff[table_row], phase_params.alpha_fca[table_row],
                                      phase_params.capacitance[table_row], phase_params.r_series[table_row], shift,
                                      fca_loss, c_j_rings, r_s_rings, flags)
            c_j_tab[i] = c_j_rings[ring]
            r_s_tab[i] = r_s_rings[ring] * float(r_s_scale)
        if r_drv_ohm is None:
            r_drv_ohm = float(np.asarray(pp.datapath.driver_output_resistance_ohm, float).reshape(-1)[
                b if np.size(pp.datapath.driver_output_resistance_ohm) > 1 else 0])
            if not np.isfinite(r_drv_ohm):
                raise ValueError("driver.output_resistance_ohm is absent; pass r_drv_ohm")
        return cls(grid, c_j_tab, r_s_tab, r_drv_ohm, c_pad_f=c_pad_f, rise_time_s=rise_time_s,
                   meta={"kind": "plant_params", "world": int(b), "ring": int(ring), "r_s_scale": float(r_s_scale),
                         "junction_model": pp.flags.junction_model})

    # static quantities
    # differential junction capacitance (F) at the reverse voltage v (V).
    def c_j(
        self: DriverJunction,
        v,
    ):
        return np.interp(v, self.v_grid, self.c_j_tab)

    # series resistance (ohm) at the reverse voltage v (V).
    def r_s(
        self: DriverJunction,
        v,
    ):
        return np.interp(v, self.v_grid, self.r_s_tab)

    # gaussian-edge standard deviation (s).
    @property
    def sigma_s(
        self: DriverJunction,
    ) -> float:
        return rise_to_sigma(self.rise_time_s)

    # small-signal V_j/V_src (complex) at the frequencies f_hz (Hz) and bias v_bias (V) (module comments).
    # with include_driver, it also has the Gaussian driver edge exp(-(2 pi f sigma)^2/2).
    def h_electrical(
        self: DriverJunction,
        v_bias: float,
        f_hz,
        include_driver: bool = True,
    ) -> np.ndarray:
        s = 2j * math.pi * np.atleast_1d(np.asarray(f_hz, dtype=float))
        c_j = float(self.c_j(v_bias))
        r_s = float(self.r_s(v_bias))
        r_drv = self.r_drv_ohm
        c_pad = self.c_pad_f
        if c_pad > 0 and r_drv > 0:
            response = 1.0 / (1.0 + s * (r_drv * c_pad + (r_drv + r_s) * c_j) + s * s * r_drv * r_s * c_pad * c_j)
        else:
            response = 1.0 / (1.0 + s * (r_drv + r_s) * c_j)
        if include_driver and self.rise_time_s > 0:
            response = response * np.exp(-0.5 * (np.abs(s) * self.sigma_s) ** 2)
        return response

    # 3 dB frequency (Hz) of |V_j/V_src| at bias v_bias (V), without the driver edge.
    def rc_pole_hz(
        self: DriverJunction,
        v_bias: float,
    ) -> float:
        from scipy.optimize import brentq
        half_power_gap = lambda x: abs(self.h_electrical(v_bias, x, include_driver=False)[0]) ** 2 - 0.5  # noqa: E731
        hi = 1e9
        while half_power_gap(hi) > 0:
            hi *= 2.0
        return float(brentq(half_power_gap, 1e6, hi, xtol=1e3))

    # fastest time constant of the network over the grid (s).
    # it sets the RK4 substep.
    def tau_min_s(
        self: DriverJunction,
    ) -> float:
        rs_min = max(float(np.min(self.r_s_tab)), 1e-3)
        cj_min = float(np.min(self.c_j_tab))
        if self.c_pad_f > 0 and self.r_drv_ohm > 0:
            r_parallel = self.r_drv_ohm * rs_min / (self.r_drv_ohm + rs_min)
            return min(rs_min * cj_min, r_parallel * self.c_pad_f)
        return (self.r_drv_ohm + rs_min) * cj_min

    # (V_lo, V_hi, flags) of the NRZ levels by mrm.plant.electrical.physics_binary_voltage_levels_row.
    # v_bias (V) and swing_vpp (V).
    # level_mode 0 centered on the bias, 1 one-sided.
    # the levels are clamped to the -0.5 .. 4.0 V junction grid, and the electrical flags say when.
    def levels(
        self: DriverJunction,
        v_bias: float,
        swing_vpp: float,
        level_mode: int = 0,
    ) -> tuple[
        float,
        float,
        int,
    ]:
        from mrm.plant import electrical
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
    # n_sub — RK4 substeps per half step (default from `tau_min_s` and the edge).
    def run(
        self: DriverJunction,
        bits,
        t_bit_s: float,
        samples_per_bit: int,
        v_lo: float,
        v_hi: float,
        *,
        n_warm_bits: int | None = None,
        n_sub: int | None = None,
    ) -> JunctionRun:
        bits = np.ascontiguousarray(np.asarray(bits, dtype=np.uint8))
        n_bits = bits.size
        if n_bits < 1 or samples_per_bit < 2:
            raise ValueError("need at least one bit and samples_per_bit >= 2")
        if n_warm_bits is None:
            n_warm_bits = n_bits if n_bits <= 256 else 64
        h_half = t_bit_s / (2 * samples_per_bit)
        if n_sub is None:
            h_sub_max = 0.1 * self.tau_min_s()
            if self.rise_time_s > 0:
                h_sub_max = min(h_sub_max, 0.5 * self.sigma_s)
            n_sub = max(1, int(math.ceil(h_half / h_sub_max)))
        n_half = 2 * samples_per_bit * (n_bits + n_warm_bits)
        if n_half > MAX_HALF_STEPS:
            raise ValueError(f"{n_bits + n_warm_bits} bits x {samples_per_bit} samples/bit = {n_half:.3g} half steps "
                             f"exceed MAX_HALF_STEPS = {MAX_HALF_STEPS:.3g} (about 100 B each through simulate): use a "
                             f"pattern segment (prbs(order, n_bits)) or fewer samples per bit")
        v_j = np.empty(n_half + 1)
        v_src = np.empty(n_half + 1)
        start_time = -n_warm_bits * t_bit_s
        junction_rc_run_nb(start_time, h_half, bits, float(t_bit_s), self.sigma_s, float(v_lo), float(v_hi),
                           self.r_drv_ohm, self.c_pad_f, self.v_grid, self.c_j_tab, self.r_s_tab, int(n_sub), v_j,
                           v_src)
        times = start_time + h_half * np.arange(n_half + 1)
        return JunctionRun(times, v_src, v_j, bits, float(t_bit_s), int(samples_per_bit), int(n_warm_bits),
                           levels=(float(v_lo), float(v_hi)))

    # 10-90 % rise and fall times (s) of the junction response to one long bit (driver edge + RC network).
    # quantity "charge" — of Q_j(t) = int C_j dV.
    # the resonance shift is proportional to the removed charge (compact-model notes, section 5.3), so this is the edge that the optics sees.
    # quantity "voltage" — of V_j(t).
    # returns {"rise", "fall", "mean"} in s, for the rise-time key of the normalized LUT (lut.py).
    def step_rise_time_s(
        self: DriverJunction,
        v_lo: float,
        v_hi: float,
        t_bit_s: float = 400e-12,
        samples_per_bit: int = 4000,
        quantity: str = "charge",
    ) -> dict:
        bits = np.array([0, 1, 1, 1, 0, 0, 0, 0], np.uint8)
        run = self.run(bits, t_bit_s, samples_per_bit, v_lo, v_hi, n_warm_bits=1)
        times, voltage = run.t_s, run.v_j
        if quantity == "charge":
            v_fine = np.linspace(min(v_lo, v_hi), max(v_lo, v_hi), 2001)
            charge = np.concatenate([[0.0], np.cumsum(0.5 * (self.c_j(v_fine[1:]) + self.c_j(v_fine[:-1]))
                                                      * np.diff(v_fine))])
            response = np.interp(voltage, v_fine, charge)
        elif quantity == "voltage":
            response = voltage
        else:
            raise ValueError("quantity must be 'charge' or 'voltage'")
        y0, y1 = response[0], response.max()
        edge = (response - y0) / (y1 - y0)                      # normalized to 0 .. 1

        # time at which the normalized edge seg_e first crosses `level` (linear interpolation).
        def crossing(
            seg_t,
            seg_e,
            level,
            rising,
        ):
            idx = np.nonzero(seg_e >= level)[0] if rising else np.nonzero(seg_e <= level)[0]
            i = int(idx[0])
            return np.interp(level, [seg_e[i - 1], seg_e[i]] if rising else [seg_e[i], seg_e[i - 1]],
                             [seg_t[i - 1], seg_t[i]] if rising else [seg_t[i], seg_t[i - 1]])

        in_rise = (times >= 0) & (times < 3 * t_bit_s)           # the 0 -> 1 edge at t = t_bit
        in_fall = times >= 3 * t_bit_s                       # the 1 -> 0 edge at t = 4 t_bit
        t_rise = crossing(times[in_rise], edge[in_rise], 0.9, True) - crossing(times[in_rise], edge[in_rise], 0.1, True)
        t_fall = crossing(times[in_fall], edge[in_fall], 0.1, False) - crossing(times[in_fall], edge[in_fall], 0.9,
            False)
        return {"rise": float(t_rise), "fall": float(t_fall), "mean": 0.5 * float(t_rise + t_fall)}
