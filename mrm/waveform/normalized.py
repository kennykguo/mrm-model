# compute normalized ring waveforms and sample their mean energy and optical modulation amplitude.
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from mrm.waveform.driver import pattern_stats
from mrm.waveform.eye import _helper_best_phase
from mrm.waveform.propagation import _physics_mode_step

_LN9 = math.log(9.0)   # 10-90 % rise of a single pole = tau_e ln 9


# samples per UI of a normalized node — at least `base`, and h <= tau_p/2 (rounded up to a multiple of 8).
def samples_per_bit_for(
    tau_ui: float,
    base: int = 32,
) -> int:
    return max(int(base), 8 * int(math.ceil(2.0 / (8.0 * tau_ui))))


# normalized node
# run one normalized node on an arbitrary cyclic pattern (for example a PRBS), without the table.
# x0, x1 — the static detunings (2 Delta/kappa) of levels 0 and 1.
# tau_ui = tau_p/UI.
# tr_ui = t_r/UI.
# returns {"u_td", "u_st", "c_mean", "oma_drop_td", "oma_drop_st", "oma_thru_td" (n_re,), "oma_thru_st" (n_re,), "re", "p1", "td", "samples_per_bit"}, with the OMA in u units (drop) and in P_in units (through).
def normalized_node(
    x0: float,
    x1: float,
    bits,
    tau_ui: float,
    tr_ui: float,
    re_grid=(0.5,),
    *,
    samples_per_bit: int | None = None,
    n_warm: int | None = None,
) -> dict:
    bits = np.ascontiguousarray(np.asarray(bits, dtype=np.uint8))
    samples = samples_per_bit_for(tau_ui) if samples_per_bit is None else int(samples_per_bit)
    warm_bits = min(bits.size, 32) if n_warm is None else int(n_warm)
    coupling_ratios = np.ascontiguousarray(np.asarray(re_grid, dtype=float))
    energy_outputs = np.zeros(4)
    through_outputs = np.zeros((2, coupling_ratios.size))
    _normalized_node_nb(float(x0), float(x1), bits, warm_bits, samples, float(tau_ui), float(tr_ui),
        coupling_ratios, energy_outputs, through_outputs)
    p1, td = pattern_stats(bits)
    return {"u_td": energy_outputs[0], "u_st": energy_outputs[1], "c_mean": energy_outputs[0] / energy_outputs[1],
        "oma_drop_td": energy_outputs[2], "oma_drop_st": energy_outputs[3],
            "oma_thru_td": through_outputs[0].copy(), "oma_thru_st": through_outputs[1].copy(),
                "re": coupling_ratios, "p1": p1, "td": td,
            "samples_per_bit": samples}


# mean-energy correction c = <u>_time / <u>_static of one normalized node (drop, loss, heat).
def normalized_correction(
    x0,
    x1,
    bits,
    tau_ui,
    tr_ui,
    **kw,
) -> float:
    return normalized_node(x0, x1, bits, tau_ui, tr_ui, **kw)["c_mean"]


# l(x) = 1/(1 + x^2) — the static normalized stored energy at detuning x.
@njit(cache=True)
def _physics_lorentzian(x):
    return 1.0 / (1.0 + x * x)


# largest |level_diff| over the phases, refined by the parabola vertex (the OMA definition of eye.py).
@njit(cache=True)
def _oma_max(
    level_diff: np.ndarray,
) -> float:
    n_phase = level_diff.shape[0]
    abs_diff = np.empty(n_phase)
    for j in range(n_phase):
        abs_diff[j] = abs(level_diff[j])
    _j_best, _d, peak = _helper_best_phase(abs_diff)
    return peak


# one normalized node (module comments).
# Simulates the cyclic pattern `bits` (warm-up n_warm bits, then n + 1 recorded bits) at s samples per UI.
# Writes out6 (4,) = (u_td, u_st with the pattern's p1, oma_drop_td, oma_drop_st) and out7 (2, n_re) =
# (oma_thru_td, oma_thru_st) per r_e.
@njit(cache=True)
def _normalized_node_nb(
    x0: float,
    x1: float,
    bits: np.ndarray,
    n_warm: int,
    s: int,
    tau_ui: float,
    tr_ui: float,
    re_grid: np.ndarray,
    out6: np.ndarray,
    out7: np.ndarray,
) -> None:
    n = bits.shape[0]
    n_tot = n_warm + n + 1
    h = 1.0 / s                                        # step (UI)
    half_rate = 0.5 / tau_ui                           # 1/(2 tau_p) - the field decay rate (1/UI)
    beta = -1j * half_rate                             # forcing -i/(2 tau_p)
    dx = x1 - x0
    # the single-pole edge e(t) relaxes toward the current bit by this factor per half step
    edge_decay = math.exp(-0.5 * h * _LN9 / tr_ui) if tr_ui > 0.0 else 0.0
    b_rec = np.empty((n + 1) * s, np.complex128)       # b at the recorded samples
    edge = float(bits[(-n_warm) % n])
    b = -1j / (1.0 + 1j * (x0 + dx * edge))            # start in the static state of the first bit
    for i in range(n_tot):
        bit = float(bits[(i - n_warm) % n])
        if tr_ui <= 0.0:
            edge = bit
        recording = i >= n_warm
        base = (i - n_warm) * s
        for j in range(s):
            if recording:
                b_rec[base + j] = b
            edge0 = edge
            edge_mid = bit + (edge0 - bit) * edge_decay
            edge1 = bit + (edge_mid - bit) * edge_decay
            lam0 = -half_rate * (1.0 + 1j * (x0 + dx * edge0))
            lam_mid = -half_rate * (1.0 + 1j * (x0 + dx * edge_mid))
            lam1 = -half_rate * (1.0 + 1j * (x0 + dx * edge1))
            b = _physics_mode_step(b, beta, lam0, lam_mid, lam1, h)
            edge = edge1
    u_sum = 0.0
    for k in range(n * s):
        z = b_rec[k]
        u_sum += z.real * z.real + z.imag * z.imag
    n_ones = 0
    for k in range(n):
        n_ones += int(bits[k])
    p1_emp = n_ones / n
    lor0 = _physics_lorentzian(x0)
    lor1 = _physics_lorentzian(x1)
    out6[0] = u_sum / (n * s)
    out6[1] = p1_emp * lor1 + (1.0 - p1_emp) * lor0
    out6[3] = abs(lor1 - lor0)
    n_re = re_grid.shape[0]
    for r in range(n_re):
        out7[1, r] = 4.0 * re_grid[r] * (1.0 - re_grid[r]) * abs(lor1 - lor0)
    if n_ones == 0 or n_ones == n:
        out6[2] = 0.0
        for r in range(n_re):
            out7[0, r] = 0.0
        return
    # conditional sums over the phases j in [0, 2s) - sample k s + j is labelled with bit k
    n_phase = 2 * s
    u_sum_by_bit = np.zeros((2, n_phase))
    im_sum_by_bit = np.zeros((2, n_phase))
    for k in range(n):
        bit_k = bits[k]
        for j in range(n_phase):
            z = b_rec[k * s + j]
            u_sum_by_bit[bit_k, j] += z.real * z.real + z.imag * z.imag
            im_sum_by_bit[bit_k, j] += z.imag
    n1_f = float(n_ones)
    n0_f = float(n - n_ones)
    level_diff = np.empty(n_phase)
    for j in range(n_phase):
        level_diff[j] = u_sum_by_bit[1, j] / n1_f - u_sum_by_bit[0, j] / n0_f
    out6[2] = _oma_max(level_diff)
    for r in range(n_re):
        r_e = re_grid[r]
        for j in range(n_phase):
            # through power / P_in = 1 + 4 r_e Im(b) + 4 r_e^2 u (module comments) - the 1 cancels in P1 - P0
            level_diff[j] = 4.0 * r_e * (im_sum_by_bit[1, j] / n1_f - im_sum_by_bit[0, j] / n0_f) + 4.0 * r_e * r_e * (
                u_sum_by_bit[1, j] / n1_f - u_sum_by_bit[0, j] / n0_f)
        out7[0, r] = _oma_max(level_diff)


# all (xc, w, tr, tau) nodes of one pattern, in parallel.
# out6 (nxc, nw, ntr, ntau, 4) and out7 (nxc, nw, ntr, ntau, 2, nre) as in `_normalized_node_nb`.
@njit(cache=True, parallel=True)
def _build_group_nb(
    ax_xc: np.ndarray,
    ax_w: np.ndarray,
    ax_tr: np.ndarray,
    ax_tau: np.ndarray,
    s_tau: np.ndarray,
    re_grid: np.ndarray,
    bits: np.ndarray,
    n_warm: int,
    out6: np.ndarray,
    out7: np.ndarray,
) -> None:
    nxc = ax_xc.shape[0]
    nw = ax_w.shape[0]
    ntr = ax_tr.shape[0]
    ntau = ax_tau.shape[0]
    total = nxc * nw * ntr * ntau
    for flat in prange(total):
        # flat index -> (ix, iw, ir, it), C order over (xc, w, tr, tau)
        it = flat % ntau
        r1 = flat // ntau
        ir = r1 % ntr
        r2 = r1 // ntr
        iw = r2 % nw
        ix = r2 // nw
        xc = ax_xc[ix]
        w = ax_w[iw]
        if w <= 0.0:                    # no swing - the static level, OMA 0
            static_energy = _physics_lorentzian(xc)
            out6[ix, iw, ir, it, 0] = static_energy
            out6[ix, iw, ir, it, 1] = static_energy
            out6[ix, iw, ir, it, 2] = 0.0
            out6[ix, iw, ir, it, 3] = 0.0
            for f in range(2):
                for r in range(out7.shape[5]):
                    out7[ix, iw, ir, it, f, r] = 0.0
            continue
        _normalized_node_nb(xc - w, xc + w, bits, n_warm, s_tau[it], ax_tau[it], ax_tr[ir], re_grid,
                            out6[ix, iw, ir, it], out7[ix, iw, ir, it])
