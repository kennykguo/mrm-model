# tabulate waveform corrections to the static average of two NRZ levels.
# the control plant averages the static powers at levels 0 and 1.
# a real field has finite photon lifetime, and junction transitions pass through intermediate detunings.
# this LUT compares those time-domain and static results in the same normalized model.
# apply its ratios or differences to exact static plant values.
# the LUT interface exists, but the control kernel does not yet apply it.
# with time in bit periods, UI, the normalized field obeys
# db/dt = -(1 + j x(t)) b / (2 tau_p) - j / (2 tau_p).
# x = 2 Delta/kappa is detuning in half-widths and tau_p = 1/kappa in UI.
# the static field is -j/(1 + j x), with energy u = |b|^2 = 1/(1 + x^2).
# physical stored energy is 4 kappa_e P_in u / kappa^2.
# drop and loss power are their decay rates times that energy.
# through power divided by P_in is 1 + 4 r_e Im(b) + 4 r_e^2 u, where r_e = kappa_e/kappa.
# `normalized_node` follows a cyclic pattern with a single-pole junction-charge
# edge.
# its 10-90 percent rise is t_r, so tau_edge = t_r/ln(9).
# this edge shape
# is an approximation to the full driver and nonlinear junction.
# OMA is the largest difference of conditional level means over sampling phase in [0, 2 UI), refined between samples.
# eye height is not tabulated.
# x_c = (x0 + x1)/2, w = |x1 - x0|/2 is swing in full linewidths, and p is the density of the higher-x level.
# symmetry stores only x_c >= 0 and swaps
# p with 1 - p on reflection.
# further axes are transition density, t_r/UI, tau_p/UI, and r_e.
# only through-port OMA needs the r_e axis.
# interpolate time-domain and analytic static quantities at the same corners, then form their ratio.
# this cancels much of the interpolation error.
# mean energy corrects drop, loss, and heat together.
# mean through power follows energy conservation because stored energy has zero net change over a period.
# `load_lut` verifies stored data and build hashes.
# `WaveformLUT.eval` raises outside its domain by default.
# the compiled lookup returns status bits and clamped values.
# non-finite inputs give NaNs.
# transition density must also obey
# td <= 2 min(p, 1 - p).
# backscatter, loss modulation, other resonance orders, noncanonical edges, and PAM4 are outside this model.
# see docs/handoff/waveform.md.
# `build_lut` and the module CLI generate float32 tables plus a JSON sidecar.
# the sidecar records the validity domain and numerical checks.
# the 3 percent mean-drop check holds only for small swings, about 0.25 FWHM or less.
from __future__ import annotations

import datetime
import hashlib
import json
import math
import platform
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numba import njit, prange

from mrm.waveform.driver import markov_bits, pattern_stats
from mrm.waveform.eye import _best_phase
from mrm.waveform.tcmt_time import _mode_step

__all__ = [
    "SCHEMA", "EXTRACTED_DIR", "DEFAULT_AXES", "F6_U_TD", "F6_OMA_D_TD", "N_F6", "F7_OMA_T_TD", "N_F7",
    "OUT_C_MEAN", "OUT_C_OMA_THRU", "OUT_D_OMA_THRU", "OUT_C_OMA_DROP", "OUT_D_OMA_DROP", "OUT_D_MEAN_U", "N_OUT",
    "ST_XC", "ST_W", "ST_P1", "ST_TD", "ST_TR", "ST_TAU", "ST_RE", "ST_NONFINITE",
    "samples_per_bit_for", "normalized_node", "normalized_correction", "lut_eval_nb", "lut_eval_strict_nb",
    "lut_query_nb", "WaveformLUT", "build_lut", "load_lut", "LutDomainError", "prbs_mean_correction_check",
    "interpolation_check",
]

SCHEMA = "waveform_lut/1"
EXTRACTED_DIR = Path(__file__).resolve().parents[1] / "data" / "extracted"

# default node axes (design choices - ranges in docs/handoff/waveform.md).
# tau_p/UI 0.07-0.25 covers Q_L 2020-4200 at 50-56 Gb/s and 1310 nm (tau_p = Q/w0 = 1.4-2.9 ps - the g25/g26 presets run 56 and 50 Gb/s), but at 25 Gb/s only Q_L >= 4030.
# t_r/UI goes up to 0.7.
# the swings go up to 1 FWHM (the relOMA acceptance numbers need about 0.5-0.7).
# the mark density is 0.3-0.7 with a transition density up to 0.6 (= 2 x 0.3, so every node is a feasible Markov pattern - PRBS has td = 2^(k-1)/(2^k - 1), slightly above 0.5).
DEFAULT_AXES = {
    "xc": [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.5, 4.0, 5.0, 6.0],
    "w": [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0],
    "p1": [0.3, 0.5, 0.7],
    "td": [0.0, 0.15, 0.3, 0.45, 0.6],
    "tr": [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7],
    "tau": [0.07, 0.085, 0.1, 0.125, 0.15, 0.175, 0.2, 0.25],
    "re": [0.3, 0.4, 0.5, 0.6, 0.7],
}
_TAB6_AXES = ("xc", "w", "p1", "td", "tr", "tau")    # the six axes of tab6 - tab7 adds "re"

# stored fields - tab6 over (xc, w, p1, td, tr, tau), tab7 over (xc, w, p1, td, tr, tau, re)
F6_U_TD, F6_OMA_D_TD = 0, 1    # tab6 rows - time-average u, drop OMA (u units)
N_F6 = 2
F7_OMA_T_TD = 0                # tab7 row - through OMA (P_in units)
N_F7 = 1

# outputs of lut_eval_nb
OUT_C_MEAN = 0       # mean stored energy - time domain / static (drop, loss, heat - through by energy conservation)
OUT_C_OMA_THRU = 1   # through-port OMA - time domain / static
OUT_D_OMA_THRU = 2   # through-port OMA - time domain - static, in units of P_in
OUT_C_OMA_DROP = 3   # drop-port OMA - time domain / static
OUT_D_OMA_DROP = 4   # drop-port OMA - time domain - static, in units of the drop peak 4 kappa_e kappa_d P_in / kappa^2
OUT_D_MEAN_U = 5     # mean u difference, in units of the peak energy 4 kappa_e P_in / kappa^2
N_OUT = 6

# status bits of lut_eval_nb (0 = inside the domain)
ST_XC, ST_W, ST_P1, ST_TD, ST_TR, ST_TAU, ST_RE, ST_NONFINITE = 1, 2, 4, 8, 16, 32, 64, 128
_STATUS_NAMES = {ST_XC: "|x_c| (detuning/HWHM)", ST_W: "w (swing/FWHM)", ST_P1: "mark density",
                 ST_TD: "transition density (incl. td <= 2 min(p1, 1 - p1))", ST_TR: "rise time/UI",
                 ST_TAU: "tau_p/UI", ST_RE: "kappa_e/kappa", ST_NONFINITE: "non-finite input"}

_LN9 = math.log(9.0)   # 10-90 % rise of a single pole = tau_e ln 9


# a query outside the stored validity domain of the waveform LUT.
class LutDomainError(ValueError):
    pass


# samples per UI of a normalized node — at least `base`, and h <= tau_p/2 (rounded up to a multiple of 8).
def samples_per_bit_for(tau_ui: float, base: int = 32) -> int:
    return max(int(base), 8 * int(math.ceil(2.0 / (8.0 * tau_ui))))


# normalized node
# run one normalized node on an arbitrary cyclic pattern (for example a PRBS), without the table.
# x0, x1 — the static detunings (2 Delta/kappa) of levels 0 and 1.
# tau_ui = tau_p/UI.
# tr_ui = t_r/UI.
# returns {"u_td", "u_st", "c_mean", "oma_drop_td", "oma_drop_st", "oma_thru_td" (n_re,), "oma_thru_st" (n_re,), "re", "p1", "td", "samples_per_bit"}, with the OMA in u units (drop) and in P_in units (through).
def normalized_node(x0: float, x1: float, bits, tau_ui: float, tr_ui: float, re_grid=(0.5,), *,
                    samples_per_bit: int | None = None, n_warm: int | None = None) -> dict:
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
def normalized_correction(x0, x1, bits, tau_ui, tr_ui, **kw) -> float:
    return normalized_node(x0, x1, bits, tau_ui, tr_ui, **kw)["c_mean"]


# l(x) = 1/(1 + x^2) — the static normalized stored energy at detuning x.
@njit(cache=True)
def _lorentzian(x):
    return 1.0 / (1.0 + x * x)


# largest |level_diff| over the phases, refined by the parabola vertex (the OMA definition of eye.py).
@njit(cache=True)
def _oma_max(level_diff):
    n_phase = level_diff.shape[0]
    abs_diff = np.empty(n_phase)
    for j in range(n_phase):
        abs_diff[j] = abs(level_diff[j])
    _j_best, _d, peak = _best_phase(abs_diff)
    return peak


# one normalized node (module comments).
# Simulates the cyclic pattern `bits` (warm-up n_warm bits, then n + 1 recorded bits) at s samples per UI.
# Writes out6 (4,) = (u_td, u_st with the pattern's p1, oma_drop_td, oma_drop_st) and out7 (2, n_re) =
# (oma_thru_td, oma_thru_st) per r_e.
@njit(cache=True)
def _normalized_node_nb(x0, x1, bits, n_warm, s, tau_ui, tr_ui, re_grid, out6, out7):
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
            b = _mode_step(b, beta, lam0, lam_mid, lam1, h)
            edge = edge1
    u_sum = 0.0
    for k in range(n * s):
        z = b_rec[k]
        u_sum += z.real * z.real + z.imag * z.imag
    n_ones = 0
    for k in range(n):
        n_ones += int(bits[k])
    p1_emp = n_ones / n
    lor0 = _lorentzian(x0)
    lor1 = _lorentzian(x1)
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
def _build_group_nb(ax_xc, ax_w, ax_tr, ax_tau, s_tau, re_grid, bits, n_warm, out6, out7):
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
            static_energy = _lorentzian(xc)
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


# lookup kernels
# evaluate the LUT (module comments) for one query.
# inputs (floats) — the static level detunings x0, x1 (= 2 Delta/kappa of NRZ levels 0 and 1), the mark density p1 (of level 1), the transition density td, the rise time t_r/UI, the photon lifetime tau_p/UI and r_e = kappa_e/kappa.
# Writes out (N_OUT,) (OUT_* indices) and returns a status — 0 inside the validity domain, else
# ST_* bits (the query is then clamped to the domain. the outputs are NaN for a non-finite input).
# it allocates nothing, so an engine kernel can call it (about 1-2 us per call).
# tab6 (N_F6, n6) and tab7 (N_F7, n6 n_re) are the C-ordered flattened tables over (xc, w, p1, td, tr, tau[, re]).
@njit(cache=True)
def lut_eval_nb(ax_xc, ax_w, ax_p1, ax_td, ax_tr, ax_tau, ax_re, tab6, tab7, x0, x1, p1, td, tr_ui, tau_ui, r_e,
                out):
    status = 0
    if not (math.isfinite(x0) and math.isfinite(x1) and math.isfinite(p1) and math.isfinite(td)
            and math.isfinite(tr_ui) and math.isfinite(tau_ui) and math.isfinite(r_e)):
        for k in range(out.shape[0]):
            out[k] = np.nan
        return ST_NONFINITE
    # canonical keys - p is the mark density of the level with the larger x, and x_c >= 0 by the symmetry
    p = p1
    if x1 < x0:
        p = 1.0 - p
    xc = 0.5 * (x0 + x1)
    w = 0.5 * abs(x1 - x0)
    if xc < 0.0:
        xc = -xc
        p = 1.0 - p
    if td > 2.0 * min(p, 1.0 - p) + 1e-9 or td < 0.0:
        status |= ST_TD
    # per axis (0 xc, 1 w, 2 p1, 3 td, 4 tr, 5 tau, 6 re) - cell index i<a>, fraction f<a> in the cell, outside flag o<a>
    i0, f0, o0 = _locate_cell(ax_xc, xc)
    i1, f1, o1 = _locate_cell(ax_w, w)
    i2, f2, o2 = _locate_cell(ax_p1, p)
    i3, f3, o3 = _locate_cell(ax_td, td)
    i4, f4, o4 = _locate_cell(ax_tr, tr_ui)
    i5, f5, o5 = _locate_cell(ax_tau, tau_ui)
    i6, f6, o6 = _locate_cell(ax_re, r_e)
    if o0:
        status |= ST_XC
    if o1:
        status |= ST_W
    if o2:
        status |= ST_P1
    if o3:
        status |= ST_TD
    if o4:
        status |= ST_TR
    if o5:
        status |= ST_TAU
    if o6:
        status |= ST_RE
    n_w = ax_w.shape[0]
    n_p1 = ax_p1.shape[0]
    n_td = ax_td.shape[0]
    n_tr = ax_tr.shape[0]
    n_tau = ax_tau.shape[0]
    n_re = ax_re.shape[0]
    # strides of the flattened tab6 index (the tau stride is 1)
    stride_tr = n_tau
    stride_td = n_tr * stride_tr
    stride_p1 = n_td * stride_td
    stride_w = n_p1 * stride_p1
    stride_xc = n_w * stride_w
    re_lo = ax_re[i6]
    re_hi = ax_re[i6 + 1]
    re_factor_lo = 4.0 * re_lo * (1.0 - re_lo)         # 4 r_e (1 - r_e) - through OMA per drop OMA (static)
    re_factor_hi = 4.0 * re_hi * (1.0 - re_hi)
    u_td = 0.0
    u_st = 0.0
    oma_d_td = 0.0
    oma_d_st = 0.0
    oma_t_td = 0.0
    oma_t_st = 0.0
    for corner in range(64):                           # the 2^6 corners of the 6-D cell - bit a picks axis a's side
        b0 = corner & 1
        b1 = (corner >> 1) & 1
        b2 = (corner >> 2) & 1
        b3 = (corner >> 3) & 1
        b4 = (corner >> 4) & 1
        b5 = (corner >> 5) & 1
        weight = ((f0 if b0 else 1.0 - f0) * (f1 if b1 else 1.0 - f1) * (f2 if b2 else 1.0 - f2)
                  * (f3 if b3 else 1.0 - f3) * (f4 if b4 else 1.0 - f4) * (f5 if b5 else 1.0 - f5))
        if weight == 0.0:
            continue
        idx = ((i0 + b0) * stride_xc + (i1 + b1) * stride_w + (i2 + b2) * stride_p1 + (i3 + b3) * stride_td
               + (i4 + b4) * stride_tr + (i5 + b5))
        # the analytic static values at this corner node
        xc_node = ax_xc[i0 + b0]
        w_node = ax_w[i1 + b1]
        p_node = ax_p1[i2 + b2]
        lor_lo = 1.0 / (1.0 + (xc_node - w_node) * (xc_node - w_node))
        lor_hi = 1.0 / (1.0 + (xc_node + w_node) * (xc_node + w_node))
        lor_gap = abs(lor_hi - lor_lo)
        u_td += weight * tab6[F6_U_TD, idx]
        u_st += weight * (p_node * lor_hi + (1.0 - p_node) * lor_lo)
        oma_d_td += weight * tab6[F6_OMA_D_TD, idx]
        oma_d_st += weight * lor_gap
        idx7 = idx * n_re + i6
        oma_t_td += weight * ((1.0 - f6) * tab7[F7_OMA_T_TD, idx7] + f6 * tab7[F7_OMA_T_TD, idx7 + 1])
        oma_t_st += weight * ((1.0 - f6) * re_factor_lo + f6 * re_factor_hi) * lor_gap
    out[OUT_C_MEAN] = u_td / u_st
    out[OUT_D_MEAN_U] = u_td - u_st
    out[OUT_C_OMA_DROP] = oma_d_td / oma_d_st if oma_d_st > 0.0 else 1.0
    out[OUT_D_OMA_DROP] = oma_d_td - oma_d_st
    out[OUT_C_OMA_THRU] = oma_t_td / oma_t_st if oma_t_st > 0.0 else 1.0
    out[OUT_D_OMA_THRU] = oma_t_td - oma_t_st
    return status


# `lut_eval_nb` that raises ValueError outside the validity domain.
# the Python wrapper WaveformLUT.eval names the offending keys.
@njit(cache=True)
def lut_eval_strict_nb(ax_xc, ax_w, ax_p1, ax_td, ax_tr, ax_tau, ax_re, tab6, tab7, x0, x1, p1, td, tr_ui, tau_ui,
                       r_e, out):
    status = lut_eval_nb(ax_xc, ax_w, ax_p1, ax_td, ax_tr, ax_tau, ax_re, tab6, tab7, x0, x1, p1, td, tr_ui, tau_ui,
                         r_e, out)
    if status != 0:
        raise ValueError("waveform LUT query outside its validity domain")
    return status


# lUT keys from the plant's optics inputs of one (ring, line) (the mrm.plant.phase.physics_evaluate_ring_optical_inputs outputs).
# inputs — the round-trip phases phi0, phi1 (rad) and amplitudes a0, a1 (-) of the two NRZ levels, the per-pass K^2 of the through and drop couplers, the group delay t_rt (s), the bit rate (1/s) and the 10-90 % rise time of the junction-charge edge (s).
# the rates come from the logarithmic mapping (mrm.plant.optics.physics_energy_decay_rates_from_ring), and Delta_l = (phi_l - 2 pi m)/t_rt with m the order nearest the mean phase.
# the normalization uses the mean kappa of the two levels.
# Writes out (5,) = (x0, x1, t_r/UI, tau_p/UI, r_e).
@njit(cache=True)
def lut_query_nb(phi0, phi1, k2_th, k2_dr, a0, a1, t_rt_s, bitrate_hz, rise_time_s, out):
    order = math.floor(0.5 * (phi0 + phi1) / (2.0 * math.pi) + 0.5)
    kappa_e = -math.log1p(-k2_th) / t_rt_s
    kappa_d = -math.log1p(-k2_dr) / t_rt_s
    kappa_i0 = -2.0 * math.log(a0) / t_rt_s
    kappa_i1 = -2.0 * math.log(a1) / t_rt_s
    kappa_mean = 0.5 * (kappa_i0 + kappa_i1) + kappa_e + kappa_d
    out[0] = 2.0 * (phi0 - 2.0 * math.pi * order) / t_rt_s / kappa_mean
    out[1] = 2.0 * (phi1 - 2.0 * math.pi * order) / t_rt_s / kappa_mean
    out[2] = rise_time_s * bitrate_hz
    out[3] = bitrate_hz / kappa_mean
    out[4] = kappa_e / kappa_mean


# (i, f, outside) of v on the increasing axis ax — the cell [ax[i], ax[i+1]], the fraction f in it, and whether v lies outside the axis (then v is clamped to the nearest end).
@njit(cache=True)
def _locate_cell(ax, v):
    n = ax.shape[0]
    if v < ax[0]:
        return 0, 0.0, True
    if v > ax[n - 1]:
        return n - 2, 1.0, True
    i = np.searchsorted(ax, v, side="right") - 1
    if i > n - 2:
        i = n - 2
    if i < 0:
        i = 0
    return i, (v - ax[i]) / (ax[i + 1] - ax[i]), False


# table object
# lookup tables, axes, build configuration, and validity evidence.
# tab6 stores mean energy and drop OMA.
# tab7 adds through OMA versus r_e.
# tables are flattened in C order for the compiled lookup.
# loaded values are converted to contiguous float64 arrays.
# saved tables use float32.
@dataclass
class WaveformLUT:

    axes: dict
    tab6: np.ndarray
    tab7: np.ndarray
    config: dict
    config_hash: str
    validation: dict = field(default_factory=dict)
    path: str | None = None
    sha256: str | None = None

    def __post_init__(self):
        self.axes = {k: np.ascontiguousarray(np.asarray(v, dtype=float)) for k, v in self.axes.items()}
        for k in _TAB6_AXES + ("re",):
            axis = self.axes[k]
            if axis.ndim != 1 or axis.size < 2 or np.any(np.diff(axis) <= 0):
                raise ValueError(f"axis {k} must be strictly increasing with >= 2 nodes")
        n6 = int(np.prod([self.axes[k].size for k in _TAB6_AXES]))
        self.tab6 = np.ascontiguousarray(np.asarray(self.tab6, dtype=np.float64).reshape(N_F6, n6))
        self.tab7 = np.ascontiguousarray(np.asarray(self.tab7, dtype=np.float64).reshape(N_F7,
                                                                                        n6 * self.axes["re"].size))

    # validity domain {key — [lo, hi]} (plus the feasibility rule td <= 2 min(p1, 1 - p1)).
    @property
    def domain(self) -> dict:
        axes = self.axes
        return {"abs_xc": [0.0, float(axes["xc"][-1])], "w": [0.0, float(axes["w"][-1])],
                "p1": [float(axes["p1"][0]), float(axes["p1"][-1])], "td": [0.0, float(axes["td"][-1])],
                "tr_ui": [float(axes["tr"][0]), float(axes["tr"][-1])], "tau_ui": [float(axes["tau"][0]),
                    float(axes["tau"][-1])],
                "r_e": [float(axes["re"][0]), float(axes["re"][-1])]}

    # (ax_xc, ax_w, ax_p1, ax_td, ax_tr, ax_tau, ax_re, tab6, tab7) — the leading arguments of lut_eval_nb.
    def kernel_args(self) -> tuple:
        axes = self.axes
        return (axes["xc"], axes["w"], axes["p1"], axes["td"], axes["tr"], axes["tau"], axes["re"], self.tab6,
            self.tab7)

    # python lookup.
    # with `strict`, raises LutDomainError outside the domain and names the keys.
    # else returns
    # the clamped values with "status".
    # Keys — c_mean, c_oma_thru, d_oma_thru, c_oma_drop, d_oma_drop, d_mean_u, status.
    def eval(self, x0, x1, p1, td, tr_ui, tau_ui, r_e=0.5, *, strict: bool = True) -> dict:
        out = np.zeros(N_OUT)
        status = lut_eval_nb(*self.kernel_args(), float(x0), float(x1), float(p1), float(td), float(tr_ui),
                             float(tau_ui), float(r_e), out)
        if status and strict:
            outside_keys = [name for bit, name in _STATUS_NAMES.items() if status & bit]
            raise LutDomainError(f"waveform LUT query outside the validity domain: {', '.join(outside_keys)} "
                                 f"(query x0={x0}, x1={x1}, p1={p1}, td={td}, tr/UI={tr_ui}, tau_p/UI={tau_ui}, "
                                 f"r_e={r_e}; domain {self.domain}; LUT {self.config_hash[:12]})")
        keys = ("c_mean", "c_oma_thru", "d_oma_thru", "c_oma_drop", "d_oma_drop", "d_mean_u")
        result = {k: float(out[i]) for i, k in enumerate(keys)}
        result["status"] = int(status)
        return result

    # artefact
    # write waveform_lut_<name>.npz (float32 tables, compressed) and its sidecar waveform_lut_<name>.json.
    def save(self, name: str, out_dir: Path | None = None) -> tuple[Path, Path]:
        directory = Path(out_dir) if out_dir is not None else EXTRACTED_DIR
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"waveform_lut_{name}.npz"
        arrays = {f"ax_{k}": v for k, v in self.axes.items()}
        np.savez_compressed(path, tab6=self.tab6.astype(np.float32), tab7=self.tab7.astype(np.float32),
                            config_json=np.array(json.dumps(self.config, sort_keys=True)),
                            config_hash=np.array(self.config_hash), **arrays)
        sidecar = {
            "schema": SCHEMA, "file": path.name, "sha256": _sha256(path),
            "description": "Normalized-coordinate data-modulation LUT: time-domain corrections, relative to "
                           "the two-level static average, of the mean stored energy (drop, loss, heat; through by "
                           "energy conservation) and of the through and drop OMA, from the single-mode TCMT in "
                           "normalized time (mrm/waveform/lut.py docstring).",
            "fields6": ["u_td"], "fields6_extra": ["oma_drop_td"], "fields7": ["oma_thru_td"],
            "static_parts": "analytic: u_st = p L(x1) + (1 - p) L(x0), oma_drop_st = |L(x1) - L(x0)|, "
                            "oma_thru_st = 4 r_e (1 - r_e) oma_drop_st, L(x) = 1/(1 + x^2)",
            "storage": "float32, C order over (xc, w, p1, td, tr, tau[, re])",
            "axes": {k: v.tolist() for k, v in self.axes.items()},
            "axes_meaning": {"xc": "(x0 + x1)/2, detuning/HWHM at the level midpoint (x_c >= 0 stored; symmetry)",
                             "w": "|x1 - x0|/2 = resonance swing / FWHM", "p1": "mark density of the higher-x level",
                             "td": "transition density (cyclic)", "tr": "10-90 % rise of the junction-charge edge / UI",
                             "tau": "photon energy lifetime 1/kappa / UI", "re": "kappa_e/kappa"},
            "domain": self.domain, "config": self.config, "config_hash": self.config_hash,
            "validation": self.validation, "inputs": {"model": "normalized single-mode TCMT, g = 0, q = 0",
                                                      "code": "mrm/waveform/lut.py"},
            "tool_versions": _tool_versions(),
            "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        side_path = directory / f"waveform_lut_{name}.json"
        side_path.write_text(json.dumps(sidecar, indent=1, sort_keys=False))
        self.path, self.sha256 = str(path), sidecar["sha256"]
        return path, side_path


# load waveform_lut_<name>.npz (or a path), and verify its sha256 against the sidecar and its config hash.
# the artefact rules are in docs/ARCHITECTURE.md, "Artefact formats".
def load_lut(name_or_path: str | Path = "nrz", *, verify: bool = True) -> WaveformLUT:
    path = Path(name_or_path)
    if path.suffix != ".npz":
        path = EXTRACTED_DIR / f"waveform_lut_{name_or_path}.npz"
    side_path = path.with_suffix(".json")
    if not path.exists():
        raise FileNotFoundError(f"{path} not found (build it with python -m mrm.waveform.lut --name <name>)")
    if not side_path.exists():
        raise FileNotFoundError(f"sidecar {side_path.name} missing")
    sidecar = json.loads(side_path.read_text())
    if sidecar.get("schema") != SCHEMA:
        raise ValueError(f"{side_path.name}: schema {sidecar.get('schema')!r} is not {SCHEMA}")
    digest = _sha256(path)
    if verify and sidecar.get("sha256") != digest:
        raise ValueError(f"{path.name}: sha256 does not match its sidecar")
    with np.load(path, allow_pickle=False) as archive:
        axes = {k[3:]: archive[k] for k in archive.files if k.startswith("ax_")}
        config = json.loads(str(archive["config_json"]))
        lut = WaveformLUT(axes, archive["tab6"], archive["tab7"], config, str(archive["config_hash"]),
                          validation=sidecar.get("validation", {}), path=str(path), sha256=digest)
    if lut.config_hash != sidecar.get("config_hash") or _config_hash(config) != lut.config_hash:
        raise ValueError(f"{path.name}: config hash mismatch")
    return lut


# sha256 (hex) of a file.
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# python, platform, numpy, numba and scipy versions, for the sidecar.
def _tool_versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for p in ("numpy", "numba", "scipy"):
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = None
    return out


# sha256 (hex) of the canonical JSON of the build config.
def _config_hash(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# builder
# build the table on `axes` (default DEFAULT_AXES).
# one cyclic Markov pattern of n_bits per (p1, td) (seed seed + 1000 i_p1 + 100 i_td), the same pattern for every (xc, w, tr, tau) node, so the table is smooth across them.
# the nodes run in parallel (numba prange).
# the td = 0
# and w = 0 nodes are exact without simulation (no transitions — the static levels. no swing — u = L(x_c), OMA 0).
# U_TD is stored as c_node x U_ST(nominal p1), so the analytic static part of the lookup carries the node's own correction exactly.
def build_lut(axes: dict | None = None, *, n_bits: int = 1024, n_warm: int = 32, base_samples: int = 32,
              seed: int = 2026, progress: bool = False) -> WaveformLUT:
    import time

    ax = {k: np.asarray(v, dtype=float) for k, v in (DEFAULT_AXES if axes is None else axes).items()}
    nxc, nw, np1, ntd, ntr, ntau, nre = (ax[k].size for k in _TAB6_AXES + ("re",))
    s_tau = np.array([samples_per_bit_for(t, base_samples) for t in ax["tau"]], np.int64)
    t6 = np.zeros((nxc, nw, np1, ntd, ntr, ntau, N_F6))          # tab6 before flattening (field axis last)
    t7 = np.zeros((nxc, nw, np1, ntd, ntr, ntau, N_F7, nre))     # tab7 before flattening (field, re axes last)
    xc = ax["xc"][:, None]
    w = ax["w"][None, :]
    lor0 = 1.0 / (1.0 + (xc - w) ** 2)                 # (nxc, nw) - static L(x) of level 0 (x = xc - w)
    lor1 = 1.0 / (1.0 + (xc + w) ** 2)                 # and of level 1 (x = xc + w)
    lor_gap = np.abs(lor1 - lor0)                      # static drop OMA (u units)
    re_factor = 4.0 * ax["re"] * (1.0 - ax["re"])      # 4 r_e (1 - r_e) - through OMA per drop OMA (static)
    patterns = {}
    t_start = time.time()
    for ip, p1 in enumerate(ax["p1"]):
        u_st_nominal = p1 * lor1 + (1 - p1) * lor0         # (nxc, nw) - static mean u at the node's nominal p1
        for it, td in enumerate(ax["td"]):
            if td <= 0.0:
                t6[:, :, ip, it, :, :, F6_U_TD] = u_st_nominal[:, :, None, None]
                t6[:, :, ip, it, :, :, F6_OMA_D_TD] = lor_gap[:, :, None, None]
                t7[:, :, ip, it, :, :, F7_OMA_T_TD, :] = lor_gap[:, :, None, None, None] * re_factor
                continue
            bits = markov_bits(n_bits, p1, td, seed=seed + 1000 * ip + 100 * it)
            patterns[f"{p1:g}_{td:g}"] = list(pattern_stats(bits))
            o6 = np.zeros((nxc, nw, ntr, ntau, 4))
            o7 = np.zeros((nxc, nw, ntr, ntau, 2, nre))
            _build_group_nb(ax["xc"], ax["w"], ax["tr"], ax["tau"], s_tau, ax["re"], bits, int(n_warm), o6, o7)
            t6[:, :, ip, it, :, :, F6_U_TD] = o6[..., 0] / o6[..., 1] * u_st_nominal[:, :, None, None]
            t6[:, :, ip, it, :, :, F6_OMA_D_TD] = o6[..., 2]
            t7[:, :, ip, it, :, :, F7_OMA_T_TD, :] = o7[..., 0, :]
            if progress:
                print(f"waveform LUT: p1={p1:g} td={td:g} done ({time.time() - t_start:.1f} s)", flush=True)
    tab6 = np.moveaxis(t6, -1, 0).reshape(N_F6, -1)
    tab7 = np.moveaxis(t7, -2, 0).reshape(N_F7, -1)
    config = {"schema": SCHEMA, "axes": {k: v.tolist() for k, v in ax.items()}, "n_bits": int(n_bits),
              "n_warm": int(n_warm), "base_samples": int(base_samples), "samples_per_bit": s_tau.tolist(),
              "seed": int(seed), "pattern": "cyclic two-state Markov (driver.markov_bits, best of 64 seeds)",
              "edge": "single pole, tau_e = t_r/ln 9", "integrator": "exponential, Simpson exponent + first-order "
              "forcing correction (tcmt_time._mode_step)", "model": "normalized single-mode TCMT, g = 0, q = 0",
              "oma": "max over phases [0, 2 UI) of |P1 - P0|, parabola-refined", "storage": "float32"}
    lut = WaveformLUT(ax, tab6.astype(np.float32), tab7.astype(np.float32), config, _config_hash(config),
                      validation={"build_seconds": round(time.time() - t_start, 1), "pattern_stats": patterns})
    return lut


# validation
# the test quantity of the LUT requirement — |c_mean - 1|, the correction to the mean drop power, for PRBS data.
# for PRBS-`order` data at tau_p/UI = tau_ui (3 ps at a 20 ps UI is 0.15), computed directly (without the table) over a grid of detuning x_c, swing w and edge rise time t_r/UI.
# returns the maximum and where it occurs, the largest swing below which the correction stays under `limit` for every x_c and t_r, the maxima per swing and the full grid ("c_mean").
def prbs_mean_correction_check(tau_ui: float = 0.15, *, order: int = 9, xc=None, w=None, tr=None,
                               limit: float = 0.03) -> dict:
    from mrm.waveform.driver import prbs
    xc = np.asarray(DEFAULT_AXES["xc"] if xc is None else xc, float)
    w = np.asarray([0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0] if w is None else w, float)
    tr = np.asarray(DEFAULT_AXES["tr"] if tr is None else tr, float)
    bits = prbs(order)
    c = np.zeros((xc.size, w.size, tr.size))
    for i, xc_i in enumerate(xc):
        for j, w_j in enumerate(w):
            for k, tr_k in enumerate(tr):
                c[i, j, k] = normalized_correction(xc_i - w_j, xc_i + w_j, bits, tau_ui, tr_k, re_grid=(0.5,))
    dev = np.abs(c - 1.0)
    imax = np.unravel_index(int(np.argmax(dev)), dev.shape)
    ok_w = [float(w_j) for j, w_j in enumerate(w) if np.all(dev[:, : j + 1, :] < limit)]
    return {"tau_ui": float(tau_ui), "pattern": f"PRBS{order}", "max_abs_correction": float(dev.max()),
            "at": {"xc": float(xc[imax[0]]), "w": float(w[imax[1]]), "tr_ui": float(tr[imax[2]])},
            "max_swing_w_below_limit": max(ok_w) if ok_w else 0.0, "limit": float(limit),
            "max_abs_correction_by_w": {f"{w_j:g}": float(dev[:, j, :].max()) for j, w_j in enumerate(w)},
            "max_abs_correction_by_tr_at_w0p3": ({f"{tr_k:g}": float(dev[:, list(w).index(0.3), k].max())
                                                  for k, tr_k in enumerate(tr)} if 0.3 in list(w) else {}),
            "grid": {"xc": xc.tolist(), "w": w.tolist(), "tr": tr.tolist()}, "c_mean": c.tolist()}


# off-node accuracy — random queries inside the domain against direct normalized runs.
# the direct runs use fresh Markov patterns with the queried p1 and td, so the pattern sampling is included.
# the errors — |dc_mean| (absolute).
# the through-OMA difference |d(oma_td - oma_st)| relative to the largest static through OMA at that swing (4 r_e (1 - r_e) max_x |L(x + w) - L(x - w)|).
# and the OMA ratio error where the static OMA exceeds 25 % of that maximum.
# practical=True restricts the queries to x_c 0.3-3, w 0.05-0.6, p1 = td = 0.5, t_r <= 0.5, tau 0.1-0.2 and r_e 0.4-0.6.
def interpolation_check(lut: WaveformLUT, n_random: int = 200, seed: int = 7, n_bits: int = 1024,
                        practical: bool = False) -> dict:
    rng = np.random.default_rng(seed)
    axes = lut.axes
    err_c_mean, err_oma_diff, err_oma_ratio = [], [], []
    x_scan = np.linspace(0.0, 6.0, 1201)
    for _ in range(int(n_random)):
        if practical:
            xc, w, p1, td = rng.uniform(0.3, 3.0), rng.uniform(0.05, 0.6), 0.5, 0.5
            tr, tau, re_ = rng.uniform(0, 0.5), rng.uniform(0.1, 0.2), rng.uniform(0.4, 0.6)
        else:
            xc = rng.uniform(0, axes["xc"][-1])
            w = rng.uniform(0.02, axes["w"][-1])
            p1 = float(rng.choice([0.5, rng.uniform(axes["p1"][0], axes["p1"][-1])]))
            td = rng.uniform(0.05, min(axes["td"][-1], 2 * min(p1, 1 - p1)))
            tr = rng.uniform(axes["tr"][0], axes["tr"][-1])
            tau = rng.uniform(axes["tau"][0], axes["tau"][-1])
            re_ = rng.uniform(axes["re"][0], axes["re"][-1])
        bits = markov_bits(n_bits, p1, td, seed=int(rng.integers(1 << 30)))
        direct = normalized_node(xc - w, xc + w, bits, tau, tr, re_grid=(re_,))
        interpolated = lut.eval(xc - w, xc + w, p1, td, tr, tau, re_)
        err_c_mean.append(abs(interpolated["c_mean"] - direct["c_mean"]))
        scale = 4 * re_ * (1 - re_) * np.max(np.abs(1 / (1 + (x_scan + w) ** 2) - 1 / (1 + (x_scan - w) ** 2)))
        err_oma_diff.append(abs(interpolated["d_oma_thru"] - (direct["oma_thru_td"][0] - direct["oma_thru_st"][0])) / scale)
        if direct["oma_thru_st"][0] > 0.25 * scale:
            err_oma_ratio.append(abs(interpolated["c_oma_thru"] - direct["oma_thru_td"][0] / direct["oma_thru_st"][0]))
    err_c_mean, err_oma_diff, err_oma_ratio = np.array(err_c_mean), np.array(err_oma_diff), np.array(err_oma_ratio)
    pct = lambda x, p: float(np.percentile(x, p)) if x.size else None  # noqa: E731
    return {"n": int(n_random), "practical": bool(practical),
            "c_mean_abs_err_max": float(err_c_mean.max()), "c_mean_abs_err_p95": pct(err_c_mean, 95),
            "oma_thru_diff_err_rel_scale_max": float(err_oma_diff.max()),
            "oma_thru_diff_err_rel_scale_p95": pct(err_oma_diff, 95),
            "c_oma_thru_abs_err_max": float(err_oma_ratio.max()) if err_oma_ratio.size else None,
            "c_oma_thru_abs_err_p95": pct(err_oma_ratio, 95),
            "n_ratio": int(err_oma_ratio.size)}


# `python -m mrm.waveform.lut [--name nrz] [--quick]` — build, validate and save the artefact.
def main(argv=None) -> int:
    import argparse
    import time
    parser = argparse.ArgumentParser(description="build the waveform data-modulation LUT artefact (mrm/waveform/lut.py)")
    parser.add_argument("--name", default=None, help="artefact name (default nrz; quick with --quick)")
    parser.add_argument("--quick", action="store_true", help="small axes (smoke test), not for the engine")
    parser.add_argument("--n-random", type=int, default=300)
    args = parser.parse_args(argv)
    name = args.name or ("quick" if args.quick else "nrz")
    if args.quick and name == "nrz":
        parser.error("--quick builds a smoke-test table: it must not replace the engine artefact waveform_lut_nrz")
    axes = None
    if args.quick:
        axes = {"xc": [0, 1, 2, 6], "w": [0, 0.3, 1.0], "p1": [0.3, 0.5, 0.7], "td": [0, 0.3, 0.6],
                "tr": [0, 0.7], "tau": [0.07, 0.25], "re": [0.3, 0.7]}
    t0 = time.time()
    lut = build_lut(axes, progress=True)
    print(f"built in {time.time() - t0:.1f} s", flush=True)
    t1 = time.time()
    # the tables as stored (float32) are what the engine sees - validate those
    lut = WaveformLUT(lut.axes, lut.tab6.astype(np.float32), lut.tab7.astype(np.float32), lut.config,
                      lut.config_hash, validation=lut.validation)
    # the sidecar key "p2_6_prbs9_tau_0p15" is kept as it is - the committed artefact uses it
    lut.validation["p2_6_prbs9_tau_0p15"] = {k: v for k, v in prbs_mean_correction_check(0.15).items()
                                              if k != "c_mean"}
    lut.validation["interpolation"] = interpolation_check(lut, n_random=args.n_random)
    lut.validation["interpolation_practical"] = interpolation_check(lut, n_random=args.n_random // 2, seed=8,
                                                                    practical=True)
    lut.validation["validation_seconds"] = round(time.time() - t1, 1)
    print(json.dumps({k: v for k, v in lut.validation.items() if k != "pattern_stats"}, indent=1), flush=True)
    data_path, sidecar_path = lut.save(name)
    print(f"wrote {data_path} ({data_path.stat().st_size / 1e6:.2f} MB) and {sidecar_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
