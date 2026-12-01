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
# `physics_normalized_node` follows a cyclic pattern with a single-pole junction-charge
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
# `io_load_lut` verifies stored data and build hashes.
# `WaveformLUT.helper_lookup_corrections` raises outside its domain by default.
# the compiled lookup returns status bits and clamped values.
# non-finite inputs give NaNs.
# transition density must also obey
# td <= 2 min(p, 1 - p).
# backscatter, loss modulation, other resonance orders, noncanonical edges, and PAM4 are outside this model.
# see docs/handoff/waveform.md.
# `assembly_waveform_lut` and the module CLI generate float32 tables plus a JSON sidecar.
# the sidecar records the validity domain and numerical checks.
# the 3 percent mean-drop check holds only for small swings, about 0.25 FWHM or less.
from __future__ import annotations

from mrm.core.files import io_sha256_file

import datetime
import hashlib
import json
import math
import platform
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numba import njit
from numpy.typing import ArrayLike

from mrm.waveform.driver import helper_markov_bits, helper_pattern_densities
from mrm.waveform.normalized import _assembly_lut_group_nodes, physics_normalized_mean_correction, physics_normalized_node, helper_samples_per_bit

__all__ = [
    "SCHEMA", "EXTRACTED_DIR", "DEFAULT_AXES", "F6_U_TD", "F6_OMA_D_TD", "N_F6", "F7_OMA_T_TD", "N_F7",
    "OUT_C_MEAN", "OUT_C_OMA_THRU", "OUT_D_OMA_THRU", "OUT_C_OMA_DROP", "OUT_D_OMA_DROP", "OUT_D_MEAN_U", "N_OUT",
    "ST_XC", "ST_W", "ST_P1", "ST_TD", "ST_TR", "ST_TAU", "ST_RE", "ST_NONFINITE",
    "helper_samples_per_bit", "physics_normalized_node", "physics_normalized_mean_correction", "helper_interpolate_lut_corrections", "helper_interpolate_lut_corrections_strict",
    "physics_lut_query_keys", "WaveformLUT", "assembly_waveform_lut", "io_load_lut", "LutDomainError", "validation_prbs_mean_correction",
    "validation_lut_interpolation_accuracy",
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

# outputs of helper_interpolate_lut_corrections
OUT_C_MEAN = 0       # mean stored energy - time domain / static (drop, loss, heat - through by energy conservation)
OUT_C_OMA_THRU = 1   # through-port OMA - time domain / static
OUT_D_OMA_THRU = 2   # through-port OMA - time domain - static, in units of P_in
OUT_C_OMA_DROP = 3   # drop-port OMA - time domain / static
OUT_D_OMA_DROP = 4   # drop-port OMA - time domain - static, in units of the drop peak 4 kappa_e kappa_d P_in / kappa^2
OUT_D_MEAN_U = 5     # mean u difference, in units of the peak energy 4 kappa_e P_in / kappa^2
N_OUT = 6

# status bits of helper_interpolate_lut_corrections (0 = inside the domain)
ST_XC, ST_W, ST_P1, ST_TD, ST_TR, ST_TAU, ST_RE, ST_NONFINITE = 1, 2, 4, 8, 16, 32, 64, 128
_STATUS_NAMES = {ST_XC: "|x_c| (detuning/HWHM)", ST_W: "w (swing/FWHM)", ST_P1: "mark density",
                 ST_TD: "transition density (incl. td <= 2 min(p1, 1 - p1))", ST_TR: "rise time/UI",
                 ST_TAU: "tau_p/UI", ST_RE: "kappa_e/kappa", ST_NONFINITE: "non-finite input"}

# a query outside the stored validity domain of the waveform LUT.
class LutDomainError(ValueError):
    pass


# lookup kernels
# evaluate the LUT (module comments) for one query.
# inputs (floats) — the static level detunings x0, x1 (= 2 Delta/kappa of NRZ levels 0 and 1), the mark density p1 (of level 1), the transition density td, the rise time t_r/UI, the photon lifetime tau_p/UI and r_e = kappa_e/kappa.
# Writes out (N_OUT,) (OUT_* indices) and returns a status — 0 inside the validity domain, else
# ST_* bits (the query is then clamped to the domain. the outputs are NaN for a non-finite input).
# it allocates nothing, so an engine kernel can call it (about 1-2 us per call).
# tab6 (N_F6, n6) and tab7 (N_F7, n6 n_re) are the C-ordered flattened tables over (xc, w, p1, td, tr, tau[, re]).
@njit(cache=True)
def helper_interpolate_lut_corrections(
    ax_xc: np.ndarray,  # ax_xc = x_c (1) - midpoint detuning nodes - type float array of length n_xc
    ax_w: np.ndarray,  # ax_w = w (1) - half-swing nodes - type float array of length n_w
    ax_p1: np.ndarray,  # ax_p1 = p (1) - mark density nodes of the higher-x level - type float array of length n_p1
    ax_td: np.ndarray,  # ax_td = td (1) - transition density nodes - type float array of length n_td
    ax_tr: np.ndarray,  # ax_tr = t_r/UI (1) - rise time nodes - type float array of length n_tr
    ax_tau: np.ndarray,  # ax_tau = tau_p/UI (1) - photon lifetime nodes - type float array of length n_tau
    ax_re: np.ndarray,  # ax_re = r_e (1) - kappa_e/kappa nodes - type float array of length n_re
    tab6: np.ndarray,  # tab6 = (u_td, oma_drop_td) (u units) - flattened time-domain table - type float array of shape (N_F6, n6)
    tab7: np.ndarray,  # tab7 = oma_thru_td (P_in units) - flattened through-OMA table - type float array of shape (N_F7, n6 n_re)
    x0: float,  # x0 = x_0 (1) - static detuning 2 Delta/kappa of NRZ level 0 - type float scalar
    x1: float,  # x1 = x_1 (1) - static detuning 2 Delta/kappa of NRZ level 1 - type float scalar
    p1: float,  # p1 = p1 (1) - mark density of level 1 - type float scalar
    td: float,  # td = td (1) - transition density - type float scalar
    tr_ui: float,  # tr_ui = t_r/UI (1) - rise time in unit intervals - type float scalar
    tau_ui: float,  # tau_ui = tau_p/UI (1) - photon lifetime in unit intervals - type float scalar
    r_e: float,  # r_e = kappa_e/kappa (1) - bus share of the total decay - type float scalar
    out: np.ndarray,  # out = corrections (1 or normalized units) - destination indexed by OUT_* - type float array of length N_OUT
) -> int:  # return = status (1) - 0 inside the validity domain, else ST_* bits - type int scalar
    status = 0
    # non-finite inputs give NaNs.
    if not (math.isfinite(x0) and math.isfinite(x1) and math.isfinite(p1) and math.isfinite(td)
            and math.isfinite(tr_ui) and math.isfinite(tau_ui) and math.isfinite(r_e)):
        # every output is NaN.
        for k in range(out.shape[0]):
            out[k] = np.nan
        # no lookup is made for a non-finite query.
        return ST_NONFINITE
    # canonical keys - p is the mark density of the level with the larger x, and x_c >= 0 by the symmetry
    p = p1
    # level 0 has the larger x, so p is its mark density 1 - p1.
    if x1 < x0:
        p = 1.0 - p  # mark density of level 0
    # x_c = (x0 + x1)/2 and w = |x1 - x0|/2.
    xc = 0.5 * (x0 + x1)
    w = 0.5 * abs(x1 - x0)
    # symmetry stores only x_c >= 0 and swaps p with 1 - p on reflection.
    if xc < 0.0:
        xc = -xc
        p = 1.0 - p  # reflected mark density
    # transition density must also obey td <= 2 min(p, 1 - p).
    if td > 2.0 * min(p, 1.0 - p) + 1e-9 or td < 0.0:
        status |= ST_TD
    # per axis (0 xc, 1 w, 2 p1, 3 td, 4 tr, 5 tau, 6 re) - cell index i<a>, fraction f<a> in the cell, outside flag o<a>
    i0, f0, o0 = _helper_locate_cell(ax_xc, xc)
    i1, f1, o1 = _helper_locate_cell(ax_w, w)
    i2, f2, o2 = _helper_locate_cell(ax_p1, p)
    i3, f3, o3 = _helper_locate_cell(ax_td, td)
    i4, f4, o4 = _helper_locate_cell(ax_tr, tr_ui)
    i5, f5, o5 = _helper_locate_cell(ax_tau, tau_ui)
    # the r_e cell serves only the through OMA.
    i6, f6, o6 = _helper_locate_cell(ax_re, r_e)
    if o0:  # x_c lies outside its axis
        status |= ST_XC
    if o1:  # w lies outside its axis
        status |= ST_W
    if o2:  # p lies outside its axis
        status |= ST_P1
    if o3:  # td lies outside its axis
        status |= ST_TD
    if o4:  # t_r/UI lies outside its axis
        status |= ST_TR
    if o5:  # tau_p/UI lies outside its axis
        status |= ST_TAU
    if o6:  # r_e lies outside its axis
        status |= ST_RE
    # the axis lengths give the strides of the flattened tables.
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
    # the bracketing r_e nodes set the static through-OMA factor at each end of the r_e cell.
    re_lo = ax_re[i6]
    re_hi = ax_re[i6 + 1]
    re_factor_lo = 4.0 * re_lo * (1.0 - re_lo)         # 4 r_e (1 - r_e) - through OMA per drop OMA (static)
    re_factor_hi = 4.0 * re_hi * (1.0 - re_hi)
    # interpolate time-domain and analytic static quantities at the same corners, then form their ratio.
    u_td = 0.0
    u_st = 0.0
    oma_d_td = 0.0
    oma_d_st = 0.0
    oma_t_td = 0.0
    oma_t_st = 0.0
    for corner in range(64):                           # the 2^6 corners of the 6-D cell - bit a picks axis a's side
        b0 = corner & 1  # bit a of the corner index selects the upper node of axis a
        b1 = (corner >> 1) & 1
        b2 = (corner >> 2) & 1
        b3 = (corner >> 3) & 1
        b4 = (corner >> 4) & 1
        b5 = (corner >> 5) & 1
        # the multilinear weight takes f<a> on the upper side of axis a and 1 - f<a> on the lower side.
        weight = ((f0 if b0 else 1.0 - f0) * (f1 if b1 else 1.0 - f1) * (f2 if b2 else 1.0 - f2)
                  * (f3 if b3 else 1.0 - f3) * (f4 if b4 else 1.0 - f4) * (f5 if b5 else 1.0 - f5))
        if weight == 0.0:  # a zero-weight corner contributes nothing
            continue
        # flat tab6 index of the corner node in C order over (xc, w, p1, td, tr, tau).
        idx = ((i0 + b0) * stride_xc + (i1 + b1) * stride_w + (i2 + b2) * stride_p1 + (i3 + b3) * stride_td
               + (i4 + b4) * stride_tr + (i5 + b5))
        # the analytic static values at this corner node
        xc_node = ax_xc[i0 + b0]
        w_node = ax_w[i1 + b1]
        p_node = ax_p1[i2 + b2]
        lor_lo = 1.0 / (1.0 + (xc_node - w_node) * (xc_node - w_node))  # L(x) = 1/(1 + x^2) at x = x_c - w
        lor_hi = 1.0 / (1.0 + (xc_node + w_node) * (xc_node + w_node))  # L(x) at x = x_c + w
        lor_gap = abs(lor_hi - lor_lo)
        # u_st = p L(x1) + (1 - p) L(x0) and oma_drop_st = |L(x1) - L(x0)|.
        u_td += weight * tab6[F6_U_TD, idx]
        u_st += weight * (p_node * lor_hi + (1.0 - p_node) * lor_lo)
        oma_d_td += weight * tab6[F6_OMA_D_TD, idx]
        oma_d_st += weight * lor_gap
        # tab7 adds r_e as its last axis, interpolated linearly with fraction f6.
        idx7 = idx * n_re + i6
        oma_t_td += weight * ((1.0 - f6) * tab7[F7_OMA_T_TD, idx7] + f6 * tab7[F7_OMA_T_TD, idx7 + 1])
        oma_t_st += weight * ((1.0 - f6) * re_factor_lo + f6 * re_factor_hi) * lor_gap
    # ratios and differences of the interpolated time-domain and static values.
    out[OUT_C_MEAN] = u_td / u_st
    out[OUT_D_MEAN_U] = u_td - u_st
    # At zero static drop OMA the ratio is undefined. A factor of one leaves the static value unchanged.
    out[OUT_C_OMA_DROP] = oma_d_td / oma_d_st if oma_d_st > 0.0 else 1.0
    out[OUT_D_OMA_DROP] = oma_d_td - oma_d_st
    # At zero static through OMA the additive difference still records any predicted dynamic modulation.
    out[OUT_C_OMA_THRU] = oma_t_td / oma_t_st if oma_t_st > 0.0 else 1.0
    out[OUT_D_OMA_THRU] = oma_t_td - oma_t_st
    return status


# `helper_interpolate_lut_corrections` that raises ValueError outside the validity domain.
# the Python wrapper WaveformLUT.helper_lookup_corrections names the offending keys.
@njit(cache=True)
def helper_interpolate_lut_corrections_strict(
    ax_xc: np.ndarray,  # ax_xc = x_c (1) - midpoint detuning nodes - type float array of length n_xc
    ax_w: np.ndarray,  # ax_w = w (1) - half-swing nodes - type float array of length n_w
    ax_p1: np.ndarray,  # ax_p1 = p (1) - mark density nodes of the higher-x level - type float array of length n_p1
    ax_td: np.ndarray,  # ax_td = td (1) - transition density nodes - type float array of length n_td
    ax_tr: np.ndarray,  # ax_tr = t_r/UI (1) - rise time nodes - type float array of length n_tr
    ax_tau: np.ndarray,  # ax_tau = tau_p/UI (1) - photon lifetime nodes - type float array of length n_tau
    ax_re: np.ndarray,  # ax_re = r_e (1) - kappa_e/kappa nodes - type float array of length n_re
    tab6: np.ndarray,  # tab6 = (u_td, oma_drop_td) (u units) - flattened time-domain table - type float array of shape (N_F6, n6)
    tab7: np.ndarray,  # tab7 = oma_thru_td (P_in units) - flattened through-OMA table - type float array of shape (N_F7, n6 n_re)
    x0: float,  # x0 = x_0 (1) - static detuning 2 Delta/kappa of NRZ level 0 - type float scalar
    x1: float,  # x1 = x_1 (1) - static detuning 2 Delta/kappa of NRZ level 1 - type float scalar
    p1: float,  # p1 = p1 (1) - mark density of level 1 - type float scalar
    td: float,  # td = td (1) - transition density - type float scalar
    tr_ui: float,  # tr_ui = t_r/UI (1) - rise time in unit intervals - type float scalar
    tau_ui: float,  # tau_ui = tau_p/UI (1) - photon lifetime in unit intervals - type float scalar
    r_e: float,  # r_e = kappa_e/kappa (1) - bus share of the total decay - type float scalar
    out: np.ndarray,  # out = corrections (1 or normalized units) - destination indexed by OUT_* - type float array of length N_OUT
) -> int:  # return = status (1) - always 0, since any other status raises - type int scalar
    status = helper_interpolate_lut_corrections(ax_xc, ax_w, ax_p1, ax_td, ax_tr, ax_tau, ax_re, tab6, tab7, x0, x1, p1, td, tr_ui, tau_ui,
                         r_e, out)
    # a nonzero status marks a query outside the validity domain.
    if status != 0:
        raise ValueError("waveform LUT query outside its validity domain")
    return status


# lUT keys from the plant's optics inputs of one (ring, line) (the mrm.plant.phase.physics_evaluate_ring_optical_inputs outputs).
# inputs — the round-trip phases phi0, phi1 (rad) and amplitudes a0, a1 (-) of the two NRZ levels, the per-pass K^2 of the through and drop couplers, the group delay t_rt (s), the bit rate (1/s) and the 10-90 % rise time of the junction-charge edge (s).
# the rates come from the logarithmic mapping (mrm.plant.optics.physics_energy_decay_rates_from_ring), and Delta_l = (phi_l - 2 pi m)/t_rt with m the order nearest the mean phase.
# the normalization uses the mean kappa of the two levels.
# Writes out (5,) = (x0, x1, t_r/UI, tau_p/UI, r_e).
@njit(cache=True)
def physics_lut_query_keys(
    phi0: float,  # phi0 = phi_0 (rad) - round-trip phase of NRZ level 0 - type float scalar
    phi1: float,  # phi1 = phi_1 (rad) - round-trip phase of NRZ level 1 - type float scalar
    k2_th: float,  # k2_th = K_th^2 (1) - per-pass through-coupler power fraction - type float scalar
    k2_dr: float,  # k2_dr = K_dr^2 (1) - per-pass drop-coupler power fraction - type float scalar
    a0: float,  # a0 = a_0 (1) - round-trip field amplitude of level 0 - type float scalar
    a1: float,  # a1 = a_1 (1) - round-trip field amplitude of level 1 - type float scalar
    t_rt_s: float,  # t_rt_s = t_rt (s) - round-trip group delay - type float scalar
    bitrate_hz: float,  # bitrate_hz = 1/UI (1/s) - bit rate - type float scalar
    rise_time_s: float,  # rise_time_s = t_r (s) - 10-90 % rise time of the junction-charge edge - type float scalar
    out: np.ndarray,  # out = (x0, x1, t_r/UI, tau_p/UI, r_e) (1) - destination for the LUT keys - type float array of length 5
) -> None:  # return = effect (1) - fill the five LUT keys - type None
    # m is the order nearest the mean phase.
    order = math.floor(0.5 * (phi0 + phi1) / (2.0 * math.pi) + 0.5)
    # the logarithmic mapping gives kappa = -ln(1 - K^2)/t_rt for each coupler and -2 ln(a)/t_rt for the loss.
    kappa_e = -math.log1p(-k2_th) / t_rt_s
    kappa_d = -math.log1p(-k2_dr) / t_rt_s
    kappa_i0 = -2.0 * math.log(a0) / t_rt_s
    kappa_i1 = -2.0 * math.log(a1) / t_rt_s
    # the normalization uses the mean kappa of the two levels.
    kappa_mean = 0.5 * (kappa_i0 + kappa_i1) + kappa_e + kappa_d
    # x_l = 2 Delta_l/kappa with Delta_l = (phi_l - 2 pi m)/t_rt.
    out[0] = 2.0 * (phi0 - 2.0 * math.pi * order) / t_rt_s / kappa_mean
    out[1] = 2.0 * (phi1 - 2.0 * math.pi * order) / t_rt_s / kappa_mean
    # t_r/UI = t_r bitrate, tau_p/UI = bitrate/kappa and r_e = kappa_e/kappa.
    out[2] = rise_time_s * bitrate_hz
    out[3] = bitrate_hz / kappa_mean
    out[4] = kappa_e / kappa_mean


# (i, f, outside) of v on the increasing axis ax — the cell [ax[i], ax[i+1]], the fraction f in it, and whether v lies outside the axis (then v is clamped to the nearest end).
@njit(cache=True)
def _helper_locate_cell(
    ax: np.ndarray,  # ax = a (axis units) - increasing axis nodes - type float array of length n
    v: float,  # v = v (axis units) - query value - type float scalar
) -> tuple[
    int,  # return[0] = i (1) - index of the lower node of the cell - type int scalar
    float,  # return[1] = f (1) - fractional position of v in the cell - type float scalar
    bool,  # return[2] = outside (1) - True when v was clamped to an end of the axis - type bool scalar
]:
    n = ax.shape[0]
    # below the axis, v is clamped to the lower end of the first cell.
    if v < ax[0]:
        return (
            0,
            0.0,
            True,
        )
    # above the axis, v is clamped to the upper end of the last cell.
    if v > ax[n - 1]:
        return (
            n - 2,
            1.0,
            True,
        )
    # the cell starts at the last node at or below v.
    i = np.searchsorted(ax, v, side="right") - 1
    # v on the last node belongs to the last cell.
    if i > n - 2:
        i = n - 2  # index of the last cell
    # keep the index inside the axis.
    if i < 0:
        i = 0
    # f is the fractional position of v in [ax[i], ax[i+1]].
    return (
        i,
        (v - ax[i]) / (ax[i + 1] - ax[i]),
        False,
    )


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

    # convert the axes and tables to contiguous float64 arrays and check that every axis increases.
    def __post_init__(
        self: WaveformLUT,  # self = table (mixed units) - axes, tables and metadata given to the constructor - type WaveformLUT
    ) -> None:  # return = None - store contiguous float64 axes and flattened tables or raise ValueError - type None
        self.axes = {k: np.ascontiguousarray(np.asarray(v, dtype=float)) for k, v in self.axes.items()}
        # each of the seven axes needs at least two strictly increasing nodes.
        for k in _TAB6_AXES + ("re",):
            axis = self.axes[k]
            # interpolation cells need two increasing nodes.
            if axis.ndim != 1 or axis.size < 2 or np.any(np.diff(axis) <= 0):
                raise ValueError(f"axis {k} must be strictly increasing with >= 2 nodes")
        # n6 is the number of tab6 nodes, and tab7 has n_re values per node.
        n6 = int(np.prod([self.axes[k].size for k in _TAB6_AXES]))
        self.tab6 = np.ascontiguousarray(np.asarray(self.tab6, dtype=np.float64).reshape(N_F6, n6))
        self.tab7 = np.ascontiguousarray(np.asarray(self.tab7, dtype=np.float64).reshape(N_F7,
                                                                                        n6 * self.axes["re"].size))

    # validity domain {key — [lo, hi]} (plus the feasibility rule td <= 2 min(p1, 1 - p1)).
    @property
    def helper_validity_domain(
        self: WaveformLUT,  # self = table (mixed units) - lookup table with its axes - type WaveformLUT
    ) -> dict:  # return = domain (1) - [lo, hi] of abs_xc, w, p1, td, tr_ui, tau_ui and r_e - type dict
        axes = self.axes
        return {"abs_xc": [0.0, float(axes["xc"][-1])], "w": [0.0, float(axes["w"][-1])],
                "p1": [float(axes["p1"][0]), float(axes["p1"][-1])], "td": [0.0, float(axes["td"][-1])],
                "tr_ui": [float(axes["tr"][0]), float(axes["tr"][-1])], "tau_ui": [float(axes["tau"][0]),
                    float(axes["tau"][-1])],
                "r_e": [float(axes["re"][0]), float(axes["re"][-1])]}

    # (ax_xc, ax_w, ax_p1, ax_td, ax_tr, ax_tau, ax_re, tab6, tab7) — the leading arguments of helper_interpolate_lut_corrections.
    def packing_kernel_arguments(
        self: WaveformLUT,  # self = table (mixed units) - lookup table with its axes - type WaveformLUT
    ) -> tuple:  # return = args (1) - seven axis arrays followed by tab6 and tab7 - type tuple of nine float64 arrays
        axes = self.axes
        return (
            axes["xc"],
            axes["w"],
            axes["p1"],
            axes["td"],
            axes["tr"],
            axes["tau"],
            axes["re"],
            self.tab6,
            self.tab7,
        )

    # python lookup.
    # with `strict`, raises LutDomainError outside the domain and names the keys.
    # else returns
    # the clamped values with "status".
    # Keys — c_mean, c_oma_thru, d_oma_thru, c_oma_drop, d_oma_drop, d_mean_u, status.
    def helper_lookup_corrections(
        self: WaveformLUT,  # self = table (mixed units) - lookup table with its axes - type WaveformLUT
        x0: float,  # x0 = x_0 (1) - static detuning 2 Delta/kappa of NRZ level 0 - type float scalar
        x1: float,  # x1 = x_1 (1) - static detuning 2 Delta/kappa of NRZ level 1 - type float scalar
        p1: float,  # p1 = p1 (1) - mark density of level 1 - type float scalar
        td: float,  # td = td (1) - transition density - type float scalar
        tr_ui: float,  # tr_ui = t_r/UI (1) - rise time in unit intervals - type float scalar
        tau_ui: float,  # tau_ui = tau_p/UI (1) - photon lifetime in unit intervals - type float scalar
        r_e: float = 0.5,  # r_e = kappa_e/kappa (1) - bus share of the total decay - type float scalar
        *,
        strict: bool = True,  # strict = flag (1) - raise LutDomainError outside the domain instead of clamping - type bool scalar
    ) -> dict:  # return = corrections (1 or normalized units) - c_mean, c_oma_thru, d_oma_thru, c_oma_drop, d_oma_drop, d_mean_u and status - type dict
        out = np.zeros(N_OUT)
        status = helper_interpolate_lut_corrections(*self.packing_kernel_arguments(), float(x0), float(x1), float(p1), float(td), float(tr_ui),
                             float(tau_ui), float(r_e), out)
        # with `strict`, raises LutDomainError outside the domain and names the keys.
        if status and strict:
            outside_keys = [name for bit, name in _STATUS_NAMES.items() if status & bit]  # names of the set status bits
            # the message gives the query, the domain and the table hash.
            raise LutDomainError(f"waveform LUT query outside the validity domain: {', '.join(outside_keys)} "
                                 f"(query x0={x0}, x1={x1}, p1={p1}, td={td}, tr/UI={tr_ui}, tau_p/UI={tau_ui}, "
                                 f"r_e={r_e}; domain {self.helper_validity_domain}; LUT {self.config_hash[:12]})")
        # else returns the clamped values with "status", in OUT_* order.
        keys = ("c_mean", "c_oma_thru", "d_oma_thru", "c_oma_drop", "d_oma_drop", "d_mean_u")
        result = {k: float(out[i]) for i, k in enumerate(keys)}
        result["status"] = int(status)
        return result

    # artefact
    # write waveform_lut_<name>.npz (float32 tables, compressed) and its sidecar waveform_lut_<name>.json.
    def io_save_artifact(
        self: WaveformLUT,  # self = table (mixed units) - lookup table with its axes, configuration and validation - type WaveformLUT
        name: str,  # name = name (1) - artefact name inserted into the file names - type str scalar
        out_dir: Path | None = None,  # out_dir = directory (1) - output directory, or None for EXTRACTED_DIR - type Path or None
    ) -> tuple[
        Path,  # return[0] = path (1) - written table archive - type Path
        Path,  # return[1] = side_path (1) - written JSON sidecar - type Path
    ]:
        # the extracted data directory is the default destination.
        directory = Path(out_dir) if out_dir is not None else EXTRACTED_DIR
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"waveform_lut_{name}.npz"  # table archive inside the destination
        arrays = {f"ax_{k}": v for k, v in self.axes.items()}
        # saved tables use float32.
        np.savez_compressed(path, tab6=self.tab6.astype(np.float32), tab7=self.tab7.astype(np.float32),
                            config_json=np.array(json.dumps(self.config, sort_keys=True)),
                            config_hash=np.array(self.config_hash), **arrays)
        sidecar = {
            "schema": SCHEMA, "file": path.name, "sha256": io_sha256_file(path),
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
            "domain": self.helper_validity_domain, "config": self.config, "config_hash": self.config_hash,
            "validation": self.validation, "inputs": {"model": "normalized single-mode TCMT, g = 0, q = 0",
                                                      "code": "mrm/waveform/lut.py"},
            "tool_versions": _helper_tool_versions(),
            "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        side_path = directory / f"waveform_lut_{name}.json"  # sidecar beside the table archive
        side_path.write_text(json.dumps(sidecar, indent=1, sort_keys=False))
        self.path, self.sha256 = str(path), sidecar["sha256"]
        return (
            path,
            side_path,
        )


# load waveform_lut_<name>.npz (or a path), and verify its sha256 against the sidecar and its config hash.
# the artefact rules are in docs/ARCHITECTURE.md, "Artefact formats".
def io_load_lut(
    name_or_path: str | Path = "nrz",  # name_or_path = artefact (1) - artefact name or path to a .npz table - type str or Path
    *,
    verify: bool = True,  # verify = flag (1) - compare the table sha256 with the sidecar - type bool scalar
) -> WaveformLUT:  # return = table (mixed units) - verified lookup table with float64 axes and tables - type WaveformLUT
    path = Path(name_or_path)
    # a bare name refers to waveform_lut_<name>.npz in the extracted data directory.
    if path.suffix != ".npz":
        path = EXTRACTED_DIR / f"waveform_lut_{name_or_path}.npz"  # extracted artefact path
    side_path = path.with_suffix(".json")
    # a missing table tells the caller how to build it.
    if not path.exists():
        raise FileNotFoundError(f"{path} not found (build it with python -m mrm.waveform.lut --name <name>)")
    # the sidecar holds the hashes and validity evidence.
    if not side_path.exists():
        raise FileNotFoundError(f"sidecar {side_path.name} missing")
    sidecar = json.loads(side_path.read_text())
    # only the current schema can be read.
    if sidecar.get("schema") != SCHEMA:
        raise ValueError(f"{side_path.name}: schema {sidecar.get('schema')!r} is not {SCHEMA}")
    digest = io_sha256_file(path)
    # with verify, the stored table must match its sidecar hash.
    if verify and sidecar.get("sha256") != digest:
        raise ValueError(f"{path.name}: sha256 does not match its sidecar")
    # read the axes, configuration and tables without unpickling objects.
    with np.load(path, allow_pickle=False) as archive:
        axes = {k[3:]: archive[k] for k in archive.files if k.startswith("ax_")}
        config = json.loads(str(archive["config_json"]))
        lut = WaveformLUT(axes, archive["tab6"], archive["tab7"], config, str(archive["config_hash"]),
                          validation=sidecar.get("validation", {}), path=str(path), sha256=digest)
    # the stored, sidecar and recomputed build hashes must agree.
    if lut.config_hash != sidecar.get("config_hash") or _io_config_hash(config) != lut.config_hash:
        raise ValueError(f"{path.name}: config hash mismatch")
    return lut




# python, platform, numpy, numba and scipy versions, for the sidecar.
def _helper_tool_versions(
) -> dict:  # return = versions (1) - python, platform, numpy, numba and scipy version strings - type dict
    from importlib.metadata import PackageNotFoundError, version
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    # record the installed version of each numerical package.
    for p in ("numpy", "numba", "scipy"):
        # ask the installed package metadata for the version.
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            # a package that is not installed is recorded as None.
            out[p] = None
    return out


# sha256 (hex) of the canonical JSON of the build config.
def _io_config_hash(
    config: dict,  # config = configuration (mixed units) - build configuration of the table - type dict
) -> str:  # return = hash (1) - hexadecimal sha256 of the canonical JSON - type str scalar
    # sorted keys and compact separators make the JSON canonical.
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# builder
# build the table on `axes` (default DEFAULT_AXES).
# one cyclic Markov pattern of n_bits per (p1, td) (seed seed + 1000 i_p1 + 100 i_td), the same pattern for every (xc, w, tr, tau) node, so the table is smooth across them.
# the nodes run in parallel (numba prange).
# the td = 0
# and w = 0 nodes are exact without simulation (no transitions — the static levels. no swing — u = L(x_c), OMA 0).
# U_TD is stored as c_node x U_ST(nominal p1), so the analytic static part of the lookup carries the node's own correction exactly.
def assembly_waveform_lut(
    axes: dict | None = None,  # axes = nodes (1) - node lists for xc, w, p1, td, tr, tau and re, or None for DEFAULT_AXES - type dict or None
    *,
    n_bits: int = 1024,  # n_bits = n (1) - length of each Markov pattern - type int scalar
    n_warm: int = 32,  # n_warm = n_warm (1) - bits run before recording - type int scalar
    base_samples: int = 32,  # base_samples = s_min (1) - smallest number of samples per unit interval - type int scalar
    seed: int = 2026,  # seed = seed (1) - base random seed of the patterns - type int scalar
    progress: bool = False,  # progress = flag (1) - print a line after each (p1, td) group - type bool scalar
) -> WaveformLUT:  # return = table (mixed units) - float32 tables with configuration, hash and build evidence - type WaveformLUT
    import time

    # build the table on `axes` (default DEFAULT_AXES).
    ax = {k: np.asarray(v, dtype=float) for k, v in (DEFAULT_AXES if axes is None else axes).items()}
    nxc, nw, np1, ntd, ntr, ntau, nre = (ax[k].size for k in _TAB6_AXES + ("re",))
    s_tau = np.array([helper_samples_per_bit(t, base_samples) for t in ax["tau"]], np.int64)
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
    # one cyclic Markov pattern per (p1, td), the same pattern for every (xc, w, tr, tau) node.
    for ip, p1 in enumerate(ax["p1"]):
        u_st_nominal = p1 * lor1 + (1 - p1) * lor0         # (nxc, nw) - static mean u at the node's nominal p1
        # each transition density gets its own pattern.
        for it, td in enumerate(ax["td"]):
            # the td = 0 nodes are exact without simulation - no transitions leave the static levels.
            if td <= 0.0:
                t6[:, :, ip, it, :, :, F6_U_TD] = u_st_nominal[:, :, None, None]
                t6[:, :, ip, it, :, :, F6_OMA_D_TD] = lor_gap[:, :, None, None]
                t7[:, :, ip, it, :, :, F7_OMA_T_TD, :] = lor_gap[:, :, None, None, None] * re_factor  # static through OMA
                # no pattern is simulated for this node.
                continue
            # seed + 1000 i_p1 + 100 i_td selects the pattern of this (p1, td) group.
            bits = helper_markov_bits(n_bits, p1, td, seed=seed + 1000 * ip + 100 * it)
            patterns[f"{p1:g}_{td:g}"] = list(helper_pattern_densities(bits))
            o6 = np.zeros((nxc, nw, ntr, ntau, 4))
            o7 = np.zeros((nxc, nw, ntr, ntau, 2, nre))
            _assembly_lut_group_nodes(ax["xc"], ax["w"], ax["tr"], ax["tau"], s_tau, ax["re"], bits, int(n_warm), o6, o7)
            # U_TD is stored as c_node x U_ST(nominal p1).
            t6[:, :, ip, it, :, :, F6_U_TD] = o6[..., 0] / o6[..., 1] * u_st_nominal[:, :, None, None]
            t6[:, :, ip, it, :, :, F6_OMA_D_TD] = o6[..., 2]
            t7[:, :, ip, it, :, :, F7_OMA_T_TD, :] = o7[..., 0, :]
            # report the elapsed build time after each group.
            if progress:
                print(f"waveform LUT: p1={p1:g} td={td:g} done ({time.time() - t_start:.1f} s)", flush=True)  # seconds since the build started
    # tables are flattened in C order for the compiled lookup, with the field axis first.
    tab6 = np.moveaxis(t6, -1, 0).reshape(N_F6, -1)
    tab7 = np.moveaxis(t7, -2, 0).reshape(N_F7, -1)
    config = {"schema": SCHEMA, "axes": {k: v.tolist() for k, v in ax.items()}, "n_bits": int(n_bits),
              "n_warm": int(n_warm), "base_samples": int(base_samples), "samples_per_bit": s_tau.tolist(),
              "seed": int(seed), "pattern": "cyclic two-state Markov (driver.markov_bits, best of 64 seeds)",
              "edge": "single pole, tau_e = t_r/ln 9", "integrator": "exponential, Simpson exponent + first-order "
              "forcing correction (tcmt_time._mode_step)", "model": "normalized single-mode TCMT, g = 0, q = 0",
              "oma": "max over phases [0, 2 UI) of |P1 - P0|, parabola-refined", "storage": "float32"}
    lut = WaveformLUT(ax, tab6.astype(np.float32), tab7.astype(np.float32), config, _io_config_hash(config),
                      validation={"build_seconds": round(time.time() - t_start, 1), "pattern_stats": patterns})
    return lut


# validation
# the test quantity of the LUT requirement — |c_mean - 1|, the correction to the mean drop power, for PRBS data.
# for PRBS-`order` data at tau_p/UI = tau_ui (3 ps at a 20 ps UI is 0.15), computed directly (without the table) over a grid of detuning x_c, swing w and edge rise time t_r/UI.
# returns the maximum and where it occurs, the largest swing below which the correction stays under `limit` for every x_c and t_r, the maxima per swing and the full grid ("c_mean").
def validation_prbs_mean_correction(
    tau_ui: float = 0.15,  # tau_ui = tau_p/UI (1) - photon lifetime in unit intervals - type float scalar
    *,
    order: int = 9,  # order = k (1) - PRBS order of the test pattern - type int scalar
    xc: ArrayLike | None = None,  # xc = x_c (1) - midpoint detunings, or None for DEFAULT_AXES["xc"] - type ArrayLike of length n_xc or None
    w: ArrayLike | None = None,  # w = w (1) - half swings, or None for the built-in swing list - type ArrayLike of length n_w or None
    tr: ArrayLike | None = None,  # tr = t_r/UI (1) - rise times, or None for DEFAULT_AXES["tr"] - type ArrayLike of length n_tr or None
    limit: float = 0.03,  # limit = limit (1) - largest acceptable |c_mean - 1| - type float scalar
) -> dict:  # return = check (1) - maximum correction, its location, largest passing swing, per-swing maxima and the grid - type dict
    from mrm.waveform.driver import helper_prbs_bits
    xc = np.asarray(DEFAULT_AXES["xc"] if xc is None else xc, float)  # caller grid or the default x_c axis
    w = np.asarray([0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0] if w is None else w, float)  # caller grid or the built-in swings
    tr = np.asarray(DEFAULT_AXES["tr"] if tr is None else tr, float)  # caller grid or the default rise-time axis
    bits = helper_prbs_bits(order)
    c = np.zeros((xc.size, w.size, tr.size))
    # computed directly (without the table) over a grid of detuning x_c, swing w and edge rise time t_r/UI.
    for i, xc_i in enumerate(xc):
        # each swing places the levels at x_c - w and x_c + w.
        for j, w_j in enumerate(w):
            # each edge rise time of the grid.
            for k, tr_k in enumerate(tr):
                c[i, j, k] = physics_normalized_mean_correction(xc_i - w_j, xc_i + w_j, bits, tau_ui, tr_k, re_grid=(0.5,))  # levels x_c -+ w
    # |c_mean - 1| is the correction to the mean drop power.
    dev = np.abs(c - 1.0)
    imax = np.unravel_index(int(np.argmax(dev)), dev.shape)
    # a swing passes when it and every smaller swing stay under `limit` for every x_c and t_r.
    ok_w = [float(w_j) for j, w_j in enumerate(w) if np.all(dev[:, : j + 1, :] < limit)]
    # no passing swing is reported as 0, and the t_r breakdown needs w = 0.3 in the grid.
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
def validation_lut_interpolation_accuracy(
    lut: WaveformLUT,  # lut = table (mixed units) - lookup table under test - type WaveformLUT
    n_random: int = 200,  # n_random = n (1) - number of random queries - type int scalar
    seed: int = 7,  # seed = seed (1) - random generator seed of the queries - type int scalar
    n_bits: int = 1024,  # n_bits = n_bits (1) - length of each fresh Markov pattern - type int scalar
    practical: bool = False,  # practical = flag (1) - restrict queries to the practical operating range - type bool scalar
) -> dict:  # return = errors (1) - maxima and 95th percentiles of the three error measures and the query counts - type dict
    rng = np.random.default_rng(seed)
    axes = lut.axes
    err_c_mean, err_oma_diff, err_oma_ratio = [], [], []
    x_scan = np.linspace(0.0, 6.0, 1201)
    # off-node accuracy — random queries inside the domain against direct normalized runs.
    for _ in range(int(n_random)):
        # practical=True restricts the queries to x_c 0.3-3, w 0.05-0.6, p1 = td = 0.5, t_r <= 0.5, tau 0.1-0.2 and r_e 0.4-0.6.
        if practical:
            xc, w, p1, td = rng.uniform(0.3, 3.0), rng.uniform(0.05, 0.6), 0.5, 0.5
            tr, tau, re_ = rng.uniform(0, 0.5), rng.uniform(0.1, 0.2), rng.uniform(0.4, 0.6)
        else:
            # other queries fill the domain, with td kept below 2 min(p1, 1 - p1).
            xc = rng.uniform(0, axes["xc"][-1])
            w = rng.uniform(0.02, axes["w"][-1])
            p1 = float(rng.choice([0.5, rng.uniform(axes["p1"][0], axes["p1"][-1])]))
            td = rng.uniform(0.05, min(axes["td"][-1], 2 * min(p1, 1 - p1)))
            tr = rng.uniform(axes["tr"][0], axes["tr"][-1])
            tau = rng.uniform(axes["tau"][0], axes["tau"][-1])
            re_ = rng.uniform(axes["re"][0], axes["re"][-1])  # uniform over the r_e axis
        # the direct runs use fresh Markov patterns with the queried p1 and td, so the pattern sampling is included.
        bits = helper_markov_bits(n_bits, p1, td, seed=int(rng.integers(1 << 30)))
        direct = physics_normalized_node(xc - w, xc + w, bits, tau, tr, re_grid=(re_,))
        interpolated = lut.helper_lookup_corrections(xc - w, xc + w, p1, td, tr, tau, re_)
        err_c_mean.append(abs(interpolated["c_mean"] - direct["c_mean"]))
        # 4 r_e (1 - r_e) max_x |L(x + w) - L(x - w)| is the largest static through OMA at this swing.
        scale = 4 * re_ * (1 - re_) * np.max(np.abs(1 / (1 + (x_scan + w) ** 2) - 1 / (1 + (x_scan - w) ** 2)))
        err_oma_diff.append(abs(interpolated["d_oma_thru"] - (direct["oma_thru_td"][0] - direct["oma_thru_st"][0])) / scale)
        # the OMA ratio error where the static OMA exceeds 25 % of that maximum.
        if direct["oma_thru_st"][0] > 0.25 * scale:
            err_oma_ratio.append(abs(interpolated["c_oma_thru"] - direct["oma_thru_td"][0] / direct["oma_thru_st"][0]))  # |dc_oma_thru| (absolute)
    err_c_mean, err_oma_diff, err_oma_ratio = np.array(err_c_mean), np.array(err_oma_diff), np.array(err_oma_ratio)
    # pct gives a percentile, or None for an empty error list.
    pct = lambda x, p: float(np.percentile(x, p)) if x.size else None  # noqa: E731
    # an empty ratio list reports None for its maximum.
    return {"n": int(n_random), "practical": bool(practical),
            "c_mean_abs_err_max": float(err_c_mean.max()), "c_mean_abs_err_p95": pct(err_c_mean, 95),
            "oma_thru_diff_err_rel_scale_max": float(err_oma_diff.max()),
            "oma_thru_diff_err_rel_scale_p95": pct(err_oma_diff, 95),
            "c_oma_thru_abs_err_max": float(err_oma_ratio.max()) if err_oma_ratio.size else None,
            "c_oma_thru_abs_err_p95": pct(err_oma_ratio, 95),
            "n_ratio": int(err_oma_ratio.size)}


# `python -m mrm.waveform.lut [--name nrz] [--quick]` — build, validate and save the artefact.
def io_run_lut_command(
    argv: list[str] | None = None,  # argv = arguments (1) - command-line arguments, or None to read sys.argv - type list of str or None
) -> int:  # return = code (1) - process exit status, 0 after a saved artefact - type int scalar
    import argparse
    import time
    # options choose the artefact name, quick smoke-test axes and the number of validation queries.
    parser = argparse.ArgumentParser(description="build the waveform data-modulation LUT artefact (mrm/waveform/lut.py)")
    parser.add_argument("--name", default=None, help="artefact name (default nrz; quick with --quick)")
    parser.add_argument("--quick", action="store_true", help="small axes (smoke test), not for the engine")
    parser.add_argument("--n-random", type=int, default=300)
    args = parser.parse_args(argv)
    name = args.name or ("quick" if args.quick else "nrz")  # default nrz, or quick with --quick
    # a quick table must not replace the engine artefact.
    if args.quick and name == "nrz":
        parser.error("--quick builds a smoke-test table: it must not replace the engine artefact waveform_lut_nrz")
    axes = None
    # small axes (smoke test), not for the engine.
    if args.quick:
        axes = {"xc": [0, 1, 2, 6], "w": [0, 0.3, 1.0], "p1": [0.3, 0.5, 0.7], "td": [0, 0.3, 0.6],
                "tr": [0, 0.7], "tau": [0.07, 0.25], "re": [0.3, 0.7]}
    # build the table and report the elapsed time.
    t0 = time.time()
    lut = assembly_waveform_lut(axes, progress=True)
    print(f"built in {time.time() - t0:.1f} s", flush=True)
    t1 = time.time()
    # the tables as stored (float32) are what the engine sees - validate those
    lut = WaveformLUT(lut.axes, lut.tab6.astype(np.float32), lut.tab7.astype(np.float32), lut.config,
                      lut.config_hash, validation=lut.validation)
    # the sidecar key "p2_6_prbs9_tau_0p15" is kept as it is - the committed artefact uses it
    lut.validation["p2_6_prbs9_tau_0p15"] = {k: v for k, v in validation_prbs_mean_correction(0.15).items()
                                              if k != "c_mean"}
    lut.validation["interpolation"] = validation_lut_interpolation_accuracy(lut, n_random=args.n_random)
    lut.validation["interpolation_practical"] = validation_lut_interpolation_accuracy(lut, n_random=args.n_random // 2, seed=8,
                                                                    practical=True)
    lut.validation["validation_seconds"] = round(time.time() - t1, 1)
    print(json.dumps({k: v for k, v in lut.validation.items() if k != "pattern_stats"}, indent=1), flush=True)
    # save the validated table and report its size in MB.
    data_path, sidecar_path = lut.io_save_artifact(name)
    print(f"wrote {data_path} ({data_path.stat().st_size / 1e6:.2f} MB) and {sidecar_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(io_run_lut_command())
