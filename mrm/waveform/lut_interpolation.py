# compiled lookup of the waveform LUT - table layout, status bits and multilinear interpolation kernels.
# the normalized model and the table axes are described at the top of lut.py.
from __future__ import annotations

import math

import numpy as np
from numba import njit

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
    kappa_d = -math.log1p(-k2_dr) / t_rt_s  # kappa_d = -ln(1 - K_dr^2)/t_rt for the drop coupler
    kappa_i0 = -2.0 * math.log(a0) / t_rt_s  # kappa_i0 = -2 ln(a_0)/t_rt for level 0
    kappa_i1 = -2.0 * math.log(a1) / t_rt_s  # kappa_i1 = -2 ln(a_1)/t_rt for level 1
    # the normalization uses the mean kappa of the two levels.
    kappa_mean = 0.5 * (kappa_i0 + kappa_i1) + kappa_e + kappa_d
    # x_l = 2 Delta_l/kappa with Delta_l = (phi_l - 2 pi m)/t_rt.
    out[0] = 2.0 * (phi0 - 2.0 * math.pi * order) / t_rt_s / kappa_mean
    out[1] = 2.0 * (phi1 - 2.0 * math.pi * order) / t_rt_s / kappa_mean  # x_1 uses the phase of level 1
    # t_r/UI = t_r bitrate, tau_p/UI = bitrate/kappa and r_e = kappa_e/kappa.
    out[2] = rise_time_s * bitrate_hz
    out[3] = bitrate_hz / kappa_mean  # tau_p/UI = bitrate/kappa is the photon lifetime in unit intervals
    out[4] = kappa_e / kappa_mean  # r_e = kappa_e/kappa is the bus share of the total decay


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
