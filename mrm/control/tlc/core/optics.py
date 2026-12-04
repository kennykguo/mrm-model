# Vendored from msilve160/ECE496_project@ae9556b, thermal_control/optics.py (Apache-2.0, see LICENSE).
# Changes from the source are listed in mrm/control/tlc/core/README.md.
"""Ring optical response shared by the plant and by the controller's internal model."""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


# normalised Lorentzian drop response, 1 at resonance and 1/2 one half-width away.
def physics_lorentzian_drop(
    delta: ArrayLike,  # delta = detuning (GHz) - resonance minus laser frequency - type float or array-like, broadcast with hwhm
    hwhm: ArrayLike,  # hwhm = gamma (GHz) - half width at half maximum of the resonance - type float or array-like, broadcast with delta
) -> np.ndarray:  # return = L (1) - drop response normalised to 1 at resonance, broadcast shape of delta and hwhm - type float or float ndarray
    # x is the detuning in half-widths, x = delta / gamma.
    x = delta / hwhm
    # the Lorentzian is L = 1 / (1 + x^2).
    return 1.0 / (1.0 + x * x)


# drop response averaged over the NRZ data - a '1' shifts the resonance by +mod_shift and a '0' by -mod_shift.
# the monitor photodiode is far slower than 53 GBd, so it sees the average weighted by the fraction of ones in its sample period.
# with mod_shift = 0 (squelch) this is the bare Lorentzian.
def physics_data_averaged_drop(
    delta: ArrayLike,  # delta = detuning (GHz) - resonance minus laser frequency without modulation - type float or array-like, broadcast with hwhm and mod_shift
    hwhm: ArrayLike,  # hwhm = gamma (GHz) - half width at half maximum of the resonance - type float or array-like, broadcast with delta
    mod_shift: ArrayLike,  # mod_shift = m (GHz) - resonance shift produced by one data level of the drive - type float or array-like, broadcast with delta
    frac_ones: float = 0.5,  # frac_ones = rho (1) - fraction of ones in the monitor sample period - type float
) -> np.ndarray:  # return = L_avg (1) - data-averaged drop response, 1 at resonance when m = 0, broadcast shape of the inputs - type float or float ndarray
    # L_avg = rho * L(delta + m) + (1 - rho) * L(delta - m), the ones and zeros weighted by their share of the sample period.
    return frac_ones * physics_lorentzian_drop(delta + mod_shift, hwhm) + (1.0 - frac_ones) * physics_lorentzian_drop(delta - mod_shift, hwhm)


# 24 quadrature phases theta_q = 2 pi (q + 1/2) / 24 over one dither period, with cos(theta) and cos(2 theta) at each.
_NQ = 24
_THETA = 2 * np.pi * (np.arange(_NQ) + 0.5) / _NQ
_COS1 = np.cos(_THETA)
_COS2 = np.cos(2 * _THETA)
THETA = _THETA


# axes - Q = quadrature phases theta over one dither period, 24.
# ideal lock-in outputs normalised by the DC level, exact by quadrature over theta.
# for a detuning wobble delta + a*cos(theta), z1 = y1 / y0 is the first harmonic (~ a T'/T - slope with sign).
# z2 = y2 / y0 is the second harmonic (~ a^2 T''/(4T) - curvature), with y_k = 2 <L cos(k theta)> and y0 = <L>.
# dividing by y0 removes laser power and photodiode gain.
# a shape replaces the sinusoidal wobble by a * shape(theta), which is how square dithers are modelled.
def physics_lockin_ratios(
    delta: ArrayLike,  # delta = detuning (GHz) - mean resonance minus laser frequency - type float or array-like, broadcast with a, hwhm and mod_shift
    a: ArrayLike,  # a = fundamental dither amplitude (GHz) - peak detuning of the wobble's fundamental - type float or array-like, broadcast with delta
    hwhm: ArrayLike,  # hwhm = gamma (GHz) - half width at half maximum of the resonance - type float or array-like, broadcast with delta
    mod_shift: ArrayLike,  # mod_shift = m (GHz) - resonance shift of one data level, 0 under squelch - type float or array-like, broadcast with delta
    shape: ArrayLike | None = None,  # shape = g(theta) (1) - wobble shape with unit fundamental amplitude (2 <g cos theta> = 1), shape (..., Q), or None for cos(theta) - type float ndarray or None
) -> tuple[
    np.ndarray,  # return[0] = z1 (1) - first-harmonic lock-in output over the DC level, broadcast shape of the inputs - type float ndarray
    np.ndarray,  # return[1] = z2 (1) - second-harmonic lock-in output over the DC level, broadcast shape of the inputs - type float ndarray
]:
    # the wobble is cos(theta) for a sine dither, otherwise the supplied unit-fundamental waveform.
    wob = _COS1 if shape is None else np.asarray(shape)
    # d is the instantaneous detuning delta + a * g(theta) at each quadrature phase.
    d = np.asarray(delta)[..., None] + np.asarray(a)[..., None] * wob
    # h is the half-width broadcast against the quadrature axis.
    h = np.asarray(hwhm)[..., None]
    # m is the data modulation shift as a float array.
    m = np.asarray(mod_shift, float)
    # a scalar shift broadcasts directly, an array shift gains the quadrature axis.
    lv = physics_data_averaged_drop(d, h, m[..., None] if m.ndim else m)
    # y0 = <L> is the DC level over one dither period.
    y0 = lv.mean(-1)
    # y1 = 2 <L cos(theta)> is the first-harmonic amplitude.
    y1 = 2 * (lv * _COS1).mean(-1)
    # y2 = 2 <L cos(2 theta)> is the second-harmonic amplitude.
    y2 = 2 * (lv * _COS2).mean(-1)
    # z1 = y1 / y0 and z2 = y2 / y0.
    return (
        y1 / y0,
        y2 / y0,
    )


# through-port transmission for a transmitted '1' and '0'.
def physics_through_levels(
    delta: ArrayLike,  # delta = detuning (GHz) - resonance minus laser frequency without modulation - type float or array-like, broadcast with hwhm
    hwhm: ArrayLike,  # hwhm = gamma (GHz) - half width at half maximum of the resonance - type float or array-like, broadcast with delta
    depth: ArrayLike,  # depth = D (1) - through-port dip depth at resonance - type float or array-like, broadcast with delta
    mod_shift: ArrayLike,  # mod_shift = m (GHz) - resonance shift produced by one data level of the drive - type float or array-like, broadcast with delta
) -> tuple[
    np.ndarray,  # return[0] = t_hi (1) - higher through-port transmission of the two data levels, broadcast shape of the inputs - type float or float ndarray
    np.ndarray,  # return[1] = t_lo (1) - lower through-port transmission of the two data levels, broadcast shape of the inputs - type float or float ndarray
]:
    # one level shifts the resonance by +m, so its transmission is T_a = 1 - D * L(delta + m).
    t_a = 1 - depth * physics_lorentzian_drop(delta + mod_shift, hwhm)
    # the other level shifts it by -m, so T_b = 1 - D * L(delta - m).
    t_b = 1 - depth * physics_lorentzian_drop(delta - mod_shift, hwhm)
    # the brighter level is the high level whichever side of resonance the laser sits on.
    return (
        np.maximum(t_a, t_b),
        np.minimum(t_a, t_b),
    )


# through-port extinction ratio between the two data levels.
def physics_extinction_ratio_db(
    delta: ArrayLike,  # delta = detuning (GHz) - resonance minus laser frequency without modulation - type float or array-like, broadcast with hwhm
    hwhm: ArrayLike,  # hwhm = gamma (GHz) - half width at half maximum of the resonance - type float or array-like, broadcast with delta
    depth: ArrayLike,  # depth = D (1) - through-port dip depth at resonance - type float or array-like, broadcast with delta
    mod_shift: ArrayLike,  # mod_shift = m (GHz) - resonance shift produced by one data level of the drive - type float or array-like, broadcast with delta
) -> np.ndarray:  # return = ER (dB) - extinction ratio of the through port, broadcast shape of the inputs - type float or float ndarray
    hi, lo = physics_through_levels(delta, hwhm, depth, mod_shift)
    # ER = 10 log10(T_hi / T_lo).
    return 10 * np.log10(hi / lo)


# optical modulation amplitude at the through port for a given laser power.
def physics_oma_dbm(
    delta: ArrayLike,  # delta = detuning (GHz) - resonance minus laser frequency without modulation - type float or array-like, broadcast with hwhm
    hwhm: ArrayLike,  # hwhm = gamma (GHz) - half width at half maximum of the resonance - type float or array-like, broadcast with delta
    depth: ArrayLike,  # depth = D (1) - through-port dip depth at resonance - type float or array-like, broadcast with delta
    mod_shift: ArrayLike,  # mod_shift = m (GHz) - resonance shift produced by one data level of the drive - type float or array-like, broadcast with delta
    p_mw: ArrayLike,  # p_mw = P (mW) - laser power at the ring - type float or array-like, broadcast with delta
) -> np.ndarray:  # return = OMA (dBm) - optical modulation amplitude, broadcast shape of the inputs - type float or float ndarray
    hi, lo = physics_through_levels(delta, hwhm, depth, mod_shift)
    # OMA = 10 log10(P * (T_hi - T_lo)) with P in mW.
    return 10 * np.log10(p_mw * (hi - lo))


# zero of the second derivative of the data-averaged drop curve (maximum slope) on one side of resonance.
def solver_drop_inflection(
    hwhm: float,  # hwhm = gamma (GHz) - half width at half maximum of the resonance - type float
    mod_shift: float,  # mod_shift = m (GHz) - resonance shift produced by one data level of the drive - type float
    side: int = +1,  # side = s (1) - +1 for the long-wavelength side, -1 for the short side - type int
) -> float:  # return = x_inf (GHz) - detuning of the inflection point on the chosen side - type float
    # search 0.05 to 3 half-widths out from resonance on the chosen side.
    x = np.linspace(0.05, 3.0, 20000) * hwhm * side
    f = physics_data_averaged_drop(x, hwhm, mod_shift)
    # numerical second derivative of the drop curve along the grid.
    d2 = np.gradient(np.gradient(f, x), x)
    # grid indices where the curvature changes sign.
    s = np.where(np.diff(np.sign(d2)) != 0)[0]
    # the grid runs outward from resonance on either side, so the first sign change is the nearest inflection.
    i = s[0] if side > 0 else s[0]
    # linear interpolation of the sign change
    x0, x1, y0, y1 = x[i], x[i + 1], d2[i], d2[i + 1]
    # the zero of the line through (x0, y0) and (x1, y1).
    return x0 - y0 * (x1 - x0) / (y1 - y0)
