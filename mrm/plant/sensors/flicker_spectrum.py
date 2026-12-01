# Realize a flicker noise spectrum through the installed front-end filter.
from __future__ import annotations

from numpy.typing import ArrayLike
from numpy.typing import NDArray
import math
import numpy as np
from mrm.plant.sensors.constants import (
    AFE_INTEGRATE_DUMP, N_FLICKER_COEF, _FLICKER_F_MIN_HZ, _FLICKER_PER_DECADE, _RC_NUDGE, _SLOT_FLICKER,
    _SLOT_FL_INIT,
)
from mrm.plant.sensors.conversion import (
    physics_integrated_noise_decay,
)


# flicker (Python, build time)
# Rates (rad/s) and variances of J OU processes whose summed PSD approximates S_f(f) = s_white f_c / f.
# one OU process with rate lambda and variance sigma^2 has the one-sided PSD 4 sigma^2 lambda/(lambda^2 + w^2).
# Corners f_j = f_min r^(j + 1/2), r = 10^(1/per_decade), j = 0..J-1, J = ceil(per_decade log10(f_max/f_min)), and equal variances sigma^2 = s_white f_c ln(r) give sum_j ~ sigma^2/(f ln r) = s_white f_c / f (a log-uniform mixture of Lorentzians).
# the PSD flattens below f_min and falls as 1/f^2 above f_max (band limits).
# s_white - one-sided white PSD in the channel's unit^2/Hz - f_corner_hz - frequency where flicker equals white.
# returns empty arrays when s_white or f_corner is not positive.
# axes - F = flicker poles.
def physics_flicker_pole_spectrum(
    s_white: float,  # s_white = S_white (channel units^2/Hz) - one-sided white noise density at the flicker corner - type float scalar
    f_corner_hz: float,  # f_corner_hz = f_c (Hz) - frequency at which flicker and white noise densities agree - type float scalar
    f_min_hz: float = _FLICKER_F_MIN_HZ,  # f_min_hz = f_min (Hz) - lower flicker band limit - type float scalar
    f_max_hz: float | None = None,  # f_max_hz = f_max (Hz) - upper flicker band limit - type float scalar or None
    per_decade: int = _FLICKER_PER_DECADE,  # per_decade = n_dec (1) - number of flicker poles per decade - type int scalar
) -> tuple[
    NDArray[np.float64],  # return[0] = lambda_j (1/s) - pole rates covering the flicker band - type float64 ndarray, shape (F,)
    NDArray[np.float64],  # return[1] = sigma_j^2 (channel units^2) - stationary variance per pole - type float64 ndarray, shape (F,)
]:
    # zero white floor or corner disables the flicker contribution and needs no poles.
    if not (s_white > 0.0 and f_corner_hz > 0.0):
        return (
            np.zeros(0),
            np.zeros(0),
        )
    # choose a default upper frequency when only the flicker corner is specified.
    if f_max_hz is None:
        # one decade above the corner covers the transition to the white noise floor.
        f_max_hz = 10.0 * f_corner_hz
    # logarithmic spacing requires positive, ordered frequency bounds.
    if not (0.0 < f_min_hz < f_max_hz):
        raise ValueError(f"flicker band needs 0 < f_min ({f_min_hz}) < f_max ({f_max_hz})")
    # at least one pole per decade is needed to represent this frequency range.
    if int(per_decade) < 1:
        raise ValueError("per_decade must be >= 1")
    # equally spaced poles on a logarithmic scale have a constant frequency ratio.
    r = 10.0 ** (1.0 / per_decade)
    # multiply the logarithmic frequency span in decades by poles per decade and round up to a whole pole count.
    n_poles = max(1, int(math.ceil(per_decade * math.log10(f_max_hz / f_min_hz) - 1e-9)))
    # center each pole in its logarithmic frequency bin.
    # f is the vector of pole corner frequencies at logarithmic bin centres in hertz.
    f = f_min_hz * r ** (np.arange(n_poles) + 0.5)
    # lambda is the pole decay rate in inverse seconds, equal to two pi times its corner frequency in hertz.
    lam = 2.0 * math.pi * f
    # equal logarithmic frequency intervals contribute equal variance proportional to the natural log of the spacing ratio.
    var = np.full(n_poles, s_white * f_corner_hz * math.log(r))
    return (
        lam,
        var,
    )


# one-sided PSD of the OU sum at f_hz - sum_j 4 var_j lam_j / (lam_j^2 + (2 pi f)^2).
# axes - F = flicker poles, H = spectral sample frequencies.
def physics_flicker_spectral_density(
    f_hz: ArrayLike,  # f_hz = f (Hz) - frequencies at which the spectrum is evaluated - type array-like, broadcast to (H,)
    lam: ArrayLike,  # lam = lambda_j (1/s) - flicker pole decay rates - type array-like, broadcast to (F,)
    var: ArrayLike,  # var = sigma_j^2 (channel units^2) - stationary variance of each flicker pole - type array-like, broadcast to (F,)
) -> (
    NDArray[np.float64]  # return = S_f (channel units^2/Hz) - one-sided flicker spectrum at the requested frequencies - type float64 ndarray, shape (H,)
):
    # convert observation frequencies to angular rates before summing the Lorentzian pole spectra.
    # w is omega, the angular frequency in radians per second.
    w = 2.0 * math.pi * np.atleast_1d(np.asarray(f_hz, dtype=float))[:, None]
    lam = np.asarray(lam, dtype=float)[None, :]
    var = np.asarray(var, dtype=float)[None, :]
    # sum each pole's one-sided spectrum using its variance, decay rate lambda and angular frequency omega.
    return np.sum(4.0 * var * lam / (lam * lam + w * w), axis=1)


# g(u) = u - 2(1 - e^-u) + (1 - e^-2u)/2 (variance kernel of the integral of an OU process) - series below 1e-2.
def helper_integrated_ou_variance_factor(
    u: float,  # u = lambda_W (1) - pole decay rate times window duration - type float scalar
) -> (
    float  # return = g (1) - integrated OU noise variance factor for a rectangular window - type float scalar
):
    # for short windows the leading terms cancel in the exponential form.
    if u < 1e-2:
        # the series retains the cubic leading term when subtracting exponentials would lose precision.
        return u ** 3 / 3.0 - u ** 4 / 4.0 + 7.0 * u ** 5 / 60.0 - u ** 6 / 24.0
    # use expm1 to evaluate the integrated covariance for longer windows.
    return u + 2.0 * math.expm1(-u) - 0.5 * math.expm1(-2.0 * u)


# Cholesky factor (l00, l10, l11) of the 2 x 2 covariance [[vx, cxc], [cxc, vc]] (negative pivots -> 0).
def helper_two_state_noise_factor(
    vx: float,  # vx = var_x (channel units^2) - variance of the unfiltered noise increment - type float scalar
    cxc: float,  # cxc = cov_xy (channel units^2) - covariance of the unfiltered and filtered increments - type float scalar
    vc: float,  # vc = var_y (channel units^2) - variance of the filtered noise increment - type float scalar
) -> tuple[
    float,  # return[0] = L00 (channel units) - standard deviation of the first component - type float scalar
    float,  # return[1] = L10 (channel units) - second component coupled to the first draw - type float scalar
    float,  # return[2] = L11 (channel units) - independent part of the second component - type float scalar
]:
    # the first Cholesky pivot gives the RMS amplitude of the first random increment.
    l00 = math.sqrt(max(vx, 0.0))
    # scale the shared increment by covariance, with zero contribution for a zero pivot.
    l10 = cxc / l00 if l00 > 0.0 else 0.0
    l11 = math.sqrt(max(vc - l10 * l10, 0.0))
    return (
        l00,
        l10,
        l11,
    )


# exact sample-to-sample coefficients (J, N_FLICKER_COEF) of OU processes seen through an integrate-and-dump window.
# Between samples (period P) the process runs freely for D = P - W, then the window (W) averages it.
# Given x at the previous sample instant x0 (dx = -lam x dt + sqrt(2 lam) sigma dW) -
# x(s - W) = a_D x0 + eta,  Var eta = sigma^2 (1 - a_D^2),  a_D = e^{-lam D}
# x(s)     = a_W x(s-W) + e1,  Var e1 = sigma^2 (1 - a_W^2)
# Y        = integral over W = x(s-W)(1 - a_W)/lam + e2,  Var e2 = 2 sigma^2 g(lam W)/lam^2, Cov(e1, e2) = sigma^2 (1 - a_W)^2 / lam, and the contribution to the sample is the window mean Y/W.
# Rows - [P00, P01, P10, P11, L00, L10, L11, S00, S10, S11] (see `physics_update_flicker_poles`) - the window mean is not carried (P01 = P11 = 0) - S = stationary start (x only).
# axes - C = ten transition and noise coefficients, F = flicker poles.
def physics_integrating_flicker_coefficients(
    lam: ArrayLike,  # lam = lambda_j (1/s) - flicker pole decay rates - type array-like, broadcast to (F,)
    var: ArrayLike,  # var = sigma_j^2 (channel units^2) - stationary variance of each flicker pole - type array-like, broadcast to (F,)
    period_s: float,  # period_s = T (s) - time between consecutive samples - type float scalar
    window_s: float,  # window_s = T_int (s) - integration window duration - type float scalar
) -> (
    NDArray[np.float64]  # return = F_j (mixed units) - transition, increment and stationary-start coefficients for each noise pole - type float64 ndarray, shape (F,C)
):
    lam = np.atleast_1d(np.asarray(lam, dtype=float))
    var = np.atleast_1d(np.asarray(var, dtype=float))
    # a boxcar window needs positive duration and must fit within one sample period.
    if window_s <= 0.0 or period_s < window_s:
        raise ValueError(f"need 0 < window ({window_s}) <= period ({period_s})")
    out = np.zeros((lam.size, N_FLICKER_COEF))
    # outside the window the noise evolves freely without contributing to the measured mean.
    # d is the duration in seconds between the end of one acquisition window and the next window's start.
    d = period_s - window_s
    # build the joint update of instantaneous pole state and window-averaged noise for each pole.
    for j, (lj, vj) in enumerate(zip(lam, var)):
        # propagate the old pole through the gap, then accumulate noise over the acquisition window.
        a_d = math.exp(-lj * d)
        # the gap injects stationary variance times one minus the squared amplitude retention.
        v_eta = vj * (-math.expm1(-2.0 * lj * d))
        # u is the dimensionless window length in units of this pole's decay time.
        u = lj * window_s
        # the pole retains exp(-u) of its initial amplitude across the window.
        a_w = math.exp(-u)
        # oma is one minus the retained fraction, evaluated accurately for short windows.
        oma = -math.expm1(-u)
        # v1 is the end-state noise variance generated within the acquisition window.
        v1 = vj * (-math.expm1(-2.0 * u))
        # the end state and measured mean share noise because they integrate the same random drive.
        c12a = vj * oma * oma / lj / window_s
        # v2a is the variance of the window mean from noise generated inside the window.
        v2a = 2.0 * vj * helper_integrated_ou_variance_factor(u) / (u * u)
        # integrating the decaying starting state gives mean retention (1 - exp(-u))/u.
        m_a = oma / u
        # endpoint variance adds squared retention times the incoming gap variance to new window variance.
        vx = a_w * a_w * v_eta + v1
        # mean variance adds squared mean retention times the incoming gap variance to new mean noise variance.
        va = m_a * m_a * v_eta + v2a
        # the shared gap variance contributes the product of the two retentions to endpoint-mean covariance.
        cxa = a_w * m_a * v_eta + c12a
        # factor their covariance to turn independent normal draws into those correlated increments.
        l00, l10, l11 = helper_two_state_noise_factor(vx, cxa, va)
        # store both retentions, the correlated noise weights and the pole's stationary RMS for initialization.
        out[j] = [a_w * a_d, 0.0, m_a * a_d, 0.0, l00, l10, l11, math.sqrt(vj), 0.0, 0.0]
    # the rows contain deterministic propagation, correlated increments and stationary startup weights.
    return out


# exact sample-to-sample coefficients (J, N_FLICKER_COEF) of OU processes seen through a first-order RC front end.
# State (x, y) - dx = -lam x dt + sqrt(2 lam) sigma dW, dy = mu (x - y) dt, mu = 1/tau.
# Over the sample period P -
# Phi = [[a, 0], [kappa (a - b), b]],  a = e^{-lam P}, b = e^{-mu P}, kappa = mu/(mu - lam) -
# Q_xx = sigma^2 (1 - a^2),  Q_xy = 2 lam sigma^2 kappa [E(2 lam) - E(lam + mu)], Q_yy = 2 lam sigma^2 kappa^2 [E(2 lam) - 2 E(lam + mu) + E(2 mu)],  E(alpha) = (1 - e^{-alpha P})/alpha.
# Stationary covariance - Var x = sigma^2, Cov = Var y = sigma^2 mu/(lam + mu).
# a pole within _RC_NUDGE of mu is moved by that fraction (the closed form is singular there).
# Rows as in `physics_integrating_flicker_coefficients`.
# axes - C = ten transition and noise coefficients, F = flicker poles.
def physics_rc_flicker_coefficients(
    lam: ArrayLike,  # lam = lambda_j (1/s) - flicker pole decay rates - type array-like, broadcast to (F,)
    var: ArrayLike,  # var = sigma_j^2 (channel units^2) - stationary variance of each flicker pole - type array-like, broadcast to (F,)
    period_s: float,  # period_s = T (s) - time between consecutive samples - type float scalar
    tau_s: float,  # tau_s = tau (s) - first-order analog front-end time constant - type float scalar
) -> (
    NDArray[np.float64]  # return = F_j (mixed units) - transition, increment and stationary-start coefficients for each noise pole - type float64 ndarray, shape (F,C)
):
    lam = np.atleast_1d(np.asarray(lam, dtype=float))
    var = np.atleast_1d(np.asarray(var, dtype=float))
    # positive time constants and periods are required for the decaying RC response.
    if not (tau_s > 0.0 and period_s > 0.0):
        raise ValueError("need tau_s > 0 and period_s > 0")
    # the inverse RC time constant gives the analog filter's decay rate.
    mu = 1.0 / tau_s
    out = np.zeros((lam.size, N_FLICKER_COEF))


    # each noise pole drives a separate copy of the RC filter.
    for j, (lj, vj) in enumerate(zip(lam, var)):
        # the closed form divides by the difference between filter and pole rates.
        if abs(mu - lj) < _RC_NUDGE * mu:
            # separate nearly equal rates by the configured small fraction to avoid a singular quotient.
            lj = mu * (1.0 - _RC_NUDGE)
        # compute both decays over the same sample interval before combining their responses.
        a = math.exp(-lj * period_s)
        # b is the RC state retention over one sample period at decay rate mu.
        b = math.exp(-mu * period_s)
        # kappa weights the difference of pole and filter exponentials in the driven RC response.
        kap = mu / (mu - lj)
        # twice the pole decay rate times stationary variance gives its white driving intensity.
        b2 = 2.0 * lj * vj
        # endpoint innovation variance equals stationary variance times one minus squared pole retention.
        qxx = vj * (-math.expm1(-2.0 * lj * period_s))
        # the same stochastic drive enters both states, giving their nonzero cross covariance.
        qxy = b2 * kap * (physics_integrated_noise_decay(period_s, 2.0 * lj) - physics_integrated_noise_decay(period_s, lj + mu))
        # integrate the squared difference of the two exponentials to obtain the filter's innovation variance.
        qyy = b2 * kap * kap * (physics_integrated_noise_decay(period_s, 2.0 * lj) - 2.0 * physics_integrated_noise_decay(period_s, lj + mu) + physics_integrated_noise_decay(period_s, 2.0 * mu))
        l00, l10, l11 = helper_two_state_noise_factor(qxx, qxy, qyy)
        # stationary pole-filter covariance equals pole variance times the filter rate divided by the sum of rates.
        sxy = vj * mu / (lj + mu)
        s00, s10, s11 = helper_two_state_noise_factor(vj, sxy, sxy)
        # store the pole-filter transition matrix and noise factors for updates and stationary initialization.
        out[j] = [a, 0.0, kap * (a - b), b, l00, l10, l11, s00, s10, s11]
    return out


# (J, N_FLICKER_COEF) flicker coefficients of one channel (zero rows when flicker is off).
# default f_max = 10 min(f_corner, f_afe), f_afe = 1/(2 W) (integrate_dump) or 1/(2 pi tau) (rc) - above f_corner
# the white floor dominates, and above f_afe the front end removes the flicker anyway.
# axes - C = ten transition and noise coefficients, F = flicker poles.
def physics_front_end_flicker_coefficients(
    s_white: float,  # s_white = S_white (channel units^2/Hz) - one-sided white noise density at the flicker corner - type float scalar
    f_corner_hz: float,  # f_corner_hz = f_c (Hz) - frequency at which flicker and white noise densities agree - type float scalar
    *,
    afe_type: int,  # afe_type = front_end (1) - analog converter front-end mode - type int scalar
    period_s: float,  # period_s = T (s) - time between consecutive samples - type float scalar
    window_s: float = 0.0,  # window_s = T_int (s) - integration window duration - type float scalar
    tau_s: float = 0.0,  # tau_s = tau (s) - first-order analog front-end time constant - type float scalar
    f_min_hz: float = _FLICKER_F_MIN_HZ,  # f_min_hz = f_min (Hz) - lower flicker band limit - type float scalar
    f_max_hz: float | None = None,  # f_max_hz = f_max (Hz) - upper flicker band limit - type float scalar or None
    per_decade: int = _FLICKER_PER_DECADE,  # per_decade = n_dec (1) - number of flicker poles per decade - type int scalar
) -> (
    NDArray[np.float64]  # return = F_j (mixed units) - transition, increment and stationary-start coefficients for each noise pole - type float64 ndarray, shape (F,C)
):
    # disable the flicker bank when its spectrum has zero level or corner.
    if not (s_white > 0.0 and f_corner_hz > 0.0):
        return np.zeros((0, N_FLICKER_COEF))
    # the window or RC time constant sets the front-end bandwidth.
    f_afe = 1.0 / (2.0 * window_s) if afe_type == AFE_INTEGRATE_DUMP else 1.0 / (2.0 * math.pi * tau_s)
    # choose the high-frequency cutoff from the circuit bandwidth if none is specified.
    if f_max_hz is None:
        # the lower of the noise corner and front-end bandwidth sets the default range of modeled flicker.
        f_max_hz = 10.0 * min(f_corner_hz, f_afe)
        if f_max_hz <= f_min_hz:
            # a corner this low puts the whole 1/f band below the lowest pole, where it acts as a static offset
            return np.zeros((0, N_FLICKER_COEF))
    lam, var = physics_flicker_pole_spectrum(s_white, f_corner_hz, f_min_hz, f_max_hz, per_decade)
    # pole draws must stay inside their allocated random-counter slots.
    if lam.size >= _SLOT_FL_INIT - _SLOT_FLICKER:
        raise ValueError(f"{lam.size} flicker poles exceed the counter-RNG slot range "
                         f"({_SLOT_FL_INIT - _SLOT_FLICKER})")
    # an integrating converter observes the average over its acquisition window.
    if afe_type == AFE_INTEGRATE_DUMP:
        return physics_integrating_flicker_coefficients(lam, var, period_s, window_s)
    # an RC front end retains filtered noise state between conversions.
    return physics_rc_flicker_coefficients(lam, var, period_s, tau_s)


# pad and stack per-world flicker coefficients into (B, J_max, N_FLICKER_COEF).
# zero rows represent unused poles and contribute no noise.
# axes - B = simulated worlds, C = ten transition and noise coefficients, F = flicker poles.
def packing_flicker_coefficient_tables(
    coefs: list[NDArray[np.float64]],  # coefs = tables (mixed units) - coefficient arrays for the flicker poles of each device - type list of float64 ndarray, each with shape (F,C)
) -> (
    NDArray[np.float64]  # return = F (mixed units) - per-world coefficient banks with unused pole rows zero-filled - type float64 ndarray, shape (B,F,C)
):
    jmax = max((c.shape[0] for c in coefs), default=0)
    out = np.zeros((len(coefs), jmax, N_FLICKER_COEF))
    # place each world's active poles in a common array and leave unused rows at zero.
    for b, c in enumerate(coefs):
        out[b, :c.shape[0]] = c
    return out
