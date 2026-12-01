# Independent Lorentzian study of thermal bistability. The running plant supplies its full optical absorption to the temperature solver.
from __future__ import annotations

import math

import numpy as np
from numba import njit
from numpy.typing import ArrayLike, NDArray

# max over u of 2|u|/(1 + u^2)^2 = 3 sqrt(3)/8 at |u| = 1/sqrt(3) - the steepest Lorentzian slope per HWHM (exact).
LORENTZ_MAX_SLOPE = 3.0 * math.sqrt(3.0) / 8.0
# Bistability threshold G_sh P_abs,peak >= (8/(3 sqrt 3)) HWHM = (4 sqrt(3)/9) FWHM ~ 0.770 FWHM (exact - compact-model notes, section 6.4).
# G_sh [m/W] is the self-heating resonance shift per absorbed watt.
BISTABILITY_FACTOR = 8.0 / (3.0 * math.sqrt(3.0))

# layout of the packed arrays of physics_lorentzian_absorption_and_temperature_slope (packing_lorentzian_absorption_parameters) - packed_i = [N, off_0, ..., off_{N-1}] - ring k's block starts at packed_f[off_k] with the LZ_* header, then LZ_PER_LINE values per line
LZ_LAM_REF = 0           # lambda_ref - resonance at T_ref [m]
LZ_T_REF = 1             # T_ref [K]
LZ_S0 = 2                # s0 = dlambda_r/dT at T_ref [m/K]
LZ_BETA = 3              # beta - relative curvature of the thermo-optic law [1/K]
LZ_N_LINES = 4           # L, the number of lines (stored as a float)
LZ_HEADER = 5            # header length - line l starts at off_k + LZ_HEADER + LZ_PER_LINE * l
LZ_LINE_LAM = 0          # line wavelength lambda_line [m]
LZ_LINE_HWHM = 1         # half width at half maximum of the line's Lorentzian [m]
LZ_LINE_PEAK = 2         # absorbed power at the peak p_peak [W]
LZ_PER_LINE = 3


# built-in Lorentzian absorption (packed arguments)
# sum Lorentzian absorption and its temperature derivative for one ring.
# lambda_ref is the resonance wavelength in metres at reference temperature T_ref. delta_T = T - T_ref in kelvin.
# s0 is the reference wavelength slope in m/K. beta is its fractional change per kelvin.
# for each laser line, y = (lambda_r - lambda_line)/gamma, where gamma is its wavelength half-width.
# p_peak is one line's on-resonance absorbed power in watts. sum the line powers and their slopes at the trial temperature.
# this study model uses the TCMT Lorentzian limit.
# axes - F = packed floating fields, I = packed integer fields.
@njit
def physics_lorentzian_absorption_and_temperature_slope(
    t: float,  # t = T (K) - trial ring temperature - type float scalar
    k: int,  # k = k (1) - physical ring index - type int scalar
    packed_f: NDArray[np.float64],  # packed_f = theta_opt (mixed units) - floating optical parameters and callback workspace - type float64 ndarray, shape (F,)
    packed_i: NDArray[np.int64],  # packed_i = i_opt (1) - integer optical dimensions and offsets - type int64 ndarray, shape (I,)
) -> tuple[
    float,  # return[0] = P_abs (W) - total absorbed power - type float scalar
    float,  # return[1] = dP_abs/dT (W/K) - temperature slope of total absorption - type float scalar
]:
    # the ring index selects its parameter block through the packed offset table.
    ring_offset = packed_i[1 + k]
    reference_wavelength_m = packed_f[ring_offset + LZ_LAM_REF]
    reference_temp_k = packed_f[ring_offset + LZ_T_REF]
    reference_tuning_slope_m_per_k = packed_f[ring_offset + LZ_S0]
    relative_tuning_curvature_per_k = packed_f[ring_offset + LZ_BETA]
    n_lines = int(packed_f[ring_offset + LZ_N_LINES])
    # integrate the linear thermal tuning slope from the reference temperature to the trial temperature.
    temp_change_k = t - reference_temp_k
    # wavelength lambda_r shifts by s0*(delta_T + beta*delta_T^2/2), where beta is relative tuning curvature.
    resonance_m = reference_wavelength_m + reference_tuning_slope_m_per_k * (
        temp_change_k + 0.5 * relative_tuning_curvature_per_k * temp_change_k * temp_change_k
    )
    # differentiating the resonance wavelength above gives dlambda_r/dT = s0*(1 + beta*delta_T).
    tuning_slope_m_per_k = reference_tuning_slope_m_per_k * (
        1.0 + relative_tuning_curvature_per_k * temp_change_k
    )
    absorbed_power_w = 0.0
    d_absorbed_power_dtemp_w_per_k = 0.0
    # every laser line contributes to the total heat at this same trial temperature.
    for line_index in range(n_lines):
        # each line stores its wavelength, half-width and on-resonance absorbed power together.
        line_offset = ring_offset + LZ_HEADER + LZ_PER_LINE * line_index
        half_linewidth_m = packed_f[line_offset + LZ_LINE_HWHM]
        # detuning y counts signed half-widths gamma between the ring resonance lambda_r and this laser wavelength.
        detuning_in_half_widths = (resonance_m - packed_f[line_offset + LZ_LINE_LAM]) / half_linewidth_m
        # the Lorentzian denominator 1 + y^2 doubles one half-width from resonance.
        denominator = 1.0 + detuning_in_half_widths * detuning_in_half_widths
        peak_absorbed_w = packed_f[line_offset + LZ_LINE_PEAK]
        # add this line's peak absorbed watts divided by its Lorentzian denominator.
        absorbed_power_w += peak_absorbed_w / denominator
        # differentiate P = p_peak/(1 + y^2) to get dP/dy = -2*p_peak*y/(1 + y^2)^2.
        d_line_power_d_detuning_w = (
            -2.0 * peak_absorbed_w * detuning_in_half_widths / (denominator * denominator)
        )
        # laser wavelength and half-width stay fixed, so dy/dT = (dlambda_r/dT)/gamma.
        d_detuning_d_temp_per_k = tuning_slope_m_per_k / half_linewidth_m
        # chain rule through detuning y - add this line's dP/dT = (dP/dy)*(dy/dT) to the ring total in W/K.
        d_absorbed_power_dtemp_w_per_k += d_line_power_d_detuning_w * d_detuning_d_temp_per_k
    # the thermal solver needs both the total optical heating and its local temperature slope.
    return (
        absorbed_power_w,
        d_absorbed_power_dtemp_w_per_k,
    )


# a per-ring array broadcast to (B, N).
# axes - B = simulated worlds, N = rings.
def helper_broadcast_ring_values(
    v: np.ndarray,  # v = v (input units) - parameter values with optional leading world axis - type numeric ndarray, shape follows supplied parameter
    B: int,  # B = B (1) - number of worlds - type int scalar
    N: int,  # N = N (1) - number of rings - type int scalar
) -> (
    NDArray[np.float64]  # return = v (input units) - parameter expanded over the requested axes - type float64 ndarray, shape (B,N)
):
    # trailing ring values may be shared across any number of devices.
    return np.broadcast_to(np.atleast_2d(v) if v.ndim < 2 else v, (B, N))

# a per-(ring, line) array broadcast to (B, N, L) - a 1-D array is per ring.
# axes - B = simulated worlds, L = laser lines, N = rings.
def helper_broadcast_ring_line_values(
    v: np.ndarray,  # v = v (input units) - parameter values with optional leading world axis - type numeric ndarray, shape follows supplied parameter
    B: int,  # B = B (1) - number of worlds - type int scalar
    N: int,  # N = N (1) - number of rings - type int scalar
    L: int,  # L = L (1) - number of laser lines - type int scalar
) -> (
    NDArray[np.float64]  # return = v (input units) - parameter expanded over the requested axes - type float64 ndarray, shape (B,N,L)
):
    # a vector indexes rings and therefore needs a trailing singleton laser axis.
    v = v if v.ndim == 3 else (v[None] if v.ndim == 2 else np.reshape(v, (1, -1, 1) if v.ndim == 1 else (1, 1, 1)))
    # broadcast the normalized axes without duplicating a shared parameter.
    return np.broadcast_to(v, (B, N, L))


# pack physics_lorentzian_absorption_and_temperature_slope parameters - per ring (B|1, N) arrays and per (ring, line) (B|1, N, L) arrays.
# returns (packed_f (B, nf) float64, packed_i (B, 1+N) int64).
# every ring has the same L (use p_peak 0 to pad).
# axes - B = simulated worlds, F = packed floating fields, I = packed integer fields, L = laser lines, N = rings.
def packing_lorentzian_absorption_parameters(
    lam_ref_m: ArrayLike,  # lam_ref_m = lambda_ref (m) - cold resonance at the reference temperature - type array-like, broadcast to (B,N)
    t_ref_k: ArrayLike,  # t_ref_k = T_ref (K) - reference temperature of the cold resonance - type array-like, broadcast to (B,N)
    s0_m_per_k: ArrayLike,  # s0_m_per_k = s_0 (m/K) - first-order tuning slope at the reference temperature - type array-like, broadcast to (B,N)
    beta_per_k: ArrayLike,  # beta_per_k = beta (1/K) - relative change of tuning slope per kelvin - type array-like, broadcast to (B,N)
    lam_line_m: ArrayLike,  # lam_line_m = lambda_L (m) - laser vacuum wavelength - type array-like, broadcast to (B,N,L)
    hwhm_m: ArrayLike,  # hwhm_m = gamma_lambda (m) - half-width at half maximum of the absorption peak - type array-like, broadcast to (B,N,L)
    p_peak_w: ArrayLike,  # p_peak_w = P_peak (W) - on-resonance absorption for each ring and laser line - type array-like, broadcast to (B,N,L)
) -> tuple[
    NDArray[np.float64],  # return[0] = theta_opt (mixed units) - floating optical parameters and callback workspace - type float64 ndarray, shape (B,F)
    NDArray[np.int64],  # return[1] = i_opt (1) - integer optical dimensions and offsets - type int64 ndarray, shape (B,I)
]:
    lp = np.asarray(p_peak_w, np.float64)
    # a vector of peak powers represents one line per ring in a single world.
    if lp.ndim == 1:
        lp = lp[None, :, None]
    elif lp.ndim == 2:
        # a ring-by-line matrix represents one device with multiple laser lines.
        lp = lp[None]
    B0, N, L = lp.shape
    per_ring = [np.asarray(v, np.float64) for v in (lam_ref_m, t_ref_k, s0_m_per_k, beta_per_k)]
    per_line = [np.asarray(v, np.float64) for v in (lam_line_m, hwhm_m)]
    # batch rows - only the leading axis of a (B, N) per-ring or (B, N, L) per-line array counts (np.atleast_3d would turn an (N, L) array into (N, L, 1) and take N for B)
    B = max([B0] + [v.shape[0] for v in per_ring if v.ndim == 2] + [v.shape[0] for v in per_line if v.ndim == 3])

    lam_ref, t_ref, s0, beta = (helper_broadcast_ring_values(v, B, N) for v in per_ring)
    lam_l, hw = (helper_broadcast_ring_line_values(v, B, N, L) for v in per_line)
    pk = np.broadcast_to(lp, (B, N, L))
    # a positive half-width is required to normalize wavelength detuning.
    if np.any(hw <= 0):
        raise ValueError("HWHM must be > 0")
    # every ring block holds a fixed header followed by three quantities per line.
    block = LZ_HEADER + LZ_PER_LINE * L
    packed_f = np.zeros((B, N * block))
    packed_i = np.zeros((B, 1 + N), np.int64)
    packed_i[:, 0] = N
    # the offset table lets the compiled callback jump directly to one ring.
    for k in range(N):
        # fixed-size ring records start one full block apart.
        off = k * block
        packed_i[:, 1 + k] = off
        packed_f[:, off + LZ_LAM_REF] = lam_ref[:, k]
        packed_f[:, off + LZ_T_REF] = t_ref[:, k]
        packed_f[:, off + LZ_S0] = s0[:, k]
        packed_f[:, off + LZ_BETA] = beta[:, k]
        # the header records how many line contributions to sum.
        packed_f[:, off + LZ_N_LINES] = L
        # pack each laser’s wavelength and Lorentzian scale beside its peak power.
        for l in range(L):
            # skip the fixed ring header before advancing by one line record.
            j = off + LZ_HEADER + LZ_PER_LINE * l
            packed_f[:, j + LZ_LINE_LAM] = lam_l[:, k, l]
            packed_f[:, j + LZ_LINE_HWHM] = hw[:, k, l]
            packed_f[:, j + LZ_LINE_PEAK] = pk[:, k, l]
    return (
        packed_f,
        packed_i,
    )


# bound absorption and its first two temperature derivatives over all laser lines.
# line arrays have shape (..., N, L), and tuning arrays broadcast to (..., N).
# with u=(lambda_r-lambda_L)/gamma_lambda, max|dP/du|=(3*sqrt(3)/8)*P_peak.
# max|d^2P/du^2|=2*P_peak, and |dlambda_r/dT| <= |s_0|*(1+|beta|*dt_max_k).
# sum line bounds to bound the full absorption curve.
# the default 200 K excursion is an assumed margin, not a solved temperature.
# dmax checks cross-ring lag gain, and d2max safeguards the temperature solve.
# axes - L = laser lines, N = rings.
def physics_lorentzian_absorption_bounds(
    p_peak_w: ArrayLike,  # p_peak_w = P_peak (W) - on-resonance absorption for each ring and laser line - type array-like, broadcast to (...,N,L)
    hwhm_m: ArrayLike,  # hwhm_m = gamma_lambda (m) - half-width at half maximum of the absorption peak - type array-like, broadcast to (...,N,L)
    s0_m_per_k: ArrayLike,  # s0_m_per_k = s_0 (m/K) - first-order tuning slope at the reference temperature - type array-like, broadcast to (...,N)
    beta_per_k: ArrayLike = 0.0,  # beta_per_k = beta (1/K) - relative change of tuning slope per kelvin - type array-like, broadcast to (...,N)
    dt_max_k: float = 200.0,  # dt_max_k = Delta_T_max (K) - assumed maximum absolute temperature excursion - type float scalar
) -> tuple[
    np.float64 | NDArray[np.float64],  # return[0] = P_max (W) - peak powers summed over the final line axis - type float64 scalar or float64 ndarray, shape equal to the leading power axes
    np.float64 | NDArray[np.float64],  # return[1] = D_T (W/K) - upper bound on the absolute temperature slope - type float64 scalar or float64 ndarray, shape broadcast from leading line-array axes and tuning parameters
    np.float64 | NDArray[np.float64],  # return[2] = D_TT (W/K^2) - upper bound on absolute temperature curvature - type float64 scalar or float64 ndarray, shape broadcast from leading line-array axes and tuning parameters
]:
    peak_absorbed_power_w = np.asarray(p_peak_w, np.float64)
    half_linewidth_m = np.asarray(hwhm_m, np.float64)
    # absolute slopes bound either sign of the thermo-optic response.
    abs_tuning_slope_m_per_k = np.abs(np.asarray(s0_m_per_k, np.float64))
    # use the magnitude of beta, the fractional change in tuning slope per kelvin.
    abs_relative_tuning_curvature_per_k = np.abs(np.asarray(beta_per_k, np.float64))
    # allow the reference slope to grow by at most its fractional curvature times the temperature excursion.
    tuning_slope_bound_m_per_k = abs_tuning_slope_m_per_k * (
        1.0 + abs_relative_tuning_curvature_per_k * float(dt_max_k)
    )
    # summing the line peaks bounds the power even when the peaks occur at different temperatures.
    absorbed_power_bound_w = peak_absorbed_power_w.sum(axis=-1)
    # the chain rule scales the worst Lorentzian slope by the largest local wavelength sensitivity.
    power_temp_derivative_bound_w_per_k = (LORENTZ_MAX_SLOPE * peak_absorbed_power_w / half_linewidth_m).sum(
        axis=-1
    ) * tuning_slope_bound_m_per_k
    # second-order chain rule - sum line-shape curvature times squared detuning slope and line-shape slope times detuning curvature.
    power_temp_curvature_bound_w_per_k2 = (2.0 * peak_absorbed_power_w / half_linewidth_m**2).sum(
        axis=-1
    ) * tuning_slope_bound_m_per_k**2 + (LORENTZ_MAX_SLOPE * peak_absorbed_power_w / half_linewidth_m).sum(
        axis=-1
    ) * abs_tuning_slope_m_per_k * abs_relative_tuning_curvature_per_k
    return (
        absorbed_power_bound_w,
        power_temp_derivative_bound_w_per_k,
        power_temp_curvature_bound_w_per_k2,
    )


# analytic results of the single-line problem (test targets)
# Compact-model notes, section 6.4.
# the self-heating tests check the solver against these closed forms.
# find folds of y = y_o + A/(1+y^2) for one laser line.
# y = (lambda_r-lambda_L)/HWHM (1), and y_o excludes optical heating.
# folds satisfy (1+y^2)^2 + 2*A*y = 0, with y_a < y_b < 0 and y_o,a > y_o,b.
# increasing heater input jumps at y_o,a, and decreasing input jumps at y_o,b.
# return None when A <= 8/(3*sqrt(3)) or no fold pair is found.
def solver_lorentzian_fold_detunings(
    A: float,  # A = A (1) - peak self-heating wavelength shift in units of the half-width - type float scalar
) -> (
    tuple[
        float,  # return[0] = y_a (1) - lower normalized fold detuning - type float scalar
        float,  # return[1] = y_b (1) - upper normalized fold detuning - type float scalar
        float,  # return[2] = y_o_a (1) - heater detuning for the upward sweep jump - type float scalar
        float,  # return[3] = y_o_b (1) - heater detuning for the downward sweep jump - type float scalar
    ]
    | None  # return = None - no fold pair exists - type None
):
    # below or at the cusp there are no two distinct switching temperatures.
    if A <= BISTABILITY_FACTOR:
        return None
    # extrema of the heater-only detuning give the quartic for the two folds.
    polynomial_roots = np.roots([1.0, 0.0, 2.0, 2.0 * A, 1.0])
    real_fold_detunings = np.sort(polynomial_roots[np.abs(polynomial_roots.imag) < 1e-9 * max(1.0, A)].real)
    if real_fold_detunings.size < 2:
        # fewer than two real roots cannot delimit a bistable interval.
        return None
    lower_fold_detuning, upper_fold_detuning = float(real_fold_detunings[0]), float(real_fold_detunings[-1])
    # subtract the Lorentzian heating shift to recover the externally controlled detuning.
    return (
        lower_fold_detuning,
        upper_fold_detuning,
        lower_fold_detuning - A / (1.0 + lower_fold_detuning * lower_fold_detuning),
        upper_fold_detuning - A / (1.0 + upper_fold_detuning * upper_fold_detuning),
    )


# find every equilibrium detuning of the single-line Lorentzian model.
# lambda_0 includes heater and external heating, but excludes optical heating.
# these roots include unstable equilibria - root finding alone does not select a branch.
# axes - R = real roots.
def solver_lorentzian_equilibrium_detunings(
    y_o: float,  # y_o = y_o (1) - detuning in half-widths before optical heating - type float scalar
    A: float,  # A = A (1) - peak self-heating wavelength shift in units of the half-width - type float scalar
) -> (
    NDArray[np.float64]  # return = y (1) - sorted real equilibrium detunings - type float64 ndarray, shape (R,)
):
    # clearing the Lorentzian denominator gives the cubic for all steady temperatures.
    equilibrium_roots = np.roots([1.0, -y_o, 1.0, -(y_o + A)])
    return np.sort(equilibrium_roots[np.abs(equilibrium_roots.imag) < 1e-7 * max(1.0, abs(A), abs(y_o))].real)


# compare optical heating strength with the Lorentzian fold threshold.
# a ratio above one permits bistability over a detuning interval.
# the ratio alone does not establish bistability at the current operating point.
def physics_lorentzian_bistability_ratio(
    g_sh_m_per_w: ArrayLike,  # g_sh_m_per_w = G_sh (m/W) - resonance wavelength shift per absorbed watt - type array-like, broadcast to (...)
    p_abs_peak_w: ArrayLike,  # p_abs_peak_w = P_peak (W) - on-resonance absorbed power - type array-like, broadcast to (...)
    fwhm_m: ArrayLike,  # fwhm_m = FWHM (m) - full width at half maximum - type array-like, broadcast to (...)
) -> (
    float | NDArray[np.float64]  # return = r (1) - strength relative to the onset of folds - type real scalar or float64 ndarray, broadcast input shape
):
    # threshold heating shifts the resonance by the cusp fraction of one linewidth.
    return np.asarray(g_sh_m_per_w) * np.asarray(p_abs_peak_w) / (0.5 * BISTABILITY_FACTOR * np.asarray(fwhm_m))
