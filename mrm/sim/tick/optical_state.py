# Translate phase coordinates and cache the laser wavelengths used by ring calculations.
from __future__ import annotations

import numpy as np
from numba import njit
from numpy.typing import NDArray

from mrm.plant import optics, phase
from mrm.sim.tick.layout import (
    _TWO_PI,
)
from mrm.units import C0


# find the phase sensitivity to a rigid shift of the resonance at fixed laser wavelength.
@njit(cache=True, _nrt=False)
def physics_shifted_phase_sensitivity(
    lam_l: float,  # lam_l = lambda_L (m) - fixed laser wavelength - type float
    shift: float,  # shift = delta_lambda (m) - translation of the cold phase curve - type float
    t_rt: float,  # t_rt = T_rt (s) - group delay at the translated coordinate - type float
) -> float:  # return = dphi/dlambda_r (rad/m) - phase slope for a resonance shift - type float
    # x is the cold-curve wavelength (m) sampled by the fixed laser after the translation.
    x = lam_l - shift
    # dx/dshift = -1 reverses the cold phase slope, giving +2*pi*c*T_rt/x^2.
    return _TWO_PI * C0 * t_rt / (x * x)


# invert the cold round-trip phase to find the wavelength for a specified phase in cycles.
# axes - F = phase parameters of one ring.
@njit(cache=True, _nrt=False)
def solver_cold_phase_coordinate(
    rp_row: phase.Float64Vector,  # rp_row = p (mixed units) - cold ring phase parameters - type float64 ndarray, shape (F,)
    x0: float,  # x0 = x_0 (m) - initial wavelength near the desired phase - type float
    target: float,  # target = phi/(2*pi) (1) - desired round-trip phase in cycles - type float
) -> float:  # return = x (m) - cold wavelength at the target phase - type float
    lam_r = rp_row[phase.RING_PARAMETER_COLUMN_COLD_RESONANCE_WAVELENGTH]
    ne = rp_row[phase.RING_PARAMETER_COLUMN_EFFECTIVE_INDEX]
    ng = rp_row[phase.RING_PARAMETER_COLUMN_GROUP_INDEX]
    dng = rp_row[phase.RING_PARAMETER_COLUMN_GROUP_INDEX_WAVELENGTH_DERIVATIVE]
    ln = rp_row[phase.RING_PARAMETER_COLUMN_ROUND_TRIP_LENGTH]
    x = x0
    # refine the nearby wavelength estimate with up to five Newton steps.
    for _ in range(5):
        # the quadratic effective index around lam_r gives the group index n_g(x) = n(x) - x*n'(x).
        dd = x - lam_r
        n_x = ne + (ne - ng) * dd / lam_r - 0.5 * dng * dd * dd / lam_r
        ng_x = ng + dng * dd + 0.5 * dng * dd * dd / lam_r
        # g is the phase residual in cycles, with wavelength derivative -n_g(x)*L/x^2.
        g = n_x * ln / x - target
        x_new = x + g * x * x / (ng_x * ln)
        # an identical floating-point wavelength would give the same next iterate.
        if x_new == x:
            break
        x = x_new
    return x


# measure the signed distance from the laser to the shifted resonance of order m.
# axes - F = phase parameters of one ring.
@njit(cache=True, _nrt=False)
def physics_resonance_detuning(
    rp_row: phase.Float64Vector,  # rp_row = p (mixed units) - cold ring phase parameters - type float64 ndarray, shape (F,)
    lam_l: float,  # lam_l = lambda_L (m) - laser wavelength - type float
    shift: float,  # shift = delta_lambda (m) - translation of the cold resonance - type float
    m: float,  # m = m (1) - longitudinal resonance order - type float
) -> float:  # return = lambda_res - lambda_L (m) - positive when the resonance is red of the laser - type float
    # remove the shift to express the laser wavelength on the cold curve.
    x_end = lam_l - shift
    # subtracting the cold laser coordinate from the cold order-m resonance preserves their shifted separation.
    return solver_cold_phase_coordinate(rp_row, x_end, float(m)) - x_end


# self-heating optics adapter
# the self-heating solver asks pabs_fn for one ring's absorbed power at a trial temperature, then calls commit_fn at the chosen temperature.
# this adapter uses optics.packing_build_self_heating_optical_state rows (S.selfheat_float, P.selfheat_int).
# packing_extend_self_heating_rows appends N_EXT int64 offsets and the corresponding float blocks -
# E_THRU  (L,)     through power of the last evaluation of a backscatter ring (general path) (W)
# E_LAM   (L,)     line wavelengths that the K^2 rows were computed for (NaN - none yet) (m)
# E_FWHM  (N, L)   linewidth lam_l^2 fwhm_hz / c of every ring at every line, for the wrong-line window of truth (m)
#
# every ring uses the same two-direction field calculation.
# an identical final trial may be reused at commit without changing its result.
#
# sum P_abs and dP_abs/dT in the order of optics.physics_evaluate_ring_absorbed_power_and_resonance_wavelength_derivative.
# reuse the last evaluation when the solver commits at the same temperature.
# this adapter also fills RING_LINE_OUTPUT_ROW_ABSORBED_POWER_ROUND_TRIP_PHASE_DERIVATIVE and RING_OUTPUT_ROW_ABSORBED_POWER_RESONANCE_WAVELENGTH_DERIVATIVE on the general path.
# the optics adapter fills those slopes only when commit_slope is enabled.
N_EXT = 3                                # number of extension blocks
E_THRU, E_LAM, E_FWHM = range(N_EXT)    # extension block ids


# return packed rows with space for the engine optics adapter.
# append N_EXT int64 offsets to packed_i and the corresponding E_* blocks to packed_f.
# keep the float row length even.
# E_LAM starts as NaN so the first wavelength check refreshes K^2.
# axes - B = worlds, F = original float slots, I = original integer slots, G = extended float slots, J = extended integer slots.
def packing_extend_self_heating_rows(
    packed_f: NDArray[np.float64],  # packed_f = f (mixed units) - packed optical state - type float64 ndarray, shape (B, F)
    packed_i: NDArray[np.int64],  # packed_i = i (1) - dimensions and offsets of the optical state - type int64 ndarray, shape (B, I)
) -> tuple[
    NDArray[np.float64],  # return[0] = f_ext (mixed units) - state with through power, wavelength and linewidth blocks - type float64 ndarray, shape (B, G)
    NDArray[np.int64],  # return[1] = i_ext (1) - original header followed by block offsets - type int64 ndarray, shape (B, J)
]:
    B = packed_f.shape[0]
    N = int(packed_i[0, optics.SELF_HEATING_HEADER_INDEX_RING_COUNT])
    L = int(packed_i[0, optics.SELF_HEATING_HEADER_INDEX_LASER_LINE_COUNT])
    nf = packed_f.shape[1]
    # through power and wavelength need one slot per line, while linewidth also varies by ring.
    sizes = (L, L, N * L)
    offs = []
    o = nf
    # each offset addresses the first slot after the preceding block.
    for sz in sizes:
        offs.append(o)
        o += sz
    # pad odd row lengths so the next world starts on an even float index.
    extra = o - nf
    extra += (nf + extra) % 2
    af = np.zeros((B, nf + extra))
    af[:, :nf] = packed_f
    # retain the original header and append an address for each extension block.
    ai = np.zeros((B, packed_i.shape[1] + N_EXT), np.int64)
    ai[:, :packed_i.shape[1]] = packed_i
    # every world shares this layout, so each new offset fills an entire header column.
    for j, oo in enumerate(offs):
        # block j begins at offset oo, saved immediately after the original header.
        ai[:, packed_i.shape[1] + j] = oo
    # a NaN cache entry forces the first real laser wavelength to trigger a refresh.
    af[:, offs[E_LAM]:offs[E_LAM] + L] = np.nan
    return (
        np.ascontiguousarray(af),
        np.ascontiguousarray(ai),
    )


# return extension block j's offset in packed_f, where j is an E_* index.
@njit(cache=True, inline="always")
def _packing_extension_offset(
    packed_i: NDArray[np.int64],  # packed_i = i (1) - extended header for one world - type int64 ndarray, variable length
    j: int,  # j = j (1) - extension block index - type int
) -> int:  # return = offset (1) - start of the selected block in the packed float row - type int
    # the last three header entries address the three float blocks in extension order.
    return packed_i[packed_i.shape[0] - N_EXT + j]


# record line wavelengths lam_l (L,) (m) and return whether the cached wavelengths changed.
# an uninitialized NaN also counts as a change.
# K^2 depends only on wavelength and the world's fixed ring constants, so unchanged wavelengths need no update to mrm.plant.phase.physics_evaluate_coupler_power_fractions.
@njit(cache=True, _nrt=False)
def cache_update_laser_wavelengths(
    packed_f: NDArray[np.float64],  # packed_f = f (mixed units) - mutable optical state for one world - type float64 ndarray, variable length
    packed_i: NDArray[np.int64],  # packed_i = i (1) - optical offsets for one world - type int64 ndarray, variable length
    lam_l: NDArray[np.float64],  # lam_l = lambda_L (m) - current wavelength of each laser line - type float64 ndarray, variable length
) -> bool:  # return = changed (1) - whether any line requires wavelength-dependent optics to be refreshed - type bool
    o = _packing_extension_offset(packed_i, E_LAM)
    changed = False
    # compare each laser with its own previous wavelength in the cache.
    for l in range(lam_l.shape[0]):
        # equality fails for the initial NaN, triggering the first optical calculation.
        if not (packed_f[o + l] == lam_l[l]):
            changed = True
            # slot o + l holds the wavelength used for this laser line.
            packed_f[o + l] = lam_l[l]
    return changed
