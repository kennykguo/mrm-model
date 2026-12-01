# Translate phase coordinates and cache the laser wavelengths used by ring calculations.
from __future__ import annotations

import numpy as np
from numba import njit

from mrm.plant import optics, phase
from mrm.sim.tick.layout import (
    _TWO_PI,
)
from mrm.units import C0


# return the round-trip phase slope d phi / d lambda_res (rad/m) at lam_l (m).
# shift (m) moves the cold phase curve rigidly.
# t_rt (s) is the group delay n_g(x) L / c from mrm.plant.phase.physics_evaluate_ring_optical_inputs.
# at the shifted coordinate x = lam_l - shift, d phi / d lambda_res = 2 pi n_g(x) L / x^2 = 2 pi c t_rt / x^2
# see mrm.plant.phase equation 2.
# evaluating at lam_l instead of x would add about 1.2 % error for the 7.6 nm shift of the heated g26 rings.
@njit(cache=True, _nrt=False)
def dphi_dlamres(lam_l, shift, t_rt):
    x = lam_l - shift
    return _TWO_PI * C0 * t_rt / (x * x)


# return the cold wavelength x (m) whose round-trip phase is 2 pi target.
# rp_row holds one ring's phase constants (RP_* columns of mrm.plant.phase).
# x0 (m) starts the Newton search for n(x) L / x = target.
# the cold curve is mrm.plant.phase equation 2 -
# n(x) = n_eff + (n_eff - n_g) D / lam_res - (dn_g/dlambda) D^2 / (2 lam_res),   D = x - lam_res
# the exact derivative is -n_g(x) L / x^2, where n_g(x) = n - x n'(x) = n_g + dn_g D +
# dn_g D^2 / (2 lam_res).
# five iterations give an error below 1e-21 m from half an FSR (5 nm) away.
# an exact floating-point fixed point ends the search early.
# an integer target m selects that order's cold resonance.
# a state with phase phi at the line
# sits at x(phi / 2 pi).
# its order-m resonance is lambda_res = lam_l + x(m) - x(phi / 2 pi).
@njit(cache=True, _nrt=False)
def cold_coordinate(rp_row, x0, target):
    lam_r = rp_row[phase.RING_PARAMETER_COLUMN_COLD_RESONANCE_WAVELENGTH]
    ne = rp_row[phase.RING_PARAMETER_COLUMN_EFFECTIVE_INDEX]
    ng = rp_row[phase.RING_PARAMETER_COLUMN_GROUP_INDEX]
    dng = rp_row[phase.RING_PARAMETER_COLUMN_GROUP_INDEX_WAVELENGTH_DERIVATIVE]
    ln = rp_row[phase.RING_PARAMETER_COLUMN_ROUND_TRIP_LENGTH]
    x = x0
    for _ in range(5):
        dd = x - lam_r
        n_x = ne + (ne - ng) * dd / lam_r - 0.5 * dng * dd * dd / lam_r
        ng_x = ng + dng * dd + 0.5 * dng * dd * dd / lam_r
        g = n_x * ln / x - target
        x_new = x + g * x * x / (ng_x * ln)
        if x_new == x:
            # an exact floating-point fixed point - every remaining iteration would return x again (the update is a function of x alone), so stopping here is bit-identical to the five iterations
            break
        x = x_new
    return x


# return lambda_res - lam_l (m) for longitudinal order m and rigid shift (m).
# the detuning is x_m - (lam_l - shift).
# `cold_coordinate` gives the order-m cold resonance x_m.
@njit(cache=True, _nrt=False)
def resonance_detuning(rp_row, lam_l, shift, m):
    x_end = lam_l - shift
    return cold_coordinate(rp_row, x_end, float(m)) - x_end


# self-heating optics adapter
# the self-heating solver asks pabs_fn for one ring's absorbed power at a trial temperature, then calls commit_fn at the chosen temperature.
# this adapter uses optics.packing_build_self_heating_optical_state rows (S.selfheat_float, P.selfheat_int).
# extend_selfheat_rows appends N_EXT int64 offsets and the corresponding float blocks -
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
def extend_selfheat_rows(packed_f, packed_i):
    B = packed_f.shape[0]
    N = int(packed_i[0, optics.SELF_HEATING_HEADER_INDEX_RING_COUNT])
    L = int(packed_i[0, optics.SELF_HEATING_HEADER_INDEX_LASER_LINE_COUNT])
    nf = packed_f.shape[1]
    sizes = (L, L, N * L)
    offs = []
    o = nf
    for sz in sizes:
        offs.append(o)
        o += sz
    extra = o - nf
    extra += (nf + extra) % 2
    af = np.zeros((B, nf + extra))
    af[:, :nf] = packed_f
    ai = np.zeros((B, packed_i.shape[1] + N_EXT), np.int64)
    ai[:, :packed_i.shape[1]] = packed_i
    for j, oo in enumerate(offs):
        ai[:, packed_i.shape[1] + j] = oo
    af[:, offs[E_LAM]:offs[E_LAM] + L] = np.nan
    return np.ascontiguousarray(af), np.ascontiguousarray(ai)


# return extension block j's offset in packed_f, where j is an E_* index.
@njit(cache=True, inline="always")
def _ext_offset(packed_i, j):
    return packed_i[packed_i.shape[0] - N_EXT + j]


# record line wavelengths lam_l (L,) (m) and return whether the cached wavelengths changed.
# an uninitialized NaN also counts as a change.
# K^2 depends only on wavelength and the world's fixed ring constants, so unchanged wavelengths need no update to mrm.plant.phase.physics_evaluate_coupler_power_fractions.
@njit(cache=True, _nrt=False)
def cache_update_laser_wavelengths(packed_f, packed_i, lam_l):
    o = _ext_offset(packed_i, E_LAM)
    changed = False
    for l in range(lam_l.shape[0]):
        if not (packed_f[o + l] == lam_l[l]):
            changed = True
            packed_f[o + l] = lam_l[l]
    return changed
