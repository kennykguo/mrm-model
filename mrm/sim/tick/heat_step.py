# Apply the thermal impulse responses and solve optical heating for this interval.
from __future__ import annotations

import numpy as np
from numba import njit
from numpy.typing import NDArray

from mrm.plant.selfheat import validation_require_converged_temperature
from mrm.sim.tick.absorption import (
    physics_commit_optical_power_for_tick,
)
from mrm.sim.tick.layout import (
    _COEF_A,
    _COEF_C0,
    _COEF_C1,
    _COEF_STRIDE,
    _COEF_W,
    _PAIR_LAG,
    _PAIR_SRC,
    _PAIR_STRIDE,
    _TRIPLE_LAG,
    _TRIPLE_OBS,
    _TRIPLE_RING,
    _TRIPLE_STRIDE,
    _UU_END,
    _UU_STRIDE,
    _as_unsigned_array_index,
)
from mrm.sim.tick.self_heating import (
    _solver_ring_temperature_for_tick,
)


# advance thermal lags and solve the temperature-dependent optical heat of one world in bus order.
# the packed gain and source tables retain lag order within each observer to preserve the reference summation.
# axes - M = thermal lags, N = rings, O = observers, S = thermal sources, F = optical floats, I = optical integer fields.
@njit(cache=True, _nrt=False)
def _solver_coupled_temperatures_for_tick(
    x: NDArray[np.float64],  # x = x (K) - temperature rise stored in each thermal lag, updated in place - type float64 ndarray, shape (M,)
    coef: NDArray[np.float64],  # coef = coef (mixed units) - packed decay and gains for the two endpoints and constant forcing - type float64 ndarray, length four slots per lag
    uu: NDArray[np.float64],  # uu = uu (W) - source powers at interval start and end - type float64 ndarray, length two slots per source
    ms_exo: NDArray[np.int64],  # ms_exo = ms_exo (1) - pairs of active prescribed-source lag and source indices - type int64 ndarray, length two slots per pair
    ms_cross: NDArray[np.int64],  # ms_cross = ms_cross (1) - pairs of cross-ring lag and source ring indices - type int64 ndarray, length two slots per pair
    idx_ax: NDArray[np.int64],  # idx_ax = idx_ax (1) - lags initially updated by decay alone - type int64 ndarray, variable length
    opt_tab: NDArray[np.int64],  # opt_tab = opt_tab (1) - accepted-power lag, observer and source ring triples - type int64 ndarray, length three slots per triple
    lag_obs: NDArray[np.int64],  # lag_obs = o_m (1) - observer index for each lag - type int64 ndarray, shape (M,)
    obs_ptr: NDArray[np.int64],  # obs_ptr = p_o (1) - offsets delimiting each observer’s contiguous lag rows - type int64 ndarray, shape (O+1,)
    obs_end: NDArray[np.int64],  # obs_end = obs_end (1) - exclusive end of the active lag interval per observer - type int64 ndarray, shape (O,)
    ring_obs: NDArray[np.int64],  # ring_obs = o_k (1) - waveguide-temperature observer index for each ring - type int64 ndarray, shape (N,)
    bus_order: NDArray[np.int64],  # bus_order = k_bus (1) - ring indices in forward optical propagation order - type int64 ndarray, shape (N,)
    src_scale: NDArray[np.float64],  # src_scale = s_u (1) - simulation multiplier for each source's thermal gain - normally 1, varied for robustness studies - type float64 ndarray, shape (S,)
    unit: bool,  # unit = unity (1) - whether all prescribed-source scale factors equal one - type bool
    t_base: float,  # t_base = T_base (K) - base temperature at the end of the substep - type float scalar
    p_prev: NDArray[np.float64],  # p_prev = P_prev (W) - previously accepted absorbed power used for cross-ring heating - type float64 ndarray, shape (N,)
    t_prev: NDArray[np.float64],  # t_prev = T_prev (K) - previous ring temperature used to continue its branch - type float64 ndarray, shape (N,)
    packed_f: NDArray[np.float64],  # packed_f = theta_opt (mixed units) - floating optical parameters and callback workspace - type float64 ndarray, shape (F,)
    packed_i: NDArray[np.int64],  # packed_i = i_opt (1) - integer optical dimensions and offsets - type int64 ndarray, shape (I,)
    p_max: NDArray[np.float64],  # p_max = P_max (W) - upper bound on absorbed power - type float64 ndarray, shape (N,)
    d2p_max: NDArray[np.float64],  # d2p_max = K_2P (W/K^2) - upper bound on absolute absorption curvature with temperature - type float64 ndarray, shape (N,)
    max_iter: int,  # max_iter = n_max (1) - maximum iterations per ring solve - type int scalar
    tol_k: float,  # tol_k = epsilon_T (K) - residual or bracket tolerance - type float scalar
    n_outer: int,  # n_outer = n_sweep (1) - requested number of optical crosstalk sweeps within one step - type int scalar
    g_work: NDArray[np.float64],  # g_work = g_o (K/W) - scratch space for the local absorbed-power gain at each observer - type float64 ndarray, shape (O,)
    t_obs: NDArray[np.float64],  # t_obs = T_obs (K) - updated absolute temperature at each observer - type float64 ndarray, shape (O,)
    p_new: NDArray[np.float64],  # p_new = P_next (W) - absorbed power supplied to the thermal update - type float64 ndarray, shape (N,)
    t_ring: NDArray[np.float64],  # t_ring = T_next (K) - ring temperatures returned by the optical heating solve - type float64 ndarray, shape (N,)
    n_iter: NDArray[np.int64],  # n_iter = n_iter (1) - total solver iterations accumulated per ring - type int64 ndarray, shape (N,)
    gobs: NDArray[np.float64],  # gobs = gobs (K/W) - same-ring absorbed-power gain per observer - type float64 ndarray, shape (O,)
    full: bool,  # full = diagnostics (1) - whether the cached optical commit includes final reflection diagnostics - type bool
    p_cross: NDArray[np.float64],  # p_cross = p_cross (W) - absorbed powers currently used in cross-ring lag states - type float64 ndarray, shape (N,)
) -> int:  # return = failures (1) - zero on success, with unconverged ring temperatures raising an error - type int
    nr = ring_obs.shape[0]
    # forward propagation requires exactly one bus position for every ring.
    if bus_order.shape[0] != nr:
        raise ValueError("implicit_step: bus_order must list every ring once")
    # reuse the iteration counters as visit flags during the bus-order check.
    for k in range(nr):
        n_iter[k] = 0
    # check that each bus position identifies a distinct physical ring with a thermal observer.
    for q in range(nr):  # bus_order must be a permutation of 0..N-1 (n_iter as the marker)
        k = bus_order[q]
        # an out-of-range or repeated ring would propagate the wrong incident power downstream.
        if k < 0 or k >= nr or n_iter[k] != 0:
            raise ValueError("implicit_step: bus_order must be a permutation of the ring indices")
        # the implicit optical heat balance requires a waveguide temperature for every ring.
        if ring_obs[k] < 0:
            raise ValueError("implicit_step needs the ring_mode_weighted observer of every ring")
        n_iter[k] = 1
    # every lag advanced with the known inputs (observer sums and implicit gains)
    n_obs = obs_ptr.shape[0] - 1
    # advance each lag with its known input, then sum lags per observer.
    # the kind lists and gobs table replace repeated tests and gain sums.
    # skip src_scale only when every scale is exactly 1.0.
    # unsigned indices avoid negative-index checks.
    # each observer keeps the reference summation order.
    n_exo = ms_exo.shape[0] // _PAIR_STRIDE
    # unity source gains leave the prescribed endpoint powers unchanged.
    if unit:
        # each active prescribed source drives the lag identified by its paired index.
        for i in range(n_exo):
            # locate the lag row from this packed source pair.
            m = _as_unsigned_array_index(ms_exo[_PAIR_STRIDE * i + _PAIR_LAG])
            # each source occupies two slots for its starting and ending powers.
            s_uu = _as_unsigned_array_index(_UU_STRIDE * ms_exo[_PAIR_STRIDE * i + _PAIR_SRC])
            # each lag owns four coefficients in the flat table.
            m_coef = m * _as_unsigned_array_index(_COEF_STRIDE)
            # combine retained thermal memory with linearly interpolated source forcing.
            x[m] = coef[m_coef + _as_unsigned_array_index(_COEF_A)] * x[m] + (
                coef[m_coef + _as_unsigned_array_index(_COEF_C0)] * uu[s_uu]
                + coef[m_coef + _as_unsigned_array_index(_COEF_C1)]
                * uu[s_uu + _as_unsigned_array_index(_UU_END)]
            )
    else:
        # apply each source’s gain when the gain table contains a nonunity value.
        for i in range(n_exo):
            # locate the lag row from this packed source pair.
            m = _as_unsigned_array_index(ms_exo[_PAIR_STRIDE * i + _PAIR_LAG])
            # read the source index paired with the lag.
            sv = _as_unsigned_array_index(ms_exo[_PAIR_STRIDE * i + _PAIR_SRC])
            # locate the first endpoint for this source.
            s_uu = sv * _as_unsigned_array_index(_UU_STRIDE)
            # each lag owns four coefficients in the flat table.
            m_coef = m * _as_unsigned_array_index(_COEF_STRIDE)
            # combine retained thermal memory with linearly interpolated source forcing.
            x[m] = coef[m_coef + _as_unsigned_array_index(_COEF_A)] * x[m] + src_scale[sv] * (
                coef[m_coef + _as_unsigned_array_index(_COEF_C0)] * uu[s_uu]
                + coef[m_coef + _as_unsigned_array_index(_COEF_C1)]
                * uu[s_uu + _as_unsigned_array_index(_UU_END)]
            )
    # each cross-ring lag uses the previously accepted absorption until the optical sweep updates it.
    n_cross = ms_cross.shape[0] // _PAIR_STRIDE
    # advance cross-ring thermal memory with the last available absorbed power.
    for i in range(n_cross):
        # the first element of each pair identifies its destination lag.
        m = _as_unsigned_array_index(ms_cross[_PAIR_STRIDE * i + _PAIR_LAG])
        # the lag stride selects its decay and thermal gains.
        m_coef = m * _as_unsigned_array_index(_COEF_STRIDE)
        # combine the decayed lag and heat deposited by the other ring.
        x[m] = (
            coef[m_coef + _as_unsigned_array_index(_COEF_A)] * x[m]
            + coef[m_coef + _as_unsigned_array_index(_COEF_W)]
            * p_prev[_as_unsigned_array_index(ms_cross[_PAIR_STRIDE * i + _PAIR_SRC])]
        )
    # defer the new optical forcing of the remaining lags until absorption has been solved.
    for i in range(idx_ax.shape[0]):
        m = _as_unsigned_array_index(idx_ax[i])
        # retain only the homogeneous decay of the old temperature rise.
        x[m] = coef[m * _as_unsigned_array_index(_COEF_STRIDE) + _as_unsigned_array_index(_COEF_A)] * x[m]
    # sum lag rises above the end-of-interval thermal background at each observer.
    for o in range(n_obs):
        e = t_base
        # only active lags contribute to this observer’s known temperature.
        for m in range(obs_ptr[o], obs_end[o]):
            e += x[_as_unsigned_array_index(m)]
        t_obs[o] = e  # everything except the new optical inputs
        g_work[o] = gobs[o]
    # ring solves in bus order
    # p_cross - the P_abs currently driving the LAG_OPT_CROSS_RING lags
    for k in range(nr):
        p_cross[k] = p_prev[k]
        t_ring[k] = t_prev[k]
        n_iter[k] = 0
    # at least one sweep updates each ring’s absorption and the downstream optical input.
    for sweep in range(max(n_outer, 1)):
        # solve upstream rings before passing their transmitted light to downstream rings.
        for q in range(nr):
            k = bus_order[q]
            o = ring_obs[k]
            # a missing waveguide observer leaves the ring heat-balance equation undefined.
            if o < 0:
                raise ValueError("implicit_step needs the ring_mode_weighted observer of every ring")
            # ring solve (Newton, ring evaluations)
            t, p, d, it, st = _solver_ring_temperature_for_tick(
                k, packed_f, packed_i, t_obs[o], g_work[o], t_ring[k], p_max[k], d2p_max[k], max_iter, tol_k
            )
            validation_require_converged_temperature(st)
            t_ring[k] = t
            p_new[k] = p
            n_iter[k] += it
            # commit (outputs of the ring, through power to the next ring)
            physics_commit_optical_power_for_tick(t, k, packed_f, packed_i, full)
        # the final optical sweep leaves no subsequent solve to use another crosstalk update.
        if sweep + 1 >= n_outer:
            break
        # Gauss-Seidel - drive the cross-ring lags with the newest P_abs, then sweep again
        change = 0.0
        scale = 0.0
        # measure the largest absorbed-power change against the largest current ring absorption.
        for k in range(nr):
            # take the maximum absolute mismatch in watts over all cross-ring source powers.
            change = max(change, abs(p_new[k] - p_cross[k]))
            scale = max(scale, abs(p_new[k]))
        # a relative change below one part in a trillion ends the crosstalk iteration.
        if change <= 1e-12 * scale:
            break
        # correct each cross-ring lag using the change from its previously applied source power.
        for i in range(n_cross):
            # the first entry selects the thermal lag to correct.
            m = _as_unsigned_array_index(ms_cross[_PAIR_STRIDE * i + _PAIR_LAG])
            # the second element identifies the ring whose absorption drives this lag.
            j = _as_unsigned_array_index(ms_cross[_PAIR_STRIDE * i + _PAIR_SRC])
            # the gain in kelvins per watt converts the absorbed-power correction to a temperature rise.
            dx = coef[m * _as_unsigned_array_index(_COEF_STRIDE) + _as_unsigned_array_index(_COEF_W)] * (
                p_new[j] - p_cross[j]
            )
            x[m] += dx
            t_obs[_as_unsigned_array_index(lag_obs[m])] += dx
        # remember the forcing now represented in the lag state for the next crosstalk sweep.
        for k in range(nr):
            p_cross[k] = p_new[k]
    # optical lags with the new absorbed powers
    # carry an observer's sum across its consecutive lags to avoid a store and reload per lag.
    # keep the additions in the same order as t_obs[lag_obs[m]] += dx.
    o_cur = -1
    t_run = 0.0
    # apply accepted optical power to the remaining lag contributions in observer order.
    for i in range(opt_tab.shape[0] // _TRIPLE_STRIDE):
        # the first triple entry identifies the lag receiving the accepted ring power.
        m = _as_unsigned_array_index(opt_tab[_TRIPLE_STRIDE * i + _TRIPLE_LAG])
        # the second triple entry identifies the temperature observer receiving that rise.
        o = opt_tab[_TRIPLE_STRIDE * i + _TRIPLE_OBS]
        # when the destination changes, finish the previous sum before starting the next one.
        if o != o_cur:
            # only a previously visited observer has a completed temperature sum to save.
            if o_cur >= 0:
                t_obs[_as_unsigned_array_index(o_cur)] = t_run
            o_cur = o
            t_run = t_obs[_as_unsigned_array_index(o)]
        # the accepted absorbed power times its thermal gain is this lag’s additional temperature rise.
        dx = (
            coef[m * _as_unsigned_array_index(_COEF_STRIDE) + _as_unsigned_array_index(_COEF_W)]
            * p_new[_as_unsigned_array_index(opt_tab[_TRIPLE_STRIDE * i + _TRIPLE_RING])]
        )
        x[m] += dx
        t_run += dx
    # store the last observer sum when the optical table contained at least one entry.
    if o_cur >= 0:
        t_obs[o_cur] = t_run
    return 0
