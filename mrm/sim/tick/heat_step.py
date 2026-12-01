# Apply the thermal impulse responses and solve optical heating for this interval.
from __future__ import annotations

from numba import njit

from mrm.plant.selfheat import validation_require_converged_temperature
from mrm.sim.tick.absorption import (
    eng_commit,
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
    _solve_ring_eng,
)


# advance the thermal state and solve self-heating in bus order.
# return the failed-ring count.
# x holds lag temperature rises (K).
# t_base (K) is the end-of-step base temperature.
# t_obs and t_ring receive observer and ring temperatures (K).
# p_new receives absorbed powers (W), and n_iter receives the iteration count per ring.
# p_prev and t_prev start the solve.
# this follows mrm.plant.selfheat.solver_coupled_temperatures_for_world with direct `eng_pabs` and `eng_commit` calls.
# passing adapters as function values embeds dispatcher addresses in numba code and prevents disk caching.
# tests/verification/test_kernel_parity.py checks the reference-engine parity.
# coef packs a, c0, c1 and w per lag.
# uu packs source powers u0 and u1.
# ms_exo holds (lag, source) pairs, ms_cross holds (lag, source ring) pairs, and opt_tab holds (lag, observer, source ring) triples.
# gobs holds implicit observer gains (K/W).
# the tables replace per-lag tests and keep the reference arithmetic order.
# ms_exo omits dead-source lags.
# obs_end omits each observer's trailing dead lags.
# these lags stay exactly +0.0 while their input stays zero.
# p_cross (N,) is scratch (W).
# full selects whether `eng_commit` writes every optics output.
@njit(cache=True, _nrt=False)
def _implicit_step_eng(
    x,
    coef,
    uu,
    ms_exo,
    ms_cross,
    idx_ax,
    opt_tab,
    lag_obs,
    obs_ptr,
    obs_end,
    ring_obs,
    bus_order,
    src_scale,
    unit,
    t_base,
    p_prev,
    t_prev,
    packed_f,
    packed_i,
    p_max,
    d2p_max,
    max_iter,
    tol_k,
    n_outer,
    g_work,
    t_obs,
    p_new,
    t_ring,
    n_iter,
    gobs,
    full,
    p_cross,
):
    nr = ring_obs.shape[0]
    if bus_order.shape[0] != nr:
        raise ValueError("implicit_step: bus_order must list every ring once")
    for k in range(nr):
        n_iter[k] = 0
    for q in range(nr):  # bus_order must be a permutation of 0..N-1 (n_iter as the marker)
        k = bus_order[q]
        if k < 0 or k >= nr or n_iter[k] != 0:
            raise ValueError("implicit_step: bus_order must be a permutation of the ring indices")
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
    if unit:
        for i in range(n_exo):
            m = _as_unsigned_array_index(ms_exo[_PAIR_STRIDE * i + _PAIR_LAG])
            s_uu = _as_unsigned_array_index(_UU_STRIDE * ms_exo[_PAIR_STRIDE * i + _PAIR_SRC])
            m_coef = m * _as_unsigned_array_index(_COEF_STRIDE)
            x[m] = coef[m_coef + _as_unsigned_array_index(_COEF_A)] * x[m] + (
                coef[m_coef + _as_unsigned_array_index(_COEF_C0)] * uu[s_uu]
                + coef[m_coef + _as_unsigned_array_index(_COEF_C1)]
                * uu[s_uu + _as_unsigned_array_index(_UU_END)]
            )
    else:
        for i in range(n_exo):
            m = _as_unsigned_array_index(ms_exo[_PAIR_STRIDE * i + _PAIR_LAG])
            sv = _as_unsigned_array_index(ms_exo[_PAIR_STRIDE * i + _PAIR_SRC])
            s_uu = sv * _as_unsigned_array_index(_UU_STRIDE)
            m_coef = m * _as_unsigned_array_index(_COEF_STRIDE)
            x[m] = coef[m_coef + _as_unsigned_array_index(_COEF_A)] * x[m] + src_scale[sv] * (
                coef[m_coef + _as_unsigned_array_index(_COEF_C0)] * uu[s_uu]
                + coef[m_coef + _as_unsigned_array_index(_COEF_C1)]
                * uu[s_uu + _as_unsigned_array_index(_UU_END)]
            )
    n_cross = ms_cross.shape[0] // _PAIR_STRIDE
    for i in range(n_cross):
        m = _as_unsigned_array_index(ms_cross[_PAIR_STRIDE * i + _PAIR_LAG])
        m_coef = m * _as_unsigned_array_index(_COEF_STRIDE)
        x[m] = (
            coef[m_coef + _as_unsigned_array_index(_COEF_A)] * x[m]
            + coef[m_coef + _as_unsigned_array_index(_COEF_W)]
            * p_prev[_as_unsigned_array_index(ms_cross[_PAIR_STRIDE * i + _PAIR_SRC])]
        )
    for i in range(idx_ax.shape[0]):
        m = _as_unsigned_array_index(idx_ax[i])
        x[m] = coef[m * _as_unsigned_array_index(_COEF_STRIDE) + _as_unsigned_array_index(_COEF_A)] * x[m]
    for o in range(n_obs):
        e = t_base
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
    for sweep in range(max(n_outer, 1)):
        for q in range(nr):
            k = bus_order[q]
            o = ring_obs[k]
            if o < 0:
                raise ValueError("implicit_step needs the ring_mode_weighted observer of every ring")
            # ring solve (Newton, ring evaluations)
            t, p, d, it, st = _solve_ring_eng(
                k, packed_f, packed_i, t_obs[o], g_work[o], t_ring[k], p_max[k], d2p_max[k], max_iter, tol_k
            )
            validation_require_converged_temperature(st)
            t_ring[k] = t
            p_new[k] = p
            n_iter[k] += it
            # commit (outputs of the ring, through power to the next ring)
            eng_commit(t, k, packed_f, packed_i, full)
        if sweep + 1 >= n_outer:
            break
        # Gauss-Seidel - drive the cross-ring lags with the newest P_abs, then sweep again
        change = 0.0
        scale = 0.0
        for k in range(nr):
            change = max(change, abs(p_new[k] - p_cross[k]))
            scale = max(scale, abs(p_new[k]))
        if change <= 1e-12 * scale:
            break
        for i in range(n_cross):
            m = _as_unsigned_array_index(ms_cross[_PAIR_STRIDE * i + _PAIR_LAG])
            j = _as_unsigned_array_index(ms_cross[_PAIR_STRIDE * i + _PAIR_SRC])
            dx = coef[m * _as_unsigned_array_index(_COEF_STRIDE) + _as_unsigned_array_index(_COEF_W)] * (
                p_new[j] - p_cross[j]
            )
            x[m] += dx
            t_obs[_as_unsigned_array_index(lag_obs[m])] += dx
        for k in range(nr):
            p_cross[k] = p_new[k]
    # optical lags with the new absorbed powers
    # carry an observer's sum across its consecutive lags to avoid a store and reload per lag.
    # keep the additions in the same order as t_obs[lag_obs[m]] += dx.
    o_cur = -1
    t_run = 0.0
    for i in range(opt_tab.shape[0] // _TRIPLE_STRIDE):
        m = _as_unsigned_array_index(opt_tab[_TRIPLE_STRIDE * i + _TRIPLE_LAG])
        o = opt_tab[_TRIPLE_STRIDE * i + _TRIPLE_OBS]
        if o != o_cur:
            if o_cur >= 0:
                t_obs[_as_unsigned_array_index(o_cur)] = t_run
            o_cur = o
            t_run = t_obs[_as_unsigned_array_index(o)]
        dx = (
            coef[m * _as_unsigned_array_index(_COEF_STRIDE) + _as_unsigned_array_index(_COEF_W)]
            * p_new[_as_unsigned_array_index(opt_tab[_TRIPLE_STRIDE * i + _TRIPLE_RING])]
        )
        x[m] += dx
        t_run += dx
    if o_cur >= 0:
        t_obs[o_cur] = t_run
    return 0
