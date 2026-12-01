# Build reusable lag and source tables for heater power and thermal crosstalk.
from __future__ import annotations

import math

import numpy as np
from numba import njit

from mrm.plant.thermal import LAG_EXOGENOUS, LAG_OPT_CROSS_RING, LAG_OPT_SELF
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
    _UU_START,
    _UU_STRIDE,
    _as_unsigned_array_index,
)


# thermal lag-pass tables
# each first-order thermal lag m connects heat source lag_src[m] to observer lag_obs[m].
# its state x[m] is a temperature rise (K).
# each observer adds its lag states to the base temperature.
# over a step of length h -
# x[m] = a[m] x[m] + src_scale[s] (c0[m] u0[s] + c1[m] u1[s])
# u0 and u1 are source powers at the step's start and end (W).
# build lag-kind lists and own-heater ranges once per block.
# build w = src_scale (c0 + c1), observer gains and heater-split gains once per block and substep length.
# these tables replace the per-lag tests in selfheat.solver_coupled_temperatures_for_world and thermal.physics_separate_known_heat_and_source_gain_for_observer.
# keep the same arithmetic and each observer's summation order for bit-identical results.
# build one block's lag-index lists and contiguous heater ranges.
# return (idx_exo, idx_cross, idx_ax, unit, hs_lo, hs_hi).
# the lists select LAG_EXOGENOUS, LAG_OPT_CROSS_RING and all remaining kinds.
# the last group gets only a x in the first pass.
# unit is True when every src_scale is exactly 1.0, so the multiplication can be skipped. [hs_lo[n], hs_hi[n]) selects the own-heater lags in heater observer n.
# hs_lo[n] = -1 means the own-heater lags are absent or are not contiguous.
@njit(cache=True)
def _lag_lists(
    lag_src,
    lag_kind,
    obs_ptr,
    heater_obs,
    heater_src,
    src_scale,
):
    m_tot = lag_kind.shape[0]
    n_exo = 0
    n_cross = 0
    for m in range(m_tot):
        if lag_kind[m] == LAG_EXOGENOUS:
            n_exo += 1
        elif lag_kind[m] == LAG_OPT_CROSS_RING:
            n_cross += 1
    idx_exo = np.empty(n_exo, np.int64)
    idx_cross = np.empty(n_cross, np.int64)
    idx_ax = np.empty(m_tot - n_exo - n_cross, np.int64)
    i0 = 0
    i1 = 0
    i2 = 0
    for m in range(m_tot):
        if lag_kind[m] == LAG_EXOGENOUS:
            idx_exo[i0] = m
            i0 += 1
        elif lag_kind[m] == LAG_OPT_CROSS_RING:
            idx_cross[i1] = m
            i1 += 1
        else:
            idx_ax[i2] = m
            i2 += 1
    unit = True
    for s in range(src_scale.shape[0]):
        if not (src_scale[s] == 1.0):
            unit = False
    nr = heater_obs.shape[0]
    hs_lo = np.full(nr, -1, np.int64)
    hs_hi = np.full(nr, -1, np.int64)
    for n in range(nr):
        o = heater_obs[n]
        lo = -1
        hi = -1
        for m in range(obs_ptr[o], obs_ptr[o + 1]):
            if lag_src[m] == heater_src[n]:
                if lo < 0:
                    lo = m
                hi = m + 1
        ok = lo >= 0
        for m in range(max(lo, 0), max(hi, 0)):
            if lag_src[m] != heater_src[n]:
                ok = False
        if ok:
            hs_lo[n] = lo
            hs_hi[n] = hi
    return (
        idx_exo,
        idx_cross,
        idx_ax,
        unit,
        hs_lo,
        hs_hi,
    )


# write lag, observer and heater-split gains (K/W) for one substep length.
# w[m] = src_scale[s] (c0[m] + c1[m]).
# gobs[o] sums w over observer o's LAG_OPT_SELF lags.
# gsplit[n] sums w over heater_src[n]'s lags in heater observer n.
# preserve the lag order and expressions from selfheat.solver_coupled_temperatures_for_world and thermal.physics_separate_known_heat_and_source_gain_for_observer.
@njit(cache=True, _nrt=False)
def _thermal_gains(
    c0,
    c1,
    lag_src,
    lag_kind,
    obs_ptr,
    heater_obs,
    heater_src,
    src_scale,
    w,
    gobs,
    gsplit,
) -> None:
    for m in range(lag_kind.shape[0]):
        w[m] = src_scale[lag_src[m]] * (c0[m] + c1[m])
    for o in range(obs_ptr.shape[0] - 1):
        g = 0.0
        for m in range(obs_ptr[o], obs_ptr[o + 1]):
            if lag_kind[m] == LAG_OPT_SELF:
                g += src_scale[lag_src[m]] * (c0[m] + c1[m])
        gobs[o] = g
    for n in range(heater_obs.shape[0]):
        o = heater_obs[n]
        g = 0.0
        for m in range(obs_ptr[o], obs_ptr[o + 1]):
            if lag_src[m] == heater_src[n]:
                g += src_scale[lag_src[m]] * (c0[m] + c1[m])
        gsplit[n] = g


# return the heater observer's end temperature rise (K) without its own heater power this step.
# this is pre in thermal.physics_separate_known_heat_and_source_gain_for_observer.
# `_thermal_gains` supplies the corresponding gain.
# when unit is True and own-heater lags form [lo_s, hi_s), skip their per-lag source tests.
# obs_end excludes trailing dead lags that would each add +0.0.
# keep the reference sum order.
@njit(cache=True, _nrt=False)
def _heater_split(
    x,
    a,
    c0,
    c1,
    lag_src,
    obs_ptr,
    obs_end,
    obs,
    self_src,
    lo_s,
    hi_s,
    unit,
    u0,
    u1,
    src_scale,
):
    pre = 0.0
    lo = obs_ptr[obs]
    hi = obs_end[obs]
    if lo_s < 0 or not unit:
        for m in range(lo, hi):
            s = lag_src[m]
            pre += a[m] * x[m]
            if s != self_src:
                pre += src_scale[s] * (c0[m] * u0[s] + c1[m] * u1[s])
        return pre
    for m in range(lo, lo_s):
        s = lag_src[m]
        pre += a[m] * x[m]
        pre += c0[m] * u0[s] + c1[m] * u1[s]
    for m in range(lo_s, hi_s):
        pre += a[m] * x[m]
    for m in range(hi_s, max(hi, hi_s)):
        s = lag_src[m]
        pre += a[m] * x[m]
        pre += c0[m] * u0[s] + c1[m] * u1[s]
    return pre


# write the lag/source pairs for `_heater_split_all` into hs_tab (2 N max_lags,).
# return the common lag count ln up to obs_end, or -1 when heater observers have different counts.
# at lag position j and ring n, hs_tab[2 (j N + n)] starts the pair (lag, source).
# source = -1 marks the ring's own heater.
# the lockstep loop can read the pair together.
@njit(cache=True, _nrt=False)
def _heater_split_table(
    obs_ptr,
    obs_end,
    lag_src,
    heater_obs,
    heater_src,
    hs_tab,
):
    nr = heater_obs.shape[0]
    ln = obs_end[heater_obs[0]] - obs_ptr[heater_obs[0]] if nr > 0 else 0
    for n in range(nr):
        if obs_end[heater_obs[n]] - obs_ptr[heater_obs[n]] != ln:
            ln = -1
    for j in range(max(ln, 0)):
        for n in range(nr):
            m = obs_ptr[heater_obs[n]] + j
            q = _PAIR_STRIDE * (j * nr + n)
            hs_tab[q + _PAIR_LAG] = m
            hs_tab[q + _PAIR_SRC] = -1 if lag_src[m] == heater_src[n] else lag_src[m]
    return ln


# mark zero exogenous sources in dead and return their count.
# dead[s] is True when the source has lags, all are LAG_EXOGENOUS, and all are exactly +0.0 with a clear sign bit.
# examples include an undriven aggressor site or a cold driver.
# while its input is zero, each such lag stays +0.0 -
# a (+0.0) + (c0 0 + c1 0) = +0.0
# the input term can be either signed zero, and +0.0 + -0.0 = +0.0 in round-to-nearest.
# the lag pass can skip these lags.
# the observer sum can omit their +0.0 contributions.
@njit(cache=True)
def _find_dead_sources(
    x,
    lag_src,
    lag_kind,
    n_src,
    dead,
):
    for s in range(n_src):
        dead[s] = False
    n_lags = np.zeros(n_src, np.int64)
    ok = np.ones(n_src, np.bool_)
    for m in range(lag_src.shape[0]):
        s = lag_src[m]
        n_lags[s] += 1
        if lag_kind[m] != LAG_EXOGENOUS or not (x[m] == 0.0 and math.copysign(1.0, x[m]) > 0.0):
            ok[s] = False
    nd = 0
    for s in range(n_src):
        if ok[s] and n_lags[s] > 0:
            dead[s] = True
            nd += 1
    return nd


# write live exogenous (lag, source) pairs into out_ms and return their count.
# exclude idx_exo entries driven by dead sources.
# write each observer's lag-range end into out_obs_end after removing trailing dead lags.
# dead lags inside the range still add +0.0.
@njit(cache=True, _nrt=False)
def _live_lags(
    dead,
    lag_src,
    obs_ptr,
    idx_exo,
    out_ms,
    out_obs_end,
):
    n = 0
    for i in range(idx_exo.shape[0]):
        m = idx_exo[i]
        if not dead[lag_src[m]]:
            out_ms[_PAIR_STRIDE * n + _PAIR_LAG] = m
            out_ms[_PAIR_STRIDE * n + _PAIR_SRC] = lag_src[m]
            n += 1
    for o in range(obs_ptr.shape[0] - 1):
        e = obs_ptr[o + 1]
        while e > obs_ptr[o] and dead[lag_src[e - 1]]:
            e -= 1
        out_obs_end[o] = e
    return n


# build cross-ring (lag, source ring) pairs and optical (lag, observer, source ring) triples.
# build these tables once per block so a lag pass reads each set of indices together.
@njit(cache=True)
def _lag_pair_tables(
    idx_cross,
    opt_lags,
    lag_src,
    lag_obs,
    src_ring,
):
    ms_cross = np.empty(_PAIR_STRIDE * idx_cross.shape[0], np.int64)
    for i in range(idx_cross.shape[0]):
        m = idx_cross[i]
        ms_cross[_PAIR_STRIDE * i + _PAIR_LAG] = m
        ms_cross[_PAIR_STRIDE * i + _PAIR_SRC] = src_ring[lag_src[m]]
    opt_tab = np.empty(_TRIPLE_STRIDE * opt_lags.shape[0], np.int64)
    for i in range(opt_lags.shape[0]):
        m = opt_lags[i]
        opt_tab[_TRIPLE_STRIDE * i + _TRIPLE_LAG] = m
        opt_tab[_TRIPLE_STRIDE * i + _TRIPLE_OBS] = lag_obs[m]
        opt_tab[_TRIPLE_STRIDE * i + _TRIPLE_RING] = src_ring[lag_src[m]]
    return (
        ms_cross,
        opt_tab,
    )


# pack one substep length's a, c0, c1 and w at coef[4 m + _COEF_*] for lag m.
# adjacent coefficients let lag passes load two values together.
@njit(cache=True, _nrt=False)
def _pack_lag_coefs(
    a,
    c0,
    c1,
    w,
    coef,
) -> None:
    for m in range(a.shape[0]):
        q = _COEF_STRIDE * m
        coef[q + _COEF_A] = a[m]
        coef[q + _COEF_C0] = c0[m]
        coef[q + _COEF_C1] = c1[m]
        coef[q + _COEF_W] = w[m]


# pack source power (W) at the start and end of the step.
# uu[2 s] = u0[s] and uu[2 s + 1] = u1[s] for source s.
@njit(cache=True, _nrt=False)
def _pack_source_inputs(
    u0,
    u1,
    uu,
) -> None:
    for s in range(u0.shape[0]):
        uu[_UU_STRIDE * s + _UU_START] = u0[s]
        uu[_UU_STRIDE * s + _UU_END] = u1[s]


# mark dead sources live when u0 or u1 is nonzero and return whether any woke.
# the caller must rebuild the lag tables when this returns True.
@njit(cache=True, _nrt=False)
def _wake_dead_sources(
    dead,
    u0,
    u1,
):
    woke = False
    for s in range(dead.shape[0]):
        if dead[s] and (u0[s] != 0.0 or u1[s] != 0.0):
            dead[s] = False
            woke = True
    return woke


# write every ring's heater split into out_pre (N,) (K).
# ln >= 0 means each heater observer has the same lag count.
# use `_heater_split_table` to sum lag j of all rings before lag j + 1.
# independent CPU addition chains can then overlap, while each ring keeps the reference addition order.
# otherwise call `_heater_split` per ring.
# coef holds packed lag coefficients.
# uu holds packed source powers.
# sums (N,) is scratch.
@njit(cache=True, _nrt=False, inline="always")
def _heater_split_all(
    x,
    a,
    c0,
    c1,
    lag_src,
    obs_ptr,
    obs_end,
    heater_obs,
    heater_src,
    hs_lo,
    hs_hi,
    unit,
    u0,
    u1,
    src_scale,
    ln,
    hs_tab,
    coef,
    uu,
    sums,
    out_pre,
) -> None:
    nr = heater_obs.shape[0]
    if ln < 0 or not unit:
        for n in range(nr):
            out_pre[n] = _heater_split(
                x,
                a,
                c0,
                c1,
                lag_src,
                obs_ptr,
                obs_end,
                heater_obs[n],
                heater_src[n],
                hs_lo[n],
                hs_hi[n],
                unit,
                u0,
                u1,
                src_scale,
            )
        return
    for n in range(nr):
        sums[n] = 0.0
    q = 0
    for j in range(ln):
        for n in range(nr):
            m = _as_unsigned_array_index(hs_tab[q + _PAIR_LAG])
            sv = hs_tab[q + _PAIR_SRC]  # source of lag m. -1 for the ring's own heater
            q += _PAIR_STRIDE
            m_coef = m * _as_unsigned_array_index(_COEF_STRIDE)
            pre = sums[n] + coef[m_coef + _as_unsigned_array_index(_COEF_A)] * x[m]
            if sv >= 0:
                s_uu = _as_unsigned_array_index(
                    _UU_STRIDE * sv
                )  # uu[s_uu] - the power at the start of the step
                pre = pre + (
                    coef[m_coef + _as_unsigned_array_index(_COEF_C0)] * uu[s_uu]
                    + coef[m_coef + _as_unsigned_array_index(_COEF_C1)]
                    * uu[s_uu + _as_unsigned_array_index(_UU_END)]
                )
            sums[n] = pre
    for n in range(nr):
        out_pre[n] = sums[n]
