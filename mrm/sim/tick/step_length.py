# Choose the next event boundary when an archived run requests variable step lengths.
from __future__ import annotations

import numpy as np
from numba import njit

from mrm.plant import electrical
from mrm.scenarios import generators
from mrm.sim.metrics import AI_WIN_TICKS, MPI_BER_WIN
from mrm.sim.tick.layout import (
    _REC_DECIMATION,
    _REC_SAMPLES,
    _SI_NC,
    _SI_OFF,
    _SIG_AGGRESSOR,
    _SIG_T_BASE,
    _SIG_XPU_RISE,
    R8_BI_HAS,
    R8_HE_HAS,
    RB_VAL_B,
    RB_VAL_H,
    RF_BI_VT,
    RF_BI_YO,
    RF_BI_YS,
    RF_HE_UT,
    RF_HE_YO,
    RF_HE_YS,
    RF_P_ABS,
    RF_PABS_PREV,
    RI_BI_CMD,
    RI_BI_REG,
    RI_HE_ADD,
    RI_HE_CMD,
    RI_HE_REG,
    WF_RATE,
    WI_EDGE_NEXT,
    WI_K_RESET,
    WI_LAST_H,
    WI_ORACLE_NEXT,
)
from mrm.sim.tick.views import (
    _helper_world_row,
)


# auto substep policy
# return the largest allowed power-of-two step h (ticks) at tick k.
# stop at the next controller edge, command latch, record window, BER window, oracle tick or bias-noise redraw when its period exceeds one tick.
# force one tick during the laser ramp, with a fast kernel, dac_glitch offset, and when a latch changes a DAC register.
# both DAC paths must have no pending write and must have reached their targets.
# their FIFO entries must match the held registers.
# base temperature, XPU rise and aggressor power use a first-order hold and must stay linear.
# all other scenario signals must stay constant.
# helper_last_linear_tick bounds these intervals.
# the previous detuning rate times h must not exceed sim.max_detuning_step_pm.
# the previous absorbed-power change must be within au_pabs_tol relative tolerance.
# two forward guards limit the response to a new disturbance.
# a changed held signal or a first-order-hold slope change of more than half forces one tick.
# h can at most double from the previous step.
# after reset, start with one tick while the rate estimate develops.
@njit(cache=True)
def _helper_auto_substep(
    P,
    S,
    b,
    k,
    k_end,
):
    bb = b if P.sc_comp_f.shape[0] > 1 else 0
    return _helper_auto_substep_a(k, k_end, P.n_rings, P.fast_on, P.au_max_pow, P.reset_protocol, P.ramp_ticks, P.oracle_on,
                           P.bi_noise_per, _helper_world_row(P.bi_noise, b), P.au_max_det, P.au_pabs_tol,
                           S.world_int[b], S.world_float[b], S.ring_int[b], S.ring_int8[b], S.ring_float[b],
                           S.ring_bool[b], S.pipe_meta[b], S.pipe_ticks[b], S.he_fifo[b], S.bi_fifo[b], P.sc_sig_i,
                           P.sc_sig_f, P.sc_def, P.sc_comp, P.sc_comp_i, P.sc_comp_f[bb], P.sc_tab[bb], P.sc_keys[b],
                           S.sc_cache[b], S.sc_vp[b], S.sc_v0[b], S.sc_v1[b], S.sc_va[b], P.rec_i, S.rec_idx[b],
                           S.rec_cnt[b], P.mp_i, S.m_ai[b])


# apply `_helper_auto_substep` rules to one world's arrays in the same order.
# the held-signal check evaluates the scenario with generators.assembly_world_disturbances, as `_assembly_world_scenario_values` does.
# the array interface avoids copying KParams and KState descriptors each tick.
@njit(cache=True, _nrt=False)
def _helper_auto_substep_a(
    k,
    k_end,
    n_rings,
    fast_on,
    au_max_pow,
    reset_protocol,
    ramp_ticks,
    oracle_on,
    bi_noise_per,
    bi_noise,
    au_max_det,
    au_pabs_tol,
    world_int,
    world_float,
    ring_int,
    ring_int8,
    ring_float,
    ring_bool,
    pipe_meta,
    pipe_ticks,
    he_fifo,
    bi_fifo,
    sc_sig_i,
    sc_sig_f,
    sc_def,
    sc_comp,
    sc_comp_i,
    sc_comp_f,
    sc_tab,
    sc_keys,
    sc_cache,
    sc_vp,
    sc_v0,
    sc_v1,
    sc_va,
    rec_i,
    rec_idx,
    rec_cnt,
    mp_i,
    m_ai,
):
    if fast_on != 0:
        return 1
    hmax = np.int64(1) << au_max_pow
    lim = k_end - k
    e = world_int[WI_EDGE_NEXT] - k
    if e > 0 and e < lim:
        lim = e
    meta = pipe_meta                       # [head, count] of the controller pipeline
    if meta[1] > 0:
        t = pipe_ticks[meta[0]] - k        # ticks until the next queued command latches
        if t <= 0:
            return 1
        if t < lim:
            lim = t
    if reset_protocol == 0 and ramp_ticks > 0 and k - world_int[WI_K_RESET] < ramp_ticks:
        return 1
    if world_int[WI_ORACLE_NEXT] - k > 0 and world_int[WI_ORACLE_NEXT] - k < lim and oracle_on != 0:
        lim = world_int[WI_ORACLE_NEXT] - k
    # allow at most twice the previous step length while the detuning rate estimate develops
    g2 = 2 * world_int[WI_LAST_H]
    if g2 < lim:
        lim = g2
    if lim < 2:
        return 1
    if not electrical.validation_actuator_at_rest(ring_int[RI_HE_REG], ring_int8[R8_HE_HAS], he_fifo, ring_float[RF_HE_YS],
                                             ring_float[RF_HE_YO], ring_float[RF_HE_UT], 1e-9):
        return 1
    if not electrical.validation_actuator_at_rest(ring_int[RI_BI_REG], ring_int8[R8_BI_HAS], bi_fifo, ring_float[RF_BI_YS],
                                             ring_float[RF_BI_YO], ring_float[RF_BI_VT], 1e-9):
        return 1
    for n in range(n_rings):
        if ring_int[RI_HE_ADD, n] != 0:
            return 1
        # a command latched at this tick changes the register - one tick first
        if ring_bool[RB_VAL_H, n] and ring_int[RI_HE_CMD, n] != ring_int[RI_HE_REG, n]:
            return 1
        if ring_bool[RB_VAL_B, n] and ring_int[RI_BI_CMD, n] != ring_int[RI_BI_REG, n]:
            return 1
    # bias-DAC noise - never across a redraw when it is redrawn less often than every tick (with a per-tick redraw the draw of the first tick is held over the substep, a stated approximation)
    if bi_noise_per > 1:
        nz = bi_noise
        on = False
        for n in range(nz.shape[0]):
            if nz[n] != 0.0:
                on = True
        if on:
            nxt = (k // bi_noise_per + 1) * bi_noise_per - k
            if nxt < lim:
                lim = nxt
    # start a new scenario event at k with one tick
    hp = world_int[WI_LAST_H]
    if hp < 1:
        hp = 1
    vp = sc_vp
    v0 = sc_v0
    v1 = sc_v1
    for s in range(sc_sig_i.shape[0]):
        if sc_sig_i[s, _SI_NC] == 0:
            continue
        off = sc_sig_i[s, _SI_OFF]
        foh = s == _SIG_T_BASE or s == _SIG_XPU_RISE or s == _SIG_AGGRESSOR
        for j in range(sc_sig_i[s, generators.SI_WIDTH]):
            a = vp[off + j]
            c = v0[off + j]
            if foh:
                # a kink - the slope per tick changed by more than half (a ramp starts, ends or reverses).
                # the smooth curvature of a sine or rect_sine between its scenario breaks does not count, and changes below 1e-12 of the value per tick (0.3 mK/s at 300 K) are float noise
                s_prev = (c - a) / hp
                s_now = v1[off + j] - c
                ds = abs(s_now - s_prev)
                if ds > 0.5 * max(abs(s_now), abs(s_prev)) and ds > 1e-12 * abs(c):
                    return 1
            elif not (a == c or (a != a and c != c)):
                return 1
    # scenario - FOH signals (base temperature, XPU rise, aggressor power) must stay linear.
    # every other active signal must stay constant (held over the substep)
    for s in range(sc_sig_i.shape[0]):
        if sc_sig_i[s, _SI_NC] == 0:
            continue
        kb = generators.helper_last_linear_tick(s, k, sc_comp, sc_sig_i, sc_comp_i, sc_comp_f, sc_tab)
        if kb - k < lim:
            lim = kb - k
        if lim < 2:
            return 1
    # detuning-rate and P_abs criteria from the previous substep
    rate = world_float[WF_RATE]
    if rate > 0.0:
        hr = au_max_det / rate
        if hr < lim:
            lim = np.int64(hr) if hr >= 1.0 else 1
    for n in range(n_rings):
        pa = ring_float[RF_P_ABS, n]
        pp_ = ring_float[RF_PABS_PREV, n]
        sc = max(abs(pa), abs(pp_))
        if sc > 0.0 and abs(pa - pp_) > au_pabs_tol * sc:
            return 1
    # record windows (while the record still records) and BER windows - a substep never straddles one
    for r in range(rec_i.shape[0]):
        if rec_idx[r] >= rec_i[r, _REC_SAMPLES]:
            continue
        dec = rec_i[r, _REC_DECIMATION]
        left = dec - rec_cnt[r]
        if left < lim:
            lim = left
    win = mp_i[MPI_BER_WIN]
    if win > 0:
        left = win - m_ai[0, AI_WIN_TICKS]
        if left > 0 and left < lim:
            lim = left
    if lim > hmax:
        lim = hmax
    h = np.int64(1)
    while h * 2 <= lim:
        h *= 2
    if h > 1:
        # held scenario signals must not change over [k, k + h] - compare the values at k + h with those at k
        va = sc_va
        for i in range(va.shape[0]):
            va[i] = sc_v1[i]
        generators.assembly_world_disturbances(k + h, sc_comp, sc_sig_i, sc_sig_f, sc_def, sc_comp_i, sc_comp_f, sc_tab, sc_keys,
                               sc_cache, va)
        while h > 1:
            ok = True
            for s in range(sc_sig_i.shape[0]):
                if sc_sig_i[s, _SI_NC] == 0 or s == _SIG_T_BASE or s == _SIG_XPU_RISE or s == _SIG_AGGRESSOR:
                    continue
                off = sc_sig_i[s, _SI_OFF]
                for e in range(sc_sig_i[s, generators.SI_WIDTH]):
                    a = sc_v0[off + e]
                    c = va[off + e]
                    if not (a == c or (a != a and c != c)):
                        ok = False
            if ok:
                break
            h //= 2
            generators.assembly_world_disturbances(k + h, sc_comp, sc_sig_i, sc_sig_f, sc_def, sc_comp_i, sc_comp_f, sc_tab, sc_keys,
                                   sc_cache, va)
    return h
