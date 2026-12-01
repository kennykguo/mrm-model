# Choose the next event boundary when an archived run requests variable step lengths.
from __future__ import annotations

import numpy as np
from numba import njit
from numpy.typing import NDArray

from mrm.plant import electrical
from mrm.scenarios import generators
from mrm.sim.metrics import AI_WIN_TICKS, MPI_BER_WIN
from mrm.sim.tick.layout import (
    KParams,
    KState,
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
    P: KParams,  # P = P (mixed units) - packed plant parameters and scenario tables - type KParams
    S: KState,  # S = S (mixed units) - mutable state of the simulated worlds - type KState
    b: int,  # b = b (1) - index of this simulated world - type int
    k: int,  # k = k (ticks) - current plant tick - type int
    k_end: int,  # k_end = k_end (ticks) - exclusive end tick of this block - type int
) -> int:  # return = h (ticks) - largest allowed power-of-two step at tick k - type int
    # a single scenario table row applies to all worlds, while otherwise each world owns a row.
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
# axes - N = rings, D = FIFO depths, V = scenario outputs, R = records.
# axes - NRF = ring_float rows, NRI = ring_int rows, NR8 = ring_int8 rows, NRB = ring_bool rows, NWI = world_int rows, NWF = world_float rows, n_sig = scenario signals, n_comp = scenario components, n_tab = scenario table slots, n_cache = scenario cache slots, NMP_I = integer metric settings, NAI = integer metric accumulators.
@njit(cache=True, _nrt=False)
def _helper_auto_substep_a(
    k: int,  # k = k (ticks) - current plant tick - type int
    k_end: int,  # k_end = k_end (ticks) - exclusive end tick of this block - type int
    n_rings: int,  # n_rings = N (1) - number of rings - type int
    fast_on: int,  # fast_on = fast_on (1) - 1 when a compiled controller's fast kernel runs - type int
    au_max_pow: int,  # au_max_pow = au_max_pow (1) - log2 of the largest auto substep - type int
    reset_protocol: int,  # reset_protocol = reset_protocol (1) - reset protocol, 0 laser_ramp, 1 branch_low, 2 branch_high - type int
    ramp_ticks: int,  # ramp_ticks = ramp_ticks (ticks) - laser turn-on ramp length of laser_ramp - type int
    oracle_on: int,  # oracle_on = oracle_on (1) - 1 when the oracle runs - type int
    bi_noise_per: int,  # bi_noise_per = bi_noise_per (ticks) - ticks between two bias noise draws - type int
    bi_noise: NDArray[np.float64],  # bi_noise = bi_noise (codes) - bias DAC noise rms of each ring - type float64 ndarray, shape (N,)
    au_max_det: float,  # au_max_det = au_max_det (m) - largest resonance change per substep, sim.max_detuning_step_pm - type float
    au_pabs_tol: float,  # au_pabs_tol = au_pabs_tol (1) - largest relative change of P_abs over a substep - type float
    world_int: NDArray[np.int64],  # world_int = world_int (mixed units) - integer values of this world - type int64 ndarray, shape (NWI,)
    world_float: NDArray[np.float64],  # world_float = world_float (mixed units) - float values of this world - type float64 ndarray, shape (NWF,)
    ring_int: NDArray[np.int64],  # ring_int = ring_int (mixed units) - integer values of each ring - type int64 ndarray, shape (NRI, N)
    ring_int8: NDArray[np.int8],  # ring_int8 = ring_int8 (1) - small integer flags of each ring - type int8 ndarray, shape (NR8, N)
    ring_float: NDArray[np.float64],  # ring_float = ring_float (mixed units) - float values of each ring - type float64 ndarray, shape (NRF, N)
    ring_bool: NDArray[np.bool_],  # ring_bool = ring_bool (1) - boolean values of each ring - type bool ndarray, shape (NRB, N)
    pipe_meta: NDArray[np.int64],  # pipe_meta = q (1) - circular queue head and occupied slot count - type int64 ndarray, shape (2,)
    pipe_ticks: NDArray[np.int64],  # pipe_ticks = k_due (ticks) - time at which each queued vector can latch - type int64 ndarray, shape (D,)
    he_fifo: NDArray[np.int64],  # he_fifo = queue (codes) - delayed heater register values by ring and latency slot - type int64 ndarray, shape (N, D)
    bi_fifo: NDArray[np.int64],  # bi_fifo = queue (codes) - delayed bias register values by ring and latency slot - type int64 ndarray, shape (N, D)
    sc_sig_i: NDArray[np.int64],  # sc_sig_i = sc_sig_i (1) - integer table of the scenario signals, offset, width and components - type int64 ndarray, shape (n_sig, 5)
    sc_sig_f: NDArray[np.float64],  # sc_sig_f = sc_sig_f (mixed units) - float table of the scenario signals - type float64 ndarray, shape (n_sig, 2)
    sc_def: NDArray[np.float64],  # sc_def = sc_def (mixed units) - default value of every scenario output - type float64 ndarray, shape (V,)
    sc_comp: float,  # sc_comp = sc_comp (1) - scenario time compression - type float
    sc_comp_i: NDArray[np.int64],  # sc_comp_i = sc_comp_i (1) - integer table of the scenario components - type int64 ndarray, shape (n_comp, 11)
    sc_comp_f: NDArray[np.float64],  # sc_comp_f = sc_comp_f (mixed units) - disturbance gains, times and levels for this world - type float64 ndarray, shape (n_comp, 15)
    sc_tab: NDArray[np.float64],  # sc_tab = sc_tab (mixed units) - packed disturbance knots and sample values - type float64 ndarray, shape (n_tab,)
    sc_keys: NDArray[np.uint64],  # sc_keys = sc_keys (1) - random key per disturbance component - type uint64 ndarray, shape (n_comp,)
    sc_cache: NDArray[np.float64],  # sc_cache = sc_cache (mixed units) - mutable disturbance history for this world - type float64 ndarray, shape (n_cache,)
    sc_vp: NDArray[np.float64],  # sc_vp = vp (mixed units) - scenario outputs at the start of the previous step - type float64 ndarray, shape (V,)
    sc_v0: NDArray[np.float64],  # sc_v0 = v0 (mixed units) - every scenario output signal at tick k, the start of the step - type float64 ndarray, shape (V,)
    sc_v1: NDArray[np.float64],  # sc_v1 = v1 (mixed units) - scenario values one tick ahead - type float64 ndarray, shape (V,)
    sc_va: NDArray[np.float64],  # sc_va = va (mixed units) - scenario outputs at k + h tried by the auto policy, as scratch - type float64 ndarray, shape (V,)
    rec_i: NDArray[np.int64],  # rec_i = rec_i (1) - record table, Truth row, decimation, reducer, offset and samples of each record - type int64 ndarray, shape (R, 5)
    rec_idx: NDArray[np.int64],  # rec_idx = rec_idx (samples) - samples written by each record - type int64 ndarray, shape (R,)
    rec_cnt: NDArray[np.int64],  # rec_cnt = rec_cnt (ticks) - ticks in the open decimation window of each record - type int64 ndarray, shape (R,)
    mp_i: NDArray[np.int64],  # mp_i = mp_i (1) - integer metric settings MPI_*, histogram, BER window and code range - type int64 ndarray, shape (NMP_I,)
    m_ai: NDArray[np.int64],  # m_ai = m_ai (1) - integer metric accumulators per ring - type int64 ndarray, shape (N, NAI)
) -> int:  # return = h (ticks) - largest allowed power-of-two step at tick k - type int
    # the fast kernel must see the samples released at every tick, so it forces one tick.
    if fast_on != 0:
        return 1
    # the largest auto substep is 2^au_max_pow ticks.
    hmax = np.int64(1) << au_max_pow
    # the step may not pass the block end or the next controller edge.
    lim = k_end - k
    e = world_int[WI_EDGE_NEXT] - k
    # a later controller edge inside the block shortens the limit so that the step reaches it exactly.
    if e > 0 and e < lim:
        lim = e
    meta = pipe_meta                       # [head, count] of the controller pipeline
    # a queued command latches at its due tick, so the step must stop there.
    if meta[1] > 0:
        t = pipe_ticks[meta[0]] - k        # ticks until the next queued command latches
        # a command due now changes the DAC command inputs at this tick, so take one tick.
        if t <= 0:
            return 1
        # stop the step at the latch tick of the next queued command.
        if t < lim:
            lim = t
    # the laser_ramp reset protocol forces one tick during the laser turn-on ramp.
    if reset_protocol == 0 and ramp_ticks > 0 and k - world_int[WI_K_RESET] < ramp_ticks:
        return 1
    # a running oracle stops the step at its next oracle tick.
    if world_int[WI_ORACLE_NEXT] - k > 0 and world_int[WI_ORACLE_NEXT] - k < lim and oracle_on != 0:
        # ticks remaining until the oracle runs again.
        lim = world_int[WI_ORACLE_NEXT] - k
    # allow at most twice the previous step length while the detuning rate estimate develops
    g2 = 2 * world_int[WI_LAST_H]
    # h can at most double from the previous step.
    if g2 < lim:
        lim = g2
    # a limit below two ticks leaves only the one-tick step.
    if lim < 2:
        return 1
    # the heater DAC path must have no pending write and must have reached its target.
    if not electrical.validation_actuator_at_rest(ring_int[RI_HE_REG], ring_int8[R8_HE_HAS], he_fifo, ring_float[RF_HE_YS],
                                             ring_float[RF_HE_YO], ring_float[RF_HE_UT], 1e-9):
        return 1
    # the bias DAC path must also have no pending write and must have reached its target.
    if not electrical.validation_actuator_at_rest(ring_int[RI_BI_REG], ring_int8[R8_BI_HAS], bi_fifo, ring_float[RF_BI_YS],
                                             ring_float[RF_BI_YO], ring_float[RF_BI_VT], 1e-9):
        return 1
    # check the per-ring glitch and latch conditions that force one tick.
    for n in range(n_rings):
        # a dac_glitch heater code offset forces one tick.
        if ring_int[RI_HE_ADD, n] != 0:
            return 1
        # a command latched at this tick changes the register - one tick first
        if ring_bool[RB_VAL_H, n] and ring_int[RI_HE_CMD, n] != ring_int[RI_HE_REG, n]:
            return 1
        # a latched bias command that differs from its register also forces one tick.
        if ring_bool[RB_VAL_B, n] and ring_int[RI_BI_CMD, n] != ring_int[RI_BI_REG, n]:
            return 1
    # bias-DAC noise - never across a redraw when it is redrawn less often than every tick (with a per-tick redraw the draw of the first tick is held over the substep, a stated approximation)
    if bi_noise_per > 1:
        nz = bi_noise
        on = False
        # the redraw limit applies only when some ring has nonzero bias noise.
        for n in range(nz.shape[0]):
            # any nonzero noise rms turns the redraw limit on.
            if nz[n] != 0.0:
                on = True
        # stop the step at the next bias noise redraw.
        if on:
            # ticks until the next multiple of bi_noise_per, where the noise is redrawn.
            nxt = (k // bi_noise_per + 1) * bi_noise_per - k
            # the redraw is closer than the current limit.
            if nxt < lim:
                lim = nxt
    # start a new scenario event at k with one tick
    hp = world_int[WI_LAST_H]
    # the slope comparison divides by the previous step length, which needs at least one tick.
    if hp < 1:
        hp = 1
    vp = sc_vp
    v0 = sc_v0
    v1 = sc_v1
    # compare every active scenario signal at the previous and the current step start.
    for s in range(sc_sig_i.shape[0]):
        # a signal without components keeps its default and cannot start an event.
        if sc_sig_i[s, _SI_NC] == 0:
            continue
        # the base temperature, XPU rise and aggressor power use a first-order hold, the others are held.
        off = sc_sig_i[s, _SI_OFF]
        foh = s == _SIG_T_BASE or s == _SIG_XPU_RISE or s == _SIG_AGGRESSOR
        # check every element of the signal.
        for j in range(sc_sig_i[s, generators.SI_WIDTH]):
            # a is the value at the previous step start and c the value at k.
            a = vp[off + j]
            c = v0[off + j]
            if foh:
                # a kink - the slope per tick changed by more than half (a ramp starts, ends or reverses).
                # the smooth curvature of a sine or rect_sine between its scenario breaks does not count, and changes below 1e-12 of the value per tick (0.3 mK/s at 300 K) are float noise
                s_prev = (c - a) / hp
                s_now = v1[off + j] - c
                ds = abs(s_now - s_prev)
                # a kink of the first-order-hold signal above float noise forces one tick.
                if ds > 0.5 * max(abs(s_now), abs(s_prev)) and ds > 1e-12 * abs(c):
                    return 1
            # a changed held signal forces one tick, with two NaN values counted as equal.
            elif not (a == c or (a != a and c != c)):
                return 1
    # scenario - FOH signals (base temperature, XPU rise, aggressor power) must stay linear.
    # every other active signal must stay constant (held over the substep)
    for s in range(sc_sig_i.shape[0]):
        # a signal without components stays at its default value.
        if sc_sig_i[s, _SI_NC] == 0:
            continue
        kb = generators.helper_last_linear_tick(s, k, sc_comp, sc_sig_i, sc_comp_i, sc_comp_f, sc_tab)
        # stop the step where this signal stops being linear or held.
        if kb - k < lim:
            # ticks until the last linear tick of this signal.
            lim = kb - k
        # a limit below two ticks leaves only the one-tick step.
        if lim < 2:
            return 1
    # detuning-rate and P_abs criteria from the previous substep
    rate = world_float[WF_RATE]
    # a positive previous detuning rate limits h so that rate times h stays within au_max_det.
    if rate > 0.0:
        # hr is the step length at which the previous rate reaches the detuning limit.
        hr = au_max_det / rate
        # the detuning limit is tighter than the current limit.
        if hr < lim:
            # round down to whole ticks while keeping at least one tick.
            lim = np.int64(hr) if hr >= 1.0 else 1
    # compare each ring's absorbed power with its value at the previous step.
    for n in range(n_rings):
        pa = ring_float[RF_P_ABS, n]
        pp_ = ring_float[RF_PABS_PREV, n]
        # the larger absorbed-power magnitude scales the relative tolerance.
        sc = max(abs(pa), abs(pp_))
        # a relative P_abs change above au_pabs_tol forces one tick.
        if sc > 0.0 and abs(pa - pp_) > au_pabs_tol * sc:
            return 1
    # record windows (while the record still records) and BER windows - a substep never straddles one
    for r in range(rec_i.shape[0]):
        # a record that has written all its samples no longer limits the step.
        if rec_idx[r] >= rec_i[r, _REC_SAMPLES]:
            continue
        # ticks left in the open decimation window of record r.
        dec = rec_i[r, _REC_DECIMATION]
        left = dec - rec_cnt[r]
        # stop the step at the end of that window.
        if left < lim:
            lim = left
    win = mp_i[MPI_BER_WIN]
    # a configured BER window must not be straddled by the step.
    if win > 0:
        # ticks left in the current BER window.
        left = win - m_ai[0, AI_WIN_TICKS]
        # stop the step at the end of the BER window.
        if left > 0 and left < lim:
            lim = left
    # the step may not exceed the largest auto substep.
    if lim > hmax:
        lim = hmax
    h = np.int64(1)
    # take the largest power of two within the limit.
    while h * 2 <= lim:
        h *= 2
    # a multi-tick step must still keep every held signal constant up to k + h.
    if h > 1:
        # held scenario signals must not change over [k, k + h] - compare the values at k + h with those at k
        va = sc_va
        # initialize the trial values from the current end-of-step values.
        for i in range(va.shape[0]):
            va[i] = sc_v1[i]
        # evaluate the scenario at the trial end tick k + h.
        generators.assembly_world_disturbances(k + h, sc_comp, sc_sig_i, sc_sig_f, sc_def, sc_comp_i, sc_comp_f, sc_tab, sc_keys,
                               sc_cache, va)
        # halve h until every held signal is unchanged at k + h.
        while h > 1:
            ok = True
            # compare every held signal at k and at the trial end tick.
            for s in range(sc_sig_i.shape[0]):
                # skip default-only signals and the first-order-hold signals, which may vary linearly.
                if sc_sig_i[s, _SI_NC] == 0 or s == _SIG_T_BASE or s == _SIG_XPU_RISE or s == _SIG_AGGRESSOR:
                    continue
                off = sc_sig_i[s, _SI_OFF]
                # check every element of the held signal.
                for e in range(sc_sig_i[s, generators.SI_WIDTH]):
                    # a is the value at k and c the value at the trial end tick.
                    a = sc_v0[off + e]
                    c = va[off + e]
                    # any change rejects this h, with two NaN values counted as equal.
                    if not (a == c or (a != a and c != c)):
                        ok = False
            # every held signal is unchanged, so this h is valid.
            if ok:
                break
            # otherwise try half the step and evaluate the scenario at the new end tick.
            h //= 2
            generators.assembly_world_disturbances(k + h, sc_comp, sc_sig_i, sc_sig_f, sc_def, sc_comp_i, sc_comp_f, sc_tab, sc_keys,
                                   sc_cache, va)
    return h
