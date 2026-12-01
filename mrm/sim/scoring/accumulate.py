# Count lock intervals and integrate heat, light and errors at each tick.
from __future__ import annotations

import math

from numba import njit

from mrm.sim.scoring.fields import (
    AF_BITS,
    AF_EXP_ERRORS,
    AF_HEATER_ENERGY,
    AF_MAX_ABS_DET,
    AF_MAX_ABS_ERR,
    AF_MAX_WIN_BER,
    AF_PEAK_SLEW,
    AF_SUM_DET,
    AF_SUM_DET2,
    AF_SUM_ERR2,
    AF_SUM_ORACLE,
    AF_SUM_ORACLE_UNR,
    AF_SUM_PABS,
    AF_SUM_RELOMA,
    AF_WIN_BITS,
    AF_WIN_ERRORS,
    AI_ABOVE0,
    AI_BER_OVER,
    AI_BER_WINDOWS,
    AI_CODE_MAX,
    AI_CODE_MIN,
    AI_EVER_LOCKED,
    AI_EXC_COUNT,
    AI_FIRST_LOCK,
    AI_FSR_HOPS,
    AI_LAST_LOCK,
    AI_LOCKED,
    AI_ORDER_CHANGES,
    AI_ORDER_LOCK,
    AI_ORDER_PREV,
    AI_PREV_POP_REG,
    AI_PREV_POP_TICK,
    AI_RUN_CUR,
    AI_RUN_MAX,
    AI_SAT_HI,
    AI_SAT_LO,
    AI_T0,
    AI_TICKS,
    AI_TICKS_UNLOCKED,
    AI_WIN_TICKS,
    AI_WRONG_EVENTS,
    AI_WRONG_STATE,
    AI_WRONG_TICKS,
    MP_ABOVE0,
    MP_BER_LIMIT,
    MP_COARSE_BIN,
    MP_DT,
    MP_FINE_BIN,
    MP_FINE_W,
    MP_HYST,
    MP_THR,
    MPI_BER_WIN,
    MPI_CODE_HI,
    MPI_CODE_LO,
    MPI_HIST,
    MPI_N_ABOVE,
    MPI_NCOARSE,
    MPI_NFINE,
    N_RUNHIST,
)

_INT_MIN = -(2 ** 62)   # "no order recorded yet" (AI_ORDER_LOCK, AI_ORDER_PREV)


# per-tick kernels
# clear the accumulators of one world at the reset tick k0.
# reg (N,) — the initial heater registers.
@njit(cache=True)
def metrics_reset_row(k0, reg, af, ai, hist, runhist):
    for n in range(af.shape[0]):
        for j in range(af.shape[1]):
            af[n, j] = 0.0
        for j in range(ai.shape[1]):
            ai[n, j] = 0
        ai[n, AI_FIRST_LOCK] = -1
        ai[n, AI_LAST_LOCK] = -1
        ai[n, AI_ORDER_LOCK] = _INT_MIN
        ai[n, AI_ORDER_PREV] = _INT_MIN
        ai[n, AI_CODE_MIN] = reg[n]
        ai[n, AI_CODE_MAX] = reg[n]
        ai[n, AI_PREV_POP_REG] = reg[n]
        ai[n, AI_PREV_POP_TICK] = k0
        ai[n, AI_T0] = k0
        for j in range(hist.shape[1]):
            hist[n, j] = 0
        for j in range(runhist.shape[1]):
            runhist[n, j] = 0


# locate detuning in a fine central region, coarse tails, or an overflow bin.
# fine bins span plus or minus two bank-maximum linewidths.
# coarse bins extend to the bank-maximum half FSR.
# widths and counts come from the metric settings.
@njit(cache=True)
def _hist_bin(d, mpf, mpi):
    fine_bins = mpi[MPI_NFINE]
    coarse_bins = mpi[MPI_NCOARSE]
    fine_half_width = mpf[MP_FINE_W]
    if d >= -fine_half_width and d < fine_half_width:
        j = int(math.floor((d + fine_half_width) / mpf[MP_FINE_BIN]))
        if j >= fine_bins:
            j = fine_bins - 1
        return 1 + coarse_bins + j
    if d < -fine_half_width:
        j = int(math.floor((-fine_half_width - d) / mpf[MP_COARSE_BIN]))      # 0 next to the fine region
        if j >= coarse_bins:
            return 0                                            # underflow
        return coarse_bins - j
    j = int(math.floor((d - fine_half_width) / mpf[MP_COARSE_BIN]))
    if j >= coarse_bins:
        return 1 + coarse_bins + fine_bins + coarse_bins                                 # overflow
    return 1 + coarse_bins + fine_bins + j


# bin of a run length of n ticks in the log2 histogram — floor(log2 n) (0 for n <= 1), at most N_RUNHIST - 1.
@njit(cache=True)
def _log2_bin(n):
    j = 0
    while n > 1 and j < N_RUNHIST - 1:
        n >>= 1
        j += 1
    return j


# update one world's ring metrics with the state at the end of [k, k+h).
# mpf and mpi hold MP and MPI settings.
# af and ai hold per-ring AF and AI accumulators.
# hist and runhist count detuning ticks and excursion lengths.
# all per-ring inputs have N values.
# det and ref are in m.
# powers are in W.
# reg is the latched heater code.
# popped marks a controller latch.
# count h ticks at the endpoint value.
# detect lock entries and exits with hysteresis, then track excursions only after the first lock.
# count hops on relock separately from order changes independent of lock.
# integrate relOMA, absorbed power, heater energy, expected errors, rails, and threshold durations.
# only complete BER windows contribute to window acceptance metrics.
@njit(cache=True, _nrt=False, inline="always")
def metrics_tick_row(k, h, mpf, mpi, det, ref, order, wrong, reloma, oracle, oracle_unr, p_heater, p_abs, reg,
                     popped, ber, bits, af, ai, hist, runhist):
    dt_s = mpf[MP_DT]
    threshold_m = mpf[MP_THR]
    hysteresis_m = mpf[MP_HYST]
    n_above = mpi[MPI_N_ABOVE]
    hist_on = mpi[MPI_HIST] != 0
    ber_window_ticks = mpi[MPI_BER_WIN]
    code_lo = mpi[MPI_CODE_LO]
    code_hi = mpi[MPI_CODE_HI]
    tick_weight = float(h)                            # the tick weight of this step
    end_tick = k + h
    for n in range(det.shape[0]):
        d = det[n]
        abs_d = abs(d)
        ai[n, AI_TICKS] += h
        af[n, AF_SUM_DET] += d * tick_weight
        af[n, AF_SUM_DET2] += d * d * tick_weight
        if abs_d > af[n, AF_MAX_ABS_DET]:
            af[n, AF_MAX_ABS_DET] = abs_d
        err = d - ref[n]                     # lock error about the lock reference
        abs_err = abs(err)
        af[n, AF_SUM_ERR2] += err * err * tick_weight
        if abs_err > af[n, AF_MAX_ABS_ERR]:
            af[n, AF_MAX_ABS_ERR] = abs_err
        for i in range(n_above):
            if abs_err > mpf[MP_ABOVE0 + i]:
                ai[n, AI_ABOVE0 + i] += h
        # use separate entry and exit thresholds to prevent lock-state chatter.
        # count excursions only after this ring has acquired lock at least once.
        if ai[n, AI_LOCKED] == 0:
            entry_threshold_m = threshold_m if ai[n, AI_EVER_LOCKED] == 0 else threshold_m - hysteresis_m
            if abs_err <= entry_threshold_m:
                ai[n, AI_LOCKED] = 1
                ai[n, AI_LAST_LOCK] = end_tick
                if ai[n, AI_EVER_LOCKED] == 0:
                    ai[n, AI_EVER_LOCKED] = 1
                    ai[n, AI_FIRST_LOCK] = end_tick
                else:
                    excursion_ticks = ai[n, AI_RUN_CUR]
                    if excursion_ticks > ai[n, AI_RUN_MAX]:
                        ai[n, AI_RUN_MAX] = excursion_ticks
                    runhist[n, _log2_bin(excursion_ticks)] += 1
                    ai[n, AI_RUN_CUR] = 0
                previous_lock_order = ai[n, AI_ORDER_LOCK]
                if previous_lock_order != _INT_MIN and previous_lock_order != order[n]:
                    ai[n, AI_FSR_HOPS] += 1
                ai[n, AI_ORDER_LOCK] = order[n]
            elif ai[n, AI_EVER_LOCKED] != 0:
                ai[n, AI_RUN_CUR] += h
                ai[n, AI_TICKS_UNLOCKED] += h
        else:
            if abs_err > threshold_m:
                ai[n, AI_LOCKED] = 0
                ai[n, AI_EXC_COUNT] += 1
                ai[n, AI_RUN_CUR] = h
                ai[n, AI_TICKS_UNLOCKED] += h
        # order changes (lock-independent FSR hops of the order nearest the declared line)
        current_order = order[n]
        if ai[n, AI_ORDER_PREV] != _INT_MIN and current_order != ai[n, AI_ORDER_PREV]:
            ai[n, AI_ORDER_CHANGES] += 1
        ai[n, AI_ORDER_PREV] = current_order
        # wrong line (decided by the kernel against the declared assignment)
        if wrong[n]:
            ai[n, AI_WRONG_TICKS] += h
            if ai[n, AI_WRONG_STATE] == 0:
                ai[n, AI_WRONG_EVENTS] += 1
            ai[n, AI_WRONG_STATE] = 1
        else:
            ai[n, AI_WRONG_STATE] = 0
        # OMA
        af[n, AF_SUM_RELOMA] += reloma[n] * tick_weight
        af[n, AF_SUM_ORACLE] += oracle[n] * tick_weight
        af[n, AF_SUM_ORACLE_UNR] += oracle_unr[n] * tick_weight
        af[n, AF_SUM_PABS] += p_abs[n] * tick_weight
        # expected errors and BER windows
        expected_errors = ber[n] * bits[n]
        af[n, AF_EXP_ERRORS] += expected_errors
        af[n, AF_BITS] += bits[n]
        if ber_window_ticks > 0:
            af[n, AF_WIN_ERRORS] += expected_errors
            af[n, AF_WIN_BITS] += bits[n]
            ai[n, AI_WIN_TICKS] += h
            if ai[n, AI_WIN_TICKS] >= ber_window_ticks:
                ai[n, AI_BER_WINDOWS] += 1
                window_ber = af[n, AF_WIN_ERRORS] / af[n, AF_WIN_BITS] if af[n, AF_WIN_BITS] > 0.0 else 0.0
                if window_ber > af[n, AF_MAX_WIN_BER]:
                    af[n, AF_MAX_WIN_BER] = window_ber
                if window_ber > mpf[MP_BER_LIMIT]:
                    ai[n, AI_BER_OVER] += 1
                af[n, AF_WIN_ERRORS] = 0.0
                af[n, AF_WIN_BITS] = 0.0
                ai[n, AI_WIN_TICKS] = 0
        # integrate heater energy and rail time.
        # measure demanded slew between command latches.
        af[n, AF_HEATER_ENERGY] += p_heater[n] * tick_weight * dt_s
        code = reg[n]
        if code >= code_hi:
            ai[n, AI_SAT_HI] += h
        if code <= code_lo:
            ai[n, AI_SAT_LO] += h
        if code < ai[n, AI_CODE_MIN]:
            ai[n, AI_CODE_MIN] = code
        if code > ai[n, AI_CODE_MAX]:
            ai[n, AI_CODE_MAX] = code
        if popped[n]:
            span = k - ai[n, AI_PREV_POP_TICK]
            if span > 0:
                slew = abs(code - ai[n, AI_PREV_POP_REG]) / (span * dt_s)
                if slew > af[n, AF_PEAK_SLEW]:
                    af[n, AF_PEAK_SLEW] = slew
            ai[n, AI_PREV_POP_REG] = code
            ai[n, AI_PREV_POP_TICK] = k
        if hist_on:
            hist[n, _hist_bin(d, mpf, mpi)] += h
