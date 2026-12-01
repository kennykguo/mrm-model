# Count lock intervals and integrate heat, light and errors at each tick.
from __future__ import annotations

import math
import numpy as np

from numba import njit

from mrm.sim.scoring.fields import (
    AF_BITS,
    AF_EXP_ERRORS,
    AF_HEATER_ENERGY,
    AF_MAX_ABS_DET,
    AF_MAX_ABS_ERR,
    AF_MAX_WIN_BER,
    AF_MONITOR_MIN_A,
    AF_MONITOR_MAX_A,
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
    MP_COARSE_W,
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
def packing_clear_world_scores(
    k0: int,  # k0 = start (ticks) - absolute clock edge where the scored interval begins - type int scalar
    reg: np.ndarray,  # reg = register (codes) - latched heater command for each ring, shape (rings,) - type np.ndarray
    af: np.ndarray,  # af = totals (mixed units) - per-ring floating-point sums, energies and extrema, shape (rings, real fields) - type np.ndarray
    ai: np.ndarray,  # ai = counters (mixed units) - per-ring clock counts, register history and lock state, shape (rings, integer fields) - type np.ndarray
    hist: np.ndarray,  # hist = counts (ticks) - detuning occupancy in bins for each ring, shape (rings, detuning bins) - type np.ndarray
    runhist: np.ndarray,  # runhist = counts (excursions) - completed excursions by power-of-two tick duration, shape (rings, duration bins) - type np.ndarray
) -> (
    None  # return = None - initialize every accumulator in this bank at the given clock edge - type None
):
    # Each ring tracks its own first lock, transmissions and heater history.
    for n in range(af.shape[0]):
        # Real-valued integrals start at zero at the scoring boundary.
        for j in range(af.shape[1]):
            af[n, j] = 0.0
        # Clear all elapsed-time counters before installing the initial register and clock.
        for j in range(ai.shape[1]):
            ai[n, j] = 0
        # Negative infinity is below every physical error rate. It marks an empty maximum until a complete window carries traffic.
        af[n, AF_MAX_WIN_BER] = -np.inf
        # Opposite infinities make the first measured photocurrent both extremes. A later missing value propagates.
        af[n, AF_MONITOR_MIN_A] = np.inf
        af[n, AF_MONITOR_MAX_A] = -np.inf
        ai[n, AI_FIRST_LOCK] = -1
        ai[n, AI_LAST_LOCK] = -1
        ai[n, AI_ORDER_LOCK] = _INT_MIN
        ai[n, AI_ORDER_PREV] = _INT_MIN
        # The starting register belongs to the heater range even if the controller never latches another value.
        ai[n, AI_CODE_MIN] = reg[n]
        # Include the starting heater code in both extrema even when the first tick changes it.
        ai[n, AI_CODE_MAX] = reg[n]
        ai[n, AI_PREV_POP_REG] = reg[n]
        ai[n, AI_PREV_POP_TICK] = k0
        ai[n, AI_T0] = k0
        # A new run starts with zero dwell time in every detuning bin.
        for j in range(hist.shape[1]):
            hist[n, j] = 0
        # An excursion enters the duration histogram only when lock returns.
        for j in range(runhist.shape[1]):
            runhist[n, j] = 0


# The printed bin edges and compiled histogram must use identical floating-point expressions at boundaries.
@njit(cache=True, inline="always")
def helper_detuning_edge(
    i: int,  # i = index (1) - position of an edge in the saved detuning histogram - type int scalar
    mpf: np.ndarray,  # mpf = settings (mixed units) - real-valued lock budgets and histogram geometry, shape (float settings,) - type np.ndarray
    mpi: np.ndarray,  # mpi = settings (counts) - integer bin counts, heater limits and error window length, shape (integer settings,) - type np.ndarray
) -> (
    float  # return = edge (m) - lower or upper detuning boundary in the saved histogram - type float scalar
):
    # The negative coarse tail follows an underflow bin, so the central fine grid starts one edge later.
    fine_start = 1 + mpi[MPI_NCOARSE]
    fine_stop = fine_start + mpi[MPI_NFINE]
    half_width = mpf[MP_FINE_W]
    # The first bin accepts every detuning below the finite grid.
    if i == 0:
        # Its lower bound is unbounded.
        return -np.inf
    # To the left of the fine grid, count coarse widths backward from its first edge.
    if i < fine_start:
        # Anchor the left tail at minus the fine half-width, exactly as in the exported edges.
        return -half_width - mpf[MP_COARSE_BIN] * (fine_start - i)
    # The rightmost fine boundary belongs to the central grid when constructing the edges.
    if i <= fine_stop:
        # Count fine widths forward from the same left endpoint used in the saved histogram.
        return -half_width + mpf[MP_FINE_BIN] * (i - fine_start)
    # After the fine grid, the upper tail uses coarse widths again.
    if i <= fine_stop + mpi[MPI_NCOARSE]:
        # The last finite edge also serves as the start of overflow.
        return half_width + mpf[MP_COARSE_BIN] * (i - fine_stop)
    return np.inf


# Locate detuning in half-open bins with the same boundary convention as NumPy's histogram.
@njit(cache=True)
def helper_detuning_bin(
    d: float,  # d = detuning (m) - resonance wavelength minus the declared laser wavelength - type float scalar
    mpf: np.ndarray,  # mpf = settings (mixed units) - real-valued lock budgets and histogram geometry, shape (float settings,) - type np.ndarray
    mpi: np.ndarray,  # mpi = settings (counts) - integer bin counts, heater limits and error window length, shape (integer settings,) - type np.ndarray
) -> (
    int  # return = index (1) - bin containing this reading, including underflow or overflow - type int scalar
):
    fine_bins = mpi[MPI_NFINE]
    coarse_bins = mpi[MPI_NCOARSE]
    fine_width = mpf[MP_FINE_W]
    # Count both coarse tails and the fine grid after the underflow bin.
    overflow = 1 + 2 * coarse_bins + fine_bins
    # A reading below the most negative finite edge lies outside the coarse range.
    if d < -mpf[MP_COARSE_W]:
        # The first histogram count collects that entire tail.
        return 0
    # The final finite edge is inclusive on the overflow side.
    if d >= mpf[MP_COARSE_W]:
        # Positive infinity belongs to the upper tail too.
        return overflow
    # For a negative coarse reading, measure the distance back from the left edge of the fine grid.
    if d < -fine_width:
        # The coarse bins run in the opposite direction to distance from that edge.
        candidate = coarse_bins - int(math.floor((-fine_width - d) / mpf[MP_COARSE_BIN]))
    # The central grid resolves changes smaller than one optical linewidth.
    elif d < fine_width:
        # Offset the fine index past underflow and all the negative coarse bins.
        candidate = 1 + coarse_bins + int(math.floor((d + fine_width) / mpf[MP_FINE_BIN]))
    else:
        # The positive coarse tail starts after the last fine bin.
        candidate = 1 + coarse_bins + fine_bins + int(math.floor((d - fine_width) / mpf[MP_COARSE_BIN]))
    # Dividing by a narrow bin can round a value onto the adjacent bin. Compare the actual saved edges.
    if d < helper_detuning_edge(candidate, mpf, mpi):
        return candidate - 1
    # A candidate can also fall one bin too low when the quotient rounds down.
    if d >= helper_detuning_edge(candidate + 1, mpf, mpi):
        # The upper edge belongs to the next bin, including exact equality.
        return candidate + 1
    return candidate


# bin of a run length of n ticks in the log2 histogram — floor(log2 n) (0 for n <= 1), at most N_RUNHIST - 1.
@njit(cache=True)
def helper_excursion_bin(
    n: int,  # n = duration (ticks) - number of ticks in a single post-lock excursion - type int scalar
) -> (
    int  # return = index (1) - duration bin with the final bin also holding longer excursions - type int scalar
):
    j = 0
    # Each right shift removes a factor of two in duration. The last bin collects every longer excursion.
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
def packing_accumulate_world_scores(
    k: int,  # k = start (ticks) - absolute clock edge at the beginning of this integration step - type int scalar
    h: int,  # h = length (ticks) - ticks represented by this endpoint without crossing a measurement-window boundary - type int scalar
    mpf: np.ndarray,  # mpf = settings (mixed units) - real-valued lock budgets and histogram geometry, shape (float settings,) - type np.ndarray
    mpi: np.ndarray,  # mpi = settings (counts) - integer bin counts, heater limits and error window length, shape (integer settings,) - type np.ndarray
    det: np.ndarray,  # det = detuning (m) - resonance wavelength minus the declared line wavelength, shape (rings,) - type np.ndarray
    ref: np.ndarray,  # ref = reference (m) - operating detuning about which lock is assessed, shape (rings,) - type np.ndarray
    order: np.ndarray,  # order = order (1) - longitudinal resonance order nearest the assigned line, shape (rings,) - type np.ndarray
    wrong: np.ndarray,  # wrong = foreign (1) - whether the ring occupies a disallowed laser line, shape (rings,) - type np.ndarray
    reloma: np.ndarray,  # reloma = modulation (1) - through-port modulation amplitude divided by ring input power, shape (rings,) - type np.ndarray
    oracle: np.ndarray,  # oracle = optimum (1) - best relative modulation at a stable operating point, shape (rings,) - type np.ndarray
    oracle_unr: np.ndarray,  # oracle_unr = optimum (1) - best relative modulation across all sampled operating points, shape (rings,) - type np.ndarray
    p_heater: np.ndarray,  # p_heater = power (W) - electrical power dissipated in each heater, shape (rings,) - type np.ndarray
    p_abs: np.ndarray,  # p_abs = power (W) - optical power absorbed as heat, shape (rings,) - type np.ndarray
    reg: np.ndarray,  # reg = register (codes) - latched heater command for each ring, shape (rings,) - type np.ndarray
    popped: np.ndarray,  # popped = latch (1) - whether a queued heater command latched at the starting clock edge, shape (rings,) - type np.ndarray
    ber: np.ndarray,  # ber = probability (1) - predicted bit error probability for each ring’s assigned line, shape (rings,) - type np.ndarray
    bits: np.ndarray,  # bits = traffic (bits) - bits sent during the whole step for each ring’s assigned line, shape (rings,) - type np.ndarray
    af: np.ndarray,  # af = totals (mixed units) - per-ring floating-point sums, energies and extrema, shape (rings, real fields) - type np.ndarray
    ai: np.ndarray,  # ai = counters (mixed units) - per-ring clock counts, register history and lock state, shape (rings, integer fields) - type np.ndarray
    hist: np.ndarray,  # hist = counts (ticks) - detuning occupancy in bins for each ring, shape (rings, detuning bins) - type np.ndarray
    runhist: np.ndarray,  # runhist = counts (excursions) - completed excursions by power-of-two tick duration, shape (rings, duration bins) - type np.ndarray
    monitor_a: np.ndarray | None = None,  # monitor_a = current (A) - photocurrent at this endpoint when supplied, shape (rings,) - type np.ndarray | None
) -> (
    None  # return = None - add this endpoint and its elapsed time to the bank’s ring measurements - type None
):
    dt_s = mpf[MP_DT]
    threshold_m = mpf[MP_THR]
    hysteresis_m = mpf[MP_HYST]
    n_above = mpi[MPI_N_ABOVE]
    hist_on = mpi[MPI_HIST] != 0
    ber_window_ticks = mpi[MPI_BER_WIN]
    # Time at the lower and upper heater limits is counted separately.
    code_lo = mpi[MPI_CODE_LO]
    code_hi = mpi[MPI_CODE_HI]
    tick_weight = float(h)                            # the tick weight of this step
    end_tick = k + h
    # The rings share a clock, while each ring has its own reference and state.
    for n in range(det.shape[0]):
        # Keep extrema on every scored tick, including those that fall outside complete trace windows.
        if monitor_a is not None:
            # Update both bounds from this physical endpoint. A missing reading makes the extrema unknown.
            af[n, AF_MONITOR_MIN_A] = np.minimum(af[n, AF_MONITOR_MIN_A], monitor_a[n])
            af[n, AF_MONITOR_MAX_A] = np.maximum(af[n, AF_MONITOR_MAX_A], monitor_a[n])
        d = det[n]
        # Peak detuning measures distance from the laser regardless of which side the resonance occupies.
        abs_d = abs(d)
        ai[n, AI_TICKS] += h
        af[n, AF_SUM_DET] += d * tick_weight
        af[n, AF_SUM_DET2] += d * d * tick_weight
        # Keep the largest detuning observed at any endpoint since scoring started.
        if abs_d > af[n, AF_MAX_ABS_DET]:
            af[n, AF_MAX_ABS_DET] = abs_d
        err = d - ref[n]                     # lock error about the lock reference
        abs_err = abs(err)
        af[n, AF_SUM_ERR2] += err * err * tick_weight
        # This peak uses the operating reference, which may be displaced from the laser.
        if abs_err > af[n, AF_MAX_ABS_ERR]:
            af[n, AF_MAX_ABS_ERR] = abs_err
        # A run can ask how long the same ring exceeded several different error budgets.
        for i in range(n_above):
            # Equality lies inside a stated error budget.
            if abs_err > mpf[MP_ABOVE0 + i]:
                # The endpoint represents h plant ticks with this classification.
                ai[n, AI_ABOVE0 + i] += h
        # use separate entry and exit thresholds to prevent lock-state chatter.
        # count excursions only after this ring has acquired lock at least once.
        if ai[n, AI_LOCKED] == 0:
            # A first acquisition may enter anywhere in budget. Relocking requires moving farther inside by the hysteresis width.
            entry_threshold_m = threshold_m if ai[n, AI_EVER_LOCKED] == 0 else threshold_m - hysteresis_m
            # Record the clock edge where the measurement enters the applicable band.
            if abs_err <= entry_threshold_m:
                ai[n, AI_LOCKED] = 1
                ai[n, AI_LAST_LOCK] = end_tick
                # Preserve the first acquisition separately from later returns to lock.
                if ai[n, AI_EVER_LOCKED] == 0:
                    ai[n, AI_EVER_LOCKED] = 1
                    ai[n, AI_FIRST_LOCK] = end_tick
                else:
                    # Returning to lock closes the preceding excursion and makes its total duration known.
                    excursion_ticks = ai[n, AI_RUN_CUR]
                    # Keep the longest completed excursion seen during scoring.
                    if excursion_ticks > ai[n, AI_RUN_MAX]:
                        ai[n, AI_RUN_MAX] = excursion_ticks
                    runhist[n, helper_excursion_bin(excursion_ticks)] += 1
                    ai[n, AI_RUN_CUR] = 0
                previous_lock_order = ai[n, AI_ORDER_LOCK]
                # A hop on relock needs both an earlier locked order and a different current order.
                if previous_lock_order != _INT_MIN and previous_lock_order != order[n]:
                    ai[n, AI_FSR_HOPS] += 1
                ai[n, AI_ORDER_LOCK] = order[n]
            # Startup time before the first lock is excluded from excursion duration.
            elif ai[n, AI_EVER_LOCKED] != 0:
                ai[n, AI_RUN_CUR] += h
                ai[n, AI_TICKS_UNLOCKED] += h
        else:
            # Crossing the outer threshold starts a new excursion at this endpoint.
            if abs_err > threshold_m:
                ai[n, AI_LOCKED] = 0
                ai[n, AI_EXC_COUNT] += 1
                ai[n, AI_RUN_CUR] = h
                ai[n, AI_TICKS_UNLOCKED] += h
        # order changes (lock-independent FSR hops of the order nearest the declared line)
        current_order = order[n]
        # A change of nearest order counts even while the ring has never acquired lock.
        if ai[n, AI_ORDER_PREV] != _INT_MIN and current_order != ai[n, AI_ORDER_PREV]:
            ai[n, AI_ORDER_CHANGES] += 1
        ai[n, AI_ORDER_PREV] = current_order
        # wrong line (decided by the kernel against the declared assignment)
        if wrong[n]:
            ai[n, AI_WRONG_TICKS] += h
            # Consecutive ticks on a foreign line belong to one event.
            if ai[n, AI_WRONG_STATE] == 0:
                ai[n, AI_WRONG_EVENTS] += 1
            ai[n, AI_WRONG_STATE] = 1
        else:
            # A return to an allowed assignment ends the event and permits another entry to be counted.
            ai[n, AI_WRONG_STATE] = 0
        # OMA
        # Use the same time weights for the measured and achievable optical contrast.
        af[n, AF_SUM_RELOMA] += reloma[n] * tick_weight
        af[n, AF_SUM_ORACLE] += oracle[n] * tick_weight
        af[n, AF_SUM_ORACLE_UNR] += oracle_unr[n] * tick_weight
        af[n, AF_SUM_PABS] += p_abs[n] * tick_weight
        # expected errors and BER windows
        # No bits were exposed to error during an idle tick, even when the hypothetical BER is undefined.
        expected_errors = ber[n] * bits[n] if bits[n] > 0 else 0.0
        af[n, AF_EXP_ERRORS] += expected_errors
        af[n, AF_BITS] += bits[n]
        # A zero observation period disables window scores while preserving totals over the run.
        if ber_window_ticks > 0:
            af[n, AF_WIN_ERRORS] += expected_errors
            af[n, AF_WIN_BITS] += bits[n]
            ai[n, AI_WIN_TICKS] += h
            # The scheduler ends a step at the window edge so the accumulated bits belong to exactly one window.
            if ai[n, AI_WIN_TICKS] >= ber_window_ticks:
                ai[n, AI_BER_WINDOWS] += 1
                # An elapsed window with no transmitted bits has no defined bit error fraction.
                if af[n, AF_WIN_BITS] > 0:
                    # Divide total expected errors by total transmitted bits so busy ticks carry proportional weight.
                    window_ber = af[n, AF_WIN_ERRORS] / af[n, AF_WIN_BITS]
                    # An undefined rate with real traffic makes the peak unknowable even if another window was measured.
                    af[n, AF_MAX_WIN_BER] = np.maximum(af[n, AF_MAX_WIN_BER], window_ber)
                    # Only windows strictly above the experiment’s allowed probability count as failures.
                    if window_ber > mpf[MP_BER_LIMIT]:
                        ai[n, AI_BER_OVER] += 1
                af[n, AF_WIN_ERRORS] = 0.0
                af[n, AF_WIN_BITS] = 0.0
                ai[n, AI_WIN_TICKS] = 0
        # integrate heater energy and rail time.
        # measure demanded slew between command latches.
        af[n, AF_HEATER_ENERGY] += p_heater[n] * tick_weight * dt_s
        code = reg[n]
        # Count every tick for which no larger heater command is available.
        if code >= code_hi:
            ai[n, AI_SAT_HI] += h
        # Count the lower rail independently because a heating-only actuator can also run out of downward range.
        if code <= code_lo:
            ai[n, AI_SAT_LO] += h
        # A lower latched register extends the range the controller actually requested.
        if code < ai[n, AI_CODE_MIN]:
            ai[n, AI_CODE_MIN] = code
        # Keep the matching upper endpoint of that commanded range.
        if code > ai[n, AI_CODE_MAX]:
            ai[n, AI_CODE_MAX] = code
        # Slew describes changes between register latches, so a held register contributes no new sample.
        if popped[n]:
            # Use elapsed time since the last command actually latched.
            span = k - ai[n, AI_PREV_POP_TICK]
            # A simultaneous latch supplies no positive interval for a rate measurement.
            if span > 0:
                # Divide code distance by seconds between latches to obtain demanded codes per second.
                slew = abs(code - ai[n, AI_PREV_POP_REG]) / (span * dt_s)
                # Retain the steepest demand over the scored interval.
                if slew > af[n, AF_PEAK_SLEW]:
                    af[n, AF_PEAK_SLEW] = slew
            ai[n, AI_PREV_POP_REG] = code
            ai[n, AI_PREV_POP_TICK] = k
        # An absent detuning has no location on the histogram axis.
        if hist_on and not np.isnan(d):
            hist[n, helper_detuning_bin(d, mpf, mpi)] += h
