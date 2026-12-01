# measure lock behavior and link performance while the simulation runs.
# `metrics_tick_row` updates fixed-size accumulators for one world's rings.
# `summarize` converts them to saved run metrics.
# `MetricsSpec` defines thresholds and references.
# `metrics_from_trace` independently checks the streaming results using full per-tick traces.
# detuning means resonance wavelength minus declared laser wavelength, positive on the red side.
# lock error subtracts a chosen operating-point reference.
# keep those quantities distinct because a useful modulation point can sit hundreds of pm from the laser while its lock error stays near zero.
# streaming preserves short lock excursions without storing every sample.
# full traces for 256 worlds, eight rings, ten signals, and one second at 1 us would use about 164 GB.
# optional `RecordSpec` windows retain selected means, extrema, or last values.
# `envelope` pairs minima and maxima to retain spikes.
# the kernels update arrays in place.
# an automatic h-tick step weights its end-of-step values by h.
# fixed stepping has h equal to one.
# accumulator and Truth indices below are shared with the compiled kernel and saved outputs.
from __future__ import annotations

from typing import Any

import numpy as np

from mrm.sim.scoring.accumulate import (
    metrics_reset_row,
    metrics_tick_row,
)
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
    N_ABOVE_MAX,
    N_RUNHIST,
    N_TR,
    NAF,
    NAI,
    NMP_F,
    NMP_I,
    TR,
    TRUTH_FIELDS,
)
from mrm.sim.scoring.records import (
    _REC_DECIMATION,
    _REC_FIELD,
    _REC_SAMPLES,
    REDUCERS,
    RecordSet,
    RecordSpec,
    assembly_record_envelope,
    packing_record_step,
)
from mrm.sim.scoring.settings import (
    LOCK_REFERENCES,
    MetricsSpec,
    MetricsState,
)

__all__ = [
    'AF_BITS',
    'AF_EXP_ERRORS',
    'AF_HEATER_ENERGY',
    'AF_MAX_ABS_DET',
    'AF_MAX_ABS_ERR',
    'AF_MAX_WIN_BER',
    'AF_PEAK_SLEW',
    'AF_SUM_DET',
    'AF_SUM_DET2',
    'AF_SUM_ERR2',
    'AF_SUM_ORACLE',
    'AF_SUM_ORACLE_UNR',
    'AF_SUM_PABS',
    'AF_SUM_RELOMA',
    'AF_WIN_BITS',
    'AF_WIN_ERRORS',
    'AI_ABOVE0',
    'AI_BER_OVER',
    'AI_BER_WINDOWS',
    'AI_CODE_MAX',
    'AI_CODE_MIN',
    'AI_EVER_LOCKED',
    'AI_EXC_COUNT',
    'AI_FIRST_LOCK',
    'AI_FSR_HOPS',
    'AI_LAST_LOCK',
    'AI_LOCKED',
    'AI_ORDER_CHANGES',
    'AI_ORDER_LOCK',
    'AI_ORDER_PREV',
    'AI_PREV_POP_REG',
    'AI_PREV_POP_TICK',
    'AI_RUN_CUR',
    'AI_RUN_MAX',
    'AI_SAT_HI',
    'AI_SAT_LO',
    'AI_T0',
    'AI_TICKS',
    'AI_TICKS_UNLOCKED',
    'AI_WIN_TICKS',
    'AI_WRONG_EVENTS',
    'AI_WRONG_STATE',
    'AI_WRONG_TICKS',
    'LOCK_REFERENCES',
    'MPI_BER_WIN',
    'MPI_CODE_HI',
    'MPI_CODE_LO',
    'MPI_HIST',
    'MPI_NCOARSE',
    'MPI_NFINE',
    'MPI_N_ABOVE',
    'MP_ABOVE0',
    'MP_BER_LIMIT',
    'MP_COARSE_BIN',
    'MP_COARSE_W',
    'MP_DT',
    'MP_FINE_BIN',
    'MP_FINE_W',
    'MP_HYST',
    'MP_THR',
    'MetricsSpec',
    'MetricsState',
    'NAF',
    'NAI',
    'NMP_F',
    'NMP_I',
    'N_ABOVE_MAX',
    'N_RUNHIST',
    'N_TR',
    'REDUCERS',
    'RecordSet',
    'RecordSpec',
    'TR',
    'TRUTH_FIELDS',
    '_REC_DECIMATION',
    '_REC_FIELD',
    '_REC_SAMPLES',
    'assembly_record_envelope',
    'metrics_from_trace',
    'metrics_reset_row',
    'metrics_tick_row',
    'packing_record_step',
    'summarize',
]


# summary
# a / b as float arrays, without divide warnings (x / 0 gives inf or nan).
def _ratio(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(a, float) / np.asarray(b, float)


# 10 log10(x), without divide warnings.
def _db(x):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10.0 * np.log10(x)


# convert streaming accumulators to per-ring and world-level run metrics.
# per-ring arrays have shape `(B, N)`.
# world summaries reduce across rings.
# detuning metrics describe distance from the laser.
# lock-error metrics describe distance from the selected operating reference.
# first_lock_s is the first entry.
# time_to_lock_s starts the locked interval still active at the end, or is NaN if unlocked.
# times are relative to scoring reset.
# include any unfinished excursion when reporting its maximum length.
# completed-excursion histograms remain counts of completed runs.
# OMA penalty is `10*log10(sum_oracle / sum_reloma)`.
# mean BER uses total expected errors divided by total bits.
# heater energy integrates power over time.
# peak slew is requested register change per time between controller latches, not a hardware slew limit.
# retain all metric keys for saved-file compatibility.
# k_now is accepted but unused.
def summarize(state: MetricsState, *, k_now: int | None = None) -> dict[str, Any]:
    af, ai, dt, spec = state.af, state.ai, state.dt_s, state.spec
    ticks = ai[:, :, AI_TICKS].astype(float)
    nonzero_ticks = np.where(ticks > 0, ticks, np.nan)
    t0 = ai[:, :, AI_T0]
    out: dict[str, Any] = {}
    out["duration_s"] = ticks * dt
    out["max_abs_detuning_pm"] = af[:, :, AF_MAX_ABS_DET] * 1e12
    out["mean_detuning_pm"] = _ratio(af[:, :, AF_SUM_DET], nonzero_ticks) * 1e12
    out["rms_detuning_pm"] = np.sqrt(_ratio(af[:, :, AF_SUM_DET2], nonzero_ticks)) * 1e12
    out["max_abs_lock_error_pm"] = af[:, :, AF_MAX_ABS_ERR] * 1e12
    out["rms_lock_error_pm"] = np.sqrt(_ratio(af[:, :, AF_SUM_ERR2], nonzero_ticks)) * 1e12
    if state.ref is not None:
        out["lock_reference_pm"] = state.ref * 1e12
    out["time_above_s"] = {f"{t:g}pm": ai[:, :, AI_ABOVE0 + i] * dt for i, t in enumerate(spec.time_above_pm)}
    out["locked_final"] = ai[:, :, AI_LOCKED].astype(bool)
    out["ever_locked"] = ai[:, :, AI_EVER_LOCKED].astype(bool)
    out["excursion_count"] = ai[:, :, AI_EXC_COUNT].copy()
    run_max = np.maximum(ai[:, :, AI_RUN_MAX], np.where(ai[:, :, AI_LOCKED] == 0, ai[:, :, AI_RUN_CUR], 0))
    out["excursion_max_s"] = run_max * dt
    out["time_unlocked_s"] = ai[:, :, AI_TICKS_UNLOCKED] * dt
    out["excursion_run_hist_log2"] = state.runhist.copy()
    first_lock_tick = ai[:, :, AI_FIRST_LOCK]
    last_lock_tick = ai[:, :, AI_LAST_LOCK]
    out["first_lock_s"] = np.where(first_lock_tick >= 0, (first_lock_tick - t0) * dt, np.nan)
    out["time_to_lock_s"] = np.where((last_lock_tick >= 0) & (ai[:, :, AI_LOCKED] == 1), (last_lock_tick - t0) * dt,
        np.nan)
    out["wrong_line_s"] = ai[:, :, AI_WRONG_TICKS] * dt
    out["wrong_line_events"] = ai[:, :, AI_WRONG_EVENTS].copy()
    out["wrong_line_final"] = ai[:, :, AI_WRONG_STATE].astype(bool)
    out["fsr_hop_events"] = ai[:, :, AI_FSR_HOPS].copy()
    out["order_changes"] = ai[:, :, AI_ORDER_CHANGES].copy()
    reloma_sum, oracle_sum, unrestricted_sum = af[:, :, AF_SUM_RELOMA], af[:, :, AF_SUM_ORACLE], af[:, :,
        AF_SUM_ORACLE_UNR]
    out["mean_reloma"] = _ratio(reloma_sum, nonzero_ticks)
    out["mean_reloma_db"] = _db(_ratio(reloma_sum, nonzero_ticks))
    out["oracle_reloma_db"] = _db(_ratio(oracle_sum, nonzero_ticks))
    out["oracle_reloma_unrestricted_db"] = _db(_ratio(unrestricted_sum, nonzero_ticks))
    out["oma_penalty_db"] = _db(_ratio(oracle_sum, reloma_sum))
    out["oma_penalty_unrestricted_db"] = _db(_ratio(unrestricted_sum, reloma_sum))
    out["mean_p_abs_w"] = _ratio(af[:, :, AF_SUM_PABS], nonzero_ticks)
    bits = af[:, :, AF_BITS]
    out["expected_errors"] = af[:, :, AF_EXP_ERRORS].copy()
    out["bits"] = bits.copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        out["ber_mean"] = np.where(bits > 0, af[:, :, AF_EXP_ERRORS] / bits, np.nan)
    out["ber_windows"] = ai[:, :, AI_BER_WINDOWS].copy()
    out["ber_windows_over_limit"] = ai[:, :, AI_BER_OVER].copy()
    out["max_window_ber"] = af[:, :, AF_MAX_WIN_BER].copy()
    out["heater_energy_j"] = af[:, :, AF_HEATER_ENERGY].copy()
    out["heater_sat_s"] = ai[:, :, AI_SAT_HI] * dt
    out["heater_low_rail_s"] = ai[:, :, AI_SAT_LO] * dt
    out["peak_slew_codes_per_s"] = af[:, :, AF_PEAK_SLEW].copy()
    out["code_min_used"] = ai[:, :, AI_CODE_MIN].copy()
    out["code_max_used"] = ai[:, :, AI_CODE_MAX].copy()
    out["heater_range_used_codes"] = ai[:, :, AI_CODE_MAX] - ai[:, :, AI_CODE_MIN]
    if state.hist_edges_m is not None:
        out["detuning_histogram"] = {"edges_pm": state.hist_edges_m * 1e12, "counts": state.hist.copy()}
    out["world"] = {
        "max_abs_detuning_pm": out["max_abs_detuning_pm"].max(axis=1),
        "wrong_line_events": out["wrong_line_events"].sum(axis=1),
        "fsr_hop_events": out["fsr_hop_events"].sum(axis=1),
        "order_changes": out["order_changes"].sum(axis=1),
        "heater_range_used_codes": out["heater_range_used_codes"].max(axis=1),
        "integrated_errors": out["expected_errors"].sum(axis=1),
        "excursion_count": out["excursion_count"].sum(axis=1),
        "time_unlocked_s": out["time_unlocked_s"].sum(axis=1),
    }
    out["settings"] = {"lock_threshold_pm": spec.lock_threshold_pm, "hysteresis_pm": spec.hysteresis_pm,
                       "ber_sample_period_s": spec.ber_sample_period_s, "ber_limit": spec.ber_limit,
                       "allowed_assignments": spec.allowed_assignments,
                       "wrong_line_window_fwhm": spec.wrong_line_window_fwhm,
                       "reloma_definition": spec.reloma_definition, "lock_reference": spec.lock_reference}
    return out


# independently compute comparable metrics from full per-tick `(T, B, N)` traces.
# repeat lock-state and latch accounting in NumPy without calling the streaming kernel.
# lock_ref_m is a per-tick reference in m, broadcastable to the trace.
# None uses the laser line.
# decimated traces cannot verify short excursions.
def metrics_from_trace(spec: MetricsSpec, dt_s: float, *, det_m, order, wrong, reloma, oracle, oracle_unr,
                       p_heater_w, p_abs_w, reg, popped, ber, bits, code_lo: int, code_hi: int,
                       reg0, k0: int = 0, lock_ref_m=None) -> dict[str, np.ndarray]:
    det = np.asarray(det_m, float)
    T, B, N = det.shape
    thr = spec.lock_threshold_pm * 1e-12
    hyst = spec.hysteresis_pm * 1e-12
    err = det - (0.0 if lock_ref_m is None else np.broadcast_to(np.asarray(lock_ref_m, float), det.shape))
    abs_error = np.abs(err)
    out = {"max_abs_detuning_pm": np.abs(det).max(axis=0) * 1e12, "mean_detuning_pm": det.mean(axis=0) * 1e12,
           "rms_detuning_pm": np.sqrt((det ** 2).mean(axis=0)) * 1e12,
           "max_abs_lock_error_pm": abs_error.max(axis=0) * 1e12,
               "rms_lock_error_pm": np.sqrt((err ** 2).mean(axis=0)) * 1e12}
    out["time_above_s"] = {f"{t:g}pm": (abs_error > t * 1e-12).sum(axis=0) * dt_s for t in spec.time_above_pm}
    excursions = np.zeros((B, N), np.int64)
    unlocked_ticks = np.zeros((B, N), np.int64)
    run_max = np.zeros((B, N), np.int64)
    first = np.full((B, N), -1, np.int64)
    last = np.full((B, N), -1, np.int64)
    locked_final = np.zeros((B, N), bool)
    hops = np.zeros((B, N), np.int64)
    for b in range(B):
        for n in range(N):
            locked, ever, run, previous_order = False, False, 0, None
            for t in range(T):
                x = abs_error[t, b, n]
                k = k0 + t
                if not locked:
                    if x <= (thr if not ever else thr - hyst):
                        locked = True
                        last[b, n] = k + 1
                        if not ever:
                            ever = True
                            first[b, n] = k + 1
                        else:
                            run_max[b, n] = max(run_max[b, n], run)
                            run = 0
                        if previous_order is not None and previous_order != order[t, b, n]:
                            hops[b, n] += 1
                        previous_order = order[t, b, n]
                    elif ever:
                        run += 1
                        unlocked_ticks[b, n] += 1
                else:
                    if x > thr:
                        locked = False
                        excursions[b, n] += 1
                        run = 1
                        unlocked_ticks[b, n] += 1
            if not locked:
                run_max[b, n] = max(run_max[b, n], run)
            locked_final[b, n] = locked
    out["excursion_count"] = excursions
    out["time_unlocked_s"] = unlocked_ticks * dt_s
    out["excursion_max_s"] = run_max * dt_s
    out["first_lock_s"] = np.where(first >= 0, (first - k0) * dt_s, np.nan)
    out["time_to_lock_s"] = np.where((last >= 0) & locked_final, (last - k0) * dt_s, np.nan)
    out["locked_final"] = locked_final
    out["fsr_hop_events"] = hops
    o = np.asarray(order, np.int64)
    out["order_changes"] = (o[1:] != o[:-1]).sum(axis=0).astype(np.int64)
    w = np.asarray(wrong, bool)
    out["wrong_line_s"] = w.sum(axis=0) * dt_s
    entries = w.copy()
    entries[1:] &= ~w[:-1]
    out["wrong_line_events"] = entries.sum(axis=0)
    out["wrong_line_final"] = w[-1]
    rel, oracle_values, unrestricted_values = (np.asarray(x, float) for x in (reloma, oracle, oracle_unr))
    out["mean_reloma"] = rel.mean(axis=0)
    out["oma_penalty_db"] = _db(_ratio(oracle_values.sum(axis=0), rel.sum(axis=0)))
    out["oma_penalty_unrestricted_db"] = _db(_ratio(unrestricted_values.sum(axis=0), rel.sum(axis=0)))
    out["mean_p_abs_w"] = np.asarray(p_abs_w, float).mean(axis=0)
    expected_errors = np.asarray(ber, float) * np.asarray(bits, float)
    out["expected_errors"] = expected_errors.sum(axis=0)
    out["heater_energy_j"] = np.asarray(p_heater_w, float).sum(axis=0) * dt_s
    registers = np.asarray(reg, np.int64)
    out["heater_sat_s"] = (registers >= code_hi).sum(axis=0) * dt_s
    out["heater_low_rail_s"] = (registers <= code_lo).sum(axis=0) * dt_s
    out["code_min_used"] = registers.min(axis=0)
    out["code_max_used"] = registers.max(axis=0)
    out["heater_range_used_codes"] = registers.max(axis=0) - registers.min(axis=0)
    peak_slew = np.zeros((B, N))
    latches = np.asarray(popped, bool)
    initial_registers = np.asarray(reg0, np.int64)
    for b in range(B):
        for n in range(N):
            previous_latch_tick, previous_register = k0, int(initial_registers[b, n])
            for t in np.flatnonzero(latches[:, b, n]):
                register = int(registers[t, b, n])
                span = (k0 + t) - previous_latch_tick
                if span > 0:
                    peak_slew[b, n] = max(peak_slew[b, n], abs(register - previous_register) / (span * dt_s))
                previous_latch_tick, previous_register = k0 + t, register
    out["peak_slew_codes_per_s"] = peak_slew
    return out
