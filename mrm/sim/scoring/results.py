"""Read the counters accumulated during scoring as per-ring measurements in physical units."""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from .settings import MetricsState
from .fields import (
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
    AI_RUN_CUR,
    AI_RUN_MAX,
    AI_SAT_HI,
    AI_SAT_LO,
    AI_T0,
    AI_TICKS,
    AI_TICKS_UNLOCKED,
    AI_WRONG_EVENTS,
    AI_WRONG_STATE,
    AI_WRONG_TICKS,
)

from typing import Any

# summary
# a / b as float arrays, without divide warnings (x / 0 gives inf or nan).
def helper_signal_ratio(
    a: ArrayLike,  # a = numerator (ratio units) - scalar or array of signal or error totals, shape broadcastable to the divisor - type ArrayLike
    b: ArrayLike,  # b = denominator (ratio units) - scalar or array of reference or traffic totals, shape broadcastable to the numerator - type ArrayLike
) -> (
    np.ndarray | np.floating  # return = ratio (quotient units) - elementwise quotient with the broadcast input shape, scalar for scalar inputs - type np.ndarray | np.floating
):
    # A missing optical reference or no transmitted traffic can legitimately produce an undefined ratio.
    with np.errstate(divide="ignore", invalid="ignore"):
        # Divide elementwise, preserving infinity for a positive numerator over zero and NaN for zero over zero.
        return np.asarray(a, float) / np.asarray(b, float)


# 10 log10(x), without divide warnings.
def helper_power_decibels(
    x: ArrayLike,  # x = ratio (1) - linear optical power ratio, scalar or array of arbitrary shape - type ArrayLike
) -> (
    np.ndarray | np.floating  # return = level (dB) - power ratio in decibels with the input shape, scalar for a scalar input - type np.ndarray | np.floating
):
    # An extinguished optical signal can reach zero power.
    with np.errstate(divide="ignore", invalid="ignore"):
        # Power ratios use ten times the base-ten logarithm. Zero power yields minus infinity in decibels.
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
def packing_run_scores(
    state: MetricsState,  # state = state (mixed units) - counters, sums and clock of the scored banks - type MetricsState
    *,
    k_now: int | None = None,  # k_now = edge (ticks) - optional caller clock retained for compatibility, elapsed time comes from scored tick counts - type int | None
) -> (
    dict[str, Any]  # return = scores (metric units) - per-ring results, per-world reductions, histogram data and their measurement settings - type dict[str, Any]
):
    af, ai, dt, spec = state.af, state.ai, state.dt_s, state.spec
    ticks = ai[:, :, AI_TICKS].astype(float)
    nonzero_ticks = np.where(ticks > 0, ticks, np.nan)
    t0 = ai[:, :, AI_T0]
    out: dict[str, Any] = {}
    # Score duration is the number of included plant ticks multiplied by their duration.
    out["duration_s"] = ticks * dt
    # Convert the wavelength accumulators from meters to the picometers used in the run report.
    out["max_abs_detuning_pm"] = af[:, :, AF_MAX_ABS_DET] * 1e12
    out["mean_detuning_pm"] = helper_signal_ratio(af[:, :, AF_SUM_DET], nonzero_ticks) * 1e12
    out["rms_detuning_pm"] = np.sqrt(helper_signal_ratio(af[:, :, AF_SUM_DET2], nonzero_ticks)) * 1e12
    out["max_abs_lock_error_pm"] = af[:, :, AF_MAX_ABS_ERR] * 1e12
    out["rms_lock_error_pm"] = np.sqrt(helper_signal_ratio(af[:, :, AF_SUM_ERR2], nonzero_ticks)) * 1e12
    # A saved reference allows a reader to distinguish resonance detuning from lock error.
    if state.ref is not None:
        # The stored reference is the final operating-point detuning for each ring.
        out["lock_reference_pm"] = state.ref * 1e12
    # Preserve enough digits in each threshold label to distinguish neighboring requested error budgets.
    out["time_above_s"] = {f"{str(float(t)).removesuffix('.0')}pm": ai[:, :, AI_ABOVE0 + i] * dt for i, t in enumerate(spec.time_above_pm)}
    out["locked_final"] = ai[:, :, AI_LOCKED].astype(bool)
    out["ever_locked"] = ai[:, :, AI_EVER_LOCKED].astype(bool)
    out["excursion_count"] = ai[:, :, AI_EXC_COUNT].copy()
    run_max = np.maximum(ai[:, :, AI_RUN_MAX], np.where(ai[:, :, AI_LOCKED] == 0, ai[:, :, AI_RUN_CUR], 0))
    out["excursion_max_s"] = run_max * dt
    # Sum time outside the hysteretic band only after the first lock. Startup time is excluded.
    out["time_unlocked_s"] = ai[:, :, AI_TICKS_UNLOCKED] * dt
    out["excursion_run_hist_log2"] = state.runhist.copy()
    first_lock_tick = ai[:, :, AI_FIRST_LOCK]
    last_lock_tick = ai[:, :, AI_LAST_LOCK]
    out["first_lock_s"] = np.where(first_lock_tick >= 0, (first_lock_tick - t0) * dt, np.nan)
    out["time_to_lock_s"] = np.where((last_lock_tick >= 0) & (ai[:, :, AI_LOCKED] == 1), (last_lock_tick - t0) * dt,
        np.nan)
    # Foreign-line dwell time and entry count answer different questions about misrouting.
    out["wrong_line_s"] = ai[:, :, AI_WRONG_TICKS] * dt
    out["wrong_line_events"] = ai[:, :, AI_WRONG_EVENTS].copy()
    out["wrong_line_final"] = ai[:, :, AI_WRONG_STATE].astype(bool)
    out["fsr_hop_events"] = ai[:, :, AI_FSR_HOPS].copy()
    out["order_changes"] = ai[:, :, AI_ORDER_CHANGES].copy()
    reloma_sum, oracle_sum, unrestricted_sum = af[:, :, AF_SUM_RELOMA], af[:, :, AF_SUM_ORACLE], af[:, :,
        AF_SUM_ORACLE_UNR]
    # Average optical contrast on its linear power scale before converting to decibels.
    out["mean_reloma"] = helper_signal_ratio(reloma_sum, nonzero_ticks)
    out["mean_reloma_db"] = helper_power_decibels(helper_signal_ratio(reloma_sum, nonzero_ticks))
    out["oracle_reloma_db"] = helper_power_decibels(helper_signal_ratio(oracle_sum, nonzero_ticks))
    out["oracle_reloma_unrestricted_db"] = helper_power_decibels(helper_signal_ratio(unrestricted_sum, nonzero_ticks))
    out["oma_penalty_db"] = helper_power_decibels(helper_signal_ratio(oracle_sum, reloma_sum))
    out["oma_penalty_unrestricted_db"] = helper_power_decibels(helper_signal_ratio(unrestricted_sum, reloma_sum))
    # Absorbed optical power is a time mean. Bit errors instead accumulate in proportion to traffic.
    out["mean_p_abs_w"] = helper_signal_ratio(af[:, :, AF_SUM_PABS], nonzero_ticks)
    bits = af[:, :, AF_BITS]
    out["expected_errors"] = af[:, :, AF_EXP_ERRORS].copy()
    out["bits"] = bits.copy()
    # No observed traffic leaves a predicted error fraction undefined.
    with np.errstate(divide="ignore", invalid="ignore"):
        # The bit-weighted rate includes every transmitted bit, even in an unfinished last window.
        out["ber_mean"] = np.where(bits > 0, af[:, :, AF_EXP_ERRORS] / bits, np.nan)
    out["ber_windows"] = ai[:, :, AI_BER_WINDOWS].copy()
    # The number of completed windows can be zero. The largest window BER then has no value.
    out["ber_windows_over_limit"] = ai[:, :, AI_BER_OVER].copy()
    window_peak = af[:, :, AF_MAX_WIN_BER]
    # The empty-maximum sentinel means no complete window contained traffic. Keep any undefined observed rates missing too.
    out["max_window_ber"] = np.where((ai[:, :, AI_BER_WINDOWS] > 0) & (window_peak != -np.inf), window_peak, np.nan)
    out["heater_energy_j"] = af[:, :, AF_HEATER_ENERGY].copy()
    # Each tick spent at a heater rail contributes one clock interval.
    out["heater_sat_s"] = ai[:, :, AI_SAT_HI] * dt
    out["heater_low_rail_s"] = ai[:, :, AI_SAT_LO] * dt
    out["peak_slew_codes_per_s"] = af[:, :, AF_PEAK_SLEW].copy()
    # Include the starting register when reporting the range of demanded heater codes.
    out["code_min_used"] = ai[:, :, AI_CODE_MIN].copy()
    out["code_max_used"] = ai[:, :, AI_CODE_MAX].copy()
    out["heater_range_used_codes"] = ai[:, :, AI_CODE_MAX] - ai[:, :, AI_CODE_MIN]
    # Runs that enabled the histogram have both physical edges and bin counts.
    if state.hist_edges_m is not None:
        # The saved horizontal axis is in picometers and the ordinate counts plant ticks.
        out["detuning_histogram"] = {"edges_pm": state.hist_edges_m * 1e12, "counts": state.hist.copy()}
    # A world is a bank of rings. Independent event counts and ring-seconds add across that bank.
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
    # Save the measurement definitions alongside the numbers so another reader can reconstruct each score.
    return out
