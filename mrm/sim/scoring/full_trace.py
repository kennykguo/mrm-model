"""Independently calculate ring scores from a full sample at every tick."""
from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from mrm.core.timing import validation_duration_ticks
from .settings import MetricsSpec

from .results import helper_power_decibels, helper_signal_ratio

# independently compute comparable metrics from full per-tick `(T, B, N)` traces.
# repeat lock-state and latch accounting in NumPy without calling the streaming kernel.
# lock_ref_m is a per-tick reference in m, broadcastable to the trace.
# None uses the laser line.
# decimated traces cannot verify short excursions.
def validation_scores_from_full_trace(
    spec: MetricsSpec,  # spec = settings (mixed units) - reference wavelength choice, lock thresholds, error window and histogram settings - type MetricsSpec
    dt_s: float,  # dt_s = dt (s/tick) - time elapsed during one plant tick - type float scalar
    *,
    det_m: ArrayLike,  # det_m = detuning (m) - resonance wavelength minus the declared line wavelength, shape (ticks, worlds, rings) - type ArrayLike
    order: ArrayLike,  # order = order (1) - longitudinal resonance order nearest the assigned line, shape (ticks, worlds, rings) - type ArrayLike
    wrong: ArrayLike,  # wrong = foreign (1) - whether the ring occupies a disallowed laser line, shape (ticks, worlds, rings) - type ArrayLike
    reloma: ArrayLike,  # reloma = modulation (1) - through-port modulation amplitude divided by ring input power, shape (ticks, worlds, rings) - type ArrayLike
    oracle: ArrayLike,  # oracle = optimum (1) - best relative modulation at a stable operating point, shape (ticks, worlds, rings) - type ArrayLike
    oracle_unr: ArrayLike,  # oracle_unr = optimum (1) - best relative modulation across all sampled operating points, shape (ticks, worlds, rings) - type ArrayLike
    p_heater_w: ArrayLike,  # p_heater_w = power (W) - electrical power dissipated in each heater, shape (ticks, worlds, rings) - type ArrayLike
    p_abs_w: ArrayLike,  # p_abs_w = power (W) - optical power absorbed as heat, shape (ticks, worlds, rings) - type ArrayLike
    reg: ArrayLike,  # reg = register (codes) - latched heater command for each ring, shape (ticks, worlds, rings) - type ArrayLike
    popped: ArrayLike,  # popped = latch (1) - whether a queued heater command latched at the starting clock edge, shape (ticks, worlds, rings) - type ArrayLike
    ber: ArrayLike,  # ber = probability (1) - predicted bit error probability for each ring’s assigned line, shape (ticks, worlds, rings) - type ArrayLike
    bits: ArrayLike,  # bits = traffic (bits) - bits sent during the whole step for each ring’s assigned line, shape (ticks, worlds, rings) - type ArrayLike
    code_lo: int,  # code_lo = lower (codes) - smallest allowed heater register - type int scalar
    code_hi: int,  # code_hi = upper (codes) - largest allowed heater register - type int scalar
    reg0: ArrayLike,  # reg0 = initial (codes) - starting heater register, broadcastable to shape (worlds, rings) - type ArrayLike
    k0: int = 0,  # k0 = start (ticks) - absolute clock edge where the scored interval begins - type int scalar
    lock_ref_m: ArrayLike | None = None,  # lock_ref_m = reference (m) - operating detuning broadcastable to shape (ticks, worlds, rings), with zero for the laser line when omitted - type ArrayLike | None
) -> (
    dict[str, Any]  # return = scores (metric units) - independently calculated measurements of shape (worlds, rings), with separate time-above arrays per threshold - type dict[str, Any]
):
    det = np.asarray(det_m, float)
    T, B, N = det.shape
    # Convert the experiment’s picometer lock budget to the meter scale of the recorded trace.
    thr = spec.lock_threshold_pm * 1e-12
    hyst = spec.hysteresis_pm * 1e-12
    # In the absence of an explicit operating reference the laser line defines zero detuning.
    err = det - (0.0 if lock_ref_m is None else np.broadcast_to(np.asarray(lock_ref_m, float), det.shape))
    abs_error = np.abs(err)
    # Reduce the time axis and keep separate optical readings for every world and ring.
    out = {"max_abs_detuning_pm": np.abs(det).max(axis=0) * 1e12, "mean_detuning_pm": det.mean(axis=0) * 1e12,
           "rms_detuning_pm": np.sqrt((det ** 2).mean(axis=0)) * 1e12,
           "max_abs_lock_error_pm": abs_error.max(axis=0) * 1e12,
               "rms_lock_error_pm": np.sqrt((err ** 2).mean(axis=0)) * 1e12}
    out["time_above_s"] = {f"{str(float(t)).removesuffix('.0')}pm": (abs_error > t * 1e-12).sum(axis=0) * dt_s for t in spec.time_above_pm}
    excursions = np.zeros((B, N), np.int64)
    unlocked_ticks = np.zeros((B, N), np.int64)
    run_max = np.zeros((B, N), np.int64)
    first = np.full((B, N), -1, np.int64)
    # A negative tick marks a ring that has never acquired lock within this scored trace.
    last = np.full((B, N), -1, np.int64)
    locked_final = np.zeros((B, N), bool)
    hops = np.zeros((B, N), np.int64)
    # Each device has an independent acquisition history.
    for b in range(B):
        # Coupled rings can still acquire and lose lock at different times.
        for n in range(N):
            locked, ever, run, previous_order = False, False, 0, None
            # Replay consecutive plant endpoints so every entry and exit is visible.
            for t in range(T):
                x = abs_error[t, b, n]
                # The absolute clock includes any unscored startup interval before this trace.
                k = k0 + t
                # Entering the lock band depends on whether the ring has been locked before.
                if not locked:
                    # A first lock uses the full budget. Reentry uses the smaller band set by hysteresis.
                    if x <= (thr if not ever else thr - hyst):
                        locked = True
                        # The trace records the response after the interval, one edge later than its beginning.
                        last[b, n] = k + 1
                        # Keep the first acquisition time even if the ring loses lock later.
                        if not ever:
                            ever = True
                            # The first-lock measurement shares the same end-of-tick convention as relock time.
                            first[b, n] = k + 1
                        else:
                            # A return to lock completes the excursion that immediately preceded it.
                            run_max[b, n] = max(run_max[b, n], run)
                            run = 0
                        # Count a relock on a different order only if this ring previously held an identified order.
                        if previous_order is not None and previous_order != order[t, b, n]:
                            hops[b, n] += 1
                        previous_order = order[t, b, n]
                    # An unlocked ring accumulates excursion duration only after a first acquisition.
                    elif ever:
                        run += 1
                        unlocked_ticks[b, n] += 1
                else:
                    # A locked ring remains locked through equality at the outer threshold.
                    if x > thr:
                        locked = False
                        excursions[b, n] += 1
                        run = 1
                        unlocked_ticks[b, n] += 1
            # A run ending unlocked can contain its longest excursion at the last sample.
            if not locked:
                run_max[b, n] = max(run_max[b, n], run)
            locked_final[b, n] = locked
    out["excursion_count"] = excursions
    # Convert ticks outside the band after acquisition to elapsed seconds.
    out["time_unlocked_s"] = unlocked_ticks * dt_s
    # First entry and sustained final entry are different measurements when a ring briefly loses lock.
    out["excursion_max_s"] = run_max * dt_s
    out["first_lock_s"] = np.where(first >= 0, (first - k0) * dt_s, np.nan)
    out["time_to_lock_s"] = np.where((last >= 0) & locked_final, (last - k0) * dt_s, np.nan)
    out["locked_final"] = locked_final
    out["fsr_hop_events"] = hops
    o = np.asarray(order, np.int64)
    # Adjacent changes of nearest order count regardless of whether the ring held lock.
    out["order_changes"] = (o[1:] != o[:-1]).sum(axis=0).astype(np.int64)
    w = np.asarray(wrong, bool)
    out["wrong_line_s"] = w.sum(axis=0) * dt_s
    entries = w.copy()
    entries[1:] &= ~w[:-1]
    out["wrong_line_events"] = entries.sum(axis=0)
    # A foreign line at the last sample indicates a persistent final misassignment.
    out["wrong_line_final"] = w[-1]
    rel, oracle_values, unrestricted_values = (np.asarray(x, float) for x in (reloma, oracle, oracle_unr))
    out["mean_reloma"] = rel.mean(axis=0)
    out["oma_penalty_db"] = helper_power_decibels(helper_signal_ratio(oracle_values.sum(axis=0), rel.sum(axis=0)))
    out["oma_penalty_unrestricted_db"] = helper_power_decibels(helper_signal_ratio(unrestricted_values.sum(axis=0), rel.sum(axis=0)))
    out["mean_p_abs_w"] = np.asarray(p_abs_w, float).mean(axis=0)
    # Calculate expected errors only where traffic exists so idle ticks with undefined BER add zero.
    bits_sent = np.broadcast_to(np.asarray(bits, float), det.shape)
    expected_errors = np.zeros(det.shape)
    np.multiply(np.asarray(ber, float), bits_sent, where=bits_sent > 0, out=expected_errors)
    out["expected_errors"] = expected_errors.sum(axis=0)
    out["bits"] = bits_sent.sum(axis=0)
    out["ber_mean"] = helper_signal_ratio(out["expected_errors"], out["bits"])
    # Only complete groups of ticks enter a window measurement. Ignore the unfinished group at the end.
    width = validation_duration_ticks(spec.ber_sample_period_s, dt_s, "metrics.ber_sample_period_s")
    # A disabled window has no complete groups. A final partial group contributes only to whole-run totals.
    complete = T // width if width else 0
    out["ber_windows"] = np.full((B, N), complete, dtype=np.int64)
    out["ber_windows_over_limit"] = np.zeros((B, N), dtype=np.int64)
    out["max_window_ber"] = np.full((B, N), np.nan)
    # A largest complete-window BER needs at least one complete group of tick samples.
    if complete:
        dimensions = (complete, width, B, N)
        # Partition time into adjacent, equally long windows and sum their bits and errors separately.
        used_ticks = complete * width
        grouped_errors = expected_errors[:used_ticks].reshape(dimensions).sum(axis=1)
        grouped_bits = bits_sent[:used_ticks].reshape(dimensions).sum(axis=1)
        rates = helper_signal_ratio(grouped_errors, grouped_bits)
        out["ber_windows_over_limit"] = (rates > spec.ber_limit).sum(axis=0)
        # Empty windows have no rate to compare. A window with traffic and missing BER makes the observed peak undefined.
        peak = np.max(np.where(grouped_bits > 0, rates, -np.inf), axis=0)
        out["max_window_ber"] = np.where(peak == -np.inf, np.nan, peak)
    # Integrate heater power over tick duration to obtain dissipated energy in joules.
    out["heater_energy_j"] = np.asarray(p_heater_w, float).sum(axis=0) * dt_s
    registers = np.asarray(reg, np.int64)
    out["heater_sat_s"] = (registers >= code_hi).sum(axis=0) * dt_s
    out["heater_low_rail_s"] = (registers <= code_lo).sum(axis=0) * dt_s
    initial_registers = np.broadcast_to(np.asarray(reg0, np.int64), (B, N))
    out["code_min_used"] = np.minimum(initial_registers, registers.min(axis=0))
    # The initial register also belongs to the commanded range if the first tick changes it.
    out["code_max_used"] = np.maximum(initial_registers, registers.max(axis=0))
    out["heater_range_used_codes"] = out["code_max_used"] - out["code_min_used"]
    peak_slew = np.zeros((B, N))
    latches = np.asarray(popped, bool)
    # Heater command histories are independent across the simulated devices.
    for b in range(B):
        # Each heater has its own starting register and sequence of command latches.
        for n in range(N):
            previous_latch_tick, previous_register = k0, int(initial_registers[b, n])
            # A held register adds no observation to the time between issued commands.
            for t in np.flatnonzero(latches[:, b, n]):
                register = int(registers[t, b, n])
                # Count clock intervals between this latch and the preceding latch of the same ring.
                span = (k0 + t) - previous_latch_tick
                # A coincident pair cannot supply a finite difference over time.
                if span > 0:
                    # Register displacement divided by elapsed seconds gives demanded slew in codes per second.
                    peak_slew[b, n] = max(peak_slew[b, n], abs(register - previous_register) / (span * dt_s))
                # The new latch becomes the reference for the following command even if its code did not change.
                previous_latch_tick, previous_register = k0 + t, register
    out["peak_slew_codes_per_s"] = peak_slew
    # Return the per-ring reference scores so they can be compared with the streaming measurements.
    return out
