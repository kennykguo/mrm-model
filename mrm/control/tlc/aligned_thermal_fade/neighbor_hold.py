# Use a fitted adjacent ring's command to guide heater power during monitor loss.

from collections import deque

import numpy as np

from ..core.common import Mode


def _fit_neighbors(history, ring):
    """Fit a local heating relation only from preceding valid tracking commands."""
    samples = np.asarray(history)
    if len(samples) < 100:
        return None
    neighbors = np.flatnonzero(np.abs(np.arange(samples.shape[1]) - ring) == 1)
    best = None
    for neighbor in neighbors:
        x = samples[:, neighbor]
        y = samples[:, ring]
        if np.ptp(x) < 0.012 or np.ptp(y) < 0.012:
            continue
        centered = x - x.mean()
        slope = np.dot(centered, y - y.mean()) / np.dot(centered, centered)
        offset = y.mean() - slope * x.mean()
        error = np.sqrt(np.mean((y - (slope * x + offset)) ** 2))
        if 0.25 < slope < 5.0 and error < 0.08 * np.ptp(y):
            candidate = (error, neighbor, slope, offset, float(y.max()))
            if best is None or candidate[0] < best[0]:
                best = candidate
    return best


def attach(core, disable_guard=None):
    ctl = core.ctl
    produce = ctl.out.produce
    history = deque(maxlen=round(0.04 / ctl.cp.ts))
    fits = [None] * ctl.N
    was_active = np.zeros(ctl.N, dtype=bool)
    detected_before_hold = np.zeros(ctl.N, dtype=bool)

    def produce_with_guard(u_new, t, dither, guard_hi):
        active = ctl.ukf.active
        if not active.any() and np.all(ctl.modes == Mode.TRACK):
            history.append(ctl.out.u_prev.copy())
        for i in np.flatnonzero(active & ~was_active):
            fits[i] = _fit_neighbors(history, i)
        was_active[:] = active

        # In HOLD the invalid ADC no longer lets B4 raise a previously detected offset.
        detected_before_hold[:] = active & (detected_before_hold | (ctl.modes == Mode.HOLD))
        use_guard = active & ((ctl.ukf.offset >= 0.02) | detected_before_hold)
        if disable_guard is not None:
            use_guard &= ~disable_guard()
        planned = u_new.copy()
        guard = guard_hi.copy()
        ctl.dark_guard = np.zeros(ctl.N, dtype=bool)
        for i in np.flatnonzero(use_guard):
            fit = fits[i]
            if fit is None:
                continue
            _, neighbor, slope, offset, old_high = fit
            if active[neighbor] or ctl.modes[neighbor] != Mode.TRACK:
                planned[i] = ctl.out.u_prev[i]
                continue
            planned[i] = np.clip(offset + slope * u_new[neighbor], 0.0, old_high)
            guard[i] = old_high
            ctl.dark_guard[i] = True
        return produce(planned, t, dither, guard)

    ctl.out.produce = produce_with_guard
    return core
