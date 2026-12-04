# Use a fitted adjacent ring's command to guide heater power during monitor loss.

from __future__ import annotations

from collections import deque
from collections.abc import Callable

import numpy as np

from ..core.b1_dither import B1Dither
from ..core.common import Mode
from ..faithful_core import FaithfulCore
from .power_recovery import OpticalFadeCore


# fit a local heating relation only from preceding valid tracking commands.
# each adjacent ring is tried as the guide, and the line u_ring = slope * u_neighbor + offset with the smallest residual wins.
# axes - N = rings, H = stored tracking blocks.
def _helper_fit_adjacent_ring_command(
    history: deque[np.ndarray],  # history = u_hist (1) - applied heater power fractions of blocks where every ring tracked, H entries each of shape (N,) - type deque of float64 ndarray
    ring: np.int64,  # ring = i (1) - index of the ring whose command is fitted - type int64 scalar
) -> tuple[
    float,  # return[0] = error (1) - root-mean-square residual of the fitted power fraction - type float
    np.int64,  # return[1] = neighbor (1) - index of the adjacent ring used as the guide - type int64 scalar
    float,  # return[2] = slope (1) - this ring's power fraction per unit neighbor power fraction - type float
    float,  # return[3] = offset (1) - this ring's power fraction at zero neighbor power - type float
    float,  # return[4] = old_high (1) - highest power fraction this ring used in the history - type float
] | None:  # return = None - fewer than 100 stored blocks, or no adjacent ring passed the span, slope and residual tests - type None
    samples = np.asarray(history)
    # a fit needs at least 100 stored tracking blocks.
    if len(samples) < 100:
        return None
    # adjacent rings are exactly one index away from this ring.
    neighbors = np.flatnonzero(np.abs(np.arange(samples.shape[1]) - ring) == 1)
    best = None
    # fit this ring's command against each adjacent ring and keep the smallest residual.
    for neighbor in neighbors:
        # x = neighbor power fraction and y = this ring's power fraction over the H blocks.
        x = samples[:, neighbor]
        y = samples[:, ring]
        # a command span below 0.012 cannot define a slope.
        if np.ptp(x) < 0.012 or np.ptp(y) < 0.012:
            continue
        # least squares y = slope * x + offset, and its rms residual.
        centered = x - x.mean()
        slope = np.dot(centered, y - y.mean()) / np.dot(centered, centered)
        offset = y.mean() - slope * x.mean()
        error = np.sqrt(np.mean((y - (slope * x + offset)) ** 2))
        # accept a slope between 0.25 and 5 whose residual is below 8 % of this ring's command span.
        if 0.25 < slope < 5.0 and error < 0.08 * np.ptp(y):
            candidate = (error, neighbor, slope, offset, float(y.max()))
            # the first accepted fit, or one with a smaller residual, becomes the best.
            if best is None or candidate[0] < best[0]:
                best = candidate
    return best


# replace the planned heater command of each ring with an active dark offset by its fitted adjacent-ring relation.
# a fit is taken from the all-tracking history when the ring's offset first becomes active.
# axes - N = rings, H = stored tracking blocks.
class NeighborHoldGuard:

    # keep the core's output stage and start an empty tracking history 0.04 s long.
    # axes - N = rings.
    def __init__(
        self: NeighborHoldGuard,  # self = guard (mixed units) - tracking history, fitted relations and offset state of each ring - type NeighborHoldGuard
        ctl: OpticalFadeCore,  # ctl = controller core (mixed units) - fade core whose output stage is wrapped - type OpticalFadeCore
        disable_guard: Callable[[], np.ndarray] | None,  # disable_guard = scan priority (1) - returns True for rings exempt from the guard, shape (N,), or None to guard every eligible ring - type callable returning bool ndarray, or None
    ) -> None:  # return = None - stores the wrapped output stage, the history and the per-ring fit state on self - type None
        self.ctl = ctl
        self.produce = ctl.out.helper_produce_output_samples
        self.disable_guard = disable_guard
        # the history holds 0.04 s of control blocks, and each ring starts without a fit.
        self.history = deque(maxlen=round(0.04 / ctl.cp.ts))
        self.fits = [None] * ctl.N
        self.was_active = np.zeros(ctl.N, dtype=bool)
        self.detected_before_hold = np.zeros(ctl.N, dtype=bool)

    # record tracking history, fit newly dark rings, and hand the guarded plan to the wrapped output stage.
    # axes - N = rings, K = output samples in one control step.
    def helper_produce_with_guard(
        self: NeighborHoldGuard,  # self = guard (mixed units) - tracking history, fitted relations and offset state of each ring - type NeighborHoldGuard
        u_new: np.ndarray,  # u_new = u (1) - requested heater command of each ring at the end of the step, fraction of full scale, shape (N,) - type float64 ndarray
        t: float,  # t = t_0 (s) - time of the first output sample of the step - type float
        dither: B1Dither,  # dither = dither source (1) - tone generator passed through to the output stage - type B1Dither
        guard_hi: np.ndarray,  # guard_hi = u_max (1) - channel-guard ceiling on each ring's command, fraction of full scale, shape (N,) - type float64 ndarray
    ) -> tuple[
        np.ndarray,  # return[0] = out (1) - heater samples sent to the rings with dither, fraction of full scale, shape (K, N) - type float64 ndarray
        np.ndarray,  # return[1] = u_c (1) - applied command at the last sample without dither, shape (N,) - type float64 ndarray
        np.ndarray,  # return[2] = u_mean (1) - mean applied command over the step without dither, shape (N,) - type float64 ndarray
    ]:
        ctl = self.ctl
        active = ctl.ukf.active
        # store the applied command only while every ring tracks with no dark offset active.
        if not active.any() and np.all(ctl.modes == Mode.TRACK):
            self.history.append(ctl.out.u_prev.copy())
        # fit a neighbor relation once, when a ring's offset first becomes active.
        for i in np.flatnonzero(active & ~self.was_active):
            self.fits[i] = _helper_fit_adjacent_ring_command(self.history, i)
        self.was_active[:] = active

        # in HOLD the invalid ADC no longer lets B4 raise a previously detected offset.
        self.detected_before_hold[:] = active & (self.detected_before_hold | (ctl.modes == Mode.HOLD))
        use_guard = active & ((ctl.ukf.offset >= 0.02) | self.detected_before_hold)
        # a supplied priority mask exempts rings that a scan currently commands.
        if self.disable_guard is not None:
            use_guard &= ~self.disable_guard()
        planned = u_new.copy()
        guard = guard_hi.copy()
        ctl.dark_guard = np.zeros(ctl.N, dtype=bool)
        # replace each guarded ring's command with its neighbor relation.
        for i in np.flatnonzero(use_guard):
            fit = self.fits[i]
            # without an accepted fit the ring keeps its planned command.
            if fit is None:
                continue
            _, neighbor, slope, offset, old_high = fit
            # a guide that is itself dark or not tracking is not followed, so the ring holds its last command.
            if active[neighbor] or ctl.modes[neighbor] != Mode.TRACK:
                planned[i] = ctl.out.u_prev[i]
                # the held command is final for this ring, so skip the fitted relation.
                continue
            # u_i = offset + slope * u_neighbor, clipped to [0, old_high], which also becomes the ring's ceiling.
            planned[i] = np.clip(offset + slope * u_new[neighbor], 0.0, old_high)
            guard[i] = old_high
            ctl.dark_guard[i] = True
        # the wrapped output stage applies the guarded plan with its own clamp and slew limit.
        return self.produce(planned, t, dither, guard)


# wrap the adapter's output stage so rings with an active dark offset follow a fitted adjacent ring.
# axes - N = rings.
def assembly_neighbor_hold_guard(
    core: FaithfulCore,  # core = adapter (mixed units) - shipped adapter whose inner fade core is wrapped - type FaithfulCore
    disable_guard: Callable[[], np.ndarray] | None = None,  # disable_guard = scan priority (1) - returns True for rings exempt from the guard, shape (N,), or None to guard every eligible ring - type callable returning bool ndarray, or None
) -> FaithfulCore:  # return = core (mixed units) - the same adapter with the guarded output stage - type FaithfulCore
    guard = NeighborHoldGuard(core.ctl, disable_guard)
    # the core calls this output-stage attribute by name, so the guard replaces it on the instance.
    core.ctl.out.helper_produce_output_samples = guard.helper_produce_with_guard
    return core
