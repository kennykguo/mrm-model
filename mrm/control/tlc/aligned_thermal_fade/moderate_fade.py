# Align monitor samples to a shared fade and recalibrate optical gain while tracking.

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import numpy as np

from ..core.common import Mode
from ..core.optics import physics_data_averaged_drop
from ..faithful_core import FaithfulCore
from .power_recovery import OpticalFadeCore


# detect a moderate fade shared by most tracking rings and rescale their laser power in the controller model.
class ModerateFade:

    # start with no previous block level, no stored rise and no rearm delay.
    # axes - N = rings.
    def __init__(
        self: ModerateFade,  # self = fade monitor (mixed units) - previous block levels, last common rise and rearm step - type ModerateFade
        controller: OpticalFadeCore,  # controller = controller core (mixed units) - fade core whose calibration is corrected - type OpticalFadeCore
    ) -> None:  # return = None - stores the controller and the cleared fade state on self - type None
        self.controller = controller
        self.previous = np.full(controller.N, np.nan)
        self.positive_step = 0.0
        self.rearm = 0
        self.last_scale_ratio = np.zeros(controller.N)

    # compare this block's monitor level with the previous one, and on a moderate common fade scale p_laser of the faded rings.
    # the thermal model, its history and the UKF ring estimates are then restarted at the corrected scale.
    # axes - S = monitor samples in the block, N = rings, F = faded rings.
    def helper_recalibrate_on_shared_fade(
        self: ModerateFade,  # self = fade monitor (mixed units) - previous block levels, last common rise and rearm step - type ModerateFade
        pd: np.ndarray,  # pd = y (FS) - monitor photodiode samples as fractions of ADC full scale, shape (S, N) - type float64 ndarray
        t_block_start: float,  # t_block_start = t_0 (s) - time of the first monitor sample of the block - type float
    ) -> None:  # return = None - updates the controller calibration, model, estimator and fade state in place - type None
        ctl = self.controller
        level = ctl._helper_block_monitor_level(pd)
        # a ratio counts only for a settled tracking ring with a previous level above 0.2 FS, heater above 0.06 and no dark offset.
        valid = (np.isfinite(level) & np.isfinite(self.previous) & (self.previous > 0.2)
                 & (ctl.modes == Mode.TRACK) & ~ctl.ukf.active & (ctl.u_cmd > 0.06)
                 & (ctl.k >= ctl.relock_hold_until))
        # ratio = level / previous level, 1 where the ring does not count.
        ratio = np.divide(level, self.previous, out=np.ones(ctl.N), where=valid)
        # the quorum is two thirds of the rings, rounded up.
        quorum = (2 * ctl.N + 2) // 3
        rise = valid & (ratio > 1.055)
        falling = valid & (ratio < 0.97) & (ratio > 0.84)
        # a quorum of falls to 84-97 % qualifies unless any counted ring fell below 65 %.
        eligible = np.count_nonzero(falling) >= quorum and not np.any(valid & (ratio < 0.65))
        self.previous[:] = level
        # the cooldown is one lock-in window in control steps.
        cooldown = int(np.ceil(ctl.cp.lockin_window / ctl.cp.ts))
        # a common rise above 5.5 % stores its log step and blocks fades for four cooldowns.
        if np.count_nonzero(rise) >= quorum:
            # positive_step is the median log ratio of the rising rings.
            self.positive_step = float(np.median(np.log(ratio[rise])))
            self.rearm = ctl.k + 4 * cooldown
        # no correction while rearming, during the first two lock-in windows, or without a qualifying fall.
        if ctl.k < self.rearm or ctl.k * ctl.cp.ts < 2 * ctl.cp.lockin_window or not eligible:
            return
        # a common positive edge and a comparable reversal can be a traffic-mode
        # transition. Its settling tail should not change the gain calibration.
        depth = float(np.median(-np.log(ratio[falling])))
        # a fall depth within 55-145 % of the stored rise in log units is taken as its reversal.
        if 0.55 * self.positive_step <= depth <= 1.45 * self.positive_step:
            # forget the rise and rearm four cooldowns later.
            self.positive_step = 0.0
            self.rearm = ctl.k + 4 * cooldown
            # a reversal changes no calibration.
            return

        # keep the faded rings' detuning, the model's heater detuning and its gains before the correction.
        idx = np.flatnonzero(falling)
        old_delta = ctl.ukf.packing_view_detuning[idx].copy()
        old_shift = ctl.model.physics_heater_detuning(ctl.out.u_prev)
        old_ghs, old_gx = ctl.model.ghs.copy(), ctl.model.gx.copy()
        # absorbed power P_abs = abs_frac * P_laser (mW to W) * D(old_delta), with D the drop lineshape.
        old_optical = physics_data_averaged_drop(old_delta, ctl.cal.hwhm[idx], ctl.cal.mod)
        absorbed = ctl.pp.abs_frac * ctl.cal.p_laser[idx] * 1e-3 * old_optical
        # self-heating response after half a step - sum of R_k (1 - exp(-dt / (2 tau_k))) over the fast and slow paths, in K/W.
        dt = ctl.cp.ts
        residues = np.array([ctl.pp.r_shf, ctl.pp.r_shs])
        tau = np.array([ctl.pp.tau_shf, ctl.pp.tau_shs])
        response = np.sum(residues * -np.expm1(-0.5 * dt / tau))
        # the lost absorbed power cools the ring - delta_new = delta_old + kappa * response * P_abs * (ratio - 1).
        new_delta = old_delta + ctl.cal.kappa * response * absorbed * (ratio[idx] - 1.0)
        new_optical = physics_data_averaged_drop(new_delta, ctl.cal.hwhm[idx], ctl.cal.mod)
        # the laser power ratio removes the lineshape change from the monitor ratio - ratio * D(old) / D(new).
        effective_ratio = ratio[idx] * old_optical / new_optical
        # reject a correction that leaves a ring within 0.1 half-width of resonance, spreads by more than 0.04, or lies outside 0.60-0.96.
        if (np.any(new_delta <= 0.1 * ctl.cal.hwhm[idx]) or np.ptp(effective_ratio) > 0.04
                or not np.all((effective_ratio >= 0.60) & (effective_ratio <= 0.96))):
            return

        # scale the laser power, rebuild the model, and rescale its lag states by the gain ratios.
        ctl.cal.p_laser[idx] *= effective_ratio
        ctl._assembly_controller_model()
        ctl.model.z_hs *= ctl.model.ghs / old_ghs
        old_x = old_gx @ ctl.out.u_prev
        new_x = ctl.model.gx @ ctl.out.u_prev
        ctl.model.z_x *= np.divide(new_x, old_x, out=np.ones(ctl.N), where=np.abs(old_x) > 1e-9)
        # shift the stored heater-detuning history by the change of the model's heater detuning.
        shift = ctl.model.physics_heater_detuning(ctl.out.u_prev) - old_shift
        # each stored entry is an array updated in place.
        for past in ctl.h_hist:
            past += shift
        # events are stamped at the end of the block.
        time = t_block_start + ctl.cp.ts
        # restart each faded ring at its new detuning, with DC scale p = level / D(new_delta), and hold it for one cooldown.
        for i, delta, local_shape, estimated in zip(idx, new_delta, new_optical, effective_ratio):
            # the measured level over the new lineshape value gives the DC scale.
            scale = level[i] / local_shape
            ctl.ukf.helper_reset_ring_estimate(i, delta, var=4.0, p=scale)
            ctl.locked_scale[i] = scale
            ctl.relock_hold_until[i] = ctl.k + cooldown
            ctl.ukf.gated[i] = 0
            ctl.events.append((time, int(i), "moderate_fade", float(ratio[i]), float(estimated)))
        # record the applied ratios and block further corrections for two cooldowns.
        self.last_scale_ratio[idx] = effective_ratio
        self.rearm = ctl.k + 2 * cooldown


# find a shared fade edge at sample resolution inside the monitor stream before applying the block-ratio correction.
# the level before the edge is compared with the first sample_span samples after it, even when they span two blocks.
class SampleAlignedFade(ModerateFade):

    # keep two edge windows of samples, sample_span being at least 6 samples or 72 us.
    # axes - N = rings.
    def __init__(
        self: SampleAlignedFade,  # self = fade monitor (mixed units) - sample tail, pending edge and previous block levels - type SampleAlignedFade
        controller: OpticalFadeCore,  # controller = controller core (mixed units) - fade core whose calibration is corrected - type OpticalFadeCore
    ) -> None:  # return = None - stores the empty sample tail and cleared edge state on self - type None
        super().__init__(controller)
        # 72 us of samples at pd_rate, and never fewer than 6.
        self.sample_span = max(6, round(72e-6 * controller.pp.pd_rate))
        self.tail = np.empty((0, controller.N))
        self.reference = None
        self.after_edge = None
        self.previous_level = np.full(controller.N, np.nan)

    # locate a common fade edge in the sample history and pass the aligned before and after levels to the block correction.
    # axes - S = monitor samples in the block, N = rings, T = samples in the tail plus this block, W = 6-sample windows.
    def helper_recalibrate_on_shared_fade(
        self: SampleAlignedFade,  # self = fade monitor (mixed units) - sample tail, pending edge and previous block levels - type SampleAlignedFade
        pd: np.ndarray,  # pd = y (FS) - monitor photodiode samples as fractions of ADC full scale, shape (S, N) - type float64 ndarray
        t_block_start: float,  # t_block_start = t_0 (s) - time of the first monitor sample of the block - type float
    ) -> None:  # return = None - updates the edge state and, once an edge is complete, the controller calibration - type None
        ctl = self.controller
        # unclipped finite samples are kept, and the others become NaN.
        valid = np.isfinite(pd) & (pd >= 0) & (pd < 1.0 - 2.0 ** -ctl.pp.pd_bits)
        samples = np.where(valid, pd, np.nan)
        previous_count = len(self.tail)
        history = np.vstack((self.tail, samples))
        level = ctl._helper_block_monitor_level(pd)
        # a ring counts when it tracks with no dark offset, heater above 0.06, and its relock hold has ended.
        settled = ((ctl.modes == Mode.TRACK) & ~ctl.ukf.active
                   & (ctl.u_cmd > 0.06) & (ctl.k >= ctl.relock_hold_until))
        # the quorum is two thirds of the rings, rounded up.
        quorum = (2 * ctl.N + 2) // 3
        self.tail = history[-2 * self.sample_span:]
        previous_level = self.previous_level.copy()
        # block_ratio = level / previous block level where that level exceeds 0.2 FS, else 1.
        block_ratio = np.divide(level, previous_level, out=np.ones(ctl.N), where=previous_level > 0.2)
        rising = settled & (block_ratio > 1.055)
        self.previous_level[:] = level
        # a common rise stores its log step, blocks fades for four lock-in windows and drops a pending edge.
        if np.count_nonzero(rising) >= quorum:
            # positive_step is the median log ratio, and the rearm waits four lock-in windows of steps.
            self.positive_step = float(np.median(np.log(block_ratio[rising])))
            self.rearm = ctl.k + 4 * int(np.ceil(ctl.cp.lockin_window / ctl.cp.ts))
            self.after_edge = None
            # a rise is not a fade, so nothing further is checked in this block.
            return
        # no search while rearming or during the first two lock-in windows.
        if ctl.k < self.rearm or ctl.k * ctl.cp.ts < 2 * ctl.cp.lockin_window:
            return
        # a pending edge continues with its stored reference and the new samples.
        if self.after_edge is not None:
            before = self.reference
            after = np.vstack((self.after_edge, samples))
        else:
            # an edge search needs more than one 6-sample window of history.
            if len(history) <= 6:
                return
            # ratio of each sample to the mean of the 6 samples before it, 1 where that mean is at most 0.2 FS.
            recent = np.lib.stride_tricks.sliding_window_view(history, 6, axis=0)
            means = recent[:-1].mean(axis=-1)
            edge = history[6:]
            ratio = np.divide(edge, means, out=np.ones_like(edge), where=means > 0.2)
            # an edge sample has a quorum of settled rings at 84-97 % and none below 65 %.
            moderate = settled & (ratio > 0.84) & (ratio < 0.97)
            accepted = (np.count_nonzero(moderate, axis=1) >= quorum) & ~np.any(settled & (ratio < 0.65), axis=1)
            candidates = np.flatnonzero(accepted & (np.arange(6, len(history)) >= previous_count))
            # only an edge inside this block's new samples is considered.
            if not len(candidates):
                return
            # the first accepted sample, as an index into history, is the edge.
            change = int(candidates[0]) + 6
            # an edge within two samples of the block start is handled at block resolution.
            if change - previous_count <= 2:
                # this ADC block already consists almost entirely of post-edge
                # samples, so use the original block-mean estimator.
                self.previous[:] = previous_level
                super().helper_recalibrate_on_shared_fade(pd, t_block_start)
                # the block-mean estimator has handled this edge.
                return
            # the reference is the mean of up to two spans before the edge, and the samples after it follow.
            before = ctl._helper_block_monitor_level(history[max(0, change - 2 * self.sample_span):change])
            after = history[change:]
        # with fewer than one span after the edge, keep the edge pending for the next block.
        if len(after) < self.sample_span:
            self.reference, self.after_edge = before, after.copy()
            # the correction waits for the rest of the span.
            return
        # the first span after the edge, against the reference level, drives the block correction.
        self.reference, self.after_edge = None, None
        self.previous[:] = before
        super().helper_recalibrate_on_shared_fade(after[:self.sample_span], t_block_start)


# run the fade monitor on each monitor block before the core's own block step.
# axes - S = monitor samples in the block, K = output samples in one control step, N = rings.
def _helper_observe_fade_then_step(
    monitor: SampleAlignedFade,  # monitor = fade monitor (mixed units) - sample-aligned fade detector of this core - type SampleAlignedFade
    original: Callable[[np.ndarray, float], np.ndarray],  # original = block step (mixed units) - the core's own block step, bound to the core, returning heater samples of shape (K, N) - type callable returning float64 ndarray
    pd: np.ndarray,  # pd = y (FS) - monitor photodiode samples as fractions of ADC full scale, shape (S, N) - type float64 ndarray
    t_block_start: float,  # t_block_start = t_0 (s) - time of the first monitor sample of the block - type float
) -> np.ndarray:  # return = seq (1) - heater output samples for the next block with dither, fraction of full scale, shape (K, N) - type float64 ndarray
    monitor.helper_recalibrate_on_shared_fade(pd, t_block_start)
    # the core then plans the next block with any corrected calibration.
    return original(pd, t_block_start)


# install the sample-aligned fade monitor ahead of the core's block step.
def assembly_sample_aligned_fade(
    core: FaithfulCore,  # core = adapter (mixed units) - shipped adapter whose inner fade core is modified - type FaithfulCore
) -> FaithfulCore:  # return = core (mixed units) - the same adapter with the fade monitor installed - type FaithfulCore
    monitor = SampleAlignedFade(core.ctl)
    original = core.ctl.helper_control_block_step
    # the adapter calls the core's block step by name, so the monitored step replaces it on the instance.
    core.ctl.helper_control_block_step = partial(_helper_observe_fade_then_step, monitor, original)
    core.ctl.moderate_fade = monitor
    return core
