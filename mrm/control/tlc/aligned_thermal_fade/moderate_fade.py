# Align monitor samples to a shared fade and recalibrate optical gain while tracking.

import numpy as np

from ..core.common import Mode
from ..core.optics import drop_avg


class ModerateFade:
    def __init__(self, controller):
        self.controller = controller
        self.previous = np.full(controller.N, np.nan)
        self.positive_step = 0.0
        self.rearm = 0
        self.last_scale_ratio = np.zeros(controller.N)

    def observe(self, pd, t_block_start):
        ctl = self.controller
        level = ctl._raw_monitor(pd)
        valid = (np.isfinite(level) & np.isfinite(self.previous) & (self.previous > 0.2)
                 & (ctl.modes == Mode.TRACK) & ~ctl.ukf.active & (ctl.u_cmd > 0.06)
                 & (ctl.k >= ctl.relock_hold_until))
        ratio = np.divide(level, self.previous, out=np.ones(ctl.N), where=valid)
        quorum = (2 * ctl.N + 2) // 3
        rise = valid & (ratio > 1.055)
        falling = valid & (ratio < 0.97) & (ratio > 0.84)
        eligible = np.count_nonzero(falling) >= quorum and not np.any(valid & (ratio < 0.65))
        self.previous[:] = level
        cooldown = int(np.ceil(ctl.cp.lockin_window / ctl.cp.ts))
        if np.count_nonzero(rise) >= quorum:
            self.positive_step = float(np.median(np.log(ratio[rise])))
            self.rearm = ctl.k + 4 * cooldown
        if ctl.k < self.rearm or ctl.k * ctl.cp.ts < 2 * ctl.cp.lockin_window or not eligible:
            return
        # A common positive edge and a comparable reversal can be a traffic-mode
        # transition. Its settling tail should not change the gain calibration.
        depth = float(np.median(-np.log(ratio[falling])))
        if 0.55 * self.positive_step <= depth <= 1.45 * self.positive_step:
            self.positive_step = 0.0
            self.rearm = ctl.k + 4 * cooldown
            return

        idx = np.flatnonzero(falling)
        old_delta = ctl.ukf.delta[idx].copy()
        old_shift = ctl.model.h(ctl.out.u_prev)
        old_ghs, old_gx = ctl.model.ghs.copy(), ctl.model.gx.copy()
        old_optical = drop_avg(old_delta, ctl.cal.hwhm[idx], ctl.cal.mod)
        absorbed = ctl.pp.abs_frac * ctl.cal.p_laser[idx] * 1e-3 * old_optical
        dt = ctl.cp.ts
        residues = np.array([ctl.pp.r_shf, ctl.pp.r_shs])
        tau = np.array([ctl.pp.tau_shf, ctl.pp.tau_shs])
        response = np.sum(residues * -np.expm1(-0.5 * dt / tau))
        new_delta = old_delta + ctl.cal.kappa * response * absorbed * (ratio[idx] - 1.0)
        new_optical = drop_avg(new_delta, ctl.cal.hwhm[idx], ctl.cal.mod)
        effective_ratio = ratio[idx] * old_optical / new_optical
        if (np.any(new_delta <= 0.1 * ctl.cal.hwhm[idx]) or np.ptp(effective_ratio) > 0.04
                or not np.all((effective_ratio >= 0.60) & (effective_ratio <= 0.96))):
            return

        ctl.cal.p_laser[idx] *= effective_ratio
        ctl._refresh_model()
        ctl.model.z_hs *= ctl.model.ghs / old_ghs
        old_x = old_gx @ ctl.out.u_prev
        new_x = ctl.model.gx @ ctl.out.u_prev
        ctl.model.z_x *= np.divide(new_x, old_x, out=np.ones(ctl.N), where=np.abs(old_x) > 1e-9)
        shift = ctl.model.h(ctl.out.u_prev) - old_shift
        for past in ctl.h_hist:
            past += shift
        time = t_block_start + ctl.cp.ts
        for i, delta, local_shape, estimated in zip(idx, new_delta, new_optical, effective_ratio):
            scale = level[i] / local_shape
            ctl.ukf.init_ring(i, delta, var=4.0, p=scale)
            ctl.locked_scale[i] = scale
            ctl.relock_hold_until[i] = ctl.k + cooldown
            ctl.ukf.gated[i] = 0
            ctl.events.append((time, int(i), "moderate_fade", float(ratio[i]), float(estimated)))
        self.last_scale_ratio[idx] = effective_ratio
        self.rearm = ctl.k + 2 * cooldown


class SampleAlignedFade(ModerateFade):
    def __init__(self, controller):
        super().__init__(controller)
        self.sample_span = max(6, round(72e-6 * controller.pp.pd_rate))
        self.tail = np.empty((0, controller.N))
        self.reference = None
        self.after_edge = None
        self.previous_level = np.full(controller.N, np.nan)

    def observe(self, pd, t_block_start):
        ctl = self.controller
        valid = np.isfinite(pd) & (pd >= 0) & (pd < 1.0 - 2.0 ** -ctl.pp.pd_bits)
        samples = np.where(valid, pd, np.nan)
        previous_count = len(self.tail)
        history = np.vstack((self.tail, samples))
        level = ctl._raw_monitor(pd)
        settled = ((ctl.modes == Mode.TRACK) & ~ctl.ukf.active
                   & (ctl.u_cmd > 0.06) & (ctl.k >= ctl.relock_hold_until))
        quorum = (2 * ctl.N + 2) // 3
        self.tail = history[-2 * self.sample_span:]
        previous_level = self.previous_level.copy()
        block_ratio = np.divide(level, previous_level, out=np.ones(ctl.N), where=previous_level > 0.2)
        rising = settled & (block_ratio > 1.055)
        self.previous_level[:] = level
        if np.count_nonzero(rising) >= quorum:
            self.positive_step = float(np.median(np.log(block_ratio[rising])))
            self.rearm = ctl.k + 4 * int(np.ceil(ctl.cp.lockin_window / ctl.cp.ts))
            self.after_edge = None
            return
        if ctl.k < self.rearm or ctl.k * ctl.cp.ts < 2 * ctl.cp.lockin_window:
            return
        if self.after_edge is not None:
            before = self.reference
            after = np.vstack((self.after_edge, samples))
        else:
            if len(history) <= 6:
                return
            recent = np.lib.stride_tricks.sliding_window_view(history, 6, axis=0)
            means = recent[:-1].mean(axis=-1)
            edge = history[6:]
            ratio = np.divide(edge, means, out=np.ones_like(edge), where=means > 0.2)
            moderate = settled & (ratio > 0.84) & (ratio < 0.97)
            accepted = (np.count_nonzero(moderate, axis=1) >= quorum) & ~np.any(settled & (ratio < 0.65), axis=1)
            candidates = np.flatnonzero(accepted & (np.arange(6, len(history)) >= previous_count))
            if not len(candidates):
                return
            change = int(candidates[0]) + 6
            if change - previous_count <= 2:
                # This ADC block already consists almost entirely of post-edge
                # samples, so use the original block-mean estimator.
                self.previous[:] = previous_level
                super().observe(pd, t_block_start)
                return
            before = ctl._raw_monitor(history[max(0, change - 2 * self.sample_span):change])
            after = history[change:]
        if len(after) < self.sample_span:
            self.reference, self.after_edge = before, after.copy()
            return
        self.reference, self.after_edge = None, None
        self.previous[:] = before
        super().observe(after[:self.sample_span], t_block_start)


def attach_sample_aligned_fade(core):
    monitor = SampleAlignedFade(core.ctl)
    original = core.ctl.step

    def step(pd, t_block_start):
        monitor.observe(pd, t_block_start)
        return original(pd, t_block_start)

    core.ctl.step = step
    core.ctl.moderate_fade = monitor
    return core
