# estimate data-level medians from comparator counts and keep their eye centre at a chosen target.
# datapath.bitstat_above counts samples above the requested threshold in a W-bit window.
# for Gaussian levels, above=Binomial(n1,p1)+Binomial(n0,p0), where p1/p0 are above-threshold chances.
# tx.ones_count/tx.bits estimates ones density rho.
# the window's exact n1 is not exposed, so use rho*W.
# RampFSM acquires the ring and supplies a fast inner monitor loop.
# two alternating threshold trackers estimate upper/lower medians.
# their difference D is eye opening and their mean c is centre.
# correct the inner monitor target for ones density so changing the data pattern does not move c.
# a slow outer loop holds an initially measured eye ratio, or seeks maximum D by perturb-and-observe.
# see step for target equations and tracker timing.
# the method needs data from both classes to estimate an eye.
# freeze trackers outside the density range and freeze outer adaptation for a collapsed eye.
# keep the last good opening for cancellation.
# nominal trackers settle in about 10–20 updates per level, or 0.2–0.4 ms at 100 kHz.
# the outer loop is slower.
# inner monitor feedback rejects fast disturbances.
# all calibration comes from measured peaks/slopes and channel facts, never Truth.
# sources — Sun et al., VLSI 2015/JSSC 2016, and thermal/control notes C6.
# Sun reports 76 kHz decisions and lock within 7 ms.
# this implementation uses the comparator-threshold form of that statistic.
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mrm.control.api import BaseController, ControllerSpec, Observation
from mrm.control.baselines.ramp_acquire import ST_LOCK, RampFSM, RampParams, helper_monitor_mean_with_clip_flag, validation_simultaneous_schedule
from mrm.control.registry import assembly_register_controller

__all__ = ["BitStatParams", "BitStatLock"]


# extend RampParams with threshold tracking and slow eye-target adaptation.
# alpha is acquisition's background-relative target.
# alpha_eye0 starts the later eye loop at 0.75.
# three-quarters is the small-swing Lorentzian maximum-slope fraction, not a universal physical target.
# ratio mode captures D/(c-background) after good-data delay/capture windows, then adjusts alpha
# with ratio_gain.
# keep alpha>=max(alpha_min,0.55) because this ratio reverses slope beyond HWHM.
# po mode changes alpha by po_step after po_dwell_steps, scoring the dwell's second half.
# settle_steps delays eye adaptation after acquisition.
# rho_min/max require both data classes.
# eye_min_frac requires adequate eye opening.
# one_is_red defines which NRZ level is dimmer.
# step0_frac, step_min_codes, and step_max_frac bound adaptive threshold-tracker steps.
# all loop gains, bounds, and thresholds are design hyperparameters.
@dataclass
class BitStatParams(RampParams):
    alpha: float = 0.5
    alpha_eye0: float = 0.75
    alpha_min: float = 0.35
    alpha_max: float = 0.92
    po_step: float = 0.01
    po_dwell_steps: int = 60
    settle_steps: int = 40
    rho_min: float = 0.2
    rho_max: float = 0.8
    eye_min_frac: float = 0.06
    one_is_red: bool = True
    mode: str = "ratio"
    ratio_gain: float = 0.01
    ratio_capture_steps: int = 30
    ratio_capture_delay_steps: int = 100
    step0_frac: float = 0.02
    step_min_codes: float = 2.0
    step_max_frac: float = 0.1


# write heater codes and comparator thresholds for a Sun-style eye-centre lock.
# telemetry reports inner lock state, heater limits, eye opening/centre, target fraction, thresholds, ones density, data validity, and measured/reference eye ratios, with shape (B, N).
# in ratio mode, R=D/(c-background) approximately equals 2*x*dx/(1+x^2) for a Lorentzian and small swing.
# a common optical-power scale cancels.
# swing dx does not cancel, so swing/bias changes move the lock.
# a swing loss above about 13% from alpha=0.75 makes the old ratio unreachable and drives alpha to its floor.
# po mode can find a distorted line's maximum eye, but recorded wander was about 10 pm peak-to-peak on the flat optimum and power-step tracking was slower than ms.
# see thermal/control notes C6.
@assembly_register_controller("bitstat_lock")
class BitStatLock(BaseController):
    name = "bitstat_lock"
    Params = BitStatParams

    # check the schedule and bit-statistics channels, then allocate the acquisition, tracker and eye-target state.
    def reset(
        self: BitStatLock,  # self = controller (mixed units) - heater commands and eye-comparator thresholds - type BitStatLock
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> None:  # return = None - stores the reset state on self, or raises for a missing channel or unknown mode - type None
        super().reset(spec)
        validation_simultaneous_schedule(spec, self.name)
        # the comparator threshold actuator is required to measure the eye.
        if "datapath.bitstat_threshold" not in spec.helper_actuator_channels:
            raise ValueError("BitStatLock needs datapath.bitstat_threshold bound to the controller")
        # the above-threshold count and the ones density are required sensor channels.
        for ch in ("datapath.bitstat_above", "tx.ones_count", "tx.bits"):
            # refuse an interface that does not publish this channel.
            if ch not in spec.helper_sensor_channels:
                raise ValueError(f"BitStatLock needs the {ch} sensor channel")
        params = self.params
        self.fsm = RampFSM(spec, params)
        # W is the comparator window length in bits, and thr_max the largest threshold code.
        B, N = spec.n_batch, spec.n_rings
        self.W = float(spec.channels["datapath.bitstat_above"].max)
        self.thr_max = float(spec.channels["datapath.bitstat_threshold"].max)
        # upper and lower threshold trackers start unset, with zero step and run length.
        self.t_hi = np.full((B, N), np.nan)
        self.t_lo = np.full((B, N), np.nan)
        self.s_hi = np.full((B, N), 0.0)
        self.s_lo = np.full((B, N), 0.0)
        self.run_hi = np.full((B, N), 0, np.int64)            # signed run length of agreeing signs
        self.run_lo = np.full((B, N), 0, np.int64)
        self.which = np.full((B, N), 0, np.int64)             # tracker whose threshold is applied for the next window - 0 hi, 1 lo
        self.sent = np.full((B, N), -1, np.int64)             # tracker of the threshold sent at the last edge (-1 none)
        # the threshold sent at edge j latches at j + latency_ticks and is used by the window released at the first edge after the latch (the event order of the timing contract - release, then latch) - that is the window of edge j + 1 + latency_ticks // period.
        # hist[0] is the tracker in effect for the window released now.
        self.n_hist = 1 + int(getattr(self, "latency_ticks", 0) or 0) // int(spec.period_ticks)
        self.hist = np.full((self.n_hist, B, N), -1, np.int64)
        # the eye target starts at alpha_eye0, with empty perturb-and-observe dwell records.
        self.alpha_eye = np.full((B, N), params.alpha_eye0, dtype=np.float64)
        self.po_dir = np.full((B, N), 1.0)
        self.po_count = np.full((B, N), 0, np.int64)
        self.po_sum = np.full((B, N), 0.0)
        self.po_n = np.full((B, N), 0, np.int64)
        self.po_prev = np.full((B, N), np.nan)
        # eye estimates start unmeasured.
        self.eye = np.full((B, N), np.nan)
        self.eye_last = np.full((B, N), np.nan)
        # the ratio-mode reference, its capture sums and its wait count start empty.
        self.r_ref = np.full((B, N), np.nan)
        self.r_acc = np.full((B, N), 0.0)
        self.r_n = np.full((B, N), 0, np.int64)
        self.r_wait = np.full((B, N), 0, np.int64)
        self.ratio = np.full((B, N), np.nan)
        # only the ratio and perturb-and-observe modes are implemented.
        if params.mode not in ("ratio", "po"):
            raise ValueError(f"BitStatLock: mode {params.mode!r} must be 'ratio' or 'po'")
        # ones density starts at one half until the data counters report it.
        self.center = np.full((B, N), np.nan)
        self.rho = np.full((B, N), 0.5)
        self.data_ok = np.full((B, N), False, bool)
        self.lock_steps = np.full((B, N), 0, np.int64)
        # convert the start delay to plant ticks, counted from the first step.
        self.delay_ticks = int(round(params.start_delay_s / spec.tick_s))
        self.t0: int | None = None              # tick of the first step after reset (start delay origin)
        self.started = False
        self.y = np.full((B, N), np.nan)
        self.thr = np.full((B, N), 0.0)
        # the eye ratio R = 2 x dx / (1 + x^2) rises with the detuning x only up to x = 1 (alpha = 1/2) and falls
        # beyond - an integral law on R is stable only for alpha > 1/2, so the ratio mode keeps alpha above this floor
        self.alpha_floor = max(params.alpha_min, 0.55) if params.mode == "ratio" else params.alpha_min

    # threshold trackers
    # move one threshold toward a class median using the sign of above-target.
    # tracker zero estimates the upper level.
    # tracker one estimates the lower.
    # a positive count error means the threshold is too low.
    # increase it.
    # grow step by 1.5 after three agreeing signs.
    # halve it after a sign change.
    # clip step to [step_min_codes, step_max_frac*amp] and threshold to converter range.
    # amp is peak height above background in ADC codes.
    # axes - B = worlds, N = rings.
    def _helper_update_threshold_tracker(
        self: BitStatLock,  # self = controller (mixed units) - heater commands and eye-comparator thresholds - type BitStatLock
        sel: np.ndarray,  # sel = s (1) - rings whose window was measured with this tracker's threshold - type bool ndarray, shape (B, N)
        which: int,  # which = j (1) - tracker index, 0 for the upper level and 1 for the lower - type int
        above: np.ndarray,  # above = a (samples) - comparator count above threshold in the released window - type float64 ndarray, shape (B, N)
        target: np.ndarray,  # target = a_target (samples) - count expected when the threshold sits at the class median - type float64 ndarray, shape (B, N)
        amp: np.ndarray,  # amp = amp (ADC codes) - peak height above background - type float64 ndarray, shape (B, N)
    ) -> None:  # return = None - move one threshold toward a class median using the sign of above-target - type None
        # which = 0 selects the upper-level tracker, and 1 the lower.
        threshold = self.t_hi if which == 0 else self.t_lo
        # the step size of the same tracker.
        step_size = self.s_hi if which == 0 else self.s_lo
        # the signed run length of the same tracker.
        run = self.run_hi if which == 0 else self.run_lo
        params = self.params
        direction = np.sign(above - target)                 # above > target - threshold too low -> raise it
        same = (np.sign(run) == direction) & (direction != 0)
        new_run = np.where(direction == 0, 0, np.where(same, run + direction.astype(np.int64),
            direction.astype(np.int64)))
        # grow the step by 1.5 after three agreeing signs, and halve it after a sign change.
        grow = same & (np.abs(new_run) >= 3)
        flip = (np.sign(run) != direction) & (run != 0) & (direction != 0)
        next_step = np.where(grow, step_size * 1.5, np.where(flip, step_size * 0.5, step_size))
        # clip the step to [step_min_codes, step_max_frac*amp] and the threshold to the converter range.
        next_step = np.clip(next_step, params.step_min_codes, params.step_max_frac * amp)
        next_threshold = np.clip(threshold + direction * next_step, 0.0, self.thr_max)
        # only the selected rings take the new threshold, step and run length.
        threshold[...] = np.where(sel, next_threshold, threshold)
        step_size[...] = np.where(sel, next_step, step_size)
        run[...] = np.where(sel, new_run, run)

    # one controller step
    # update level estimates, adapt the eye target, run the inner lock, and issue the next threshold.
    # upper tracker seeks E[above]=n_upper/2.
    # lower seeks n_upper+n_lower/2.
    # under separated Gaussian classes, these thresholds estimate class medians.
    # which threshold produced a returned count is tracked through controller latency with hist.
    # when one_is_red, ones are the dimmer class on the stable flank, so zeros are upper.
    # monitor = centre + (rho-0.5)*(mu1-mu0)
    # monitor_target = eye_centre_target + (rho-0.5)*(mu1-mu0)
    # eye_centre_target = background + alpha_eye*(peak-background)
    # use mu1-mu0=-D when one_is_red.
    # retain the last good D through all-zero/all-one or idle intervals.
    # without this correction, a density step moves a plain monitor lock by about (rho-0.5)*D/abs(dy/dlambda).
    # require inner lock, tracker settling, valid density/bits, and sufficient eye opening.
    # a squelched single level can falsely produce D about 1.35*sigma, roughly 2.5% of lightmatter_2026_eight_ring_transmitter peak.
    # the default 6% eye threshold rejects this case.
    # ratio mode captures its reference once the target and trackers settle, then holds it.
    # po mode compares dwell-mean eye openings and reverses direction when a move makes the eye worse.
    # finally apply density cancellation and alternate the next threshold.
    # axes - B = worlds, N = rings.
    def step(
        self: BitStatLock,  # self = controller (mixed units) - heater commands and eye-comparator thresholds - type BitStatLock
        obs: Observation,  # obs = sample (mixed units) - released sensor readings, validity flags and applied settings at the controller edge - type Observation
    ) -> dict[str, np.ndarray]:  # return = commands (codes) - heater codes under tx.heater and comparator threshold codes under datapath.bitstat_threshold - type dict[str, np.ndarray] of int64 arrays, shape (B, N)
        params = self.params
        acquisition = self.fsm
        # before any mean exists, rings without a sample fall back to the latest reading instead of NaN.
        y, valid, clip = helper_monitor_mean_with_clip_flag(obs, None if np.all(np.isnan(self.y)) else self.y)
        self.y = y
        # the first step after reset starts the delay clock.
        if self.t0 is None:
            self.t0 = int(obs.tick)
        # until the search starts, rings outside params.rings keep their applied codes.
        if not self.started:
            applied_codes = np.asarray(obs.sensors["tx.heater.applied"], dtype=np.int64)
            acquisition.code = np.where(acquisition.active, acquisition.code, applied_codes)
            # hold the codes until the start delay for turn-on self-heating has passed.
            if obs.tick - self.t0 < self.delay_ticks:
                return {"tx.heater": acquisition.code.copy(), "datapath.bitstat_threshold": self._helper_threshold_codes()}
            acquisition.helper_start_search(np.ones((acquisition.B, acquisition.N), bool))
            self.started = True
        # ones density rho = tx.ones_count/tx.bits, kept from the last interval that reported bits.
        ones = np.asarray(obs.sensors["tx.ones_count"], dtype=np.float64)
        bits = np.asarray(obs.sensors["tx.bits"], dtype=np.float64)
        self.rho = np.where(bits > 0, ones / np.maximum(bits, 1.0), self.rho)
        above = np.asarray(obs.sensors["datapath.bitstat_above"], dtype=np.float64)
        new_bitstat = np.asarray(obs.new["datapath.bitstat_above"], dtype=bool)

        # only rings in the inner LOCK state run the trackers, scaled by the measured peak height.
        locked = acquisition.active & (acquisition.state == ST_LOCK)
        peak_height = np.maximum(acquisition.y_pk - acquisition.y_bg, 1.0)
        # hand-off - initialize the trackers around the measured monitor level (y ~ eye centre)
        first = locked & np.isnan(self.t_hi)
        # rings entering lock start both trackers and clear their threshold history.
        if np.any(first):
            # place the thresholds 0.15 peak heights either side of y, with initial step step0_frac of the peak.
            half = 0.15 * peak_height
            self.t_hi = np.where(first, y + half, self.t_hi)
            self.t_lo = np.where(first, np.maximum(y - half, 0.0), self.t_lo)
            self.s_hi = np.where(first, params.step0_frac * peak_height, self.s_hi)
            self.s_lo = np.where(first, params.step0_frac * peak_height, self.s_lo)
            # restart the lock step count and forget thresholds sent before lock.
            self.lock_steps = np.where(first, 0, self.lock_steps)
            self.sent = np.where(first, -1, self.sent)
            self.hist[:, first] = -1
        # count consecutive locked steps for tracker settling.
        self.lock_steps = np.where(locked, self.lock_steps + 1, 0)
        lost = ~locked & ~np.isnan(self.t_hi)                 # the inner loop lost lock - re-initialize later
        self.t_hi = np.where(lost, np.nan, self.t_hi)
        self.t_lo = np.where(lost, np.nan, self.t_lo)
        # a lost lock also discards the ratio reference and its capture progress.
        self.r_ref = np.where(lost, np.nan, self.r_ref)
        self.r_acc = np.where(lost, 0.0, self.r_acc)
        self.r_n = np.where(lost, 0, self.r_n)
        self.r_wait = np.where(lost, 0, self.r_wait)

        # data needed for the level estimate (Sun - no data, no statistic)
        rho_ok = (self.rho >= params.rho_min) & (self.rho <= params.rho_max) & (bits > 0)
        # class sizes in a window - on the red side with one_is_red the zeros are the upper (brighter) class
        upper_is_zero = params.one_is_red
        # the upper class holds (1 - rho)*W bits when zeros are upper, otherwise rho*W.
        n_hi = self.W * ((1.0 - self.rho) if upper_is_zero else self.rho)
        n_lo = self.W - n_hi
        measured_tracker = self.hist[0]                                    # tracker whose threshold this window used
        # the upper tracker seeks n_upper/2 counts and the lower seeks n_upper + n_lower/2.
        update_mask = locked & rho_ok & new_bitstat & (measured_tracker >= 0)
        self._helper_update_threshold_tracker(update_mask & (measured_tracker == 0), 0, above, 0.5 * n_hi, peak_height)
        self._helper_update_threshold_tracker(update_mask & (measured_tracker == 1), 1, above, n_hi + 0.5 * n_lo, peak_height)
        # eye estimate
        # opening D = t_hi - t_lo and centre c = (t_hi + t_lo)/2 for locked rings.
        eye_opening = self.t_hi - self.t_lo
        self.eye = np.where(locked, eye_opening, np.nan)
        self.center = np.where(locked, 0.5 * (self.t_hi + self.t_lo), np.nan)
        # data_ok needs tracker settling, valid density and sufficient opening, and keeps the last good D.
        settled = locked & (self.lock_steps > params.settle_steps)
        self.data_ok = settled & rho_ok & (eye_opening >= params.eye_min_frac * peak_height)
        self.eye_last = np.where(self.data_ok, eye_opening, self.eye_last)

        # eye ratio R = D / (c - y_bg) - a function of the detuning only (both scale with the optical power), captured
        # once the trackers have settled at the start alpha and then held by moving alpha (mode 'ratio')
        ratio = np.where(self.data_ok, eye_opening / np.maximum(self.center - acquisition.y_bg, 1.0), np.nan)
        if params.mode == "ratio":
            # capture only after the inner loop has moved to alpha_eye0 and the trackers have followed it
            self.r_wait = np.where(self.data_ok, self.r_wait + 1, self.r_wait)
            capture_reference = self.data_ok & np.isnan(self.r_ref) & (self.r_wait > params.ratio_capture_delay_steps)
            self.r_acc = np.where(capture_reference, self.r_acc + ratio, self.r_acc)
            self.r_n = np.where(capture_reference, self.r_n + 1, self.r_n)
            # the reference is the mean ratio over ratio_capture_steps captured windows, then held.
            ready =capture_reference & (self.r_n >= params.ratio_capture_steps)
            self.r_ref = np.where(ready, self.r_acc / np.maximum(self.r_n, 1), self.r_ref)
            hold = self.data_ok & np.isfinite(self.r_ref)
            ratio_error = np.where(hold, (ratio - self.r_ref) / self.r_ref, 0.0)
            # R rises with |x| on the red flank up to the half maximum - R above the reference = too far from the line = a larger fraction alpha (d alpha = 0.75 dR/R at x = 1/sqrt 3, Lorentzian, small swing)
            self.alpha_eye = np.where(hold, np.clip(self.alpha_eye + params.ratio_gain * 0.75 * ratio_error,
                self.alpha_floor,
                                                    params.alpha_max), self.alpha_eye)
        self.ratio = ratio
        # eye P&O on alpha (mode 'po', Sun's lock)
        po = self.data_ok & (params.mode == "po")
        self.po_count = np.where(po, self.po_count + 1, self.po_count)
        # score the eye opening over the second half of each dwell.
        score = po & (self.po_count > params.po_dwell_steps // 2)
        self.po_sum = np.where(score, self.po_sum + eye_opening, self.po_sum)
        self.po_n = np.where(score, self.po_n + 1, self.po_n)
        done = po & (self.po_count >= params.po_dwell_steps) & (self.po_n > 0)
        # at the end of a dwell, reverse direction when the mean eye got worse, then step alpha.
        if np.any(done):
            # mean eye opening over the scored half of the dwell.
            mean_eye = self.po_sum / np.maximum(self.po_n, 1)
            worse = done & np.isfinite(self.po_prev) & (mean_eye < self.po_prev)
            self.po_dir = np.where(worse, -self.po_dir, self.po_dir)
            self.po_prev = np.where(done, mean_eye, self.po_prev)
            self.alpha_eye = np.where(done, np.clip(self.alpha_eye + params.po_step * self.po_dir, params.alpha_min,
                                                    params.alpha_max), self.alpha_eye)
            # start the next dwell.
            self.po_count = np.where(done, 0, self.po_count)
            self.po_sum = np.where(done, 0.0, self.po_sum)
            self.po_n = np.where(done, 0, self.po_n)

        # inner set-point - eye centre target plus the ones-density canceller (mu1 - mu0 = -D on the red side)
        settled_eye = settled & np.isfinite(self.eye_last)
        eye_target = acquisition.y_bg + self.alpha_eye * (acquisition.y_pk - acquisition.y_bg)
        # mu1 - mu0 = -D when one_is_red, otherwise +D.
        sign = -1.0 if params.one_is_red else 1.0
        monitor_target = eye_target + (self.rho - 0.5) * sign * np.nan_to_num(self.eye_last)
        acquisition.setpoint = np.where(settled_eye, monitor_target, acquisition.setpoint)

        # run the acquisition and inner lock with the corrected set-point.
        acquisition.helper_auto_rearm_failed()
        code = acquisition.helper_update_acquisition(y, valid, clip)

        # threshold for the next window - alternate the trackers
        next_tracker = np.where(self.sent == 0, 1, 0)
        self.thr = np.where(locked, np.where(next_tracker == 0, self.t_hi, self.t_lo), self.thr)
        self.sent = np.where(locked, next_tracker, -1)
        self.hist = np.concatenate([self.hist[1:], self.sent[None]], axis=0)
        return {"tx.heater": code, "datapath.bitstat_threshold": self._helper_threshold_codes()}

    # round the next threshold to a converter code, sending zero for an unset threshold.
    # axes - B = worlds, N = rings.
    def _helper_threshold_codes(
        self: BitStatLock,  # self = controller (mixed units) - heater commands and eye-comparator thresholds - type BitStatLock
    ) -> np.ndarray:  # return = thr (ADC codes) - comparator threshold within [0, thr_max] - type int64 ndarray, shape (B, N)
        return np.clip(np.rint(np.nan_to_num(self.thr)), 0, self.thr_max).astype(np.int64)

    # report the inner lock, eye estimate, threshold, density and ratio diagnostics listed in the class header.
    # axes - B = worlds, N = rings.
    def telemetry(
        self: BitStatLock,  # self = controller (mixed units) - heater commands and eye-comparator thresholds - type BitStatLock
    ) -> dict[str, np.ndarray]:  # return = telemetry (mixed units) - lock, eye, threshold, density and ratio arrays keyed by name - type dict[str, np.ndarray], each shape (B, N)
        acquisition = self.fsm
        return {"state": acquisition.state.astype(float), "locked": acquisition.locked.astype(float),
                "detuning_est_pm": acquisition.physics_detuning_estimate_pm(self.y), "integrator": acquisition.u.copy(),
                "integrator_saturated": acquisition.saturated.astype(float), "eye_codes": self.eye.copy(),
                "eye_center": self.center.copy(), "alpha_eye": self.alpha_eye.copy(), "thr_hi": self.t_hi.copy(),
                "thr_lo": self.t_lo.copy(), "rho": self.rho.copy(), "data_ok": self.data_ok.astype(float),
                "eye_ratio": np.nan_to_num(self.ratio, nan=np.nan), "eye_ratio_ref": self.r_ref.copy()}
