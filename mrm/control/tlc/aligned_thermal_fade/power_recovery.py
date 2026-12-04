# Propagate lost self-heating and reacquire after a deep shared optical fade.

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from mrm.control.api import ControllerSpec

from ..arm2 import Arm2Options, Arm2TLC
from ..controller import TlcArm2Controller
from ..core.common import Mode
from ..core.optics import physics_data_averaged_drop
from ..core.params import ControllerParams, PlantParams
from ..faithful_core import FaithfulCore
from ..units import HeaterLaw


@dataclass
class Sweep:
    start_code: float
    start_level: float
    start_scale: float
    start_power: float
    start_step: int
    command_code: float
    stage: str = "up"
    peak_level: float = 0.0
    peak_code: float = 0.0
    lower_bound: float = 0.0
    upper_bound: float = 0.0
    map_step: int = 0


# the UKF hooks that add the fade's predicted detuning to each prediction and skip lock-in updates during a relock hold.
class UkfFadeHooks:

    # keep the core and the filter's prediction and correction as they were when the hooks were installed.
    # axes - N = rings.
    def __init__(
        self: UkfFadeHooks,  # self = hooks (mixed units) - the core and the filter steps being wrapped - type UkfFadeHooks
        core: OpticalFadeCore,  # core = controller core (mixed units) - fade core supplying the extra detuning and hold state - type OpticalFadeCore
        predict: Callable[[np.ndarray], None],  # predict = prediction (GHz) - the filter's prediction step taking a detuning change of shape (N,) - type callable
        update: Callable[[dict], None],  # update = correction (mixed units) - the filter's correction step taking a measurement dict of arrays of length N - type callable
    ) -> None:  # return = None - stores the core and the wrapped steps on self - type None
        self.core = core
        self.predict = predict
        self.update = update

    # predict with the heater detuning change plus the fade's extra detuning of this block.
    # axes - N = rings.
    def physics_predict_with_absorption(
        self: UkfFadeHooks,  # self = hooks (mixed units) - the core and the filter steps being wrapped - type UkfFadeHooks
        thermal_change: np.ndarray,  # thermal_change = Delta_h (GHz) - heater detuning change of this update from the thermal model, shape (N,) - type float64 ndarray
    ) -> None:  # return = None - the wrapped prediction updates the filter state in place - type None
        # the detuning change is the heater term plus the extra fade term, Delta_h + Delta_extra.
        self.predict(thermal_change + self.core.extra_delta)

    # correct the filter without lock-in data from rings still in their relock hold, then hold any measured DC scale.
    # axes - S = monitor samples in the block, N = rings.
    def helper_update_after_sweep(
        self: UkfFadeHooks,  # self = hooks (mixed units) - the core and the filter steps being wrapped - type UkfFadeHooks
        measurement: dict,  # measurement = m (mixed units) - lock-in and block DC measurements with their noise and validity, arrays of length N or shape (S, N) - type dict of ndarray values
    ) -> None:  # return = None - the wrapped correction and the scale hold update the filter state in place - type None
        core = self.core
        fresh = core.k >= core.relock_hold_until
        # rings still in their relock hold lose their lock-in measurement this step.
        if not fresh.all():
            # a copy of the measurement keeps ok_lock only for fresh rings.
            measurement = {**measurement, "ok_lock": measurement["ok_lock"] & fresh}
        self.update(measurement)
        # a ring with a measured scale keeps it, and the others keep the filter's estimate.
        if core.experiment.hold_measured_scale:
            # the DC scales are the last N states, from entry 2N.
            core.ukf.x[2 * core.N:] = np.where(np.isfinite(core.locked_scale), core.locked_scale, core.ukf.packing_view_dc_scale)


# second-arm TLC core that detects a deep shared fade, propagates the lost self-heating and sweeps each ring back to its line.
class OpticalFadeCore(Arm2TLC):

    # build the second-arm core and clear the fade, sweep and relock state of every ring.
    # axes - N = rings.
    def __init__(
        self: OpticalFadeCore,  # self = core (mixed units) - second-arm TLC with fade detection and reacquisition sweeps - type OpticalFadeCore
        pp: PlantParams,  # pp = plant (mixed units) - plant priors of the core - type PlantParams
        cp: ControllerParams,  # cp = controller (mixed units) - controller parameters of the core - type ControllerParams
        *,
        arm2: Arm2Options,  # arm2 = options (mixed units) - the selected second-arm adaptations - type Arm2Options
        heater_law: HeaterLaw,  # heater_law = law (codes) - heater DAC code range and the square-law code to power conversion - type HeaterLaw
        experiment: TlcArm2Controller.Params,  # experiment = settings (mixed units) - controller Params with the fade ratio, scan steps, search span and timeout, and the enable flags - type TlcArm2Controller.Params
    ) -> None:  # return = None - stores the settings and the cleared per-ring fade state, then installs the UKF hooks - type None
        super().__init__(pp, cp, options=arm2)
        self.heater_law = heater_law
        self.experiment = experiment
        # reference and current monitor levels are unknown until the first block.
        self.reference = np.full(self.N, np.nan)
        self.low_count = np.zeros(self.N, int)
        self.level = np.full(self.N, np.nan)
        self.sweeps: dict[int, Sweep] = {}
        # the fast and slow optical self-heating detuning and the extra predicted detuning start at zero.
        self.optical_delta = np.zeros((2, self.N))
        self.extra_delta = np.zeros(self.N)
        self.last_model_heater = np.zeros(self.N)
        # no ring is in a relock hold or has a measured scale, and the event log starts empty.
        self.relock_hold_until = np.zeros(self.N, int)
        self.locked_scale = np.full(self.N, np.nan)
        self.events: list[tuple[float, int, str, float, float]] = []
        self.assembly_ukf_fade_hooks()

    # attach the fade prediction to the current UKF, including a decorated UKF.
    def assembly_ukf_fade_hooks(
        self: OpticalFadeCore,  # self = core (mixed units) - second-arm TLC with fade detection and reacquisition sweeps - type OpticalFadeCore
    ) -> None:  # return = None - replaces the filter's prediction and correction attributes with the hooks - type None
        hooks = UkfFadeHooks(self, self.ukf.solver_predict_ring_states, self.ukf.solver_correct_ring_states)
        # the core calls the filter steps by these attribute names, so the hooks replace them on the instance.
        self.ukf.solver_predict_ring_states = hooks.physics_predict_with_absorption
        self.ukf.solver_correct_ring_states = hooks.helper_update_after_sweep

    # mean monitor level of each ring over one block of samples.
    # axes - S = monitor samples in the block, N = rings.
    def _helper_block_monitor_level(
        self: OpticalFadeCore,  # self = core (mixed units) - second-arm TLC with fade detection and reacquisition sweeps - type OpticalFadeCore
        pd: np.ndarray,  # pd = y (FS) - monitor photodiode samples as fractions of ADC full scale, shape (S, N) - type float64 ndarray
    ) -> np.ndarray:  # return = level (FS) - mean of the valid samples of each ring, NaN with fewer than max(3, S // 2) valid samples, shape (N,) - type float64 ndarray
        # Use the fast delivered block, even when the long lock-in window is stale.
        # Require enough real, unclipped ADC samples; a missing or saturated block is not a fade.
        valid = np.isfinite(pd) & (pd >= 0) & (pd < 1.0 - 2.0 ** -self.pp.pd_bits)
        count = valid.sum(axis=0)
        total = np.where(valid, pd, 0).sum(axis=0)
        # the level is total / count where at least max(3, S // 2) samples are valid.
        return np.divide(total, count, out=np.full(self.N, np.nan), where=count >= max(3, pd.shape[0] // 2))

    # normalized drop level at ring i's tracking setpoint.
    def _physics_target_drop_level(
        self: OpticalFadeCore,  # self = core (mixed units) - second-arm TLC with fade detection and reacquisition sweeps - type OpticalFadeCore
        i: int,  # i = ring index (1) - ring whose setpoint is evaluated - type int
    ) -> float:  # return = D_target (1) - data-averaged drop at the setpoint detuning, 1 at resonance - type float
        # the drop lineshape D at the setpoint detuning, half-width and modulation of ring i.
        return float(physics_data_averaged_drop(self.sp.targets[i], self.cal.hwhm[i], self.cal.mod))

    # heater DAC code of a power fraction under the square law code = code_max * sqrt(u).
    def _helper_heater_code(
        self: OpticalFadeCore,  # self = core (mixed units) - second-arm TLC with fade detection and reacquisition sweeps - type OpticalFadeCore
        power: float,  # power = u (1) - heater command as a fraction of full power - type float
    ) -> float:  # return = code (codes) - unrounded heater DAC code, with u clipped to [0, 1] - type float
        # code = code_max * sqrt(u), with u clipped to [0, 1].
        return float(self.heater_law.code_max * np.sqrt(np.clip(power, 0.0, 1.0)))

    # start ring i's reacquisition sweep from its current command after a shared fade.
    def _helper_start_sweep(
        self: OpticalFadeCore,  # self = core (mixed units) - second-arm TLC with fade detection and reacquisition sweeps - type OpticalFadeCore
        i: int,  # i = ring index (1) - ring whose sweep starts - type int
        time: float,  # time = t (s) - controller time at the end of this block - type float
    ) -> None:  # return = None - stores the sweep, logs a fade event and, with reacquisition on, puts the ring in REACQUIRE - type None
        power = float(self.u_cmd[i])
        code = self._helper_heater_code(power)
        # the starting optical scale is the reference level over the setpoint drop level.
        scale = self.reference[i] / self._physics_target_drop_level(i)
        # the sweep spans 1500 codes below to search_span_codes above the start, within the DAC range.
        sw = Sweep(code, self.reference[i], scale, power, self.k, code,
                   lower_bound=max(code - 1500.0, self.heater_law.code_min),
                   upper_bound=min(code + self.experiment.search_span_codes, self.heater_law.code_max))
        self.sweeps[i] = sw
        self.locked_scale[i] = np.nan
        self.events.append((time, i, "fade", code, self.level[i] / self.reference[i]))
        # with reacquisition on, the ring restarts its estimate with a 10 GHz detuning deviation at the new scale.
        if self.experiment.enable_reacquisition:
            self.modes[i] = Mode.REACQUIRE
            self.acq[i] = {}
            self.ukf.helper_reset_ring_estimate(i, self.ukf.packing_view_detuning[i], var=100.0, p=scale)

    # propagate the change in optical self-heating of a sweeping ring into this block's extra detuning.
    def _physics_propagate_absorption_detuning(
        self: OpticalFadeCore,  # self = core (mixed units) - second-arm TLC with fade detection and reacquisition sweeps - type OpticalFadeCore
        i: int,  # i = ring index (1) - sweeping ring - type int
        sw: Sweep,  # sw = sweep (mixed units) - the ring's sweep with its starting level and heater power - type Sweep
    ) -> None:  # return = None - updates optical_delta, last_model_heater and extra_delta of ring i in place - type None
        # P_drop and P_abs use the same normalized Lorentzian in the TLC plant prior.
        # Their ratio tracks relative *absorbed* power even when detuning contributes to the fade.
        if not self.experiment.enable_process_model or not np.isfinite(self.level[i]):
            return
        # heat_frac = level / start_level, clipped to [0, 2], is the absorbed power relative to the start.
        heat_frac = np.clip(self.level[i] / sw.start_level, 0.0, 2.0)
        # optical_power = abs_frac * P_laser (mW to W) * D_target, the absorbed power at the setpoint in watts.
        optical_power = self.pp.abs_frac * self.cal.p_laser[i] * 1e-3 * self._physics_target_drop_level(i)
        # residues R_k in K/W and time constants tau_k in s of the fast and slow self-heating paths.
        residues = np.array([self.pp.r_shf, self.pp.r_shs])
        taus = np.array([self.pp.tau_shf, self.pp.tau_shs])
        # each path's settled detuning change is kappa * R_k * P_abs * (heat_frac - 1), in GHz.
        change = self.cal.kappa * residues * optical_power * (heat_frac - 1.0)
        previous = self.optical_delta[:, i].copy()
        # each path relaxes toward its settled change by 1 - exp(-T_s / tau_k) per step.
        self.optical_delta[:, i] += -np.expm1(-self.cp.ts / taus) * (change - previous)
        # extra is this step's total increment of the two paths.
        extra = float(np.sum(self.optical_delta[:, i] - previous))
        if self.experiment.enable_reacquisition:
            # The inherited predictor disables its closed-loop heater gain in ACQUIRE/REACQUIRE.
            # During the scan, propagate the open-loop heater contribution separately.
            heater = self.cal.physics_open_loop_dc_gain()[i] * (self.u_cmd[i] - sw.start_power)
            # the heater term adds its change since the last step.
            extra += heater - self.last_model_heater[i]
            self.last_model_heater[i] = heater
        self.extra_delta[i] = extra

    # capture ring i at the end of its sweep - rescale the laser power from the sweep peak, restart its estimate and return it to TRACK.
    def _helper_capture_ring(
        self: OpticalFadeCore,  # self = core (mixed units) - second-arm TLC with fade detection and reacquisition sweeps - type OpticalFadeCore
        i: int,  # i = ring index (1) - ring being captured - type int
        sw: Sweep,  # sw = sweep (mixed units) - the ring's sweep with its peak level and starting scale - type Sweep
        time: float,  # time = t (s) - controller time at the end of this block - type float
    ) -> None:  # return = None - updates the calibration, model, estimator and ring state, logs a capture and deletes the sweep - type None
        # the optical scale is the peak level over the lineshape peak D(0), and ratio is its change, clipped to [0.15, 1].
        line_peak = float(physics_data_averaged_drop(0.0, self.cal.hwhm[i], self.cal.mod))
        scale = sw.peak_level / line_peak
        ratio = np.clip(scale / sw.start_scale, 0.15, 1.0)
        # with the process model on, scale p_laser and rescale the model's lag states and heater-detuning history.
        if self.experiment.enable_process_model:
            old_h = self.model.physics_heater_detuning(self.out.u_prev)
            old_ghs, old_gx = self.model.ghs.copy(), self.model.gx.copy()
            self.cal.p_laser[i] *= ratio
            self._assembly_controller_model()
            # the lag states scale by the new over old gains.
            self.model.z_hs *= self.model.ghs / old_ghs
            old_x = old_gx @ self.out.u_prev
            new_x = self.model.gx @ self.out.u_prev
            self.model.z_x *= np.divide(new_x, old_x, out=np.ones(self.N), where=np.abs(old_x) > 1e-9)
            # the stored heater detuning shifts by the model's change at the current command.
            offset = self.model.physics_heater_detuning(self.out.u_prev) - old_h
            # each stored entry is an array updated in place.
            for past in self.h_hist:
                past += offset
        # the ring restarts at its setpoint with a 2 GHz deviation and the measured scale.
        self.ukf.helper_reset_ring_estimate(i, self.sp.targets[i], var=4.0, p=scale)
        self.locked_scale[i] = scale
        self.ukf.gated[i] = 0
        self.ukf.qm[i] = 1
        self.modes[i] = Mode.TRACK
        # A scan measures the optical scale at its peak, so there is no need for the
        # ordinary point-initialized scale to wander during the post-acquisition window.
        self._track_since[i] = time - self.arm2.stiff_settle_s
        self.lol_count[i] = 0
        self.relock_hold_until[i] = self.k + int(round(self.cp.lockin_window / self.cp.ts))
        # the current level becomes the new reference, and the fade state of the ring clears.
        self.reference[i] = self.level[i]
        self.low_count[i] = 0
        self.extra_delta[i] = 0.0
        self.optical_delta[:, i] = 0.0
        self.last_model_heater[i] = 0.0
        # log the capture and end the ring's sweep.
        self.events.append((time, i, "capture", self._helper_heater_code(self.u_cmd[i]), ratio))
        del self.sweeps[i]

    # step ring i's sweep - ramp up to a peak, map back across it, then return up to the setpoint level and capture.
    def _helper_scan_sweep(
        self: OpticalFadeCore,  # self = core (mixed units) - second-arm TLC with fade detection and reacquisition sweeps - type OpticalFadeCore
        i: int,  # i = ring index (1) - sweeping ring - type int
        sw: Sweep,  # sw = sweep (mixed units) - the ring's sweep, whose stage and command code are updated - type Sweep
        time: float,  # time = t (s) - controller time at the end of this block - type float
    ) -> None:  # return = None - updates the sweep and logs stage events, or captures the ring - type None
        # a failed sweep stays failed.
        if sw.stage == "failed":
            return
        # elapsed search time in seconds since the sweep started.
        elapsed = (self.k - sw.start_step) * self.cp.ts
        # past the search timeout the sweep fails and returns to its starting code.
        if elapsed >= self.experiment.search_timeout_s:
            sw.stage = "failed"
            sw.command_code = sw.start_code
            self.events.append((time, i, "timeout", self._helper_heater_code(self.u_cmd[i]), self.level[i]))
            # nothing further is commanded for a failed sweep.
            return
        level = self.level[i]
        code = self._helper_heater_code(self.u_cmd[i])
        # a missing monitor level leaves the sweep where it is for this block.
        if not np.isfinite(level):
            return

        # ramp up: track the highest level 300 codes past the start, and map once the level falls 2.5 % below a peak of at least 30 %.
        if sw.stage == "up":
            # a higher level past the first 300 codes becomes the peak.
            if code >= sw.start_code + 300.0 and level > sw.peak_level:
                sw.peak_level, sw.peak_code = level, code
            # a fall below 97.5 % of a peak of at least 30 % of the start level begins the map stage.
            if sw.peak_level >= 0.30 * sw.start_level and level < 0.975 * sw.peak_level:
                sw.stage = "map"
                sw.map_step = self.k
                self.events.append((time, i, "map", code, level))
            else:
                # otherwise ramp up by scan_step_codes, capped at the upper bound.
                sw.command_code = min(sw.command_code + self.experiment.scan_step_codes, sw.upper_bound)
                # the ramp continues on the next block.
                return
        # map: step back down in probe steps, tracking the peak until the level falls 6 % below a mature peak.
        if sw.stage == "map":
            # a higher level becomes the peak.
            if level > sw.peak_level:
                sw.peak_level, sw.peak_code = level, code
            # a mature peak is at least half the start level and at least 8 steps into the map.
            mature_peak = sw.peak_level >= 0.50 * sw.start_level and self.k - sw.map_step >= 8
            # 100 codes below a mature peak with the level under 94 % of it, return up toward the setpoint.
            if mature_peak and code < sw.peak_code - 100.0 and level < 0.94 * sw.peak_level:
                sw.stage = "return"
                self.events.append((time, i, "peak", sw.peak_code, sw.peak_level))
            else:
                # otherwise step down by probe_step_codes, limited by the lower bound.
                sw.command_code = max(sw.command_code - self.experiment.probe_step_codes, sw.lower_bound)
            # the return stage starts on the next block.
            return

        # return: the setpoint level is D_target * peak_level / D(0).
        target = self._physics_target_drop_level(i) * sw.peak_level / float(physics_data_averaged_drop(0.0, self.cal.hwhm[i], self.cal.mod))
        # 80 codes past the peak with the level within 94-102 % of target, the ring is captured.
        if code > sw.peak_code + 80.0 and 0.94 * target <= level <= 1.02 * target:
            self._helper_capture_ring(i, sw, time)
        else:
            # probe steps above the peak code and scan steps below it, capped at the upper bound.
            jump = self.experiment.probe_step_codes if code >= sw.peak_code else self.experiment.scan_step_codes
            sw.command_code = min(sw.command_code + jump, sw.upper_bound)

    # detect a shared deep fade, step every sweep, then run the second-arm core's block step.
    # axes - S = monitor samples in the block, K = output samples in one control step, N = rings.
    def helper_control_block_step(
        self: OpticalFadeCore,  # self = core (mixed units) - second-arm TLC with fade detection and reacquisition sweeps - type OpticalFadeCore
        pd: np.ndarray,  # pd = y (FS) - monitor photodiode samples of this block as fractions of ADC full scale, shape (S, N) - type float64 ndarray
        t_block_start: float,  # t_block_start = t_0 (s) - time of the first PD sample of this block - type float
    ) -> np.ndarray:  # return = seq (1) - heater output samples for the next block with dither, fraction of full scale, shape (K, N) - type float64 ndarray
        # events are stamped at the end of the block, and the extra detuning is rebuilt each block.
        time = t_block_start + self.cp.ts
        self.level = self._helper_block_monitor_level(pd)
        self.extra_delta[:] = 0.0
        good = np.isfinite(self.level)
        # the first finite level of a ring becomes its reference.
        self.reference = np.where(good & ~np.isfinite(self.reference), self.level, self.reference)
        # a level below fade_ratio of a reference above 0.08 FS is low, counted over consecutive blocks.
        low = good & (self.reference > 0.08) & (self.level < self.experiment.fade_ratio * self.reference)
        self.low_count = np.where(low, self.low_count + 1, 0)
        # a tracking or held ring with heater above 0.04, out of relock hold and low for two blocks, is eligible.
        eligible = (np.isin(self.modes, (Mode.TRACK, Mode.HOLD)) & (self.u_cmd > 0.04)
                    & (self.k >= self.relock_hold_until) & (self.low_count >= 2))
        # a fade is common when more than half the rings are eligible.
        common_fade = np.count_nonzero(eligible) > self.N // 2
        # each ring either steps its sweep, starts one, or follows its reference.
        for i in range(self.N):
            # a sweeping ring propagates its absorption and steps or times out its sweep.
            if i in self.sweeps:
                sw = self.sweeps[i]
                # a failed sweep no longer propagates absorption.
                if sw.stage != "failed":
                    self._physics_propagate_absorption_detuning(i, sw)
                # with reacquisition on, the sweep steps.
                if self.experiment.enable_reacquisition:
                    self._helper_scan_sweep(i, sw, time)
                elif self.k - sw.start_step >= round(self.experiment.search_timeout_s / self.cp.ts):
                    # without reacquisition the sweep ends at the timeout and the ring takes its current level as reference.
                    del self.sweeps[i]
                    self.reference[i] = self.level[i]
                    self.optical_delta[:, i] = 0.0
                # a sweeping ring is finished for this block.
                continue
            # after 4 ms, a common fade starts a sweep on every eligible ring.
            if self.k * self.cp.ts >= 0.004 and common_fade and eligible[i]:
                self._helper_start_sweep(i, time)
                self._physics_propagate_absorption_detuning(i, self.sweeps[i])
            elif good[i] and not low[i]:
                # a healthy level pulls the reference 8 % of the way toward it.
                self.reference[i] += 0.08 * (self.level[i] - self.reference[i])
        # the second-arm core then runs its own block step.
        return super().helper_control_block_step(pd, t_block_start)

    # supervise with sweeping rings kept out of the source state machine, then restore their sweep modes.
    # axes - N = rings.
    def _helper_supervise(
        self: OpticalFadeCore,  # self = core (mixed units) - second-arm TLC with fade detection and reacquisition sweeps - type OpticalFadeCore
        z1: np.ndarray,  # z1 = z_1 (1) - first-harmonic lock-in amplitude over the DC level of each ring, shape (N,) - type float64 ndarray
        y0: np.ndarray,  # y0 = y_0 (FS) - block-mean photodiode level of each ring as a fraction of full scale, shape (N,) - type float64 ndarray
        valid: np.ndarray,  # valid = valid (1) - True for rings whose lock-in window is usable, shape (N,) - type bool ndarray
        invalid: np.ndarray,  # invalid = invalid (1) - True for rings whose conditioner flagged this block's samples, shape (N,) - type bool ndarray
    ) -> None:  # return = None - modes, acquisition records, counters and estimator rings are updated in place - type None
        # without reacquisition the second-arm supervisor runs unchanged.
        if not self.experiment.enable_reacquisition:
            return super()._helper_supervise(z1, y0, valid, invalid)
        # sweeping rings appear as INIT, which the supervisor leaves alone.
        for i in self.sweeps:
            self.modes[i] = Mode.INIT
        # rings in their relock hold supervise with an invalid lock-in window.
        try:
            # valid is cleared for any ring whose relock hold has not ended.
            super()._helper_supervise(z1, y0, valid & (self.k >= self.relock_hold_until), invalid)
        finally:
            # a failed sweep holds, and an active one stays in REACQUIRE.
            for i, sw in self.sweeps.items():
                # HOLD for a failed sweep, REACQUIRE otherwise.
                self.modes[i] = Mode.HOLD if sw.stage == "failed" else Mode.REACQUIRE

    # planned heater command of a ring that is not tracking - a sweeping ring follows its sweep code.
    def _helper_planned_command(
        self: OpticalFadeCore,  # self = core (mixed units) - second-arm TLC with fade detection and reacquisition sweeps - type OpticalFadeCore
        i: int,  # i = ring index (1) - ring whose planned command is returned - type int
    ) -> float:  # return = u (1) - planned heater command of ring i for this step, fraction of full scale - type float
        # with reacquisition on, a sweeping ring's command is its sweep code converted to power.
        if self.experiment.enable_reacquisition and i in self.sweeps:
            return float(self.heater_law.physics_power_fraction_from_code(self.sweeps[i].command_code))
        # other rings follow the second-arm plan.
        return super()._helper_planned_command(i)


# build the shipped adapter with an optical fade core in place of its inner core.
# decorate, when given, modifies the adapter before the UKF hooks are installed on its final filter.
def assembly_optical_fade_core(
    spec: ControllerSpec,  # spec = spec (mixed units) - controller interface with the nominal design and heater DAC range and latency - type ControllerSpec
    *,
    ts: float,  # ts = T_s (s) - core period the adapter runs the core at - type float
    n_out: int,  # n_out = n_out (samples) - heater samples the adapter emits per core step - type int
    params: TlcArm2Controller.Params,  # params = settings (mixed units) - controller Params with dither, tone plan, overrides, second-arm options and the fade settings - type TlcArm2Controller.Params
    decorate: Callable[[FaithfulCore], None] | None = None,  # decorate = decorator (1) - modifies the adapter in place before the UKF hooks are reinstalled, or None - type callable or None
) -> FaithfulCore:  # return = core (mixed units) - adapter whose inner core is the optical fade core - type FaithfulCore
    # Use the shipped adapter for timing, priors, and unit conversion; replace only its inner core.
    core = FaithfulCore(spec, ts=ts, n_out=n_out, dither_shape=params.dither_shape,
                        tone_plan=params.tone_plan, cp_overrides=params.cp_overrides,
                        pp_overrides=params.pp_overrides)
    law = HeaterLaw(spec.heater_dac.code_min, spec.heater_dac.code_max)
    core.ctl = OpticalFadeCore(core.priors.pp, core.priors.cp,
                               arm2=Arm2Options.assembly_options_from_mapping(params.arm2), heater_law=law, experiment=params)
    # the DAC latency is latency_ticks ticks of tick_s seconds.
    core._helper_add_dac_latency(spec.heater_dac.latency_ticks * spec.tick_s)
    # a decorator may replace the filter, so the hooks are installed again on the final one.
    if decorate is not None:
        decorate(core)
        core.ctl.assembly_ukf_fade_hooks()
    return core
