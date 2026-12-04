# Propagate lost self-heating and reacquire after a deep shared optical fade.

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..arm2 import Arm2Options, Arm2TLC
from ..core.common import Mode
from ..core.optics import drop_avg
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


class OpticalFadeCore(Arm2TLC):
    def __init__(self, pp, cp, *, arm2, heater_law, experiment):
        super().__init__(pp, cp, options=arm2)
        self.heater_law = heater_law
        self.experiment = experiment
        self.reference = np.full(self.N, np.nan)
        self.low_count = np.zeros(self.N, int)
        self.level = np.full(self.N, np.nan)
        self.sweeps: dict[int, Sweep] = {}
        self.optical_delta = np.zeros((2, self.N))
        self.extra_delta = np.zeros(self.N)
        self.last_model_heater = np.zeros(self.N)
        self.relock_hold_until = np.zeros(self.N, int)
        self.locked_scale = np.full(self.N, np.nan)
        self.events: list[tuple[float, int, str, float, float]] = []
        self.install_ukf_hooks()

    def install_ukf_hooks(self):
        """Attach the fade prediction to the current UKF, including a decorated UKF."""
        predict = self.ukf.predict
        update = self.ukf.update

        def predict_with_absorption(thermal_change):
            predict(thermal_change + self.extra_delta)

        def update_after_sweep(measurement):
            fresh = self.k >= self.relock_hold_until
            if not fresh.all():
                measurement = {**measurement, "ok_lock": measurement["ok_lock"] & fresh}
            update(measurement)
            if self.experiment.hold_measured_scale:
                self.ukf.x[2 * self.N:] = np.where(np.isfinite(self.locked_scale), self.locked_scale, self.ukf.pscale)

        self.ukf.predict = predict_with_absorption
        self.ukf.update = update_after_sweep

    def _raw_monitor(self, pd):
        # Use the fast delivered block, even when the long lock-in window is stale.
        # Require enough real, unclipped ADC samples; a missing or saturated block is not a fade.
        valid = np.isfinite(pd) & (pd >= 0) & (pd < 1.0 - 2.0 ** -self.pp.pd_bits)
        count = valid.sum(axis=0)
        total = np.where(valid, pd, 0).sum(axis=0)
        return np.divide(total, count, out=np.full(self.N, np.nan), where=count >= max(3, pd.shape[0] // 2))

    def _power_level(self, i):
        return float(drop_avg(self.sp.targets[i], self.cal.hwhm[i], self.cal.mod))

    def _code(self, power):
        return float(self.heater_law.code_max * np.sqrt(np.clip(power, 0.0, 1.0)))

    def _start_sweep(self, i, time):
        power = float(self.u_cmd[i])
        code = self._code(power)
        scale = self.reference[i] / self._power_level(i)
        sw = Sweep(code, self.reference[i], scale, power, self.k, code,
                   lower_bound=max(code - 1500.0, self.heater_law.code_min),
                   upper_bound=min(code + self.experiment.search_span_codes, self.heater_law.code_max))
        self.sweeps[i] = sw
        self.locked_scale[i] = np.nan
        self.events.append((time, i, "fade", code, self.level[i] / self.reference[i]))
        if self.experiment.enable_reacquisition:
            self.modes[i] = Mode.REACQUIRE
            self.acq[i] = {}
            self.ukf.init_ring(i, self.ukf.delta[i], var=100.0, p=scale)

    def _predict_absorption(self, i, sw):
        # P_drop and P_abs use the same normalized Lorentzian in the TLC plant prior.
        # Their ratio tracks relative *absorbed* power even when detuning contributes to the fade.
        if not self.experiment.enable_process_model or not np.isfinite(self.level[i]):
            return
        heat_frac = np.clip(self.level[i] / sw.start_level, 0.0, 2.0)
        optical_power = self.pp.abs_frac * self.cal.p_laser[i] * 1e-3 * self._power_level(i)
        residues = np.array([self.pp.r_shf, self.pp.r_shs])
        taus = np.array([self.pp.tau_shf, self.pp.tau_shs])
        change = self.cal.kappa * residues * optical_power * (heat_frac - 1.0)
        previous = self.optical_delta[:, i].copy()
        self.optical_delta[:, i] += -np.expm1(-self.cp.ts / taus) * (change - previous)
        extra = float(np.sum(self.optical_delta[:, i] - previous))
        if self.experiment.enable_reacquisition:
            # The inherited predictor disables its closed-loop heater gain in ACQUIRE/REACQUIRE.
            # During the scan, propagate the open-loop heater contribution separately.
            heater = self.cal.dc_gain_open()[i] * (self.u_cmd[i] - sw.start_power)
            extra += heater - self.last_model_heater[i]
            self.last_model_heater[i] = heater
        self.extra_delta[i] = extra

    def _capture(self, i, sw, time):
        line_peak = float(drop_avg(0.0, self.cal.hwhm[i], self.cal.mod))
        scale = sw.peak_level / line_peak
        ratio = np.clip(scale / sw.start_scale, 0.15, 1.0)
        if self.experiment.enable_process_model:
            old_h = self.model.h(self.out.u_prev)
            old_ghs, old_gx = self.model.ghs.copy(), self.model.gx.copy()
            self.cal.p_laser[i] *= ratio
            self._refresh_model()
            self.model.z_hs *= self.model.ghs / old_ghs
            old_x = old_gx @ self.out.u_prev
            new_x = self.model.gx @ self.out.u_prev
            self.model.z_x *= np.divide(new_x, old_x, out=np.ones(self.N), where=np.abs(old_x) > 1e-9)
            offset = self.model.h(self.out.u_prev) - old_h
            for past in self.h_hist:
                past += offset
        self.ukf.init_ring(i, self.sp.targets[i], var=4.0, p=scale)
        self.locked_scale[i] = scale
        self.ukf.gated[i] = 0
        self.ukf.qm[i] = 1
        self.modes[i] = Mode.TRACK
        # A scan measures the optical scale at its peak, so there is no need for the
        # ordinary point-initialized scale to wander during the post-acquisition window.
        self._track_since[i] = time - self.arm2.stiff_settle_s
        self.lol_count[i] = 0
        self.relock_hold_until[i] = self.k + int(round(self.cp.lockin_window / self.cp.ts))
        self.reference[i] = self.level[i]
        self.low_count[i] = 0
        self.extra_delta[i] = 0.0
        self.optical_delta[:, i] = 0.0
        self.last_model_heater[i] = 0.0
        self.events.append((time, i, "capture", self._code(self.u_cmd[i]), ratio))
        del self.sweeps[i]

    def _advance_sweep(self, i, sw, time):
        if sw.stage == "failed":
            return
        elapsed = (self.k - sw.start_step) * self.cp.ts
        if elapsed >= self.experiment.search_timeout_s:
            sw.stage = "failed"
            sw.command_code = sw.start_code
            self.events.append((time, i, "timeout", self._code(self.u_cmd[i]), self.level[i]))
            return
        level = self.level[i]
        code = self._code(self.u_cmd[i])
        if not np.isfinite(level):
            return

        if sw.stage == "up":
            if code >= sw.start_code + 300.0 and level > sw.peak_level:
                sw.peak_level, sw.peak_code = level, code
            if sw.peak_level >= 0.30 * sw.start_level and level < 0.975 * sw.peak_level:
                sw.stage = "map"
                sw.map_step = self.k
                self.events.append((time, i, "map", code, level))
            else:
                sw.command_code = min(sw.command_code + self.experiment.scan_step_codes, sw.upper_bound)
                return
        if sw.stage == "map":
            if level > sw.peak_level:
                sw.peak_level, sw.peak_code = level, code
            mature_peak = sw.peak_level >= 0.50 * sw.start_level and self.k - sw.map_step >= 8
            if mature_peak and code < sw.peak_code - 100.0 and level < 0.94 * sw.peak_level:
                sw.stage = "return"
                self.events.append((time, i, "peak", sw.peak_code, sw.peak_level))
            else:
                sw.command_code = max(sw.command_code - self.experiment.probe_step_codes, sw.lower_bound)
            return

        target = self._power_level(i) * sw.peak_level / float(drop_avg(0.0, self.cal.hwhm[i], self.cal.mod))
        if code > sw.peak_code + 80.0 and 0.94 * target <= level <= 1.02 * target:
            self._capture(i, sw, time)
        else:
            jump = self.experiment.probe_step_codes if code >= sw.peak_code else self.experiment.scan_step_codes
            sw.command_code = min(sw.command_code + jump, sw.upper_bound)

    def step(self, pd, t_block_start):
        time = t_block_start + self.cp.ts
        self.level = self._raw_monitor(pd)
        self.extra_delta[:] = 0.0
        good = np.isfinite(self.level)
        self.reference = np.where(good & ~np.isfinite(self.reference), self.level, self.reference)
        low = good & (self.reference > 0.08) & (self.level < self.experiment.fade_ratio * self.reference)
        self.low_count = np.where(low, self.low_count + 1, 0)
        eligible = (np.isin(self.modes, (Mode.TRACK, Mode.HOLD)) & (self.u_cmd > 0.04)
                    & (self.k >= self.relock_hold_until) & (self.low_count >= 2))
        common_fade = np.count_nonzero(eligible) > self.N // 2
        for i in range(self.N):
            if i in self.sweeps:
                sw = self.sweeps[i]
                if sw.stage != "failed":
                    self._predict_absorption(i, sw)
                if self.experiment.enable_reacquisition:
                    self._advance_sweep(i, sw, time)
                elif self.k - sw.start_step >= round(self.experiment.search_timeout_s / self.cp.ts):
                    del self.sweeps[i]
                    self.reference[i] = self.level[i]
                    self.optical_delta[:, i] = 0.0
                continue
            if self.k * self.cp.ts >= 0.004 and common_fade and eligible[i]:
                self._start_sweep(i, time)
                self._predict_absorption(i, self.sweeps[i])
            elif good[i] and not low[i]:
                self.reference[i] += 0.08 * (self.level[i] - self.reference[i])
        return super().step(pd, t_block_start)

    def _supervise(self, z1, y0, valid, invalid):
        if not self.experiment.enable_reacquisition:
            return super()._supervise(z1, y0, valid, invalid)
        for i in self.sweeps:
            self.modes[i] = Mode.INIT
        try:
            super()._supervise(z1, y0, valid & (self.k >= self.relock_hold_until), invalid)
        finally:
            for i, sw in self.sweeps.items():
                self.modes[i] = Mode.HOLD if sw.stage == "failed" else Mode.REACQUIRE

    def _planned_command(self, i):
        if self.experiment.enable_reacquisition and i in self.sweeps:
            return float(self.heater_law.u_from_code(self.sweeps[i].command_code))
        return super()._planned_command(i)


def _make_core(spec, *, ts, n_out, params, decorate=None):
    # Use the shipped adapter for timing, priors, and unit conversion; replace only its inner core.
    core = FaithfulCore(spec, ts=ts, n_out=n_out, dither_shape=params.dither_shape,
                        tone_plan=params.tone_plan, cp_overrides=params.cp_overrides,
                        pp_overrides=params.pp_overrides)
    law = HeaterLaw(spec.heater_dac.code_min, spec.heater_dac.code_max)
    core.ctl = OpticalFadeCore(core.priors.pp, core.priors.cp,
                               arm2=Arm2Options.from_dict(params.arm2), heater_law=law, experiment=params)
    core._add_dac_latency(spec.heater_dac.latency_ticks * spec.tick_s)
    if decorate is not None:
        decorate(core)
        core.ctl.install_ukf_hooks()
    return core
