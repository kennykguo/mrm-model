# find a resonance by heater sweep, measure its true peak, then lock on its stable flank.
# with strong optical self-heating, increasing heater power follows the cold branch until a fold.
# the ring can jump onto the hot branch beyond the monitor peak.
# recorded nominal g26 behavior showed a 0.4 nm jump within 4 us, landing 0.1–0.2 nm red near half peak, with about 1.2 nm of hot-branch tuning.
# that landing is not the peak.
# decreasing heater from the stable branch can approach the peak smoothly.
# UP finds a rise above background followed by a decline.
# DOWN slowly measures the peak and slope.
# REAPPROACH returns to the same resonance's stable side.
# LOCK holds
# target = background + alpha*(peak-background).
# alpha is a target hyperparameter, default 0.5.
# its background subtraction differs from PiLock's
# fraction of the entire measured reading.
# only side='red' is implemented.
# MAP records every up-sweep crossing for a supervisor.
# PARK approaches a drive from below to reproduce an up-sweep's hysteresis history.
# failures retry within a window, then park low and optionally rearm.
# RampFSM is the vectorized (B, N) algorithm.
# RampAcquire wraps it as a controller.
# AcquireThenLock hands acquisition to another lock controller.
# factory calibration, bit-statistics, and WDM supervision also use the FSM.
# only simultaneous scheduling is supported.
# DAC facts are sufficient.
# granted nominal heater/optics knowledge improves steps and telemetry.
# never read Truth or sampled parameters.
# sources — PAT-3, US12470304B2 claims 7–10 - public Lightmatter notes section 3.2 - thermal/control C1 - Sun et al. 2015 and Kramnik et al. 2024.
# tests/verification/test_ctrl_b_ramp.py checks reference behavior.
from __future__ import annotations

import numpy as np

from mrm.control.api import BaseController, ControllerSpec, Observation
from mrm.control.baselines.acquisition.sweep import (
    ST_DOWN,
    ST_FAIL,
    ST_HOLD,
    ST_IDLE,
    ST_LOCK,
    ST_PARK,
    ST_REAPPROACH,
    ST_UP,
    STATE_NAMES,
    RampFSM,
    RampParams,
    helper_monitor_mean_with_clip_flag,
    validation_simultaneous_schedule,
)
from mrm.control.calibration import helper_code_from_drive
from mrm.control.registry import assembly_register_controller

__all__ = [
    'AcquireThenLock',
    'RampAcquire',
    'RampFSM',
    'RampParams',
    'STATE_NAMES',
    'ST_DOWN',
    'ST_FAIL',
    'ST_HOLD',
    'ST_IDLE',
    'ST_LOCK',
    'ST_PARK',
    'ST_REAPPROACH',
    'ST_UP',
    'helper_monitor_mean_with_clip_flag',
    'validation_simultaneous_schedule',
]


# PAT-3 ramp-and-maximize acquisition with the red-side lock hand-off (module comments), every ring at once.
# `controller.params` = the fields of `RampParams`.
# Writes `tx.heater` only.
# telemetry (B, N) - state, locked, detuning_est_pm, integrator (lock integrator, codes), integrator_saturated, peak_level (codes), peak_code, background (codes), setpoint (codes), jumps (bistability jumps seen), clipped (a monitor sample clipped during the search).
@assembly_register_controller("ramp_acquire")
class RampAcquire(BaseController):
    name = "ramp_acquire"
    Params = RampParams

    def reset(
        self: RampAcquire,  # self = controller (mixed units) - heater-search state for the rings on the bus - type RampAcquire
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> None:
        super().reset(spec)
        validation_simultaneous_schedule(spec, self.name)
        if self.params.side != "red":
            raise ValueError("RampAcquire: only side='red' (the self-heating-stable side) is implemented")
        self.fsm = RampFSM(spec, self.params)
        self.delay_ticks = int(round(self.params.start_delay_s / spec.tick_s))
        self.t0: int | None = None          # tick of the first step after reset (the start delay counts from it)
        self.started = False
        self.y = np.full((spec.n_batch, spec.n_rings), np.nan)

    def step(
        self: RampAcquire,  # self = controller (mixed units) - heater-search state for the rings on the bus - type RampAcquire
        obs: Observation,
    ) -> dict[str, np.ndarray]:
        acquisition = self.fsm
        y, valid, clip = helper_monitor_mean_with_clip_flag(obs, None if np.all(np.isnan(self.y)) else self.y)
        self.y = y
        if self.t0 is None:
            self.t0 = int(obs.tick)
        if not self.started:
            # rings outside params.rings keep their latched register
            applied_codes = np.asarray(obs.sensors["tx.heater.applied"], dtype=np.int64)
            acquisition.code = np.where(acquisition.active, acquisition.code, applied_codes)
            if obs.tick - self.t0 < self.delay_ticks:
                return {"tx.heater": acquisition.code.copy()}
            acquisition.helper_start_search(np.ones((acquisition.B, acquisition.N), bool))
            self.started = True
        acquisition.helper_auto_rearm_failed()
        return {"tx.heater": acquisition.helper_update_acquisition(y, valid, clip)}

    def telemetry(
        self: RampAcquire,  # self = controller (mixed units) - heater-search state for the rings on the bus - type RampAcquire
    ) -> dict[str, np.ndarray]:
        acquisition = self.fsm
        peak_codes = np.where(np.isfinite(acquisition.w_pk), helper_code_from_drive(np.nan_to_num(acquisition.w_pk),
            acquisition.code_max, acquisition.q), -1)
        return {"state": acquisition.state.astype(float), "locked": acquisition.locked.astype(float),
                "detuning_est_pm": acquisition.physics_detuning_estimate_pm(self.y), "integrator": acquisition.u.copy(),
                "integrator_saturated": acquisition.saturated.astype(float), "peak_level": acquisition.y_pk.copy(),
                "peak_code": peak_codes.astype(float), "background": acquisition.y_bg.copy(),
                    "setpoint": acquisition.setpoint.copy(),
                "jumps": acquisition.jumps.astype(float), "clipped": acquisition.clipped.astype(float)}


# acquire with RampAcquire, then hand all later observations to another controller.
# wait until every active ring stays locked for handoff_steps, then reset the lock controller with the same spec.
# its handoff sees stable-side state and applied heater codes.
# construct the lock controller at initialization because the runner reads latency_ticks before reset.
# use that one pipeline depth for the whole run.
# acquisition tolerates the added delay through its measurement/drive tracking.
# acquire supplies RampParams.
# lock supplies a registry name and params.
# CompositeController cannot sequence this handoff because its children all run from the start.
@assembly_register_controller("acquire_then_lock")
class AcquireThenLock(BaseController):
    name = "acquire_then_lock"

    def __init__(
        self: AcquireThenLock,  # self = controller (mixed units) - acquisition controller and the lock controller that takes over - type AcquireThenLock
        acquire=None,
        lock=None,
        handoff_steps: int = 20,
        lock_controller=None,
    ) -> None:
        super().__init__()
        self.acquire = RampAcquire(dict(acquire or {}))
        self.lock_spec = dict(lock or {"name": "mrm.control.baselines.pi_lock:PiLock"})
        if lock_controller is None:
            from mrm.control import registry
            lock_controller = registry.assembly_controller(self.lock_spec["name"], self.lock_spec.get("params"))
        self.lock_ctrl = lock_controller
        self.handoff_steps = int(handoff_steps)
        self.latency_ticks = max(int(getattr(self.lock_ctrl, "latency_ticks", 0) or 0), 0)

    @classmethod
    def from_params(
        cls: type[AcquireThenLock],  # cls = factory (1) - class constructed by this factory - type type[AcquireThenLock]
        params,
    ) -> "AcquireThenLock":
        params = dict(params or {})
        return cls(params.get("acquire"), params.get("lock"), int(params.get("handoff_steps", 20)))

    def reset(
        self: AcquireThenLock,  # self = controller (mixed units) - acquisition controller and the lock controller that takes over - type AcquireThenLock
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> None:
        super().reset(spec)
        self.acquire.reset(spec)
        self.handed = False
        self.held = 0

    def step(
        self: AcquireThenLock,  # self = controller (mixed units) - acquisition controller and the lock controller that takes over - type AcquireThenLock
        obs: Observation,
    ) -> dict[str, np.ndarray]:
        if self.handed:
            return self.lock_ctrl.step(obs)
        out = self.acquire.step(obs)
        acquisition = self.acquire.fsm
        done = np.all((acquisition.state == ST_LOCK) | ~acquisition.active)
        self.held = self.held + 1 if done else 0
        if self.held >= self.handoff_steps:
            self.lock_ctrl.reset(self.spec)
            self.handed = True
        return out

    def telemetry(
        self: AcquireThenLock,  # self = controller (mixed units) - acquisition controller and the lock controller that takes over - type AcquireThenLock
    ) -> dict[str, np.ndarray]:
        from mrm.control.api import helper_controller_telemetry
        tel = helper_controller_telemetry(self.lock_ctrl) if self.handed else self.acquire.telemetry()
        tel = dict(tel)
        tel["handed_off"] = np.full((self.spec.n_batch, self.spec.n_rings), float(self.handed))
        return tel
