# find a resonance by heater sweep, measure its true peak, then lock on its stable flank.
# with strong optical self-heating, increasing heater power follows the cold branch until a fold.
# the ring can jump onto the hot branch beyond the monitor peak.
# recorded nominal lightmatter_2026_eight_ring_transmitter behavior showed a 0.4 nm jump within 4 us, landing 0.1–0.2 nm red near half peak, with about 1.2 nm of hot-branch tuning.
# that landing is not the peak.
# decreasing heater from the stable branch can approach the peak smoothly.
# UP finds a rise above background followed by a decline.
# DOWN slowly measures the peak and slope.
# REAPPROACH returns to the same resonance's stable side.
# LOCK holds the monitor at background + alpha times the peak height above background.
# the default alpha of 0.5 targets half that height. PiLock takes a fraction of the entire reading.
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

from mrm.control.api import BaseController, Controller, ControllerSpec, Observation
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
)
from mrm.control.baselines.acquisition.sweep_inputs import (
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

    # check the schedule and side, then build the sweep state and start delay for a new run.
    def reset(
        self: RampAcquire,  # self = controller (mixed units) - heater-search state for the rings on the bus - type RampAcquire
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> None:  # return = None - stores the sweep state on self, or raises for an unsupported schedule or side - type None
        super().reset(spec)
        validation_simultaneous_schedule(spec, self.name)
        # only the red side is implemented, so any other side is refused.
        if self.params.side != "red":
            raise ValueError("RampAcquire: only side='red' (the self-heating-stable side) is implemented")
        self.fsm = RampFSM(spec, self.params)
        # convert the start delay to plant ticks, counted from the first step.
        self.delay_ticks = int(round(self.params.start_delay_s / spec.tick_s))
        self.t0: int | None = None          # tick of the first step after reset (the start delay counts from it)
        self.started = False
        self.y = np.full((spec.n_batch, spec.n_rings), np.nan)

    # hold the applied codes during the start delay, then advance the sweep with this period's monitor block means.
    # axes - B = worlds, N = rings.
    def step(
        self: RampAcquire,  # self = controller (mixed units) - heater-search state for the rings on the bus - type RampAcquire
        obs: Observation,  # obs = sample (mixed units) - released sensor readings, validity flags and applied settings at the controller edge - type Observation
    ) -> dict[str, np.ndarray]:  # return = commands (codes) - heater command for every world and ring under tx.heater - type dict[str, np.ndarray] holding an int64 ndarray, shape (B, N)
        acquisition = self.fsm
        # before any mean exists, rings without a sample fall back to the latest reading instead of NaN.
        y, valid, clip = helper_monitor_mean_with_clip_flag(obs, None if np.all(np.isnan(self.y)) else self.y)
        self.y = y
        # the first step after reset starts the delay clock.
        if self.t0 is None:
            self.t0 = int(obs.tick)
        if not self.started:
            # rings outside params.rings keep their latched register
            applied_codes = np.asarray(obs.sensors["tx.heater.applied"], dtype=np.int64)
            acquisition.code = np.where(acquisition.active, acquisition.code, applied_codes)
            # hold the codes until the start delay for turn-on self-heating has passed.
            if obs.tick - self.t0 < self.delay_ticks:
                return {"tx.heater": acquisition.code.copy()}
            acquisition.helper_start_search(np.ones((acquisition.B, acquisition.N), bool))
            self.started = True
        acquisition.helper_auto_rearm_failed()
        return {"tx.heater": acquisition.helper_update_acquisition(y, valid, clip)}

    # report the per-ring search and lock diagnostics listed in the class header.
    # axes - B = worlds, N = rings.
    def telemetry(
        self: RampAcquire,  # self = controller (mixed units) - heater-search state for the rings on the bus - type RampAcquire
    ) -> dict[str, np.ndarray]:  # return = telemetry (mixed units) - state, lock, estimate and record arrays keyed by name - type dict[str, np.ndarray], each shape (B, N)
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

    # build the acquisition and lock controllers now, so latency_ticks is known before reset.
    def __init__(
        self: AcquireThenLock,  # self = controller (mixed units) - acquisition controller and the lock controller that takes over - type AcquireThenLock
        acquire: dict | None = None,  # acquire = acquire_params (mixed units) - RampParams field values for the acquisition, or None for defaults - type dict or None
        lock: dict | None = None,  # lock = lock_entry (mixed units) - registry name and params of the lock controller, or None for PiLock - type dict or None
        handoff_steps: int = 20,  # handoff_steps = n_hold (controller periods) - consecutive steps with every active ring locked before handoff - type int
        lock_controller: Controller | None = None,  # lock_controller = lock (mixed units) - prebuilt lock controller, or None to build it from lock - type Controller or None
    ) -> None:  # return = None - stores both controllers and the lock's latency on self - type None
        super().__init__()
        self.acquire = RampAcquire(dict(acquire or {}))
        self.lock_spec = dict(lock or {"name": "mrm.control.baselines.pi_lock:PiLock"})
        # without a prebuilt controller, build the lock from its registry entry.
        if lock_controller is None:
            from mrm.control import registry
            lock_controller = registry.assembly_controller(self.lock_spec["name"], self.lock_spec.get("params"))
        self.lock_ctrl = lock_controller
        self.handoff_steps = int(handoff_steps)
        # use the lock's pipeline depth, at least zero, for the whole run.
        self.latency_ticks = max(int(getattr(self.lock_ctrl, "latency_ticks", 0) or 0), 0)

    # build the sequencer from the acquire, lock and handoff_steps entries of controller.params.
    @classmethod
    def from_params(
        cls: type[AcquireThenLock],  # cls = factory (1) - class constructed by this factory - type type[AcquireThenLock]
        params: dict | None,  # params = params (mixed units) - controller.params entries acquire, lock and handoff_steps, or None for defaults - type dict or None
    ) -> "AcquireThenLock":  # return = controller (mixed units) - sequencer built from params - type AcquireThenLock
        params = dict(params or {})
        return cls(params.get("acquire"), params.get("lock"), int(params.get("handoff_steps", 20)))

    # reset the acquisition with spec and clear the handoff state.
    def reset(
        self: AcquireThenLock,  # self = controller (mixed units) - acquisition controller and the lock controller that takes over - type AcquireThenLock
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> None:  # return = None - stores the reset state on self - type None
        super().reset(spec)
        self.acquire.reset(spec)
        self.handed = False
        self.held = 0

    # acquire until every active ring has stayed locked for handoff_steps, then pass observations to the lock controller.
    # axes - B = worlds, N = rings.
    def step(
        self: AcquireThenLock,  # self = controller (mixed units) - acquisition controller and the lock controller that takes over - type AcquireThenLock
        obs: Observation,  # obs = sample (mixed units) - released sensor readings, validity flags and applied settings at the controller edge - type Observation
    ) -> dict[str, np.ndarray]:  # return = commands (codes) - actuator commands from the acquisition, or from the lock controller after handoff - type dict[str, np.ndarray] of arrays shaped (B, N)
        # after the handoff the lock controller alone answers every observation.
        if self.handed:
            return self.lock_ctrl.step(obs)
        out = self.acquire.step(obs)
        acquisition = self.acquire.fsm
        # acquisition is done when every active ring is in LOCK.
        done = np.all((acquisition.state == ST_LOCK) | ~acquisition.active)
        # count consecutive done steps, restarting at zero after any step that is not done.
        self.held = self.held + 1 if done else 0
        # after the hold count, reset the lock controller with the same spec and hand over.
        if self.held >= self.handoff_steps:
            self.lock_ctrl.reset(self.spec)
            self.handed = True
        return out

    # report the lock controller's telemetry after handoff, or the acquisition's before, with a handed_off flag.
    # axes - B = worlds, N = rings.
    def telemetry(
        self: AcquireThenLock,  # self = controller (mixed units) - acquisition controller and the lock controller that takes over - type AcquireThenLock
    ) -> dict[str, np.ndarray]:  # return = telemetry (mixed units) - active controller's arrays keyed by name plus handed_off - type dict[str, np.ndarray], handed_off shape (B, N)
        from mrm.control.api import helper_controller_telemetry
        # the acquisition's telemetry applies before handoff and the lock controller's afterwards.
        tel = helper_controller_telemetry(self.lock_ctrl) if self.handed else self.acquire.telemetry()
        tel = dict(tel)
        tel["handed_off"] = np.full((self.spec.n_batch, self.spec.n_rings), float(self.handed))
        return tel
