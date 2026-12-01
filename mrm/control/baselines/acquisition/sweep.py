# Sweep a heater and identify a candidate lock point from its monitor readings.
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from mrm.control.api import ControllerSpec, Observation
from mrm.control.calibration import (
    NominalDesign,
    helper_code_from_drive,
    helper_drive_exponent,
    assembly_nominal_design,
    helper_drive_from_code,
)

ST_IDLE = 0          # waiting (start delay) - holds the code
ST_UP = 1            # search - ramp up until a resonance is passed
ST_DOWN = 2          # measure the true peak on the stable red branch, scanning down
ST_REAPPROACH = 3    # ramp up past the peak to the red side
ST_LOCK = 4          # red-side set-point loop
ST_FAIL = 5          # no resonance in the window (holds the park code)
ST_HOLD = 6          # parked at a commanded drive by a supervisor
ST_PARK = 7          # ramping up to a park drive from below (same hysteresis branch as an up-sweep)
STATE_NAMES = ("idle", "up", "down", "reapproach", "lock", "fail", "hold", "park")

_DOWN_BUF_LEN = 128  # (w, y) points kept per ring on the DOWN scan


# configure sweep steps, detection, target, lock gain, and retry policy.
# drive is w=(code/code_max)^q, with q=2 for assumed voltage/current laws and q=1 for power.
# None steps derive from granted nominal linewidth, otherwise use documented defaults.
# alpha=0.5 is a controller hyperparameter for peak height above background.
# CAL-8's reported lock
# current is 15–16 uA.
# this is an acquisition target, separate from PiLock's default fraction 0.7.
# dw_up/down/reapproach default to linewidth_drive/3.5, /10, /5, or 0.004/0.0015/0.003 without knowledge.
# detect_frac and jump_frac scale ADC full scale.
# drop_frac scales peak rise, with at least 0.01 full scale.
# lock_bw_hz sets integral crossover, default 3 kHz.
# nominal 3–13 us poles and about 10 us delay give about 70-degree margin.
# ramp-error estimate is ramp_rate/(2*pi*f_c), about 6 pm at 1616 degC/s and 70 pm/K.
# an A2 reference run measured 3.6 pm maximum.
# see test_ctrl_b_ramp_aggressor.py.
# lost_frac/steps detect loss.
# max_retries bounds searches.
# retry_reset_s clears retry count after
# sustained lock, default 10 ms.
# relock_height_frac=0.4 rejects weak foreign-line peaks during relock.
# fail_rearm_s defaults to 5 ms for standalone controllers, or None for terminal FAIL.
# a supervisor controls rearming itself.
# w_start and w_lo/hi set initial drive and search window.
# rings selects active rings.
# others keep applied codes.
# start_delay_s defaults to 50 us after the first observation for turn-on self-heating.
# law is the fallback drive hypothesis, default voltage.
# all gains, thresholds, and intervals here are controller design choices.
@dataclass
class RampParams:
    alpha: float = 0.5
    dw_up: float | None = None
    dw_down: float | None = None
    dw_reapproach: float | None = None
    detect_frac: float = 0.05
    drop_frac: float = 0.15
    jump_frac: float = 0.08
    lock_bw_hz: float = 3000.0
    lost_frac: float = 0.15
    lost_steps: int = 20
    max_retries: int = 3
    retry_reset_s: float = 10e-3
    relock_height_frac: float = 0.4
    fail_rearm_s: float | None = 5e-3
    w_start: float | list = 0.0
    w_lo: float | list = 0.0
    w_hi: float | list = 1.0
    rings: list | None = None
    start_delay_s: float = 50e-6
    law: str = "voltage"
    side: str = "red"


# Block mean of the monitor samples released since the last step, (B, N) float, with the valid mask (at least one sample and monitor_valid) and the clip flag.
# Rings without a valid sample keep `prev` (or the latest).
def helper_monitor_mean_with_clip_flag(
    obs: Observation,
    prev: np.ndarray | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    samples = np.asarray(obs.sensors["tx.monitor.samples"], dtype=np.float64)
    sample_count = np.asarray(obs.sensors["tx.monitor.count"], dtype=np.int64)
    max_samples = samples.shape[-1]
    sample_mask = np.arange(max_samples)[None, None, :] < sample_count[:, :, None]
    sample_sum = np.where(sample_mask, samples, 0.0).sum(axis=2)
    valid = sample_count > 0
    if "monitor_valid" in obs.sensors:
        valid &= np.asarray(obs.sensors["monitor_valid"], dtype=bool)
    y = np.where(valid, sample_sum / np.maximum(sample_count, 1), np.nan)
    fallback = np.asarray(obs.sensors["tx.monitor.latest"], dtype=np.float64) if prev is None else prev
    y = np.where(valid, y, fallback)
    clip = np.asarray(obs.sensors["adc_overrange"], dtype=bool) if "adc_overrange" in obs.sensors\
        else np.zeros_like(valid)
    return (
        y,
        valid,
        clip,
    )


# Refuse `controller_interface.schedule = round_robin` for a controller built on `RampFSM`.
# the FSM moves every ring's heater at every controller edge and reads the next monitor sample as the response at that drive.
# Under round_robin the engine applies only ring j % N at edge j, so the other rings' commands are never applied, and the sweeps and the lock integrator run on drives that the ring does not have.
def validation_simultaneous_schedule(
    spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    who: str,
) -> None:
    if spec.schedule != "simultaneous":
        raise ValueError(f"{who}: controller_interface.schedule = {spec.schedule!r} is not supported (the ramp FSM "
                         f"assumes a command for every ring at every edge: simultaneous)")


# initialize independent heater-drive state for each world from a scalar or per-ring setting.
def _assembly_world_ring_drives(
    drive: object,  # drive = w (normalized drive) - common drive or one value per ring - type array-like broadcast to ring count
    worlds: int,  # worlds = B (1) - number of independent controller realizations - type int scalar
    rings: int,  # rings = N (1) - number of heater drives per realization - type int scalar
) -> np.ndarray:  # return = drives (normalized drive) - writable values indexed first by world then ring - type float64 ndarray, shape (worlds, rings)
    ring_values = np.broadcast_to(np.asarray(drive, dtype=np.float64), (rings,))
    # copy the broadcast view so changing one world's drive leaves the other worlds independent.
    return np.broadcast_to(ring_values, (worlds, rings)).copy()


# share per-ring acquisition and lock state over (B, N) arrays.
# start searches a window.
# park holds a drive.
# helper_park_rings_from_below preserves up-sweep approach history.
# helper_start_map_sweep records resonance events without lock handoff.
# step reads monitor block means and returns int64 heater codes.
# inactive rings preserve code/state.
# state, peak, background, event records, and code are available to supervisors.
# see step for transitions and history-dependent recovery.
class RampFSM:

    def __init__(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
        prm: RampParams,
        design: NominalDesign | None = None,
    ) -> None:
        self.spec = spec
        self.prm = prm
        nominal = assembly_nominal_design(spec) if design is None else design
        self.design = nominal
        B, N = spec.n_batch, spec.n_rings
        self.B, self.N = B, N
        self.code_min = int(spec.heater_dac.code_min)
        self.code_max = int(spec.heater_dac.code_max)
        self.q = nominal.drive_q if nominal.drive_q is not None else helper_drive_exponent(prm.law)
        full_scale_codes = float(spec.adc.full_scale_codes)
        self.fs = full_scale_codes
        linewidth_drive = nominal.physics_fwhm_w
        # configured up-sweep step (scalar) - ``dw_up`` is the (B, N) step in use, which a supervisor may set per world
        # or ring (the WDM supervisor maps at one step and acquires at another, world by world)
        self.dw_up0 = float(prm.dw_up if prm.dw_up is not None else (linewidth_drive / 3.5 if linewidth_drive else 0.004))
        self._dw_up = np.full((B, N), self.dw_up0)
        self.dw_down = prm.dw_down if prm.dw_down is not None else (linewidth_drive / 10.0 if linewidth_drive else 0.0015)
        self.dw_re = prm.dw_reapproach if prm.dw_reapproach is not None else (linewidth_drive / 5.0 if linewidth_drive else 0.003)
        self.detect = prm.detect_frac * full_scale_codes
        self.jump = prm.jump_frac * full_scale_codes
        self.drop_min = 0.01 * full_scale_codes
        self.g_loop = 2.0 * math.pi * prm.lock_bw_hz * spec.helper_period_s
        if self.g_loop >= 1.0:
            raise ValueError(f"lock_bw_hz = {prm.lock_bw_hz} is too high for the {spec.helper_rate_hz:.4g} Hz controller")
        self.state = np.full((B, N), ST_IDLE, np.int64)
        self.active = np.full((B, N), True, bool)
        if prm.rings is not None:
            self.active[:] = False
            self.active[:, list(prm.rings)] = True
        # each world starts from the same ring settings and then updates its own writable copy.
        self.w = _assembly_world_ring_drives(prm.w_start, B, N)
        self.w_meas = self.w.copy()           # drive that the current measurement reflects (one period of lag)
        self.code = helper_code_from_drive(self.w, self.code_max, self.q, self.code_min)
        self.u = self.code.astype(np.float64)  # lock integrator (codes)
        self.w_lo = _assembly_world_ring_drives(prm.w_lo, B, N)
        self.w_hi = _assembly_world_ring_drives(prm.w_hi, B, N)
        self.w_up0 = self.w.copy()
        self.park_w = self.w.copy()
        self.dw_down_max = 6.0 * nominal.physics_fwhm_w if nominal.physics_fwhm_w else 0.1   # longest red branch scanned down (strong self-heating - G P_peak up to ~5 FWHM)
        self.y_prev = np.full((B, N), np.nan)
        self.y_floor = np.full((B, N), np.inf)
        self.floor_at_max = np.full((B, N), np.inf)
        self.y_max = np.full((B, N), -np.inf)
        self.w_max = np.full((B, N), np.nan)
        self.y_pk = np.full((B, N), np.nan)
        self.w_pk = np.full((B, N), np.nan)
        self.y_bg = np.full((B, N), np.nan)
        self.w_event = np.full((B, N), np.nan)
        self.y_land = np.full((B, N), np.nan)
        self.setpoint = np.full((B, N), np.nan)
        self.slope_code = np.full((B, N), np.nan)           # dy/dcode at the set-point, red side (< 0)
        self.ki = np.full((B, N), 0.0)
        self.jumps = np.full((B, N), 0, np.int64)
        self.w_jump = np.full((B, N), np.nan)
        self.jumped = np.full((B, N), False, bool)
        self.bistable = np.full((B, N), False,
            bool)        # the resonance was found by a jump (self-heating bistability)
        self.partial = np.full((B, N), False, bool)         # the peak lies below w = 0 - y_pk is a lower bound
        self.w_jump_ev = np.full((B, N), np.nan)
        self.lost = np.full((B, N), 0, np.int64)
        self.retries = np.full((B, N), 0, np.int64)
        self.steps = np.full((B, N), 0, np.int64)
        self.rail = np.full((B, N), 0, np.int64)            # steps of the current UP/REAPPROACH ramp spent at full scale (w = 1)
        self.fail_steps = np.full((B, N), 0, np.int64)      # steps spent in FAIL (a standalone controller re-arms after a while)
        self.w_lock_in = np.full((B, N), np.nan)            # drive at the lock entry (the window follows the tracked drift)
        self.w_good = np.full((B, N), np.nan)               # drive of the last locked step with the monitor in range
        self.w_hi_full = self.w_hi.copy()     # window top of the search (a lock-loss search narrows w_hi)
        self.relock = np.full((B, N), False, bool)          # the running search follows a loss of lock (height-checked)
        self.rise_ref = np.full((B, N), np.nan)             # peak height above background of the lock that was lost
        controller_period_s = spec.helper_period_s
        self.retry_reset_steps = max(int(round(prm.retry_reset_s / controller_period_s)), 1)
        self.rearm_steps = (None if prm.fail_rearm_s is None
                            else max(int(round(prm.fail_rearm_s / controller_period_s)), 1))
        self.clipped = np.full((B, N), False, bool)
        self.locked = np.full((B, N), False, bool)
        self.saturated = np.full((B, N), False, bool)
        # MAP mode (supervisors, factory calibration) - record every resonance passed by the up-sweep
        E = 2 * spec.n_lines + 4
        self.map_mode = np.full((B, N), False, bool)
        self.map_done = np.full((B, N), False, bool)
        self.skip = np.full((B, N), 0, np.int64)               # COUNT search - resonances to pass before the one to take
        self.map_target = np.full((B, N), spec.n_lines + 1, np.int64)
        self.ev_w = np.full((B, N, E), np.nan)
        self.ev_y = np.full((B, N, E), np.nan)
        self.ev_floor = np.full((B, N, E), np.nan)
        self.ev_wfloor = np.full((B, N, E), np.nan)   # drive of the floor before each resonance (between lines)
        self.ev_n = np.full((B, N), 0, np.int64)
        self.w_floor = np.full((B, N), np.nan)
        self.w_floor_at_max = np.full((B, N), np.nan)
        self.y_start = np.full((B, N), np.nan)
        self.buf_w = np.full((B, N, _DOWN_BUF_LEN), np.nan)
        self.buf_y = np.full((B, N, _DOWN_BUF_LEN), np.nan)
        self.buf_n = np.full((B, N), 0, np.int64)
        # resonances an UP search passed outside its window (drive of each maximum), since the search started - a supervisor aligns them with a stored map to measure the comb drift and re-centre the window
        self.sk_w = np.full((B, N, E), np.nan)
        self.sk_n = np.full((B, N), 0, np.int64)

    # Up-sweep (and park) step per controller period in drive units, (B, N).
    # Assigning a scalar or an array sets every element - `fsm.dw_up[b] = x` sets one world.
    @property
    def helper_up_sweep_step(self: RampFSM) -> np.ndarray:
        return self._dw_up

    @helper_up_sweep_step.setter
    def helper_up_sweep_step(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        v,
    ) -> None:
        self._dw_up = np.broadcast_to(np.asarray(v, dtype=np.float64), (self.B, self.N)).copy()

    # supervisor interface
    # Begin a search (UP) on the rings in `mask`.
    # the search starts at drive `w_from` (default - their current drive) inside [w_lo, w_hi] (default - the params' window) and passes `skip` resonances before taking one.
    # this COUNT search is robust to a drift of the whole resonance comb, as long as the start state is the one the count refers to.
    def helper_start_search(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        mask,
        w_from=None,
        w_lo=None,
        w_hi=None,
        skip=0,
    ) -> None:  # return = None - begin a search (UP) on the rings in mask - type None
        m = np.asarray(mask, dtype=bool) & self.active
        self.skip = np.where(m, skip, self.skip)
        if w_from is not None:
            self.w = np.where(m, w_from, self.w)
        if w_lo is not None:
            self.w_lo = np.where(m, w_lo, self.w_lo)
        if w_hi is not None:
            self.w_hi = np.where(m, w_hi, self.w_hi)
        self.w_hi_full = np.where(m, self.w_hi, self.w_hi_full)
        self.relock = np.where(m, False, self.relock)
        self.w = np.where(m, np.maximum(self.w, 0.0), self.w)
        if not getattr(self, "_mapping_call", False):
            self.map_mode = np.where(m, False, self.map_mode)
        self._helper_enter_up_sweep(m)
        self.retries = np.where(m, 0, self.retries)
        self.jumps = np.where(m, 0, self.jumps)
        self._helper_apply_drive_code(m)

    # Begin a MAP sweep on the rings in `mask`.
    # the sweep ramps up from `w_from` and records every resonance passed (drive `ev_w`, landing level `ev_y`, floor before it `ev_floor`).
    # it stops when `n_events` are recorded (default L + 1 - one full FSR) or the drive passes `w_hi`, and then holds with `map_done`.
    def helper_start_map_sweep(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        mask,
        w_from=0.0,
        w_hi=None,
        n_events=None,
    ) -> None:  # return = None - begin a MAP sweep on the rings in mask - type None
        m = np.asarray(mask, dtype=bool) & self.active
        self.map_mode = np.where(m, True, self.map_mode)
        self.map_done = np.where(m, False, self.map_done)
        if n_events is not None:
            self.map_target = np.where(m, int(n_events), self.map_target)
        self.ev_w[m] = np.nan
        self.ev_y[m] = np.nan
        self.ev_floor[m] = np.nan
        self.ev_n = np.where(m, 0, self.ev_n)
        self.y_start = np.where(m, np.nan, self.y_start)
        self._mapping_call = True
        try:
            self.helper_start_search(m, w_from=w_from, w_lo=0.0, w_hi=1.0 if w_hi is None else w_hi)
        finally:
            self._mapping_call = False

    # hold the rings in `mask` at drive `w` (state HOLD).
    def helper_park_rings(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        mask,
        w,
    ) -> None:  # return = None - hold the rings in mask at drive w (state HOLD) - type None
        m = np.asarray(mask, dtype=bool)
        self.w = np.where(m, w, self.w)
        self.state = np.where(m, ST_HOLD, self.state)
        self.locked = np.where(m, False, self.locked)
        self._helper_apply_drive_code(m)

    # Move the rings in `mask` to drive `w` approaching from below - drop to 0 if above, then ramp up by dw_up per step (state PARK, then HOLD).
    # Under self-heating bistability the state reached depends on the approach direction - from below it is the state an up-sweep recorded at `w`.
    def helper_park_rings_from_below(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        mask,
        w,
    ) -> None:  # return = None - move the rings in mask to drive w approaching from below - type None
        m = np.asarray(mask, dtype=bool) & self.active
        self.park_w = np.where(m, w, self.park_w)
        self.w = np.where(m & (self.w > w), 0.0, self.w)
        self.state = np.where(m, ST_PARK, self.state)
        self.locked = np.where(m, False, self.locked)
        self.map_mode = np.where(m, False, self.map_mode)
        self._helper_apply_drive_code(m)

    def _helper_apply_drive_code(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        m,
    ) -> None:
        codes = helper_code_from_drive(self.w, self.code_max, self.q, self.code_min)
        self.code = np.where(m, codes, self.code)
        self.u = np.where(m, self.code.astype(np.float64), self.u)

    def _helper_enter_up_sweep(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        m,
    ) -> None:
        self.state = np.where(m, ST_UP, self.state)
        self.partial = np.where(m, False, self.partial)
        self.w_up0 = np.where(m, self.w, self.w_up0)
        self.y_floor = np.where(m, np.inf, self.y_floor)
        self.floor_at_max = np.where(m, np.inf, self.floor_at_max)
        self.y_max = np.where(m, -np.inf, self.y_max)
        self.w_max = np.where(m, np.nan, self.w_max)
        self.jumped = np.where(m, False, self.jumped)
        self.locked = np.where(m, False, self.locked)
        self.steps = np.where(m, 0, self.steps)
        self.rail = np.where(m, 0, self.rail)
        self.sk_n = np.where(m, 0, self.sk_n)

    # Restart the search of the rings in `mask` (normally rings in FAIL, see `fail_steps`) with a fresh retry count, from the start drive of their last search and in their last window.
    def helper_rearm_search(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        mask,
    ) -> None:  # return = None - restart the search of the rings in mask with a fresh retry count - type None
        m = np.asarray(mask, dtype=bool) & self.active
        if not np.any(m):
            return
        self.w = np.where(m, self.w_up0, self.w)
        self.w_hi = np.where(m, self.w_hi_full, self.w_hi)       # undo a lock-loss narrowing
        self.relock = np.where(m, False, self.relock)            # and its height test - take what is there now
        self.retries = np.where(m, 0, self.retries)
        self.fail_steps = np.where(m, 0, self.fail_steps)
        self._helper_enter_up_sweep(m)
        self._helper_apply_drive_code(m)

    def _helper_enter_down_scan(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        m,
    ) -> None:
        self.state = np.where(m, ST_DOWN, self.state)
        self.bistable = np.where(m, self.jumped, self.bistable)
        self.w_jump_ev = np.where(m, np.where(self.jumped, self.w_jump, self.w_max), self.w_jump_ev)
        self.w_event = np.where(m, self.w_max, self.w_event)
        self.y_land = np.where(m, self.y_max, self.y_land)
        self.y_bg = np.where(m, np.where(np.isfinite(self.floor_at_max), self.floor_at_max, self.y_floor),
                             self.y_bg)
        self.y_max = np.where(m, -np.inf, self.y_max)
        self.w_max = np.where(m, np.nan, self.w_max)
        self.buf_n = np.where(m, 0, self.buf_n)
        self.steps = np.where(m, 0, self.steps)

    def _helper_enter_reapproach(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        m,
    ) -> None:
        self._helper_set_peak_target(m)
        self.state = np.where(m, ST_REAPPROACH, self.state)
        self.rail = np.where(m, 0, self.rail)

    # save the DOWN-scan maximum, background, target, and negative lock-point slope.
    # setpoint=background+alpha*(peak-background).
    # alpha is a configurable fraction, not a physical constant.
    def _helper_set_peak_target(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        m,
    ) -> None:  # return = None - save the DOWN-scan maximum, background, target, and negative lock-point slope - type None
        self.y_pk = np.where(m, self.y_max, self.y_pk)
        self.w_pk = np.where(m, self.w_max, self.w_pk)
        self.y_bg = np.where(m, np.minimum(self.y_bg, self.y_floor), self.y_bg)
        self.setpoint = np.where(m, self.y_bg + self.prm.alpha * (self.y_pk - self.y_bg), self.setpoint)
        if np.any(m):
            self._helper_measure_lock_slope(m)
        self.jumped = np.where(m, False, self.jumped)
        self.y_max = np.where(m, -np.inf, self.y_max)
        self.steps = np.where(m, 0, self.steps)

    # dy/dcode at the set-point from the DOWN scan points on the red side (before the maximum).
    def _helper_measure_lock_slope(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        m,
    ) -> None:
        for b, n in zip(*np.nonzero(m)):
            point_count = int(min(self.buf_n[b, n], _DOWN_BUF_LEN))
            w = self.buf_w[b, n, :point_count]
            y = self.buf_y[b, n, :point_count]
            target_code = self.setpoint[b, n]
            s_code = np.nan
            if point_count >= 3 and np.isfinite(target_code):
                peak_index = int(np.argmax(y))
                red_drive, red_monitor = w[:peak_index + 1], y[:peak_index + 1]          # red branch - w decreasing, y increasing
                crossing_indices = np.flatnonzero((red_monitor[:-1] <= target_code) & (red_monitor[1:] > target_code))
                if crossing_indices.size:
                    i = int(crossing_indices[-1])
                    lo, hi = max(i - 2, 0), min(i + 3, red_drive.size - 1)
                    dw = red_drive[hi] - red_drive[lo]
                    if dw < 0:
                        s_w = (red_monitor[hi] - red_monitor[lo]) / dw              # dy/dw < 0 on the red side
                        wc = 0.5 * (red_drive[hi] + red_drive[lo])
                        x = max(wc, 1e-9) ** (1.0 / self.q)
                        dwdc = self.q * x ** (self.q - 1) / self.code_max
                        s_code = s_w * dwdc
                elif peak_index >= 2:
                    # the scan started nearer the peak than the set-point - use the mean slope of the red branch
                    dw = red_drive[peak_index] - red_drive[0]
                    if dw < 0:
                        s_w = (red_monitor[peak_index] - red_monitor[0]) / dw
                        x = max(0.5 * (red_drive[0] + red_drive[peak_index]), 1e-9) ** (1.0 / self.q)
                        s_code = s_w * self.q * x ** (self.q - 1) / self.code_max
            if not (np.isfinite(s_code) and s_code < 0):
                # fallback - Lorentzian slope at x = 1 over the measured half-width of the red branch in codes
                half_width_drive = max(abs(self.w_event[b, n] - self.w_max[b, n]), 4 * self.dw_down)
                x = max(self.w_max[b, n], 1e-9) ** (1.0 / self.q)
                half_width_codes = half_width_drive / (self.q * x ** (self.q - 1) / self.code_max)
                s_code = -0.5 * (self.y_max[b, n] - self.y_bg[b, n]) / max(half_width_codes, 1.0)
            self.slope_code[b, n] = s_code
            self.ki[b, n] = self.g_loop / abs(s_code)

    def _helper_enter_lock(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        m,
    ) -> None:
        self.state = np.where(m, ST_LOCK, self.state)
        self.u = np.where(m, self.code.astype(np.float64), self.u)
        self.lost = np.where(m, 0, self.lost)
        self.locked = np.where(m, True, self.locked)
        self.steps = np.where(m, 0, self.steps)
        self.w_lock_in = np.where(m, helper_drive_from_code(self.code, self.code_max, self.q), self.w_lock_in)
        self.w_good = np.where(m, self.w_lock_in, self.w_good)
        self.relock = np.where(m, False, self.relock)

    def _helper_enter_fail(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        m,
    ) -> None:
        self.state = np.where(m, ST_FAIL, self.state)
        self.locked = np.where(m, False, self.locked)
        self.fail_steps = np.where(m, 0, self.fail_steps)

    # Search again from a little below the current drive (a lost peak), FAIL after max_retries.
    def _helper_retry_below_drive(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        m,
    ) -> None:  # return = None - search again from a little below the current drive, FAIL after max_retries - type None
        retry = m & (self.retries < self.prm.max_retries)
        fail = m & ~retry
        self.retries = np.where(retry, self.retries + 1, self.retries)
        self.w = np.where(retry, np.maximum(self.w - 4.0 * self.helper_up_sweep_step, self.w_lo), self.w)
        self._helper_enter_up_sweep(retry)
        self._helper_enter_fail(fail)
        self.w = np.where(fail, self.w_lo, self.w)            # FAIL parks at the window's low edge, as below

    # the search passed its window without a resonance - repeat it from the window's low edge, FAIL after max_retries (parked at w_lo).
    # retrying from w_up0 repeats a large drop to half a spacing below the new window.
    # after an online PAT-1 rotation, that drop repeats the transient that caused the first miss.
    # five of eight rings failed with that retry rule in test_ctrl_b_wdm_slow.py.
    def _helper_retry_from_window_edge(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        m,
    ) -> None:  # return = None - repeat the search from the window's low edge, FAIL after max_retries (parked at w_lo) - type None
        retry = m & (self.retries < self.prm.max_retries)
        fail = m & ~retry
        self.retries = np.where(retry, self.retries + 1, self.retries)
        self.w = np.where(retry, self.w_lo, self.w)
        self._helper_enter_up_sweep(retry)
        self._helper_enter_fail(fail)
        self.w = np.where(fail, self.w_lo, self.w)

    # Re-arm the rings that have been in FAIL for `fail_rearm_s` (standalone controllers call it before `step` - a supervisor decides itself which rings to re-arm).
    # no-op when `fail_rearm_s` is None.
    def helper_auto_rearm_failed(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
    ) -> None:  # return = None - re-arm the rings that have been in FAIL for fail_rearm_s - type None
        if self.rearm_steps is not None:
            self.helper_rearm_search((self.state == ST_FAIL) & (self.fail_steps >= self.rearm_steps))

    # one controller step
    # advance active rings by one controller period using monitor block means in ADC codes.
    # UP requires a maximum after a floor and inside the search window.
    # reject startup transients.
    # MAP records crossings.
    # COUNT skips the requested number.
    # ordinary acquisition enters DOWN.
    # DOWN records the stable branch, finds the true peak, and estimates lock slope.
    # a long hot branch plus an observed jump selects bistable reapproach - a sharp but continuous peak alone is insufficient.
    # when heater reaches zero before peak, use the highest observed point as a partial peak if valid.
    # bistable REAPPROACH waits for a jump near the recorded UP jump drive.
    # a DOWN fall can otherwise leave the ring on a neighbouring line's hot branch.
    # continuous REAPPROACH instead requires a high maximum near the recorded peak followed by a decline.
    # this works without a thermal jump.
    # integrate monitor error with Ki=2*pi*lock_bw_hz*period/abs(measured_dy_dcode).
    # clamp heater code.
    # a low signal or sustained rail triggers relock.
    # move the search window by drift tracked while near the target.
    # limit the immediate search to the lost resonance and reject peaks below the configured fraction of its old height.
    # a dark line must not cause capture of another line.
    # loss counts as a retry.
    # sustained lock clears retries.
    # exhausting retries parks at the low window edge.
    # standalone helper_auto_rearm_failed can restart after light returns.
    # w_meas associates this observation with the previous command.
    # sweep logic must not label a sample with a heater value it has just requested.
    # state updates and output conversion retain their order.
    # PARK ramps from below even without a new monitor sample.
    # its history sets the final thermal branch.
    def helper_update_acquisition(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        y: np.ndarray,
        valid: np.ndarray,
        clipped: np.ndarray | None = None,
    ) -> np.ndarray:
        prm = self.prm
        self.fail_steps = np.where(self.active & (self.state == ST_FAIL), self.fail_steps + 1, self.fail_steps)
        valid_updates = self.active & np.asarray(valid, dtype=bool)
        if clipped is not None:
            self.clipped |= valid_updates & np.asarray(clipped, dtype=bool) & (self.state != ST_LOCK)
        y = np.where(valid_updates, y, self.y_prev)
        dy = y - self.y_prev
        self.steps = np.where(valid_updates, self.steps + 1, self.steps)
        new_jump = valid_updates & np.isfinite(dy) & (dy > self.jump) & np.isin(self.state, (ST_UP, ST_REAPPROACH))
        self.jumps = np.where(new_jump, self.jumps + 1, self.jumps)
        self.w_jump = np.where(new_jump, self.w_meas, self.w_jump)
        self.jumped |= new_jump
        measured_drive = self.w_meas

        # UP - search
        state_mask = valid_updates & (self.state == ST_UP)
        if np.any(state_mask):
            # a resonance is a maximum that FOLLOWS a floor - a new minimum restarts the maximum
            new_minimum = state_mask & (y < self.y_floor)
            self.y_floor = np.where(new_minimum, y, self.y_floor)
            self.w_floor = np.where(new_minimum, measured_drive, self.w_floor)
            self.y_max = np.where(new_minimum, y, self.y_max)
            self.w_max = np.where(new_minimum, measured_drive, self.w_max)
            self.floor_at_max = np.where(new_minimum, y, self.floor_at_max)
            self.w_floor_at_max = np.where(new_minimum, measured_drive, self.w_floor_at_max)
            new_maximum = state_mask & (y > self.y_max)
            self.y_max = np.where(new_maximum, y, self.y_max)
            self.w_max = np.where(new_maximum, measured_drive, self.w_max)
            self.floor_at_max = np.where(new_maximum, self.y_floor, self.floor_at_max)
            self.w_floor_at_max = np.where(new_maximum, self.w_floor, self.w_floor_at_max)
            rise = self.y_max - self.floor_at_max
            drop = np.maximum(self.drop_min, prm.drop_frac * rise)
            # the maximum must come from the sweep, not from a transient at its start
            inside_window = ((self.w_max >= self.w_lo) & (self.w_max <= self.w_hi)
                     & (self.w_max >= self.w_up0 + 1.5 * self.helper_up_sweep_step))
            found = state_mask & (rise >= self.detect) & (y <= self.y_max - drop) & inside_window
            self.y_start = np.where(state_mask & np.isnan(self.y_start), y, self.y_start)
            # COUNT search - pass this resonance and keep going
            passed = found & ~self.map_mode & (self.skip > 0)
            if np.any(passed):
                self.skip = np.where(passed, self.skip - 1, self.skip)
                self.y_floor = np.where(passed, y, self.y_floor)
                self.w_floor = np.where(passed, measured_drive, self.w_floor)
                self.y_max = np.where(passed, y, self.y_max)
                self.w_max = np.where(passed, measured_drive, self.w_max)
                self.floor_at_max = np.where(passed, y, self.floor_at_max)
                self.jumped = np.where(passed, False, self.jumped)
                found = found & ~passed
            mapped = found & self.map_mode
            if np.any(mapped):
                world_indices, ring_indices = np.nonzero(mapped)
                k = np.minimum(self.ev_n[world_indices, ring_indices], self.ev_w.shape[2] - 1)
                self.ev_w[world_indices, ring_indices, k] = self.w_max[world_indices, ring_indices]
                self.ev_y[world_indices, ring_indices, k] = self.y_max[world_indices, ring_indices]
                self.ev_floor[world_indices, ring_indices, k] = self.floor_at_max[world_indices, ring_indices]
                self.ev_wfloor[world_indices, ring_indices, k] = self.w_floor_at_max[world_indices, ring_indices]
                self.ev_n = np.where(mapped, self.ev_n + 1, self.ev_n)
                # keep searching from here - the next resonance must follow a new floor
                self.y_floor = np.where(mapped, y, self.y_floor)
                self.w_floor = np.where(mapped, measured_drive, self.w_floor)
                self.y_max = np.where(mapped, y, self.y_max)
                self.w_max = np.where(mapped, measured_drive, self.w_max)
                self.floor_at_max = np.where(mapped, y, self.floor_at_max)
                full = mapped & (self.ev_n >= self.map_target)
                self.state = np.where(full, ST_HOLD, self.state)
                self.map_done |= full
                found = found & ~mapped
            # a passed resonance outside the window - forget it and keep searching
            skip = state_mask & (rise >= self.detect) & (y <= self.y_max - drop) & ~inside_window
            record_crossing = skip & (self.w_max >= self.w_up0 + 1.5 * self.helper_up_sweep_step)    # not a transient at the search start
            if np.any(record_crossing):
                world_indices, ring_indices = np.nonzero(record_crossing)
                kk = np.minimum(self.sk_n[world_indices, ring_indices], self.sk_w.shape[2] - 1)
                self.sk_w[world_indices, ring_indices, kk] = self.w_max[world_indices, ring_indices]
                self.sk_n = np.where(record_crossing, self.sk_n + 1, self.sk_n)
            self.y_max = np.where(skip, y, self.y_max)
            self.w_max = np.where(skip, measured_drive, self.w_max)
            self.floor_at_max = np.where(skip, y, self.floor_at_max)
            self.y_floor = np.where(skip, y, self.y_floor)
            self._helper_enter_down_scan(found)
            continuing = state_mask & ~found & (self.state == ST_UP)
            self.w = np.where(continuing, self.w + self.helper_up_sweep_step, self.w)
            # a maximum inside the window needs a few more steps for its fall to be confirmed.
            # the drive is clipped
            # to w = 1 at the end of every step, so a window reaching full scale (the default w_hi = 1) is ended by the steps spent at the rail - without that count, a search that finds nothing (no light, a resonance out of reach) would hold the heater at full scale for ever
            self.rail = np.where(continuing & (self.w > 1.0), self.rail + 1, np.where(continuing, 0, self.rail))
            over = continuing & ((self.w > self.w_hi + np.where(self.map_mode, 0.0,
                3.0 * self.helper_up_sweep_step)) | (self.rail > 3))
            map_over = over & self.map_mode
            self.state = np.where(map_over, ST_HOLD, self.state)
            self.map_done |= map_over
            self._helper_retry_from_window_edge(over & ~self.map_mode)

        # DOWN - true peak on the red branch
        state_mask = valid_updates & (self.state == ST_DOWN) & (self.steps > 1)
        first_down_step = valid_updates & (self.state == ST_DOWN) & (self.steps <= 1)
        self.w = np.where(first_down_step, self.w - self.dw_down, self.w)
        if np.any(state_mask):
            k = np.minimum(self.buf_n, _DOWN_BUF_LEN - 1)
            world_indices, ring_indices = np.nonzero(state_mask)
            self.buf_w[world_indices, ring_indices, k[world_indices, ring_indices]] = measured_drive[world_indices,
                ring_indices]
            self.buf_y[world_indices, ring_indices, k[world_indices, ring_indices]] = y[world_indices, ring_indices]
            self.buf_n = np.where(state_mask, self.buf_n + 1, self.buf_n)
            self.y_floor = np.where(state_mask, np.minimum(self.y_floor, y), self.y_floor)
            new_maximum = state_mask & (y > self.y_max)
            self.y_max = np.where(new_maximum, y, self.y_max)
            self.w_max = np.where(new_maximum, measured_drive, self.w_max)
            rise = self.y_max - self.y_bg
            fall = np.maximum(self.drop_min, prm.drop_frac * rise)
            peak = state_mask & (rise >= self.detect) & (y <= self.y_max - fall)
            # bistable = the UP sweep rose by a jump AND the true peak lies well below the up-sweep's event (a hot branch spanning more than two up-steps).
            # a sharp resonance can exceed jump_frac in one up-step without bistability.
            # here dw_up is about FWHM/3.5, and the peak is large.
            # its down-scan peak lies within about one step of the up-sweep maximum.
            # use continuous re-approach - a jump search would wait for a jump that never occurs.
            # only a long hot branch can hand the DOWN scan to the hot branch of another line (whose red flank the continuous rule would take), and a long branch keeps the jump rule.
            # (A test on the size of the final fall does not work - the block-mean monitor smears a fold over two steps, and on g26 nominal ring 2 the DOWN scan of line 2 continues onto line 7's hot branch, tests/verification/test_ctrl_b_wdm.py.)
            long_branch = (self.w_event - self.w_max) > 2.0 * self.helper_up_sweep_step
            self.bistable = np.where(peak, self.bistable & long_branch, self.bistable)
            # after lock loss, accept only a resonance at least relock_height_frac times the lost peak.
            # a lower peak can be another line during laser failover, or an occupied line.
            # skip it and continue upward without spending a retry.
            weak = peak & self.relock & ((self.y_max - self.y_bg) < prm.relock_height_frac * self.rise_ref)
            if np.any(weak):
                self.w = np.where(weak, self.w_event + self.helper_up_sweep_step, self.w)
                self._helper_enter_up_sweep(weak)
                peak = peak & ~weak
            self._helper_enter_reapproach(peak)
            continuing = state_mask & ~peak & (self.state == ST_DOWN)
            # the heater cannot cool - when the red branch reaches w = 0 (or runs longer than dw_down_max) before its peak, the ring is still on the red side - take the highest point seen as a partial peak and lock
            end = continuing & ((self.w - self.dw_down < 0.0) | (self.w - self.dw_down < self.w_event - self.dw_down_max))
            rising = end & (y >= self.y_max - self.drop_min) & (self.y_max - self.y_bg >= self.detect)
            rising &= ~(self.relock & ((self.y_max - self.y_bg) < prm.relock_height_frac * self.rise_ref))
            if np.any(rising):
                self.partial = np.where(rising, True, self.partial)
                self._helper_set_peak_target(rising)
                self._helper_enter_lock(rising)
            self._helper_retry_below_drive(end & ~rising)
            continuing = continuing & ~end
            self.w = np.where(continuing, self.w - self.dw_down, self.w)

        # REAPPROACH - back to the red side of the SAME resonance. Bistable case - the jump recurs near the drive
        # where the UP sweep jumped (the fall-off of the DOWN scan may have left the ring on the hot branch of the next bluer line, whose red flank must not be taken for this one).
        # Continuous case - a high maximum near w_pk, then a fall.
        state_mask = valid_updates & (self.state == ST_REAPPROACH)
        if np.any(state_mask):
            tol = 4.0 * self.helper_up_sweep_step
            bistable_capture = state_mask & self.bistable & new_jump & (measured_drive >= self.w_jump_ev - tol)
            near = state_mask & ~self.bistable & (measured_drive >= self.w_pk - 2.0 * self.dw_re)
            new_maximum = near & (y > self.y_max)
            self.y_max = np.where(new_maximum, y, self.y_max)
            high = self.y_max >= self.y_bg + 0.6 * (self.y_pk - self.y_bg)
            continuous_capture = near & high & (y < self.y_max - self.drop_min)
            red = (bistable_capture | continuous_capture) & (self.steps > 1)
            self._helper_enter_lock(red)
            continuing = state_mask & ~red
            self.w = np.where(continuing, self.w + self.dw_re, self.w)
            limit = np.where(self.bistable, self.w_jump_ev, self.w_pk) + tol
            self.rail = np.where(continuing & (self.w > 1.0), self.rail + 1, np.where(continuing, 0, self.rail))
            over = continuing & ((self.w > limit) | (self.rail > 3))      # a peak near full scale - the limit is unreachable
            self._helper_retry_below_drive(over)

        # LOCK - integral loop on the red side
        state_mask = valid_updates & (self.state == ST_LOCK)
        if np.any(state_mask):
            monitor_error = y - self.setpoint
            self.u = np.where(state_mask, self.u + self.ki * monitor_error, self.u)
            lo, hi = float(self.code_min), float(self.code_max)
            self.saturated = np.where(state_mask, (self.u <= lo) | (self.u >= hi), self.saturated)
            self.u = np.where(state_mask, np.clip(self.u, lo, hi), self.u)
            self.code = np.where(state_mask, np.rint(self.u).astype(np.int64), self.code)
            self.w = np.where(state_mask, helper_drive_from_code(self.code, self.code_max, self.q), self.w)
            low = state_mask & (y < self.y_bg + prm.lost_frac * (self.y_pk - self.y_bg))
            self.lost = np.where(low, self.lost + 1, np.where(state_mask, 0, self.lost))
            # drive of the last step in lock (monitor within 0.2 of the peak height of its set-point) - the drift the loop tracked since the lock entry is w_good - w_lock_in.
            # the integrator wanders while the error is large (a dark line - the monitor drops to the other lines' leakage, often above the loss threshold, and the loop runs the heater to its rail), so those steps do not count
            near_r = np.abs(y - self.setpoint) < 0.2 * np.maximum(self.y_pk - self.y_bg, 1.0)
            self.w_good = np.where(state_mask & near_r, self.w, self.w_good)
            # a lock held for retry_reset_s clears the retry count - occasional losses over a long run do not add up
            self.retries = np.where(state_mask & (self.steps >= self.retry_reset_steps), 0, self.retries)
            gone = state_mask & ((self.lost >= prm.lost_steps) | (self.saturated & (self.steps > prm.lost_steps)))
            if np.any(gone):
                # restart a little blue of the peak in a window around that peak.
                # move both peak drive and window by the drift tracked during lock.
                # a few kelvin can shift resonance by several linewidths, making the acquisition map stale.
                # the new search must find the same resonance.
                tracked_drift = np.where(gone & np.isfinite(self.w_good) & np.isfinite(self.w_lock_in),
                             self.w_good - self.w_lock_in, 0.0)
                self.w_lo = np.where(gone, np.clip(self.w_lo + tracked_drift, 0.0, 1.0), self.w_lo)
                self.w_hi_full = np.where(gone, np.clip(self.w_hi_full + tracked_drift, 0.0, 1.0), self.w_hi_full)
                self.w_pk = np.where(gone, self.w_pk + tracked_drift, self.w_pk)
                self.w_jump_ev = np.where(gone, self.w_jump_ev + tracked_drift, self.w_jump_ev)
                # the immediate re-search covers only this resonance (up to its up-sweep event + 6 steps) - a search that ran while the light was gone (a dropout longer than a few steps) would otherwise climb past it in the dark and take the next resonance up, a foreign line.
                # a re-arm after FAIL restores the full window (w_hi_full)
                top = np.fmax(self.w_pk, self.w_jump_ev) + 6.0 * self.helper_up_sweep_step
                self.w_hi = np.where(gone, np.minimum(self.w_hi_full, top), self.w_hi)
                self.locked = np.where(gone, False, self.locked)
                self.relock = np.where(gone, True, self.relock)
                self.rise_ref = np.where(gone, self.y_pk - self.y_bg, self.rise_ref)
                # a loss counts as a retry - past max_retries the ring FAILs (parked at w_lo) instead of cycling for ever, e.g. a set-point beyond full scale (lock -> rail -> loss -> search -> lock ...)
                again = gone & (self.retries < prm.max_retries)
                lo_w = np.maximum(self.w_pk - 6.0 * self.helper_up_sweep_step, 0.0)
                self.w = np.where(again, lo_w, self.w)
                self.retries = np.where(again, self.retries + 1, self.retries)
                self._helper_enter_up_sweep(again)
                self._helper_enter_fail(gone & ~again)
                self.w = np.where(gone & ~again, self.w_lo, self.w)
                self.w_up0 = np.where(gone, lo_w, self.w_up0)          # a re-arm starts from the moved peak too

        # PARK - ramp up to the park drive
        state_mask = self.active & (self.state == ST_PARK)
        if np.any(state_mask):
            self.w = np.where(state_mask, np.minimum(self.w + self.helper_up_sweep_step, self.park_w), self.w)
            self.state = np.where(state_mask & (self.w >= self.park_w), ST_HOLD, self.state)

        # drive -> code for the sweeping states
        sweep = (valid_updates & np.isin(self.state, (ST_UP, ST_DOWN, ST_REAPPROACH, ST_FAIL))) | state_mask
        sweep |= self.active & (self.state == ST_HOLD) & state_mask
        self.w = np.clip(self.w, 0.0, 1.0)
        codes = helper_code_from_drive(self.w, self.code_max, self.q, self.code_min)
        self.code = np.where(sweep, codes, self.code)
        self.w_meas = np.where(valid_updates, self.w, self.w_meas)
        self.y_prev = np.where(valid_updates, y, self.y_prev)
        return self.code.copy()

    # estimates for telemetry
    # resonance-minus-line detuning estimate (pm) of locked rings on the red side, from the Lorentzian - (y - y_bg)/(y_pk - y_bg) = 1/(1 + x^2), x = 2 delta / FWHM - needs the nominal linewidth (else NaN).
    def physics_detuning_estimate_pm(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        y: np.ndarray,
    ) -> np.ndarray:
        linewidth_m = self.design.physics_fwhm_m
        if linewidth_m is None:
            return np.full((self.B, self.N), np.nan)
        normalized_monitor = np.clip((y - self.y_bg) / np.maximum(self.y_pk - self.y_bg, 1.0), 1e-3, 1.0)
        x = np.sqrt(1.0 / normalized_monitor - 1.0)
        return np.where(self.state == ST_LOCK, 0.5 * x * linewidth_m * 1e12, np.nan)
