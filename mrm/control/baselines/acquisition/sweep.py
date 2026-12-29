# Sweep a heater and identify a candidate lock point from its monitor readings.
from __future__ import annotations

import math

import numpy as np

from mrm.control.api import ControllerSpec
from mrm.control.baselines.acquisition.lock_slope import helper_measure_lock_slope_code
from mrm.control.baselines.acquisition.sweep_inputs import RampParams, assembly_world_ring_drives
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

    # allocate the per-ring search, lock and resonance-record state for every world and ring.
    def __init__(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
        prm: RampParams,  # prm = params (mixed units) - sweep steps, detection thresholds, lock bandwidth and retry policy - type RampParams
        design: NominalDesign | None = None,  # design = nominal (mixed units) - nominal linewidth and drive law, or None to build it from spec - type NominalDesign or None
    ) -> None:  # return = None - stores the initial state on self - type None
        self.spec = spec
        self.prm = prm
        # reuse a supplied nominal design, otherwise build it from spec.
        nominal = assembly_nominal_design(spec) if design is None else design
        self.design = nominal
        # read the world and ring counts and the heater DAC code range from the interface.
        B, N = spec.n_batch, spec.n_rings
        self.B, self.N = B, N
        self.code_min = int(spec.heater_dac.code_min)
        self.code_max = int(spec.heater_dac.code_max)
        # use the nominal drive exponent when known, otherwise the configured fallback law sets q.
        self.q = nominal.drive_q if nominal.drive_q is not None else helper_drive_exponent(prm.law)
        full_scale_codes = float(spec.adc.full_scale_codes)
        self.fs = full_scale_codes
        linewidth_drive = nominal.physics_fwhm_w
        # configured up-sweep step (scalar) - ``dw_up`` is the (B, N) step in use, which a supervisor may set per world
        # or ring (the WDM supervisor maps at one step and acquires at another, world by world)
        self.dw_up0 = float(prm.dw_up if prm.dw_up is not None else (linewidth_drive / 3.5 if linewidth_drive else 0.004))
        self._dw_up = np.full((B, N), self.dw_up0)
        # an unset down step defaults to linewidth_drive/10, or 0.0015 without a nominal linewidth.
        self.dw_down = prm.dw_down if prm.dw_down is not None else (linewidth_drive / 10.0 if linewidth_drive else 0.0015)
        # an unset reapproach step defaults to linewidth_drive/5, or 0.003 without a nominal linewidth.
        self.dw_re = prm.dw_reapproach if prm.dw_reapproach is not None else (linewidth_drive / 5.0 if linewidth_drive else 0.003)
        # detection and jump thresholds scale ADC full scale, and a drop is at least 0.01 full scale.
        self.detect = prm.detect_frac * full_scale_codes
        self.jump = prm.jump_frac * full_scale_codes
        self.drop_min = 0.01 * full_scale_codes
        # loop gain per controller period, the 2*pi*lock_bw_hz*period factor of Ki.
        self.g_loop = 2.0 * math.pi * prm.lock_bw_hz * spec.helper_period_s
        # on the falling flank, the linearized error is multiplied by 1 - g_loop per correction.
        # require a positive residual so one command uses less than the full estimated correction.
        if self.g_loop >= 1.0:
            raise ValueError(f"lock_bw_hz = {prm.lock_bw_hz} is too high for the {spec.helper_rate_hz:.4g} Hz controller")
        self.state = np.full((B, N), ST_IDLE, np.int64)
        self.active = np.full((B, N), True, bool)
        # a configured ring list activates only those rings - the others keep their applied codes.
        if prm.rings is not None:
            self.active[:] = False
            self.active[:, list(prm.rings)] = True
        # each world starts from the same ring settings and then updates its own writable copy.
        self.w = assembly_world_ring_drives(prm.w_start, B, N)
        self.w_meas = self.w.copy()           # drive that the current measurement reflects (one period of lag)
        self.code = helper_code_from_drive(self.w, self.code_max, self.q, self.code_min)
        self.u = self.code.astype(np.float64)  # lock integrator (codes)
        self.w_lo = assembly_world_ring_drives(prm.w_lo, B, N)
        self.w_hi = assembly_world_ring_drives(prm.w_hi, B, N)
        self.w_up0 = self.w.copy()
        self.park_w = self.w.copy()
        self.dw_down_max = 6.0 * nominal.physics_fwhm_w if nominal.physics_fwhm_w else 0.1   # longest red branch scanned down (strong self-heating - G P_peak up to ~5 FWHM)
        # per-ring scan records start empty, as NaN or infinite sentinels, until a scan measures them.
        self.y_prev = np.full((B, N), np.nan)
        self.y_floor = np.full((B, N), np.inf)
        self.floor_at_max = np.full((B, N), np.inf)
        self.y_max = np.full((B, N), -np.inf)
        self.w_max = np.full((B, N), np.nan)
        # peak, background, event, landing and set-point values of the current resonance.
        self.y_pk = np.full((B, N), np.nan)
        self.w_pk = np.full((B, N), np.nan)
        self.y_bg = np.full((B, N), np.nan)
        self.w_event = np.full((B, N), np.nan)
        self.y_land = np.full((B, N), np.nan)
        self.setpoint = np.full((B, N), np.nan)
        self.slope_code = np.full((B, N), np.nan)           # dy/dcode at the set-point, red side (< 0)
        # the lock gain, jump records and branch flags start at zero, NaN or False until measured.
        self.ki = np.full((B, N), 0.0)
        self.jumps = np.full((B, N), 0, np.int64)
        self.w_jump = np.full((B, N), np.nan)
        self.jumped = np.full((B, N), False, bool)
        self.bistable = np.full((B, N), False,
            bool)        # the resonance was found by a jump (self-heating bistability)
        self.partial = np.full((B, N), False, bool)         # the peak lies below w = 0 - y_pk is a lower bound
        self.w_jump_ev = np.full((B, N), np.nan)
        # loss, retry and step counters start at zero.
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
        # convert the retry-reset interval to whole controller periods, at least one.
        controller_period_s = spec.helper_period_s
        self.retry_reset_steps = max(int(round(prm.retry_reset_s / controller_period_s)), 1)
        # fail_rearm_s None keeps FAIL terminal, otherwise it becomes at least one controller period.
        self.rearm_steps = (None if prm.fail_rearm_s is None
                            else max(int(round(prm.fail_rearm_s / controller_period_s)), 1))
        # status flags reported in telemetry start False.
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
        # DOWN-scan buffer of up to _DOWN_BUF_LEN (w, y) points per ring.
        self.buf_w = np.full((B, N, _DOWN_BUF_LEN), np.nan)
        self.buf_y = np.full((B, N, _DOWN_BUF_LEN), np.nan)
        self.buf_n = np.full((B, N), 0, np.int64)
        # resonances an UP search passed outside its window (drive of each maximum), since the search started - a supervisor aligns them with a stored map to measure the comb drift and re-centre the window
        self.sk_w = np.full((B, N, E), np.nan)
        self.sk_n = np.full((B, N), 0, np.int64)

    # Up-sweep (and park) step per controller period in drive units, (B, N).
    # Assigning a scalar or an array sets every element - `fsm.dw_up[b] = x` sets one world.
    # axes - B = worlds, N = rings.
    @property
    def helper_up_sweep_step(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
    ) -> np.ndarray:  # return = dw_up (normalized drive) - writable up-sweep and park step per controller period - type float64 ndarray, shape (B, N)
        return self._dw_up

    # replace every world and ring's up-sweep step with a broadcast copy of the assigned value.
    # axes - B = worlds, N = rings.
    @helper_up_sweep_step.setter
    def helper_up_sweep_step(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        v: float | np.ndarray,  # v = dw_up (normalized drive) - common step or per-world and per-ring steps - type float or float64 ndarray broadcast to (B, N)
    ) -> None:  # return = None - stores an independent (B, N) copy - type None
        self._dw_up = np.broadcast_to(np.asarray(v, dtype=np.float64), (self.B, self.N)).copy()

    # supervisor interface
    # Begin a search (UP) on the rings in `mask`.
    # the search starts at drive `w_from` (default - their current drive) inside [w_lo, w_hi] (default - the params' window) and passes `skip` resonances before taking one.
    # this COUNT search is robust to a drift of the whole resonance comb, as long as the start state is the one the count refers to.
    # axes - B = worlds, N = rings.
    def helper_start_search(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        mask: np.ndarray,  # mask = m (1) - rings to start searching, limited to the active rings - type bool ndarray, shape (B, N)
        w_from: float | None = None,  # w_from = w_0 (normalized drive) - search start drive, or None to start from the current drive - type float or None
        w_lo: float | None = None,  # w_lo = w_lo (normalized drive) - low edge of the search window, or None to keep the current edge - type float or None
        w_hi: float | None = None,  # w_hi = w_hi (normalized drive) - high edge of the search window, or None to keep the current edge - type float or None
        skip: int = 0,  # skip = k (resonances) - resonances to pass before taking one - type int
    ) -> None:  # return = None - begin a search (UP) on the rings in mask - type None
        # inactive rings keep their code and state.
        m = np.asarray(mask, dtype=bool) & self.active
        self.skip = np.where(m, skip, self.skip)
        # an omitted start drive keeps each ring's current drive.
        if w_from is not None:
            self.w = np.where(m, w_from, self.w)
        # an omitted window edge keeps the params' window or the last search's edge.
        if w_lo is not None:
            self.w_lo = np.where(m, w_lo, self.w_lo)
        # an omitted window edge keeps the params' window or the last search's edge.
        if w_hi is not None:
            self.w_hi = np.where(m, w_hi, self.w_hi)
        # record the full window top, clear the relock height test and keep the start drive non-negative.
        self.w_hi_full = np.where(m, self.w_hi, self.w_hi_full)
        self.relock = np.where(m, False, self.relock)
        self.w = np.where(m, np.maximum(self.w, 0.0), self.w)
        # an ordinary search clears MAP mode, while a MAP sweep start keeps it set.
        if not getattr(self, "_mapping_call", False):
            self.map_mode = np.where(m, False, self.map_mode)
        # enter UP with fresh retry and jump counts, then convert the start drive to codes.
        self._helper_enter_up_sweep(m)
        self.retries = np.where(m, 0, self.retries)
        self.jumps = np.where(m, 0, self.jumps)
        self._helper_apply_drive_code(m)

    # Begin a MAP sweep on the rings in `mask`.
    # the sweep ramps up from `w_from` and records every resonance passed (drive `ev_w`, landing level `ev_y`, floor before it `ev_floor`).
    # it stops when `n_events` are recorded (default L + 1 - one full FSR) or the drive passes `w_hi`, and then holds with `map_done`.
    # axes - B = worlds, N = rings.
    def helper_start_map_sweep(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        mask: np.ndarray,  # mask = m (1) - rings to map, limited to the active rings - type bool ndarray, shape (B, N)
        w_from: float = 0.0,  # w_from = w_0 (normalized drive) - drive at which the map sweep starts - type float
        w_hi: float | None = None,  # w_hi = w_hi (normalized drive) - drive at which the map stops, or None for full scale - type float or None
        n_events: int | None = None,  # n_events = E_target (resonances) - events to record before holding, or None to keep the current target - type int or None
    ) -> None:  # return = None - begin a MAP sweep on the rings in mask - type None
        # inactive rings keep their code and state.
        m = np.asarray(mask, dtype=bool) & self.active
        self.map_mode = np.where(m, True, self.map_mode)
        self.map_done = np.where(m, False, self.map_done)
        # an omitted event count keeps the current target, initially L + 1.
        if n_events is not None:
            self.map_target = np.where(m, int(n_events), self.map_target)
        # clear the previous map records of these rings.
        self.ev_w[m] = np.nan
        self.ev_y[m] = np.nan
        self.ev_floor[m] = np.nan
        self.ev_n = np.where(m, 0, self.ev_n)
        self.y_start = np.where(m, np.nan, self.y_start)
        # the flag tells helper_start_search to keep MAP mode set for this call only.
        self._mapping_call = True
        try:
            # a map sweeps the whole drive range up to w_hi, or full scale when w_hi is omitted.
            self.helper_start_search(m, w_from=w_from, w_lo=0.0, w_hi=1.0 if w_hi is None else w_hi)
        finally:
            # clear the flag even if the search start raises.
            self._mapping_call = False

    # hold the rings in `mask` at drive `w` (state HOLD).
    # axes - B = worlds, N = rings.
    def helper_park_rings(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        mask: np.ndarray,  # mask = m (1) - rings to hold - type bool ndarray, shape (B, N)
        w: float,  # w = w_park (normalized drive) - drive at which the rings are held - type float
    ) -> None:  # return = None - hold the rings in mask at drive w (state HOLD) - type None
        m = np.asarray(mask, dtype=bool)
        self.w = np.where(m, w, self.w)
        self.state = np.where(m, ST_HOLD, self.state)
        self.locked = np.where(m, False, self.locked)
        self._helper_apply_drive_code(m)

    # Move the rings in `mask` to drive `w` approaching from below - drop to 0 if above, then ramp up by dw_up per step (state PARK, then HOLD).
    # Under self-heating bistability the state reached depends on the approach direction - from below it is the state an up-sweep recorded at `w`.
    # axes - B = worlds, N = rings.
    def helper_park_rings_from_below(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        mask: np.ndarray,  # mask = m (1) - rings to park, limited to the active rings - type bool ndarray, shape (B, N)
        w: float | np.ndarray,  # w = w_park (normalized drive) - park drive, common or per world and ring - type float or float64 ndarray, shape (B, N)
    ) -> None:  # return = None - move the rings in mask to drive w approaching from below - type None
        # inactive rings keep their code and state.
        m = np.asarray(mask, dtype=bool) & self.active
        self.park_w = np.where(m, w, self.park_w)
        # rings above the park drive drop to zero so the PARK ramp approaches it from below.
        self.w = np.where(m & (self.w > w), 0.0, self.w)
        self.state = np.where(m, ST_PARK, self.state)
        self.locked = np.where(m, False, self.locked)
        self.map_mode = np.where(m, False, self.map_mode)
        self._helper_apply_drive_code(m)

    # convert the drive of the rings in m to heater codes and restart their lock integrator at that code.
    # axes - B = worlds, N = rings.
    def _helper_apply_drive_code(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        m: np.ndarray,  # m = m (1) - rings whose code follows their drive - type bool ndarray, shape (B, N)
    ) -> None:  # return = None - updates code and u for the selected rings - type None
        codes = helper_code_from_drive(self.w, self.code_max, self.q, self.code_min)
        self.code = np.where(m, codes, self.code)
        self.u = np.where(m, self.code.astype(np.float64), self.u)

    # enter UP from the current drive and clear the floor, maximum, jump and step records of the rings in m.
    # axes - B = worlds, N = rings.
    def _helper_enter_up_sweep(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        m: np.ndarray,  # m = m (1) - rings that start an up-sweep - type bool ndarray, shape (B, N)
    ) -> None:  # return = None - updates the search state of the selected rings - type None
        self.state = np.where(m, ST_UP, self.state)
        self.partial = np.where(m, False, self.partial)
        self.w_up0 = np.where(m, self.w, self.w_up0)
        # a new search has seen no floor or maximum yet.
        self.y_floor = np.where(m, np.inf, self.y_floor)
        self.floor_at_max = np.where(m, np.inf, self.floor_at_max)
        self.y_max = np.where(m, -np.inf, self.y_max)
        self.w_max = np.where(m, np.nan, self.w_max)
        # clear the jump, lock, step, rail and out-of-window records.
        self.jumped = np.where(m, False, self.jumped)
        self.locked = np.where(m, False, self.locked)
        self.steps = np.where(m, 0, self.steps)
        self.rail = np.where(m, 0, self.rail)
        self.sk_n = np.where(m, 0, self.sk_n)

    # Restart the search of the rings in `mask` (normally rings in FAIL, see `fail_steps`) with a fresh retry count, from the start drive of their last search and in their last window.
    # axes - B = worlds, N = rings.
    def helper_rearm_search(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        mask: np.ndarray,  # mask = m (1) - rings to re-arm, limited to the active rings - type bool ndarray, shape (B, N)
    ) -> None:  # return = None - restart the search of the rings in mask with a fresh retry count - type None
        # inactive rings keep their code and state.
        m = np.asarray(mask, dtype=bool) & self.active
        # no selected active ring leaves every state unchanged.
        if not np.any(m):
            return
        self.w = np.where(m, self.w_up0, self.w)
        self.w_hi = np.where(m, self.w_hi_full, self.w_hi)       # undo a lock-loss narrowing
        self.relock = np.where(m, False, self.relock)            # and its height test - take what is there now
        self.retries = np.where(m, 0, self.retries)
        self.fail_steps = np.where(m, 0, self.fail_steps)
        self._helper_enter_up_sweep(m)
        self._helper_apply_drive_code(m)

    # enter DOWN for the rings in m, saving the UP event drive, landing level and background before the scan.
    # axes - B = worlds, N = rings.
    def _helper_enter_down_scan(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        m: np.ndarray,  # m = m (1) - rings whose up-sweep found a resonance - type bool ndarray, shape (B, N)
    ) -> None:  # return = None - updates the scan state of the selected rings - type None
        self.state = np.where(m, ST_DOWN, self.state)
        self.bistable = np.where(m, self.jumped, self.bistable)
        # the event drive is the jump drive when the up-sweep jumped, otherwise its maximum.
        self.w_jump_ev = np.where(m, np.where(self.jumped, self.w_jump, self.w_max), self.w_jump_ev)
        self.w_event = np.where(m, self.w_max, self.w_event)
        self.y_land = np.where(m, self.y_max, self.y_land)
        # background is the floor before the maximum when one was recorded, otherwise the lowest floor.
        self.y_bg = np.where(m, np.where(np.isfinite(self.floor_at_max), self.floor_at_max, self.y_floor),
                             self.y_bg)
        # the DOWN scan starts a new maximum, point buffer and step count.
        self.y_max = np.where(m, -np.inf, self.y_max)
        self.w_max = np.where(m, np.nan, self.w_max)
        self.buf_n = np.where(m, 0, self.buf_n)
        self.steps = np.where(m, 0, self.steps)

    # save the peak target of the rings in m and enter REAPPROACH with a fresh rail count.
    # axes - B = worlds, N = rings.
    def _helper_enter_reapproach(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        m: np.ndarray,  # m = m (1) - rings whose DOWN scan found the peak - type bool ndarray, shape (B, N)
    ) -> None:  # return = None - updates the target and state of the selected rings - type None
        self._helper_set_peak_target(m)
        self.state = np.where(m, ST_REAPPROACH, self.state)
        self.rail = np.where(m, 0, self.rail)

    # save the DOWN-scan maximum, background, target, and negative lock-point slope.
    # setpoint=background+alpha*(peak-background).
    # alpha is a configurable fraction, not a physical constant.
    # axes - B = worlds, N = rings.
    def _helper_set_peak_target(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        m: np.ndarray,  # m = m (1) - rings whose peak and background are final - type bool ndarray, shape (B, N)
    ) -> None:  # return = None - save the DOWN-scan maximum, background, target, and negative lock-point slope - type None
        self.y_pk = np.where(m, self.y_max, self.y_pk)
        self.w_pk = np.where(m, self.w_max, self.w_pk)
        # background is the lower of the UP background and the DOWN-scan floor.
        self.y_bg = np.where(m, np.minimum(self.y_bg, self.y_floor), self.y_bg)
        # setpoint = background + alpha*(peak - background).
        self.setpoint = np.where(m, self.y_bg + self.prm.alpha * (self.y_pk - self.y_bg), self.setpoint)
        # the per-ring slope fit runs only when some ring reached its target.
        if np.any(m):
            self._helper_measure_lock_slope(m)
        # the next state starts without a jump, maximum or step count.
        self.jumped = np.where(m, False, self.jumped)
        self.y_max = np.where(m, -np.inf, self.y_max)
        self.steps = np.where(m, 0, self.steps)

    # dy/dcode at the set-point from the DOWN scan points on the red side (before the maximum).
    # axes - B = worlds, N = rings.
    def _helper_measure_lock_slope(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        m: np.ndarray,  # m = m (1) - rings whose lock slope and gain are measured - type bool ndarray, shape (B, N)
    ) -> None:  # return = None - writes slope_code and ki for the selected rings - type None
        # fit each selected ring from its own DOWN-scan points.
        for b, n in zip(*np.nonzero(m)):
            point_count = int(min(self.buf_n[b, n], _DOWN_BUF_LEN))
            s_code = helper_measure_lock_slope_code(
                self.buf_w[b, n, :point_count], self.buf_y[b, n, :point_count], point_count, self.setpoint[b, n],
                self.w_event[b, n], self.w_max[b, n], self.y_max[b, n], self.y_bg[b, n], self.q, self.code_max,
                self.dw_down)
            # Ki = 2*pi*lock_bw_hz*period/abs(dy/dcode) for this ring.
            self.slope_code[b, n] = s_code
            self.ki[b, n] = self.g_loop / abs(s_code)

    # enter LOCK for the rings in m, starting the integrator at the current code.
    # axes - B = worlds, N = rings.
    def _helper_enter_lock(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        m: np.ndarray,  # m = m (1) - rings that start locking - type bool ndarray, shape (B, N)
    ) -> None:  # return = None - updates the lock state of the selected rings - type None
        self.state = np.where(m, ST_LOCK, self.state)
        self.u = np.where(m, self.code.astype(np.float64), self.u)
        self.lost = np.where(m, 0, self.lost)
        self.locked = np.where(m, True, self.locked)
        self.steps = np.where(m, 0, self.steps)
        # the lock-entry drive is the reference for the drift tracked during lock.
        self.w_lock_in = np.where(m, helper_drive_from_code(self.code, self.code_max, self.q), self.w_lock_in)
        self.w_good = np.where(m, self.w_lock_in, self.w_good)
        self.relock = np.where(m, False, self.relock)

    # enter FAIL for the rings in m and restart their FAIL step count.
    # axes - B = worlds, N = rings.
    def _helper_enter_fail(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        m: np.ndarray,  # m = m (1) - rings that stop searching - type bool ndarray, shape (B, N)
    ) -> None:  # return = None - updates the state of the selected rings - type None
        self.state = np.where(m, ST_FAIL, self.state)
        self.locked = np.where(m, False, self.locked)
        self.fail_steps = np.where(m, 0, self.fail_steps)

    # Search again from a little below the current drive (a lost peak), FAIL after max_retries.
    # axes - B = worlds, N = rings.
    def _helper_retry_below_drive(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        m: np.ndarray,  # m = m (1) - rings whose search or reapproach failed - type bool ndarray, shape (B, N)
    ) -> None:  # return = None - search again from a little below the current drive, FAIL after max_retries - type None
        # rings with retries left search again and the rest fail.
        retry = m & (self.retries < self.prm.max_retries)
        fail = m & ~retry
        self.retries = np.where(retry, self.retries + 1, self.retries)
        # restart four up-steps below the current drive, but not below the window's low edge.
        self.w = np.where(retry, np.maximum(self.w - 4.0 * self.helper_up_sweep_step, self.w_lo), self.w)
        self._helper_enter_up_sweep(retry)
        self._helper_enter_fail(fail)
        self.w = np.where(fail, self.w_lo, self.w)            # FAIL parks at the window's low edge, as below

    # the search passed its window without a resonance - repeat it from the window's low edge, FAIL after max_retries (parked at w_lo).
    # retrying from w_up0 repeats a large drop to half a spacing below the new window.
    # after an online PAT-1 rotation, that drop repeats the transient that caused the first miss.
    # five of eight rings failed with that retry rule in test_ctrl_b_wdm_slow.py.
    # axes - B = worlds, N = rings.
    def _helper_retry_from_window_edge(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        m: np.ndarray,  # m = m (1) - rings whose up-sweep passed its window - type bool ndarray, shape (B, N)
    ) -> None:  # return = None - repeat the search from the window's low edge, FAIL after max_retries (parked at w_lo) - type None
        # rings with retries left search again from w_lo and the rest fail.
        retry = m & (self.retries < self.prm.max_retries)
        fail = m & ~retry
        self.retries = np.where(retry, self.retries + 1, self.retries)
        self.w = np.where(retry, self.w_lo, self.w)
        self._helper_enter_up_sweep(retry)
        self._helper_enter_fail(fail)
        # FAIL parks at the window's low edge.
        self.w = np.where(fail, self.w_lo, self.w)

    # Re-arm the rings that have been in FAIL for `fail_rearm_s` (standalone controllers call it before `step` - a supervisor decides itself which rings to re-arm).
    # no-op when `fail_rearm_s` is None.
    def helper_auto_rearm_failed(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
    ) -> None:  # return = None - re-arm the rings that have been in FAIL for fail_rearm_s - type None
        # fail_rearm_s None keeps FAIL terminal, so only a configured interval re-arms.
        if self.rearm_steps is not None:
            # re-arm the rings whose FAIL time reached the interval.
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
    # axes - B = worlds, N = rings.
    def helper_update_acquisition(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        y: np.ndarray,  # y = y (ADC codes) - monitor block means for this controller period - type float64 ndarray, shape (B, N)
        valid: np.ndarray,  # valid = v (1) - rings with a usable new block mean - type bool ndarray, shape (B, N)
        clipped: np.ndarray | None = None,  # clipped = c (1) - ADC over-range flags, or None to leave the clip record unchanged - type bool ndarray, shape (B, N), or None
    ) -> np.ndarray:  # return = code (codes) - heater command for every world and ring, a copy of the internal state - type int64 ndarray, shape (B, N)
        prm = self.prm
        # count controller periods spent in FAIL for the re-arm interval.
        self.fail_steps = np.where(self.active & (self.state == ST_FAIL), self.fail_steps + 1, self.fail_steps)
        valid_updates = self.active & np.asarray(valid, dtype=bool)
        # None leaves the clip record unchanged.
        if clipped is not None:
            # record clipping only outside LOCK, since the clipped flag reports clipping during the search.
            self.clipped |= valid_updates & np.asarray(clipped, dtype=bool) & (self.state != ST_LOCK)
        # rings without a valid update reuse their previous reading in place of y.
        y = np.where(valid_updates, y, self.y_prev)
        dy = y - self.y_prev
        self.steps = np.where(valid_updates, self.steps + 1, self.steps)
        # a rise above the jump threshold while sweeping up records a jump at the measured drive.
        new_jump = valid_updates & np.isfinite(dy) & (dy > self.jump) & np.isin(self.state, (ST_UP, ST_REAPPROACH))
        self.jumps = np.where(new_jump, self.jumps + 1, self.jumps)
        self.w_jump = np.where(new_jump, self.w_meas, self.w_jump)
        self.jumped |= new_jump
        # this observation reflects the drive commanded one period earlier.
        measured_drive = self.w_meas

        # UP - search
        # rings sweeping up with a new valid reading update their floor and maximum.
        state_mask = valid_updates & (self.state == ST_UP)
        if np.any(state_mask):
            # a resonance is a maximum that FOLLOWS a floor - a new minimum restarts the maximum
            new_minimum = state_mask & (y < self.y_floor)
            self.y_floor = np.where(new_minimum, y, self.y_floor)
            self.w_floor = np.where(new_minimum, measured_drive, self.w_floor)
            # the maximum and the floor recorded with it restart at the new minimum.
            self.y_max = np.where(new_minimum, y, self.y_max)
            self.w_max = np.where(new_minimum, measured_drive, self.w_max)
            self.floor_at_max = np.where(new_minimum, y, self.floor_at_max)
            self.w_floor_at_max = np.where(new_minimum, measured_drive, self.w_floor_at_max)
            # a new maximum records the floor that preceded it.
            new_maximum = state_mask & (y > self.y_max)
            self.y_max = np.where(new_maximum, y, self.y_max)
            self.w_max = np.where(new_maximum, measured_drive, self.w_max)
            self.floor_at_max = np.where(new_maximum, self.y_floor, self.floor_at_max)
            self.w_floor_at_max = np.where(new_maximum, self.w_floor, self.w_floor_at_max)
            # rise above the preceding floor, and the fall that confirms a peak, at least drop_min.
            rise = self.y_max - self.floor_at_max
            drop = np.maximum(self.drop_min, prm.drop_frac * rise)
            # the maximum must come from the sweep, not from a transient at its start
            inside_window = ((self.w_max >= self.w_lo) & (self.w_max <= self.w_hi)
                     & (self.w_max >= self.w_up0 + 1.5 * self.helper_up_sweep_step))
            found = state_mask & (rise >= self.detect) & (y <= self.y_max - drop) & inside_window
            self.y_start = np.where(state_mask & np.isnan(self.y_start), y, self.y_start)
            # COUNT search - pass this resonance and keep going
            passed = found & ~self.map_mode & (self.skip > 0)
            # passed resonances are skipped until the requested one is reached.
            if np.any(passed):
                # decrement the count and restart the floor and maximum at the current reading.
                self.skip = np.where(passed, self.skip - 1, self.skip)
                self.y_floor = np.where(passed, y, self.y_floor)
                self.w_floor = np.where(passed, measured_drive, self.w_floor)
                self.y_max = np.where(passed, y, self.y_max)
                self.w_max = np.where(passed, measured_drive, self.w_max)
                self.floor_at_max = np.where(passed, y, self.floor_at_max)
                # the next resonance starts without the passed one's jump flag.
                self.jumped = np.where(passed, False, self.jumped)
                found = found & ~passed
            # in MAP mode a found resonance becomes an event record instead of a lock target.
            mapped = found & self.map_mode
            # store each mapped resonance's drive, level and floor in its next event slot.
            if np.any(mapped):
                world_indices, ring_indices = np.nonzero(mapped)
                # the last slot absorbs any events beyond the record capacity.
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
                # a ring holds once it has recorded its target number of events.
                full = mapped & (self.ev_n >= self.map_target)
                self.state = np.where(full, ST_HOLD, self.state)
                self.map_done |= full
                found = found & ~mapped
            # a passed resonance outside the window - forget it and keep searching
            skip = state_mask & (rise >= self.detect) & (y <= self.y_max - drop) & ~inside_window
            record_crossing = skip & (self.w_max >= self.w_up0 + 1.5 * self.helper_up_sweep_step)    # not a transient at the search start
            # record the drive of each out-of-window maximum so a supervisor can align it with a stored map.
            if np.any(record_crossing):
                world_indices, ring_indices = np.nonzero(record_crossing)
                # the last slot absorbs any crossings beyond the record capacity.
                kk = np.minimum(self.sk_n[world_indices, ring_indices], self.sk_w.shape[2] - 1)
                self.sk_w[world_indices, ring_indices, kk] = self.w_max[world_indices, ring_indices]
                self.sk_n = np.where(record_crossing, self.sk_n + 1, self.sk_n)
            # forget the skipped maximum and restart its floor at the current reading.
            self.y_max = np.where(skip, y, self.y_max)
            self.w_max = np.where(skip, measured_drive, self.w_max)
            self.floor_at_max = np.where(skip, y, self.floor_at_max)
            self.y_floor = np.where(skip, y, self.y_floor)
            # found resonances start the DOWN scan, and the other UP rings step their drive up.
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
        # during the first DOWN step the drive moves down without recording a point.
        first_down_step = valid_updates & (self.state == ST_DOWN) & (self.steps <= 1)
        self.w = np.where(first_down_step, self.w - self.dw_down, self.w)
        # record each later DOWN reading with its measured drive in the ring's point buffer.
        if np.any(state_mask):
            # the last buffer slot absorbs points beyond _DOWN_BUF_LEN.
            k = np.minimum(self.buf_n, _DOWN_BUF_LEN - 1)
            world_indices, ring_indices = np.nonzero(state_mask)
            self.buf_w[world_indices, ring_indices, k[world_indices, ring_indices]] = measured_drive[world_indices,
                ring_indices]
            self.buf_y[world_indices, ring_indices, k[world_indices, ring_indices]] = y[world_indices, ring_indices]
            self.buf_n = np.where(state_mask, self.buf_n + 1, self.buf_n)
            # track the lowest reading and the new maximum along the DOWN scan.
            self.y_floor = np.where(state_mask, np.minimum(self.y_floor, y), self.y_floor)
            new_maximum = state_mask & (y > self.y_max)
            self.y_max = np.where(new_maximum, y, self.y_max)
            self.w_max = np.where(new_maximum, measured_drive, self.w_max)
            # a peak needs a detectable rise above background and a later fall of at least drop_min.
            rise = self.y_max - self.y_bg
            fall = np.maximum(self.drop_min, prm.drop_frac * rise)
            peak = state_mask & (rise >= self.detect) & (y <= self.y_max - fall)
            # bistable = the UP sweep rose by a jump AND the true peak lies well below the up-sweep's event (a hot branch spanning more than two up-steps).
            # a sharp resonance can exceed jump_frac in one up-step without bistability.
            # here dw_up is about FWHM/3.5, and the peak is large.
            # its down-scan peak lies within about one step of the up-sweep maximum.
            # use continuous re-approach - a jump search would wait for a jump that never occurs.
            # only a long hot branch can hand the DOWN scan to the hot branch of another line (whose red flank the continuous rule would take), and a long branch keeps the jump rule.
            # (A test on the size of the final fall does not work - the block-mean monitor smears a fold over two steps, and on lightmatter_2026_eight_ring_transmitter nominal ring 2 the DOWN scan of line 2 continues onto line 7's hot branch, tests/verification/test_ctrl_b_wdm.py.)
            long_branch = (self.w_event - self.w_max) > 2.0 * self.helper_up_sweep_step
            self.bistable = np.where(peak, self.bistable & long_branch, self.bistable)
            # after lock loss, accept only a resonance at least relock_height_frac times the lost peak.
            # a lower peak can be another line during laser failover, or an occupied line.
            # skip it and continue upward without spending a retry.
            weak = peak & self.relock & ((self.y_max - self.y_bg) < prm.relock_height_frac * self.rise_ref)
            # weak peaks resume the up-sweep one step above their event drive without spending a retry.
            if np.any(weak):
                # restart one up-step above the weak peak's event drive.
                self.w = np.where(weak, self.w_event + self.helper_up_sweep_step, self.w)
                self._helper_enter_up_sweep(weak)
                peak = peak & ~weak
            # accepted peaks reapproach, and rings without a peak continue the DOWN scan.
            self._helper_enter_reapproach(peak)
            continuing = state_mask & ~peak & (self.state == ST_DOWN)
            # the heater cannot cool - when the red branch reaches w = 0 (or runs longer than dw_down_max) before its peak, the ring is still on the red side - take the highest point seen as a partial peak and lock
            end = continuing & ((self.w - self.dw_down < 0.0) | (self.w - self.dw_down < self.w_event - self.dw_down_max))
            rising = end & (y >= self.y_max - self.drop_min) & (self.y_max - self.y_bg >= self.detect)
            rising &= ~(self.relock & ((self.y_max - self.y_bg) < prm.relock_height_frac * self.rise_ref))
            # a partial peak sets its target from the highest point seen and locks.
            if np.any(rising):
                self.partial = np.where(rising, True, self.partial)
                self._helper_set_peak_target(rising)
                self._helper_enter_lock(rising)
            # rings that reached the end without an acceptable partial peak retry below their drive.
            self._helper_retry_below_drive(end & ~rising)
            continuing = continuing & ~end
            self.w = np.where(continuing, self.w - self.dw_down, self.w)

        # REAPPROACH - back to the red side of the SAME resonance. Bistable case - the jump recurs near the drive
        # where the UP sweep jumped (the fall-off of the DOWN scan may have left the ring on the hot branch of the next bluer line, whose red flank must not be taken for this one).
        # Continuous case - a high maximum near w_pk, then a fall.
        state_mask = valid_updates & (self.state == ST_REAPPROACH)
        # rings in REAPPROACH test the bistable and continuous capture rules.
        if np.any(state_mask):
            # the bistable rule accepts a new jump no more than four up-steps below the recorded jump drive.
            tol = 4.0 * self.helper_up_sweep_step
            bistable_capture = state_mask & self.bistable & new_jump & (measured_drive >= self.w_jump_ev - tol)
            # continuous capture - a high maximum near the recorded peak followed by a decline.
            near = state_mask & ~self.bistable & (measured_drive >= self.w_pk - 2.0 * self.dw_re)
            new_maximum = near & (y > self.y_max)
            self.y_max = np.where(new_maximum, y, self.y_max)
            high = self.y_max >= self.y_bg + 0.6 * (self.y_pk - self.y_bg)
            continuous_capture = near & high & (y < self.y_max - self.drop_min)
            # either capture locks only after the first REAPPROACH step.
            red =(bistable_capture | continuous_capture) & (self.steps > 1)
            self._helper_enter_lock(red)
            # uncaptured rings step up until they pass the limit around the jump or peak drive, then retry.
            continuing = state_mask & ~red
            self.w = np.where(continuing, self.w + self.dw_re, self.w)
            limit = np.where(self.bistable, self.w_jump_ev, self.w_pk) + tol
            self.rail = np.where(continuing & (self.w > 1.0), self.rail + 1, np.where(continuing, 0, self.rail))
            over = continuing & ((self.w > limit) | (self.rail > 3))      # a peak near full scale - the limit is unreachable
            self._helper_retry_below_drive(over)

        # LOCK - integral loop on the red side
        state_mask = valid_updates & (self.state == ST_LOCK)
        # locked rings with a valid reading run one integrator step.
        if np.any(state_mask):
            # integrate monitor error with Ki, then clamp the heater code to the DAC range.
            monitor_error = y - self.setpoint
            self.u = np.where(state_mask, self.u + self.ki * monitor_error, self.u)
            lo, hi = float(self.code_min), float(self.code_max)
            self.saturated = np.where(state_mask, (self.u <= lo) | (self.u >= hi), self.saturated)
            self.u = np.where(state_mask, np.clip(self.u, lo, hi), self.u)
            self.code = np.where(state_mask, np.rint(self.u).astype(np.int64), self.code)
            # keep the drive consistent with the rounded code.
            self.w = np.where(state_mask, helper_drive_from_code(self.code, self.code_max, self.q), self.w)
            # count consecutive readings below the loss level, lost_frac of the peak rise above background.
            low = state_mask & (y < self.y_bg + prm.lost_frac * (self.y_pk - self.y_bg))
            self.lost = np.where(low, self.lost + 1, np.where(state_mask, 0, self.lost))
            # drive of the last step in lock (monitor within 0.2 of the peak height of its set-point) - the drift the loop tracked since the lock entry is w_good - w_lock_in.
            # the integrator wanders while the error is large (a dark line - the monitor drops to the other lines' leakage, often above the loss threshold, and the loop runs the heater to its rail), so those steps do not count
            near_r = np.abs(y - self.setpoint) < 0.2 * np.maximum(self.y_pk - self.y_bg, 1.0)
            self.w_good = np.where(state_mask & near_r, self.w, self.w_good)
            # a lock held for retry_reset_s clears the retry count - occasional losses over a long run do not add up
            self.retries = np.where(state_mask & (self.steps >= self.retry_reset_steps), 0, self.retries)
            # a low signal for lost_steps readings, or a sustained rail, triggers relock.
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
                # rings without retries left fail and park at the window's low edge.
                self._helper_enter_fail(gone & ~again)
                self.w = np.where(gone & ~again, self.w_lo, self.w)
                self.w_up0 = np.where(gone, lo_w, self.w_up0)          # a re-arm starts from the moved peak too

        # PARK - ramp up to the park drive
        state_mask = self.active & (self.state == ST_PARK)
        # parked rings approach the park drive from below and hold on reaching it.
        if np.any(state_mask):
            # step up by dw_up without passing the park drive.
            self.w = np.where(state_mask, np.minimum(self.w + self.helper_up_sweep_step, self.park_w), self.w)
            self.state = np.where(state_mask & (self.w >= self.park_w), ST_HOLD, self.state)

        # drive -> code for the sweeping states
        sweep = (valid_updates & np.isin(self.state, (ST_UP, ST_DOWN, ST_REAPPROACH, ST_FAIL))) | state_mask
        sweep |= self.active & (self.state == ST_HOLD) & state_mask
        self.w = np.clip(self.w, 0.0, 1.0)
        codes = helper_code_from_drive(self.w, self.code_max, self.q, self.code_min)
        self.code = np.where(sweep, codes, self.code)
        # the next valid reading reflects this drive, and this reading becomes the previous one.
        self.w_meas = np.where(valid_updates, self.w, self.w_meas)
        self.y_prev = np.where(valid_updates, y, self.y_prev)
        return self.code.copy()

    # estimates for telemetry
    # resonance-minus-line detuning estimate (pm) of locked rings on the red side, from the Lorentzian - (y - y_bg)/(y_pk - y_bg) = 1/(1 + x^2), x = 2 delta / FWHM - needs the nominal linewidth (else NaN).
    # axes - B = worlds, N = rings.
    def physics_detuning_estimate_pm(
        self: RampFSM,  # self = acquisition (mixed units) - search position, retries and lock state for each world and ring - type RampFSM
        y: np.ndarray,  # y = y (ADC codes) - monitor block means - type float64 ndarray, shape (B, N)
    ) -> np.ndarray:  # return = delta (pm) - detuning estimate for locked rings, NaN elsewhere or without a nominal linewidth - type float64 ndarray, shape (B, N)
        linewidth_m = self.design.physics_fwhm_m
        # without a nominal linewidth FWHM the Lorentzian cannot be inverted.
        if linewidth_m is None:
            return np.full((self.B, self.N), np.nan)
        # (y - y_bg)/(y_pk - y_bg), with a one-code floor on the rise and clipped to [1e-3, 1].
        normalized_monitor = np.clip((y - self.y_bg) / np.maximum(self.y_pk - self.y_bg, 1.0), 1e-3, 1.0)
        # invert 1/(1 + x^2) for the normalized detuning x = 2 delta / FWHM.
        x = np.sqrt(1.0 / normalized_monitor - 1.0)
        # delta = x * FWHM / 2, converted from metres to pm, for locked rings only.
        return np.where(self.state == ST_LOCK, 0.5 * x * linewidth_m * 1e12, np.nan)
