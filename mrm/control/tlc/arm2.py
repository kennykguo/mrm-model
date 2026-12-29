"""Second arm (archive/tlc/ca25c5e/docs/TLC_PORT_SPEC_AND_PLAN.md 6, Q1): disclosed LIGHTMATTER_2026 adaptations of the TLC core.

The vendored core (``mrm.control.tlc.core``) stays bit-identical to the ECE496 source; every change for LIGHTMATTER_2026 lives
here as a subclass, switched on per run through the adapter's ``arm2`` params, and reported as a separate arm.

Options (all off by default; ``Arm2Options``):

- ``stiff_scale_rel``: the UKF's DC-scale state p (laser power x monitor gain) may only move slowly. On LIGHTMATTER_2026 the lock
  point sits at about 0.6 half-widths, where the normalised lock-in signals hardly depend on detuning (zeta varies
  ~1.4e-4 per GHz against ~6e-4 noise), so a level change can be explained either by detuning or by p. In a fast
  thermal transient the filter put it into p (+18 % after the +10 K kick) and parked the ring ~40 pm off. With this
  option p is decorrelated from the other states before every update and its standard deviation capped at
  ``stiff_scale_rel`` x p, so level changes go to detuning; p still follows slow drifts. A ring whose heater sits at
  the floor (``stiff_min_u``) or is flagged heater-limited keeps the source behaviour: it is out of control anyway,
  and a free p stops light from a neighbouring line (A1 pushes ring 0 that far) being read as a blue shift. A ring
  that (re-)entered TRACK less than ``stiff_settle_s`` ago is also left free: acquisition initialises p from one
  level reading, and a stiff p would freeze that guess.
- ``red_wait_s``: the source re-acquires a lost ring by backing off and ramping the heater up, which assumes the ring
  fell to the blue. Under A1, ring 0 is lost to the RED with its heater already at zero: ramping up pushes it over the
  self-heating fold onto the next line (+1 nm). With this option a ring lost red at the floor holds its heater and
  waits for the resonance to come back blue as the aggressor cools. It re-locks when the monitor level reaches the
  level its last calibrated scale p predicts at the operating point (on the red flank, z1 < 0), with that p, so the
  re-locked ring is calibrated at once (the source's acquisition estimate assumes a ring moving red). After
  ``red_wait_s`` it falls back to the source re-acquisition.
- ``fall_level``: a laser power drop (R7: -3 dB) removes most of the self-heating that holds a LIGHTMATTER_2026 ring on its hot
  branch, and the resonance jumps ~0.9 nm blue within 0.1 ms, off its line. The source waits for its loss-of-lock
  timer and meanwhile reads the falling level as a red shift, lowering the heater the wrong way. With this option a
  tracking ring whose block-mean monitor level (100 us, not the 4 ms lock-in window, which lags) falls below
  ``fall_level`` x the level its scale p predicts at the operating point for ``fall_steps`` steps, while its heater is
  not at the floor (so it cannot be a red loss; a red excursion as large as the +10 K kick still leaves ~55 % of the
  level), restarts the source acquisition at once from its current heater command: ramp up from the blue side, the
  direction the source acquisition is built for.
- ``scale_rate_max``: a softer version: p may change by at most this fraction per second (clipped after each
  update). A thermal transient (the kick moved p 18 % in 0.5 ms) cannot be absorbed into p, while a slow change of
  a ring's input power (another ring crossing its laser line under the A1 aggressor) still can.
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

from mrm.control.tlc.core import TLC, B4UKF
from mrm.control.tlc.core.common import Mode
from mrm.control.tlc.core.optics import physics_data_averaged_drop
from mrm.control.tlc.core.params import ControllerParams, PlantParams


@dataclass(frozen=True)
class Arm2Options:
    stiff_scale_rel: float = 0.0        # 0: off; else cap on std(p) / p before each UKF update
    scale_rate_max: float = 0.0         # 0: off; else max relative change of p per second (clip after each update)
    stiff_min_u: float = 0.0            # stiffen only rings whose heater command is above this (not at the floor)
    stiff_settle_s: float = 0.0         # stiffen only rings that have tracked this long (p re-learnt after a re-lock)
    red_wait_s: float = 0.0             # 0: off; else max wait (s) for a ring lost to the red at the heater floor
    red_floor_u: float = 0.02           # heater command treated as "at the floor" for red_wait
    fall_level: float = 0.0             # 0: off; else blue fall-off when the monitor drops below this x expected
    fall_steps: int = 2                 # ... (block mean, 100 us) for this many control steps

    # build the options from a params mapping, rejecting names that are not option fields.
    @classmethod
    def assembly_options_from_mapping(
        cls: type[Arm2Options],  # cls = options class (1) - the frozen option record to build - type type[Arm2Options]
        d: dict | None,  # d = options (mixed units) - option values keyed by field name, or None for all options off - type dict or None
    ) -> Arm2Options:  # return = options (mixed units) - the selected adaptations with every other field at its default - type Arm2Options
        d = dict(d or {})
        known = {f.name for f in fields(cls)}
        # names in the mapping that are not option fields, in sorted order.
        bad = sorted(set(d) - known)
        # a misspelt option would otherwise leave its adaptation silently off.
        if bad:
            raise ValueError(f"arm2: unknown options {bad}; available: {sorted(known)}")
        return cls(**d)


# decorrelate the DC-scale states of the selected rings from the rest and cap their standard deviation at rel x p.
# axes - N = rings.
def _helper_stiffen_dc_scale(
    ukf: B4UKF,  # ukf = UKF (mixed units) - the core's filter, state x = (delta, rate, p) per ring with covariance P - type B4UKF
    rel: float,  # rel = r_p (1) - cap on the standard deviation of p relative to |p| - type float
    rings: np.ndarray,  # rings = stiff (1) - rings whose DC scale is held stiff - type bool ndarray, shape (N,)
) -> None:  # return = None - zeroes the off-diagonal covariance of each selected p and caps its variance in place - type None
    for i in np.where(rings)[0]:
        # the DC scale of ring i is state 2N + i, after the N detunings and N rates.
        s = 2 * ukf.N + i
        # the variance cap is (rel * |p|)^2, never raising the current variance.
        var = min(ukf.P[s, s], (rel * abs(ukf.x[s])) ** 2)
        ukf.P[s, :] = 0.0
        ukf.P[:, s] = 0.0
        ukf.P[s, s] = var


class Arm2TLC(TLC):
    """The vendored TLC with the selected LIGHTMATTER_2026 adaptations (``Arm2Options``)."""

    # build the vendored TLC, then wrap its UKF update when a DC-scale constraint is selected.
    def __init__(
        self: Arm2TLC,  # self = core (mixed units) - the vendored TLC with the second-arm adaptations - type Arm2TLC
        pp: PlantParams,  # pp = plant (mixed units) - plant priors of the core - type PlantParams
        cp: ControllerParams,  # cp = controller (mixed units) - controller parameters of the core - type ControllerParams
        *,
        options: Arm2Options,  # options = options (mixed units) - the selected second-arm adaptations - type Arm2Options
        **kw: object,  # kw = core options (mixed units) - further keyword options passed to the vendored TLC - type dict
    ) -> None:  # return = None - stores the options and per-ring TRACK and fall bookkeeping, and may wrap ukf.solver_correct_ring_states - type None
        super().__init__(pp, cp, **kw)
        self.arm2 = options
        self._track_since = np.full(self.N, -np.inf)   # time each ring last entered TRACK (warm start: settled)
        self._fall_count = np.zeros(self.N)
        # either DC-scale constraint runs around every UKF update of this core's filter.
        if options.stiff_scale_rel > 0 or options.scale_rate_max > 0:
            # keep the filter and its own update, so a filter swapped in later is left unconstrained.
            self._arm2_ukf = self.ukf
            self._arm2_ukf_update = self.ukf.solver_correct_ring_states
            # the largest relative change of p in one core step is scale_rate_max * ts.
            self._arm2_scale_step = options.scale_rate_max * cp.ts
            self.ukf.solver_correct_ring_states = self._helper_constrained_ukf_update

    # the UKF update with the DC scale stiffened before it and its relative change clipped after it.
    def _helper_constrained_ukf_update(
        self: Arm2TLC,  # self = core (mixed units) - the vendored TLC with the second-arm adaptations - type Arm2TLC
        m: dict,  # m = measurement (mixed units) - the core's lock-in and block-DC measurement dict for the UKF - type dict
    ) -> None:  # return = None - whatever the wrapped UKF update returns, after updating the filter state in place - type None
        options, ukf, n = self.arm2, self._arm2_ukf, self.N
        # a stiff scale applies only to settled rings with the heater off the floor and not limited.
        if options.stiff_scale_rel > 0:
            # a ring has settled once stiff_settle_s has passed since it entered TRACK.
            settled = (self.t - self._track_since) >= options.stiff_settle_s
            free = (self.u_cmd <= options.stiff_min_u) | self.limit_flag | ~settled
            _helper_stiffen_dc_scale(ukf, options.stiff_scale_rel, ~free)
        # the DC scales p are states 2N onward, saved before the wrapped update.
        p0 = ukf.x[2 * n:].copy()
        out = self._arm2_ukf_update(m)
        # the rate limit keeps each p within p0 * (1 -/+ step) of its value before the update.
        if self._arm2_scale_step > 0:
            # clip p to the band [p0 * (1 - step), p0 * (1 + step)].
            ukf.x[2 * n:] = np.clip(ukf.x[2 * n:], p0 * (1 - self._arm2_scale_step), p0 * (1 + self._arm2_scale_step))
        return out

    # the source supervisor with the held-off, red-wait and blue-fall adaptations, noting when rings enter TRACK.
    # axes - N = rings.
    def _helper_supervise(
        self: Arm2TLC,  # self = core (mixed units) - the vendored TLC with the second-arm adaptations - type Arm2TLC
        z1: np.ndarray,  # z1 = z_1 (1) - normalised first-harmonic lock-in signal of each ring - type float64 ndarray, shape (N,)
        y0: np.ndarray,  # y0 = y_0 (1) - block-mean monitor level of each ring as a fraction of full scale - type float64 ndarray, shape (N,)
        valid: np.ndarray,  # valid = valid (1) - rings whose lock-in window holds valid samples - type bool ndarray, shape (N,)
        invalid: np.ndarray,  # invalid = invalid (1) - rings whose block samples are flagged invalid - type bool ndarray, shape (N,)
    ) -> None:  # return = None - updates modes, acquisition states and TRACK entry times in place - type None
        self.y0_block = np.array(y0)                 # block-mean monitor level (diagnostics)
        before = self.modes.copy()
        self._helper_supervise_with_holdoff(z1, y0, valid, invalid, before)
        # a ring entering TRACK this step restarts its settling time.
        entered = (self.modes == Mode.TRACK) & (before != Mode.TRACK)
        self._track_since = np.where(entered, self.t, self._track_since)

    # whether ring i ramps after a blue fall while its lock-in window still holds pre-fall samples.
    def _helper_held_off(
        self: Arm2TLC,  # self = core (mixed units) - the vendored TLC with the second-arm adaptations - type Arm2TLC
        i: int,  # i = i (1) - ring index - type int
    ) -> bool:  # return = held (1) - True while the ring re-acquires before its detector hold-off time - type bool
        # a ring without a hold-off time is never held off.
        return self.modes[i] == Mode.REACQUIRE and self.t < self.acq[i].get("holdoff", -np.inf)

    # run the supervisor with held-off rings masked as INIT, then restore their REACQUIRE mode.
    # axes - N = rings.
    def _helper_supervise_with_holdoff(
        self: Arm2TLC,  # self = core (mixed units) - the vendored TLC with the second-arm adaptations - type Arm2TLC
        z1: np.ndarray,  # z1 = z_1 (1) - normalised first-harmonic lock-in signal of each ring - type float64 ndarray, shape (N,)
        y0: np.ndarray,  # y0 = y_0 (1) - block-mean monitor level of each ring as a fraction of full scale - type float64 ndarray, shape (N,)
        valid: np.ndarray,  # valid = valid (1) - rings whose lock-in window holds valid samples - type bool ndarray, shape (N,)
        invalid: np.ndarray,  # invalid = invalid (1) - rings whose block samples are flagged invalid - type bool ndarray, shape (N,)
        before: np.ndarray,  # before = modes_0 (1) - Mode of each ring before this supervisor step - type ndarray, shape (N,)
    ) -> None:  # return = None - updates modes and acquisition states in place - type None
        held = [i for i in range(self.N) if self._helper_held_off(i)]
        # the source supervisor leaves INIT rings alone, so masking skips detection for them.
        for i in held:
            self.modes[i] = Mode.INIT                # no detection while the lock-in window is stale
        # the held rings return to REACQUIRE even if the supervisor raises.
        try:
            self._helper_supervise_red_wait(z1, y0, valid, invalid, before)
        finally:
            # every held ring is restored whether the supervisor returned or raised.
            for i in held:
                self.modes[i] = Mode.REACQUIRE

    # the source supervisor plus the red-wait hold for rings lost red at the heater floor, and the blue-fall check.
    # axes - N = rings.
    def _helper_supervise_red_wait(
        self: Arm2TLC,  # self = core (mixed units) - the vendored TLC with the second-arm adaptations - type Arm2TLC
        z1: np.ndarray,  # z1 = z_1 (1) - normalised first-harmonic lock-in signal of each ring - type float64 ndarray, shape (N,)
        y0: np.ndarray,  # y0 = y_0 (1) - block-mean monitor level of each ring as a fraction of full scale - type float64 ndarray, shape (N,)
        valid: np.ndarray,  # valid = valid (1) - rings whose lock-in window holds valid samples - type bool ndarray, shape (N,)
        invalid: np.ndarray,  # invalid = invalid (1) - rings whose block samples are flagged invalid - type bool ndarray, shape (N,)
        before: np.ndarray,  # before = modes_0 (1) - Mode of each ring before this supervisor step - type ndarray, shape (N,)
    ) -> None:  # return = None - updates modes, acquisition states and alarms in place - type None
        opt = self.arm2
        # without red waiting only the blue-fall check is added to the source supervisor.
        if opt.red_wait_s <= 0:
            super()._helper_supervise(z1, y0, valid, invalid)
            self._helper_check_blue_fall(z1, y0, valid)
            # the source supervisor and the blue-fall check complete this step.
            return
        # a ring is red when its estimated detuning exceeds its target, delta - delta_target > 0.
        red = (self.ukf.packing_view_detuning - self.sp.targets) > 0
        floor = self.u_cmd <= opt.red_floor_u
        waiting = [i for i in range(self.N) if self.modes[i] == Mode.REACQUIRE and self.acq[i].get("red_wait")]
        # waiting rings are masked as INIT so the source supervisor does not re-acquire them.
        for i in waiting:
            self.modes[i] = Mode.INIT                # the source supervisor leaves INIT alone
        super()._helper_supervise(z1, y0, valid, invalid)
        # waiting rings return to REACQUIRE and take their own red-wait step.
        for i in waiting:
            self.modes[i] = Mode.REACQUIRE
            self._helper_red_wait_step(i, z1, y0, valid)
        self._helper_check_blue_fall(z1, y0, valid)
        # a ring the source just lost red at the heater floor starts waiting with its last calibrated scale.
        lost = (before == Mode.TRACK) & (self.modes == Mode.REACQUIRE) & red & floor
        for i in np.where(lost)[0]:
            # the last calibrated DC scale of ring i is state 2N + i.
            p_i = self.ukf.x[2 * self.N + i]
            # the expected operating level is p times the NRZ-averaged drop at the target detuning.
            level = p_i * physics_data_averaged_drop(self.sp.targets[i], self.cal.hwhm[i], self.cal.mod)
            self.acq[i] = dict(red_wait=True, t0=self.t, p=p_i, level=level)
            self.diag.helper_record_alarm(self.t, i, "red_wait")

    # restart the source acquisition of tracking rings whose block-mean level has fallen blue off their line.
    # axes - N = rings.
    def _helper_check_blue_fall(
        self: Arm2TLC,  # self = core (mixed units) - the vendored TLC with the second-arm adaptations - type Arm2TLC
        z1: np.ndarray,  # z1 = z_1 (1) - normalised first-harmonic lock-in signal of each ring, unused by this check - type float64 ndarray, shape (N,)
        y0: np.ndarray,  # y0 = y_0 (1) - block-mean monitor level of each ring as a fraction of full scale - type float64 ndarray, shape (N,)
        valid: np.ndarray,  # valid = valid (1) - rings whose lock-in window holds valid samples - type bool ndarray, shape (N,)
    ) -> None:  # return = None - updates fall counts, filter states, modes and alarms in place - type None
        opt = self.arm2
        # a zero fall level switches the check off.
        if opt.fall_level <= 0:
            return
        n = self.N
        # the expected level is p times the NRZ-averaged drop at each target detuning.
        expect = self.ukf.x[2 * n:] * physics_data_averaged_drop(self.sp.targets, self.cal.hwhm, self.cal.mod)
        # a fall needs a tracking ring off the heater floor whose level is below fall_level * expect.
        fallen = ((self.modes == Mode.TRACK) & valid & (self.u_cmd > opt.red_floor_u)
                  & (y0 < opt.fall_level * expect))
        self._fall_count = np.where(fallen, self._fall_count + 1, 0)
        # a ring fallen for fall_steps steps restarts from its target with a wide prior and its current scale.
        for i in np.where(self._fall_count >= opt.fall_steps)[0]:
            self.diag.helper_record_alarm(self.t, i, "blue_fall")
            # the detuning restarts at the target with variance 100 GHz^2, the DC scale is state 2N + i.
            self.ukf.helper_reset_ring_estimate(i, self.sp.targets[i], var=100.0, p=self.ukf.x[2 * n + i])
            # ramp at once, but arm the detector only once the lock-in window holds no pre-fall samples
            self.acq[i] = dict(phase="ramp", zmax=0.0, zf=0.0, n=0, holdoff=self.t + 1.25 * self.cp.lockin_window)
            self.modes[i] = Mode.REACQUIRE
            self.lol_count[i] = 0
            self._fall_count[i] = 0

    # hold the heater; the ring is back at its operating point when the monitor level, falling from the red
    # tail as the aggressor cools, reaches the level the calibrated scale p predicts there, on the red flank.
    # axes - N = rings.
    def _helper_red_wait_step(
        self: Arm2TLC,  # self = core (mixed units) - the vendored TLC with the second-arm adaptations - type Arm2TLC
        i: int,  # i = i (1) - index of the waiting ring - type int
        z1: np.ndarray,  # z1 = z_1 (1) - normalised first-harmonic lock-in signal of each ring - type float64 ndarray, shape (N,)
        y0: np.ndarray,  # y0 = y_0 (1) - block-mean monitor level of each ring as a fraction of full scale - type float64 ndarray, shape (N,)
        valid: np.ndarray,  # valid = valid (1) - rings whose lock-in window holds valid samples - type bool ndarray, shape (N,)
    ) -> None:  # return = None - re-locks the ring or hands it to the source re-acquisition in place - type None
        st = self.acq[i]
        # out of time - hand the ring to the source re-acquisition.
        if self.t - st["t0"] > self.arm2.red_wait_s:
            # the back-off in power fraction is the detuning back-off over the open-loop DC gain.
            back = self.cp.reacquire_backoff / self.cal.physics_open_loop_dc_gain()[i]
            self.acq[i] = dict(phase="back", u_floor=max(self.u_cmd[i] - back, 0.0))
            # the source re-acquisition takes over from the next step.
            return
        # a valid red-flank signal at the expected level re-locks the ring with its saved scale.
        if valid[i] and z1[i] < 0 and y0[i] >= st["level"]:
            self.ukf.helper_reset_ring_estimate(i, self.sp.targets[i], var=4.0, p=st["p"])
            self.ukf.hist.clear()
            self.modes[i] = Mode.TRACK
            self.lol_count[i] = 0
            self.diag.helper_record_alarm(self.t, i, "red_wait_locked")

    # the heater command of a ring outside TRACK, holding it while it waits red.
    def _helper_planned_command(
        self: Arm2TLC,  # self = core (mixed units) - the vendored TLC with the second-arm adaptations - type Arm2TLC
        i: int,  # i = i (1) - ring index - type int
    ) -> float:  # return = u (1) - planned heater power fraction of the ring - type float
        # a waiting ring holds its command.
        if self.modes[i] == Mode.REACQUIRE and self.acq[i].get("red_wait"):
            return self.u_cmd[i]                     # hold: the resonance comes back as the aggressor cools
        return super()._helper_planned_command(i)          # (a held-off ring ramps as in the source "ramp" phase)
