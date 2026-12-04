# Vendored from msilve160/ECE496_project@ae9556b, thermal_control/tlc/b5_supervisor.py (Apache-2.0, see LICENSE).
# Changes from the source are listed in mrm/control/tlc/core/README.md.
"""B5 Supervisor: state machine, squelch detection, loss of lock, fallback, limit flags."""
from __future__ import annotations

import numpy as np

from .optics import physics_data_averaged_drop
from .common import Mode


class SupervisorMixin:
    """B5 supervisor: per-ring mode machine (INIT/ACQUIRE/TRACK/HOLD/REACQUIRE/FAULT), squelch
    recognition, loss-of-lock detection, fallback entry and heater-limit flags (R20).
    Mixed into `TLC`, whose state it reads and updates."""

    # put ring i into ACQUIRE with an empty acquisition record.
    def helper_start_acquire(
        self: SupervisorMixin,  # self = controller (mixed units) - TLC whose ring modes, commands and estimates the supervisor updates - type SupervisorMixin
        i: int,  # i = ring index (1) - ring to start acquiring - type int
    ) -> None:  # return = None - the ring's mode and acquisition record are reset in place - type None
        self.modes[i] = Mode.ACQUIRE
        self.acq[i] = dict(zmax=0.0, zf=0.0, n=0)

    # R22 - switch the controller to the PI fallback on request.
    def helper_force_fault(
        self: SupervisorMixin,  # self = controller (mixed units) - TLC whose ring modes, commands and estimates the supervisor updates - type SupervisorMixin
    ) -> None:  # return = None - the controller enters its fault state in place - type None
        self._helper_enter_fault()

    # enter the fault state once, handing the current command to the PI and logging a fallback alarm.
    def _helper_enter_fault(
        self: SupervisorMixin,  # self = controller (mixed units) - TLC whose ring modes, commands and estimates the supervisor updates - type SupervisorMixin
    ) -> None:  # return = None - the fault flag, PI state and alarm list are updated in place - type None
        # a controller already in fault keeps its PI state and logs no second alarm.
        if not self.fault:
            self.fault = True
            self.pi.helper_reset_integrator(self.u_cmd)        # bumpless transfer (R22)
            self.diag.helper_record_alarm(self.t, -1, "fallback")

    # update each ring's squelch flag from the conditioner's instantaneous noise with two-block hysteresis.
    def _helper_update_squelch(
        self: SupervisorMixin,  # self = controller (mixed units) - TLC whose ring modes, commands and estimates the supervisor updates - type SupervisorMixin
    ) -> None:  # return = None - the squelch flags and their quiet and loud counters are updated in place - type None
        # expected data-pattern noise at lock is well above the TIA noise floor. Hysteresis: on after
        # 2 quiet blocks below 1.25x the floor, off only after 2 blocks above 2x the floor
        floor = self.pp.physics_noise_floor_fs()
        quiet = self.cond.noise_inst < 1.25 * floor
        loud = self.cond.noise_inst > 2.0 * floor
        self.sq_count = np.where(quiet, self.sq_count + 1, 0)
        self.unsq_count = np.where(loud, getattr(self, "unsq_count", np.zeros(self.N)) + 1, 0)
        tracking = self.modes == Mode.TRACK
        # a squelched ring stays on until two loud blocks; others turn on after two quiet blocks, and only tracking rings squelch.
        on = np.where(self.squelch, self.unsq_count < 2, self.sq_count >= 2)
        self.squelch = np.where(tracking, on, False)

    # heater command of a ring that is not tracking - ramp, back off or hold according to its mode.
    def _helper_planned_command(
        self: SupervisorMixin,  # self = controller (mixed units) - TLC whose ring modes, commands and estimates the supervisor updates - type SupervisorMixin
        i: int,  # i = ring index (1) - ring whose planned command is returned - type int
    ) -> float:  # return = u (1) - planned heater command of ring i for this step, fraction of full scale - type float
        cp = self.cp
        st = self.acq[i]
        # ACQUIRE ramps up at acquire_rate GHz/ms converted to command units with the open-loop gain.
        if self.modes[i] == Mode.ACQUIRE:
            # step = rate (GHz/ms) * 1e3 * ts (s) / gain (GHz per unit command).
            step = cp.acquire_rate * 1e3 * cp.ts / self.cal.physics_open_loop_dc_gain()[i]
            # raise the command by one step, capped at the channel guard.
            return min(self.u_cmd[i] + step, self._physics_bound_channel_guard_command()[i])
        # REACQUIRE first backs off, then ramps up at reacquire_rate.
        if self.modes[i] == Mode.REACQUIRE:
            # back phase - lower the command by 0.9 of the slew limit per step until the floor.
            if st.get("phase", "back") == "back":
                return max(self.u_cmd[i] - 0.9 * self.cp.slew_per_step, st["u_floor"])
            # ramp phase - step = rate (GHz/ms) * 1e3 * ts (s) / gain (GHz per unit command).
            step = cp.reacquire_rate * 1e3 * cp.ts / self.cal.physics_open_loop_dc_gain()[i]
            # raise the command by one step, capped at the channel guard.
            return min(self.u_cmd[i] + step, self._physics_bound_channel_guard_command()[i])
        return self.u_cmd[i]     # HOLD / INIT: keep last safe command

    # axes - N = rings.
    # advance each ring's mode machine for one control step from the lock-in and validity signals.
    def _helper_supervise(
        self: SupervisorMixin,  # self = controller (mixed units) - TLC whose ring modes, commands and estimates the supervisor updates - type SupervisorMixin
        z1: np.ndarray,  # z1 = z_1 (1) - first-harmonic lock-in amplitude over the DC level of each ring, shape (N,) - type float ndarray
        y0: np.ndarray,  # y0 = y_0 (1) - block-mean photodiode level of each ring as a fraction of full scale, shape (N,) - type float ndarray
        valid: np.ndarray,  # valid = valid (1) - True for rings whose lock-in window is usable, shape (N,) - type bool ndarray
        invalid: np.ndarray,  # invalid = invalid (1) - True for rings whose conditioner flagged this block's samples, shape (N,) - type bool ndarray
    ) -> None:  # return = None - modes, acquisition records, counters, estimator rings and alarms are updated in place - type None
        cp = self.cp
        # each ring's transition depends only on its own mode and signals.
        for i in range(self.N):
            m = self.modes[i]
            # sensor validity -> HOLD (R21)
            if m in (Mode.TRACK, Mode.ACQUIRE, Mode.REACQUIRE) and not valid[i] and invalid[i]:
                self.hold_from[i] = m
                self.modes[i] = Mode.HOLD
                # decouple the held ring so the other rings' updates cannot drag its estimate
                self.ukf.helper_reset_ring_estimate(i, self.ukf.x[i], var=4.0, p=self.ukf.x[2 * self.N + i])
                self.valid_count[i] = 0
                self.diag.helper_record_alarm(self.t, i, "pd_invalid")
                # the ring is now held, so no other transition applies this step.
                continue
            # HOLD leaves after three consecutive valid blocks.
            if m == Mode.HOLD:
                # count consecutive valid blocks and restart the count on an invalid one.
                self.valid_count[i] = self.valid_count[i] + 1 if valid[i] else 0
                # three valid blocks end the hold.
                if self.valid_count[i] >= 3:
                    # a ring held from TRACK resumes tracking with a widened estimate variance.
                    if self.hold_from[i] == Mode.TRACK:
                        # restart the estimate at its held detuning, keeping the DC scale at state index 2N + i.
                        self.modes[i] = Mode.TRACK
                        self.ukf.helper_reset_ring_estimate(i, self.ukf.x[i], var=9.0, p=self.ukf.x[2 * self.N + i])
                        self.ukf.hist.clear()
                    else:
                        # a ring held from acquisition restarts acquisition from scratch.
                        self.helper_start_acquire(i)
                # the hold decision is complete for this ring.
                continue
            # acquisition watches the normalised slope until the operating flank is reached.
            if m in (Mode.ACQUIRE, Mode.REACQUIRE):
                st = self.acq[i]
                # during the REACQUIRE back-off no slope is evaluated.
                if m == Mode.REACQUIRE and st.get("phase") == "back":
                    # at the floor the back-off ends and the ramp starts with a fresh record.
                    if self.u_cmd[i] <= st["u_floor"] + 1e-6:
                        st.update(phase="ramp", zmax=0.0, zf=0.0, n=0)
                    # the back-off step is finished for this ring.
                    continue
                # an invalid lock-in window gives no slope to track this step.
                if not valid[i]:
                    continue
                # zn is the slope normalised by the wobble amplitude; zf is its 0.6/0.4 low-pass filter.
                zn = z1[i] / self.dither.amp_ghz[i]
                st["zf"] = 0.6 * st.get("zf", 0.0) + 0.4 * zn
                st["zmax"] = max(st.get("zmax", 0.0), st["zf"])
                st["n"] = st.get("n", 0) + 1
                # the long-wavelength flank: normalised slope (z1 / wobble) has the opposite sign to
                # the approach and reaches ratio * peak at the operating point. Reference the peak to the
                # larger of the observed and the modelled one so a ring that starts inside the dip works.
                dg, ratio = self.acq_tab[i]
                peak = self.acq_peak[i]
                # lock once the filtered slope passes 0.85 of the target ratio times the peak.
                if st["zf"] <= 0.85 * self.acq_ratio[i] * peak:
                    # invert the tabulated ratio on 0 < detuning < 2 hwhm to estimate the detuning.
                    sel = (dg > 0) & (dg < 2 * self.cal.hwhm[i])
                    est = float(np.interp(-st["zf"] / peak, -ratio[sel], dg[sel]))
                    est += cp.acquire_rate * 1e3 * 0.5 * cp.lockin_window      # lock-in lag
                    # seed the estimator with the detuning and the DC scale y0 / drop level.
                    lv = physics_data_averaged_drop(est, self.cal.hwhm[i], self.cal.mod)
                    self.ukf.helper_reset_ring_estimate(i, est, var=9.0, p=y0[i] / max(lv, 0.05))
                    self.ukf.hist.clear()
                    self.modes[i] = Mode.TRACK
                    # a newly locked ring starts with a clear loss-of-lock count.
                    self.lol_count[i] = 0
                    self.diag.helper_record_alarm(self.t, i, "locked")
                elif self.u_cmd[i] >= self._physics_bound_channel_guard_command()[i] - 1e-6 and st["n"] > 20:
                    # reaching the guard after more than 20 slope samples without locking is a fault.
                    self.diag.helper_record_alarm(self.t, i, "acquire_failed")
                    self.modes[i] = Mode.FAULT
                # the acquisition decision is complete for this ring.
                continue
            # a tracking ring checks for loss of lock.
            if m == Mode.TRACK:
                # err is the estimated detuning minus the target in GHz.
                err = self.ukf.packing_view_detuning[i] - self.sp.targets[i]
                # a positive normalised slope above 0.25 / hwhm means the ring sits on the wrong flank.
                wrong_side = valid[i] and z1[i] > 0.25 * self.dither.amp_ghz[i] / self.cal.hwhm[i]
                bad = abs(err) > cp.lol_err or wrong_side or self.ukf.gated[i] > 20
                # count consecutive bad steps and restart the count on a good one.
                self.lol_count[i] = self.lol_count[i] + 1 if bad else 0
                # loss of lock needs bad steps lasting at least lol_time.
                if self.lol_count[i] * cp.ts >= cp.lol_time:
                    self.diag.helper_record_alarm(self.t, i, "loss_of_lock")
                    # decouple the lost ring so its runaway estimate cannot leak into its neighbours
                    self.ukf.helper_reset_ring_estimate(i, self.sp.targets[i], var=100.0, p=self.ukf.x[2 * self.N + i])
                    # back off by reacquire_backoff GHz in command units, not below zero.
                    back = cp.reacquire_backoff / self.cal.physics_open_loop_dc_gain()[i]
                    self.acq[i] = dict(phase="back", u_floor=max(self.u_cmd[i] - back, 0.0))
                    self.modes[i] = Mode.REACQUIRE
                    self.lol_count[i] = 0

    # axes - N = rings.
    # R20: flag when a heater limit blocks the correction.
    def _helper_limit_flags(
        self: SupervisorMixin,  # self = controller (mixed units) - TLC whose ring modes, commands and estimates the supervisor updates - type SupervisorMixin
        u_new: np.ndarray,  # u_new = u (1) - heater command chosen for each ring this step, fraction of full scale, shape (N,) - type float ndarray
        guard_hi: np.ndarray,  # guard_hi = u_max (1) - channel-guard ceiling on each ring's command, fraction of full scale, shape (N,) - type float ndarray
    ) -> None:  # return = None - limit counters and flags are updated and new heater_limit alarms are logged - type None
        # a tracking ring is blocked when its command sits on a limit and the 2 GHz error needs the other way.
        err = self.ukf.packing_view_detuning - self.sp.targets
        at_lo = (u_new <= 1e-4) & (err > 2.0)
        at_hi = (u_new >= guard_hi - 1e-4) & (err < -2.0)
        blocked = (at_lo | at_hi) & (self.modes == Mode.TRACK)
        # flag rings blocked for at least limit_flag_time.
        self.lim_count = np.where(blocked, self.lim_count + 1, 0)
        newflag = (self.lim_count * self.cp.ts >= self.cp.limit_flag_time)
        # alarm only on rings whose flag has just turned on.
        for i in np.where(newflag & ~self.limit_flag)[0]:
            self.diag.helper_record_alarm(self.t, i, "heater_limit")
        self.limit_flag = newflag
