# Vendored from msilve160/ECE496_project@ae9556b, thermal_control/tlc/controller.py (Apache-2.0, see LICENSE).
# Changes from the source are listed in mrm/control/tlc/core/README.md.
"""The TLC top level: wires blocks B1-B10 and runs one control step; plus the baseline PI."""
from __future__ import annotations

from collections import deque
from collections.abc import Iterable

import numpy as np

from .optics import physics_lockin_ratios, THETA
from .params import ControllerParams, PlantParams, validation_ring_count
from .b1_dither import K_HARM, B1Dither
from .b2_conditioner import B2Conditioner
from .b3_lockin import B3LockIn
from .b4_thermal_model import ThermalModel
from .b4_ukf import B4UKF
from .b5_supervisor import SupervisorMixin
from .b6_setpoints import B6Setpoints
from .b7_mpc import B7MPC
from .b7_pi import PIController
from .b8_output import B8Output
from .b9_diagnostics import B9Diagnostics
from .b10_calibration import B10Calibration
from .common import Mode




class TLC(SupervisorMixin):
    """Thermal locking controller: call helper_control_block_step() once per 100 us block of PD samples."""

    # build blocks B1-B10 from the plant priors and controller settings and start every ring in INIT.
    def __init__(
        self: TLC,  # self = controller (mixed units) - thermal locking controller with all block states - type TLC
        pp: PlantParams,  # pp = plant priors (mixed units) - nominal plant parameters the controller calibrates from - type PlantParams
        cp: ControllerParams,  # cp = settings (mixed units) - controller settings including the ring count - type ControllerParams
        use_mpc: bool = True,  # use_mpc = MPC switch (1) - True runs the B7 MPC, False the PI fallback - type bool
        learn: bool = True,  # learn = learning switch (1) - True lets B10 refine heater efficiency and coupling online - type bool
        ablate: Iterable[str] = (),  # ablate = ablations (1) - names of A/B switches that disable individual features - type iterable of str
    ) -> None:  # return = None - the controller is initialized in place - type None
        validation_ring_count(pp, cp)
        self.N = cp.n_rings
        self.pp, self.cp = pp, cp
        self.ablate = frozenset(ablate)     # A/B switches: names listed in tlc.ABLATIONS
        # B10 calibration and B6 setpoints come first because the other blocks read their priors.
        self.cal = B10Calibration(pp, cp)
        self.sp = B6Setpoints(self.cal, cp)
        self.dither = B1Dither(cp)
        self.cond = B2Conditioner(cp, pp.pd_rate)
        self.out = B8Output(cp)
        # half an output sample of delay models the zero-order hold of the dither samples.
        self.out_delay = 0.5 / cp.out_rate            # ZOH of the dither samples
        self.lockin = B3LockIn(cp, self.out_delay, pp.pd_rate / cp.decim)
        self.lockin.rect = "no_hann" in self.ablate
        # the UKF's DC scale prior is the peak drop power as a fraction of the PD full scale.
        self.ukf = B4UKF(cp, self.cal.hwhm, self.cal.mod,
                         self.cal.p_laser * self.cal.depth / pp.pd_full_scale_mw)
        self.theta_obs = np.ones(self.N)
        self.model = ThermalModel(cp.ts, pp.tau_hs, pp.tau_x, n=cp.n_rings)
        self.mpc = B7MPC(cp)
        # control law, diagnostics and the mode switches.
        self.pi = PIController(cp, self.cal.physics_open_loop_dc_gain())
        self.diag = B9Diagnostics()
        self.use_mpc = use_mpc
        self.learn = learn
        self.modes = np.full(self.N, Mode.INIT)
        self.fault = False
        # step counter, time and the heater and dither histories over one lock-in window.
        self.k = 0
        self.t = 0.0
        self.h_hist = deque(maxlen=int(round(cp.lockin_window / cp.ts)))
        self.a_hist = deque(maxlen=int(round(cp.lockin_window / cp.ts)))
        self.u_cmd = np.zeros(self.N)
        self.lol_count = np.zeros(self.N)
        # supervisor counters and flags start cleared.
        self.lim_count = np.zeros(self.N)
        self.limit_flag = np.zeros(self.N, bool)
        self.invalid_count = np.zeros(self.N)
        self.valid_count = np.zeros(self.N)
        self.squelch = np.zeros(self.N, bool)
        self.sq_count = np.zeros(self.N)
        # per-ring acquisition state, hold origin and phase correction.
        self.acq = [dict() for _ in range(self.N)]
        self.hold_from = np.full(self.N, Mode.TRACK)
        self.phcal = np.zeros(self.N)       # accumulated online phase correction of each own tone (rad)
        self.shape = None
        self._assembly_controller_model()
        # acquisition lookup: z1 / max(z1) on the approach -> detuning on the long side
        self._assembly_acquisition_tables()
        # fallback log, averaged own-tone phasors and the dither of the current block.
        self.fallback_steps = []
        self.iq_avg = np.zeros(self.N, complex)
        self.theta_obs = np.ones(self.N)
        self._d_blk = np.zeros(self.N)
        self.log = None

    # ------------------------------------------------------------------------------
    # axes - N = rings.
    # rebuild the thermal model, MPC matrices, dither responses, PI gain and lock-in target from the current calibration.
    def _assembly_controller_model(
        self: TLC,  # self = controller (mixed units) - controller whose model, H, PI gain and z1 target are rebuilt - type TLC
    ) -> None:  # return = None - model, mpc, H, h_own_abs, pi.g, z1_slope and z1_target are updated in place - type None
        gf, ghs, gx = self.cal.physics_thermal_model_gains(self.sp.targets)
        # the crosstalk ablation removes the coupling gains from the internal model.
        if "no_xtalk" in self.ablate:
            gx = np.zeros_like(gx)
        self.model.assembly_thermal_model_gains(gf, ghs, gx)
        self.mpc.assembly_prediction_matrices(self.model)
        H = self.cal.physics_dither_response(self.sp.targets, self.cp.tone_freqs, self.out_delay)
        own = np.arange(self.N)
        # a sampled wave adds the ramp delay of its fundamental to each own response.
        if self.dither.square:
            H[own, own] *= np.exp(1j * self.dither.phi1)       # ramp delay of the actual wave
        # once the online phase average is confident, keep its measured own-tone phase and take only the new magnitude.
        if hasattr(self, "H") and np.any(np.abs(getattr(self, "iq_avg", np.zeros(self.N))) > 0.5):
            own = np.arange(self.N)
            # magnitude from the new response, phase from the corrected previous one.
            H[own, own] = np.abs(H[own, own]) * np.exp(1j * np.angle(self.H[own, own]))
        self.H = H
        # |H_ii| is each ring's own detuning per unit dither command.
        self.h_own_abs = np.abs(np.diag(self.H))
        tones = np.array(self.cp.tone_freqs)
        # a sampled wave also needs the responses at its harmonics; the fundamental reuses H.
        ks = K_HARM if self.dither.square else (1,)
        # harmonic k is evaluated at k times each tone, and k = 1 is left as None.
        self._Hk0 = [None if k == 1 else self.cal.physics_dither_response(self.sp.targets, tones * k, self.out_delay)
                     for k in ks]
        # harmonic k of the ramp-delayed wave carries k times the fundamental's ramp phase.
        if self.dither.square:
            for k, Hk0 in zip(ks, self._Hk0):
                # the fundamental entry is None because it is H itself.
                if Hk0 is not None:
                    # multiply each own response by exp(j k phi1).
                    Hk0[own, own] *= np.exp(1j * k * self.dither.phi1)
        self._physics_dither_wobble_shape()
        # PI gain is the open-loop DC gain scaled by the optical self-heating factor at the targets.
        self.pi.g = self.cal.physics_open_loop_dc_gain() * np.real(self.cal.physics_self_heating_factor(self.sp.targets))
        # slope of z1 at target per GHz (for the PI error signal)
        a = self.cp.dither_nominal
        d = 0.05
        z_hi, _ = physics_lockin_ratios(self.sp.targets + d, a, self.cal.hwhm, self.cal.mod, self.shape)
        z_lo, _ = physics_lockin_ratios(self.sp.targets - d, a, self.cal.hwhm, self.cal.mod, self.shape)
        # central difference over +/- d, normalised by the dither amplitude a.
        self.z1_slope = (z_hi - z_lo) / (2 * d) / a
        # expected z1 per GHz of dither amplitude at the target.
        self.z1_target, _ = physics_lockin_ratios(self.sp.targets, a, self.cal.hwhm, self.cal.mod, self.shape)
        self.z1_target = self.z1_target / a

    # axes - N = rings, Q = quadrature phases theta over one dither period.
    # harmonic responses and the unit-fundamental wobble shape of each ring's own tone.
    # sine: nothing to do (shape None). sampled shapes: the actual one-period pattern of B1 is
    # expanded in harmonics b[k] (complex, b_1 real); each harmonic reaches the detuning through
    # the heater response at k*f. the online phase correction of the fundamental is carried to
    # harmonic k as k times (a delay error).
    def _physics_dither_wobble_shape(
        self: TLC,  # self = controller (mixed units) - controller holding H, the harmonic responses and phcal - type TLC
    ) -> None:  # return = None - Hk, hk_ks, hk_b and shape are set in place, shape is (N, Q) or None for a sine - type None
        # a sine dither has only its fundamental, so the wobble is cos(theta) and no shape is needed.
        if not self.dither.square:
            self.Hk, self.hk_ks, self.hk_b, self.shape = [self.H], (1,), [1.0], None
            # the sine state is complete, so the harmonic expansion below is skipped.
            return
        ks = K_HARM
        self.hk_ks = ks
        self.hk_b = list(self.dither.b)                  # (ks) x (tones)
        own = np.arange(self.N)
        Hk = []
        # the fundamental uses H, which already carries the online phase correction.
        for k, H0 in zip(ks, self._Hk0):
            # harmonic 1 is the corrected fundamental response itself.
            if k == 1:
                Hk.append(self.H)
            # higher harmonics take the correction phcal scaled by k, as a delay error would.
            else:
                # H is the harmonic-k heater-to-detuning response, copied so the stored prior is kept.
                H = H0.copy()
                # multiply each own response by exp(j k phcal).
                H[own, own] *= np.exp(1j * k * self.phcal)
                Hk.append(H)
        self.Hk = Hk
        h1 = np.diag(self.H)
        # g is the wobble shape of each ring on the quadrature grid, built harmonic by harmonic.
        g = np.zeros((self.N, THETA.size))
        # a1 = |b_1 h_1| is the fundamental detuning amplitude per unit command.
        a1 = np.abs(self.hk_b[0] * h1)
        for k, b, H in zip(ks, self.hk_b, Hk):
            # c is harmonic k's complex amplitude b_k h_k, rotated by -k times the fundamental's phase and divided by a1.
            c = b * np.diag(H) * np.exp(-1j * k * np.angle(self.hk_b[0] * h1)) / a1
            # add Re(c exp(j k theta)) so the fundamental is cos(theta) with unit amplitude.
            g += np.real(c[:, None] * np.exp(1j * k * THETA[None, :]))
        self.shape = g

    # tabulate z1 / max(z1) against detuning at the maximum dither for acquisition, and the lock threshold per ring.
    def _assembly_acquisition_tables(
        self: TLC,  # self = controller (mixed units) - controller receiving acq_tab, acq_peak and acq_ratio - type TLC
    ) -> None:  # return = None - acq_tab, acq_peak and acq_ratio are set in place - type None
        self.acq_tab = []
        # each ring has its own lineshape and wobble shape.
        for i in range(self.N):
            dgrid = np.linspace(-150, 60, 4201)
            # a sine dither passes no shape, a sampled dither passes this ring's row.
            z1, _ = physics_lockin_ratios(dgrid, self.cp.dither_max, self.cal.hwhm[i], self.cal.mod,
                                          None if self.shape is None else self.shape[i])
            zmax = z1.max()
            # store the normalised curve and the peak z1 per GHz of dither amplitude.
            self.acq_tab.append((dgrid, z1 / zmax))
            self.acq_peak = getattr(self, "acq_peak", []) + [zmax / self.cp.dither_max]
        # lock threshold: ratio at the target (negative) times 0.85
        self.acq_ratio = np.array([np.interp(self.sp.targets[i], *self.acq_tab[i]) for i in range(self.N)])
        self.acq_peak = np.array(self.acq_peak)

    # axes - N = rings.
    # B8 channel guard (R23): max command keeping the predicted resonance within
    # +channel_guard GHz of the ring's own laser target.
    def _physics_bound_channel_guard_command(
        self: TLC,  # self = controller (mixed units) - controller supplying modes, estimates, model gains and calibration - type TLC
    ) -> np.ndarray:  # return = hi (1) - highest permitted heater command of each ring, fraction of full scale, shape (N,) - type float ndarray
        # g_self = g_f + g_hs is the model's DC detuning per unit command of a ring's own heater.
        g_self = self.model.gf + self.model.ghs
        hi = np.ones(self.N)
        tr = self.modes == Mode.TRACK
        # room is the detuning still available below target + channel_guard from the current estimate.
        room = self.sp.targets + self.cp.channel_guard - self.ukf.packing_view_detuning
        # a tracking ring may raise its command by room / g_self.
        hi_tr = self.u_cmd + room / g_self
        # tracking rings take that bound clipped to full scale, the others keep 1 for now.
        hi = np.where(tr, np.clip(hi_tr, 0, 1), hi)
        # acquisition: bound from calibration (unheated position at reference temperature)
        acq = (self.modes == Mode.ACQUIRE) | (self.modes == Mode.REACQUIRE)
        g_open = self.cal.physics_open_loop_dc_gain()
        # an acquiring ring may heat from its unheated position up to target + channel_guard, divided by the open-loop gain.
        hi_acq = (self.sp.targets + self.cp.channel_guard - self.cal.unheated) / g_open
        # acquiring rings take that bound clipped to full scale.
        hi = np.where(acq, np.clip(hi_acq, 0, 1), hi)
        return hi

    # ------------------------------------------------------------------------------
    # axes - N = rings.
    # begin already locked (used for disturbance tests): thermal model and output at u0.
    def helper_start_locked(
        self: TLC,  # self = controller (mixed units) - controller placed in TRACK at u0 - type TLC
        u0: np.ndarray,  # u0 = u (1) - heater command of each ring as a fraction of full scale, shape (N,) - type float ndarray
        delta_true: np.ndarray,  # delta_true = delta_0 (GHz) - initial detuning estimate of each ring, shape (N,) - type float ndarray
    ) -> None:  # return = None - output, thermal model, modes, UKF, PI and dither are initialised in place - type None
        self.u_cmd = u0.copy()
        self.out.u_prev = u0.copy()
        self.out.last = u0.copy()
        self.model.physics_settle_thermal_lags(u0)
        self.modes[:] = Mode.TRACK
        # each ring's UKF starts at the given detuning with unit variance.
        for i in range(self.N):
            self.ukf.helper_reset_ring_estimate(i, delta_true[i], var=1.0)
        # the drift-rate block of the covariance starts at 100 (GHz/s)^2 per ring.
        self.ukf.P[self.N:2 * self.N, self.N:2 * self.N] = np.eye(self.N) * 100.0
        self.ukf.hist.clear()
        self.pi.helper_reset_integrator(u0)
        self.h_hist.clear()
        # fill the heater history with the settled contribution so the first lag terms are zero.
        for _ in range(self.h_hist.maxlen):
            self.h_hist.append(self.model.physics_heater_detuning(u0))
        # the schedule ablation fixes the dither at its nominal amplitude.
        self.dither.physics_schedule_dither_amplitude(self.ukf.helper_detuning_standard_deviation, self.modes, fixed=self.cp.dither_nominal if "no_sched" in self.ablate else None)
        self.dither.physics_dither_command_amplitude(self.h_own_abs, np.ones(self.N))
        self._d_blk = self.dither.cmd_amp.copy()

    # put the given rings (default all) into ACQUIRE with cleared acquisition state and schedule the dither.
    def helper_start_acquisition(
        self: TLC,  # self = controller (mixed units) - controller whose rings start acquisition - type TLC
        rings: Iterable[int] | None = None,  # rings = ring indices (1) - rings to acquire, or None for every ring - type iterable of int or None
    ) -> None:  # return = None - modes, acquisition state and dither are set in place - type None
        # no selection means every ring.
        if rings is None:
            rings = range(self.N)
        # each selected ring restarts its acquisition peak search.
        for i in rings:
            self.modes[i] = Mode.ACQUIRE
            self.acq[i] = dict(zmax=0.0, zf=0.0, n=0)
        # the schedule ablation fixes the dither at its nominal amplitude.
        self.dither.physics_schedule_dither_amplitude(self.ukf.helper_detuning_standard_deviation, self.modes, fixed=self.cp.dither_nominal if "no_sched" in self.ablate else None)
        self.dither.physics_dither_command_amplitude(self.h_own_abs, np.ones(self.N))
        self._d_blk = self.dither.cmd_amp.copy()

    # ------------------------------------------------------------------------------
    # axes - S = PD samples in one control step, K = output samples in one control step, N = rings.
    # consume one block of PD samples, return the heater command sequence for the next block.
    def helper_control_block_step(
        self: TLC,  # self = controller (mixed units) - thermal locking controller with all block states - type TLC
        pd: np.ndarray,  # pd = y (FS) - monitor photodiode samples of this block as fractions of ADC full scale, shape (S, N) - type float ndarray
        t_block_start: float,  # t_block_start = t_0 (s) - time of the first PD sample of this block - type float
    ) -> np.ndarray:  # return = seq (1) - heater output samples for the next block with dither, fraction of full scale, shape (K, N) - type float ndarray
        cp = self.cp
        ts = cp.ts
        # the controller time is the end of this block.
        self.t = t_block_start + ts
        # ---- B2 ------------------------------------------------------------------
        y, invalid = self.cond.physics_condition_monitor_samples(pd)
        n_dec = y.shape[0]
        # decimated sample times, shifted back by the conditioner's filter delay.
        t_dec = t_block_start + (np.arange(n_dec) * cp.decim) / self.pp.pd_rate - self.cond.delay
        # ---- B3 ------------------------------------------------------------------
        self.lockin.helper_queue_lockin_samples(y, t_dec, invalid)
        y0, y1, y2, y1_all, valid = self.lockin.physics_demodulate_lockin_tones(self.H)
        # B10 online phase calibration of each own tone (slope sign known on the locked side)
        trk = (self.modes == Mode.TRACK) & valid
        # the phase is learned only from tracking rings with a valid window, unless ablated.
        if trk.any() and "no_phasecal" not in self.ablate:
            # orient each own-tone phasor by the known slope sign at the target.
            c = self.lockin.own_iq * np.sign(self.z1_target)
            # average the unit phasors with weight 0.02 per step for tracking rings.
            self.iq_avg = np.where(trk, 0.98 * self.iq_avg + 0.02 * c / np.maximum(np.abs(c), 1e-9), self.iq_avg)
            ph = np.angle(self.iq_avg)
            use = np.abs(self.iq_avg) > 0.5
            # only a consistent average (resultant above 0.5) corrects the response phase.
            if use.any():
                # d is the phase error between the averaged phasor and the model's own response.
                d = np.where(use, ph - np.angle(np.diag(self.H)), 0.0)
                self.H = self.H.copy()
                # rotate each own response by exp(j d) and accumulate the correction.
                self.H[np.arange(self.N), np.arange(self.N)] *= np.exp(1j * d)
                self.phcal = self.phcal + d
                self._physics_dither_wobble_shape()
        # lock-in ratios z1 = y1 / y0 and z2 = y2 / y0, with the DC level floored.
        z1 = y1 / np.maximum(y0, 1e-6)
        z2 = y2 / np.maximum(y0, 1e-6)
        y0b = y.mean(0)                                   # fast DC level of this block
        # known detuning wobble in this block from every heater's tone (own + crosstalk), GHz
        ph_t = self.lockin.w[None, :] * (t_dec[:, None] - self.out_delay)          # (n, tones)
        wob_blk = np.zeros((n_dec, self.N))
        # the wobble ablation skips every harmonic and leaves the block wobble at zero.
        for k, b, Hk in zip(() if "no_wobble" in self.ablate else self.hk_ks, self.hk_b, self.Hk):
            # add harmonic k of every tone through the heater responses, scaled by b_k and the command amplitude.
            wob_blk = wob_blk + np.real(np.exp(1j * k * ph_t) @ (Hk * (b * self._d_blk)[None, :]).T)   # (n, rings)
        # dither amplitude averaged over the lock-in window, or the current one before any history.
        a_win = np.mean(np.array(self.a_hist), axis=0) if len(self.a_hist) else self.dither.amp_ghz
        # measurement noise from B2's noise estimate (quality score)
        sig_f = self.cond.noise * self.cond.noise_gain
        r_lock = (sig_f * np.sqrt(2.0 / self.lockin.nwin) * 1.5 / np.maximum(y0, 1e-3)) ** 2
        # a near-zero z1 is replaced by 1e-6 so the ratio zeta = z2 / z1 stays finite.
        z1s = np.where(np.abs(z1) > 1e-6, z1, 1e-6)
        zeta = z2 / z1s
        infl = 1.0 + 4.0 * (self.ukf.qm - 1.0)           # lagged channel is less reliable in transients
        # successive windows overlap by (window - Ts)/window, so each update carries only ~Ts/window
        # of new information: inflate R accordingly
        overlap = self.lockin.nwin / n_dec
        rz = (r_lock / z1s ** 2 + (zeta ** 2) * r_lock / z1s ** 2 + (0.05 * zeta) ** 2 + (3e-4) ** 2) * infl * overlap
        # quality: the slope must be clearly present for the ratio to be meaningful
        z1_exp = np.abs(self.z1_target) * a_win
        lock_q = np.abs(z1) > 0.4 * z1_exp
        # DC measurement variance from the block-averaged noise plus a 0.15 % relative floor.
        r0 = (sig_f / np.sqrt(n_dec)) ** 2 * 2.0 + (1.5e-3 * y0b) ** 2

        # squelch recognition from the PD alone: data-pattern noise disappears
        self._helper_update_squelch()
        # the squelch ablation ignores any detected squelch.
        if "no_squelch" in self.ablate:
            self.squelch = np.zeros(self.N, bool)

        # ---- B4 predict with the thermal model (commands applied during this block) --
        # the previous heater contribution, or the settled one at the last command before any history.
        h_prev = self.h_hist[-1] if len(self.h_hist) else self.model.physics_heater_detuning(self.out.u_prev)
        # the mean command over the last block, or the current command on the first step.
        u_mean = self._u_mean_last if hasattr(self, "_u_mean_last") else self.u_cmd
        h_now = self.model.physics_advance_thermal_model(u_mean, self.out.u_prev)
        # dh is the change in the heater contribution over this block.
        dh = h_now - h_prev
        self.h_hist.append(h_now)
        tracking = (self.modes == Mode.TRACK)
        # only tracking and held rings move their prediction by the modelled heater change.
        self.ukf.solver_predict_ring_states(np.where(tracking | (self.modes == Mode.HOLD), dh, 0.0))
        prior = self.ukf.packing_view_detuning.copy()
        # history of estimates over the lock-in window, or the prior alone before any history.
        hist = np.array(self.ukf.hist) if len(self.ukf.hist) else prior[None, :]
        # the lock-in sees the window mean, so lag_lock is the prior minus that mean.
        lag_lock = prior - hist.mean(0)
        # the block DC level lags by half a step, so lag_dc is half the change since the last estimate.
        lag_dc = 0.5 * (prior - hist[-1])
        # the lag ablation assumes both measurements are current.
        if "no_lag" in self.ablate:
            lag_lock, lag_dc = np.zeros(self.N), np.zeros(self.N)
        # bundle the lock-in and DC measurements with their noise, gates and lags for the UKF update.
        meas = dict(zeta=zeta, rz=rz, ok_lock=valid & tracking & lock_q,
                    y0b=y0b, r0=r0, ok_dc=~invalid & tracking & ("no_dc" not in self.ablate), a_nom=a_win,
                    wob_blk=wob_blk, lag_lock=lag_lock, lag_dc=lag_dc, squelch=self.squelch, shape=self.shape)
        p_before = self.ukf.x[2 * self.N:].copy()
        self.ukf.solver_correct_ring_states(meas)
        # squelch changes the lineshape, not the optical power or PD gain: keep the DC scale fixed so
        # the model mismatch of the bare Lorentzian cannot be absorbed into p as a detuning bias
        sq = self.squelch & tracking
        self.ukf.x[2 * self.N:] = np.where(sq, p_before, self.ukf.x[2 * self.N:])
        # a held ring has no measurement: propagate it on the model alone, with the common drift
        # rate seen by the tracking rings
        held = ~tracking
        # physical bound on the drift rate: D2's peak rate is 2300 K/s = 34.5 GHz/ms
        self.ukf.x[self.N:2 * self.N] = np.clip(self.ukf.x[self.N:2 * self.N], -self.cp.rate_max, self.cp.rate_max)
        # held rings keep their prior and take the common drift rate.
        if held.any():
            # the common rate is the tracking rings' mean, or zero when none track.
            common = self.ukf.packing_view_drift_rate[tracking].mean() if tracking.any() else 0.0
            # overwrite each held ring's detuning and rate states.
            for i in np.where(held)[0]:
                self.ukf.x[i] = prior[i]
                # the rate state of ring i sits N entries after its detuning state.
                self.ukf.x[self.N + i] = common
        self.ukf.helper_record_detuning_history()
        # rings with a valid lock-in window while tracking were updated this step.
        upd = valid & tracking

        # ---- B10 learning ---------------------------------------------------------
        # heater efficiency at the tone: measured slope vs. the model's slope at the estimate
        zm1, _ = physics_lockin_ratios(self.ukf.packing_view_detuning - lag_lock, a_win, self.cal.hwhm,
                                       np.where(self.squelch, 0.0, self.cal.mod), self.shape)
        # theta_obs = z1 / z1_model where the model slope is nonzero, otherwise 1.
        th_obs = np.where(np.abs(zm1) > 1e-6, z1 / np.where(np.abs(zm1) > 1e-6, zm1, 1.0), 1.0)
        ok_th = upd & lock_q & ~self.squelch & (self.ukf.helper_detuning_standard_deviation < 1.0) & (self.ukf.helper_largest_drift_noise_multiplier < 2.0)
        # slow average of the observed efficiency with weight 0.005 per accepted step.
        self.theta_obs = np.where(ok_th, 0.995 * self.theta_obs + 0.005 * th_obs, self.theta_obs)
        # online learning updates the B10 calibration only when enabled.
        if self.learn:
            # the RLS sees the observed efficiency clipped to 0.5 - 1.6.
            self.cal.solver_refine_heater_efficiency(np.clip(th_obs, 0.5, 1.6), ok_th)
            # coupling from cross tones: y1_all[i, j] for neighbours j
            if np.all(upd) and not self.squelch.any() and self.ukf.helper_largest_drift_noise_multiplier < 2.0:
                yy, pp_ = [], []
                # pair each ring with its existing nearest neighbours.
                for i in range(self.N):
                    for j in (i - 1, i + 1):
                        # neighbours outside the bank do not exist.
                        if 0 <= j < self.N:
                            # expected cross response relative to own: |H_ij| d_j / (|H_ii| d_i)
                            ratio = (np.abs(self.H[i, j]) * self.dither.cmd_amp[j]) / \
                                    (np.abs(self.H[i, i]) * self.dither.cmd_amp[i])
                            yy.append(y1_all[i, j])
                            # prediction from the own first harmonic, corrected by both rings' observed efficiencies.
                            pp_.append(y1[i] * ratio / max(self.theta_obs[i], 0.5) * self.theta_obs[j])
                self.cal.solver_accumulate_coupling_scale(np.array(yy), np.array(pp_), True)
            # every 500 steps a committed calibration change rebuilds the model.
            if self.k % 500 == 499 and self.cal.helper_apply_learned_calibration():
                ghs0, gx0 = self.model.ghs.copy(), self.model.gx.copy()
                self._assembly_controller_model()
                # keep the model's heater contribution continuous across the gain change
                self.model.z_hs *= self.model.ghs / ghs0
                xs_old = gx0 @ self.out.u_prev
                xs_new = self.model.gx @ self.out.u_prev
                # rescale the crosstalk state by new over old drive where the old drive is nonzero.
                self.model.z_x *= np.where(np.abs(xs_old) > 1e-9, xs_new / np.where(np.abs(xs_old) > 1e-9, xs_old, 1), 1)
                self.h_hist[-1] = self.model.physics_heater_detuning(self.out.u_prev)
                h_now = self.h_hist[-1]      # the MPC below must see the same model as its matrices

        # ---- B5 supervisor ---------------------------------------------------------
        # the supervisor ablation leaves every mode unchanged.
        if "no_sup" not in self.ablate:
            self._helper_supervise(z1, y0b, valid, invalid)

        # ---- B6 targets, B7 control -------------------------------------------------
        target = self.sp.targets
        guard_hi = self._physics_bound_channel_guard_command()
        lo = np.zeros(self.N)
        hi = guard_hi.copy()
        planned = self.u_cmd.copy()
        qmask = (self.modes == Mode.TRACK).astype(float)
        # rings outside TRACK follow the supervisor's planned command, pinned by equal bounds.
        for i in range(self.N):
            # these modes have a planned command rather than a tracking objective.
            if self.modes[i] in (Mode.ACQUIRE, Mode.REACQUIRE, Mode.HOLD, Mode.INIT):
                planned[i] = self._helper_planned_command(i)
                lo[i] = hi[i] = planned[i]
        # a fault or a disabled MPC falls back to the PI on the z1 slope error.
        if self.fault or not self.use_mpc:
            # detuning error = (measured z1 per GHz of dither - target) / slope of z1 per GHz.
            err = (z1 / np.maximum(self.dither.amp_ghz, 1e-3) - self.z1_target) / self.z1_slope
            u_pi = self.pi.helper_pi_step(err, valid & tracking, guard_hi)
            u_new = np.where(tracking, u_pi, planned)
            # rings outside TRACK load their planned command into the PI for a bumpless return.
            self.pi.u = u_new.copy(); self.pi.integ = np.where(tracking, self.pi.integ, u_new)
            pred = None
        else:
            # otherwise the MPC plans the commands within the bounds.
            u_new, pred = self.mpc.solver_heater_commands(self.ukf.packing_view_detuning, self.ukf.packing_view_drift_rate, h_now, self.u_cmd,
                                         target, qmask, lo, np.maximum(hi, lo))
        self._helper_limit_flags(u_new, guard_hi)

        # ---- B1 dither schedule, B8 output ----------------------------------------------
        # the schedule ablation fixes the dither at its nominal amplitude.
        self.dither.physics_schedule_dither_amplitude(self.ukf.helper_detuning_standard_deviation, self.modes, fixed=self.cp.dither_nominal if "no_sched" in self.ablate else None)
        self.dither.physics_dither_command_amplitude(self.h_own_abs, np.ones(self.N))
        self._d_blk = self.dither.cmd_amp.copy()
        # record the fundamental detuning amplitude: command amplitude times |H_ii| times the fundamental factor.
        self.a_hist.append(self.dither.cmd_amp * self.h_own_abs * self.dither.fund)
        self._d_blk = self.dither.cmd_amp.copy()
        seq, u_c, u_mean = self.out.helper_produce_output_samples(u_new, t_block_start + ts, self.dither, guard_hi)
        self._u_mean_last = u_mean
        # store the applied command and advance the step counter.
        self.u_cmd = u_c
        self.k += 1
        # report status every 100 steps (10 ms).
        if self.k % 100 == 0:
            # log modes, tracking error and commands.
            self.diag.helper_record_status(self.t, self.modes, self.ukf.packing_view_detuning - target, self.u_cmd)
        # telemetry snapshot of this step.
        self.last = dict(z1=z1, z2=z2, y0=y0, valid=valid, delta_hat=self.ukf.packing_view_detuning.copy(),
                         rate_hat=self.ukf.packing_view_drift_rate.copy(), theta=self.theta_obs.copy(),
                         sigma=self.ukf.helper_detuning_standard_deviation.copy(), modes=self.modes.copy(), u=u_c.copy(),
                         amp=self.dither.amp_ghz.copy(), squelch=self.squelch.copy(),
                         fault=self.fault, limit=self.limit_flag.copy(), eff=self.cal.eff.copy(),
                         cpl=self.cal.cpl, qmult=self.ukf.helper_largest_drift_noise_multiplier)
        return seq


class BaselinePI(TLC):
    """Baseline (App. C.3): independent per-ring dither lock-in + PI, fixed offline target map,
    no coupling model, no disturbance estimate, no learning. Shares B1/B2/B3/B8 with the TLC."""

    # build the TLC blocks with the PI fallback and learning off.
    def __init__(
        self: BaselinePI,  # self = baseline controller (mixed units) - per-ring dither lock-in and PI sharing the TLC blocks - type BaselinePI
        pp: PlantParams,  # pp = plant priors (mixed units) - nominal plant parameters the controller calibrates from - type PlantParams
        cp: ControllerParams,  # cp = settings (mixed units) - controller settings including the ring count - type ControllerParams
    ) -> None:  # return = None - the controller is initialized in place - type None
        super().__init__(pp, cp, use_mpc=False, learn=False)

    # axes - S = PD samples in one control step, K = output samples in one control step, N = rings.
    # consume one block of PD samples with the independent PI loops and return the next heater sequence.
    def helper_control_block_step(
        self: BaselinePI,  # self = baseline controller (mixed units) - per-ring dither lock-in and PI sharing the TLC blocks - type BaselinePI
        pd: np.ndarray,  # pd = y (FS) - monitor photodiode samples of this block as fractions of ADC full scale, shape (S, N) - type float ndarray
        t_block_start: float,  # t_block_start = t_0 (s) - time of the first PD sample of this block - type float
    ) -> np.ndarray:  # return = seq (1) - heater output samples for the next block with dither, fraction of full scale, shape (K, N) - type float ndarray
        cp = self.cp
        ts = cp.ts
        # the controller time is the end of this block.
        self.t = t_block_start + ts
        y, invalid = self.cond.physics_condition_monitor_samples(pd)
        # decimated sample times, shifted back by the conditioner's filter delay.
        t_dec = t_block_start + (np.arange(y.shape[0]) * cp.decim) / self.pp.pd_rate - self.cond.delay
        self.lockin.helper_queue_lockin_samples(y, t_dec, invalid)
        y0, y1, y2, y1_all, valid = self.lockin.physics_demodulate_lockin_tones(self.H)
        # z1 = y1 / y0 with the DC level floored.
        z1 = y1 / np.maximum(y0, 1e-6)
        # detuning error = (z1 per GHz of the nominal dither - target) / slope of z1 per GHz.
        err = (z1 / cp.dither_nominal - self.z1_target) / self.z1_slope
        # no channel guard: the baseline's only ceiling is full scale.
        hi = np.ones(self.N)
        u_new = self.pi.helper_pi_step(err, valid, hi)
        self.dither.physics_schedule_dither_amplitude(None, None, fixed=cp.dither_nominal)
        self.dither.physics_dither_command_amplitude(self.h_own_abs, np.ones(self.N))
        seq, u_c, _ = self.out.helper_produce_output_samples(u_new, t_block_start + ts, self.dither, hi)
        # store the applied command and advance the step counter.
        self.u_cmd = u_c
        self.k += 1
        # the baseline reports the target plus the measured error as its detuning estimate.
        self.last = dict(z1=z1, y0=y0, valid=valid, delta_hat=self.sp.targets + np.where(valid, err, 0),
                         u=u_c.copy(), modes=self.modes.copy(), amp=self.dither.amp_ghz.copy(),
                         fault=False, squelch=np.zeros(self.N, bool), limit=np.zeros(self.N, bool))
        return seq
