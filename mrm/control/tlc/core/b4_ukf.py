# Vendored from msilve160/ECE496_project@ae9556b, thermal_control/tlc/b4_ukf.py (Apache-2.0, see LICENSE).
# Changes from the source are listed in mrm/control/tlc/core/README.md.
"""B4 Unscented Kalman filter."""
from __future__ import annotations

from collections import deque

import numpy as np
from numpy.typing import NDArray

from .optics import physics_lockin_ratios, physics_data_averaged_drop
from .params import ControllerParams


class B4UKF:
    """Unscented Kalman filter over the four rings.

    State x = [delta (4), drift rate r (4), DC scale p (4)]
      delta  detuning from the ring's own laser (GHz)
      r      drift rate of the unmeasured heat, GHz/s. Random walk whose covariance is shaped as
             one common shift + two gradients (linear, quadratic across the row) + a small local term
      p      PD DC scale (laser power x coupling x PD gain), ADC full-scale units, slow random walk
    Process: delta(k+1) = delta + dh (reduced-order thermal model, known heater input) + Ts*r.
    Measurements, both through the exact data-averaged Lorentzian:
      zeta = y2/y1   curvature/slope ratio of the lock-in (proposal eq. 1): independent of optical
                     power and zero at the operating point whatever the dither gain, so it anchors the
                     absolute detuning without bias; slow (4 ms window, ~2 ms lag handled with the
                     estimate history) and noisy
      y0b            DC level of the latest 100 us block = p * L(delta + wobble): fast, needs p
    """

    # start every ring at zero detuning and drift rate with the nominal DC scale, and set the unscented weights.
    # axes - N = rings in the row
    def __init__(
        self: B4UKF,  # self = filter (mixed units) - state mean, covariance and noise settings of the ring estimator - type B4UKF
        cp: ControllerParams,  # cp = settings (mixed units) - controller settings, using n_rings, ts, lockin_window and the ukf_ noise levels - type ControllerParams
        hwhm: np.ndarray,  # hwhm = gamma (GHz) - Lorentzian half width at half maximum of each ring - type float ndarray, shape (N,)
        mod: float,  # mod = delta_mod (GHz) - resonance shift of the data modulation - type float
        p_nominal: np.ndarray,  # p_nominal = p_0 (FS) - nominal monitor DC scale of each ring - type float ndarray, shape (N,)
    ) -> None:  # return = None - stores the initial state, covariance, process noise shape and weights on self - type None
        self.N = cp.n_rings
        self.cp = cp
        self.hwhm = np.asarray(hwhm)
        self.mod = mod
        # the state stacks detuning, drift rate and DC scale for every ring.
        self.nx = 3 * self.N
        self.x = np.zeros(self.nx)
        self.x[2 * self.N:] = p_nominal
        # prior standard deviations - 5 GHz detuning, 100 GHz/s drift rate and 3 % of the DC scale.
        self.P = np.diag(np.r_[np.full(self.N, 25.0), np.full(self.N, 1e4), (0.03 * np.asarray(p_nominal)) ** 2])
        # e e^T * 4/N is the projector on the unit-norm common mode ones/sqrt(N).
        e = np.ones(self.N) / 2
        # g1 is the unit-norm linear gradient across the row.
        g1 = np.linspace(-1, 1, self.N); g1 /= np.linalg.norm(g1)
        # g2 is the unit-norm quadratic gradient, made zero-mean so it carries no common shift.
        g2 = g1 ** 2; g2 -= g2.mean(); g2 /= np.linalg.norm(g2)
        # drift-rate noise covariance - common, two gradient and local terms, each with its own rms per step.
        self.Qr_base = ((cp.ukf_q_rate_common ** 2) * np.outer(e, e) * 4 / self.N
                        + (cp.ukf_q_rate_grad ** 2) * (np.outer(g1, g1) + np.outer(g2, g2))
                        + (cp.ukf_q_rate_local ** 2) * np.eye(self.N))
        self.qm = np.ones(self.N)            # per-ring adaptive multiplier of the drift-rate noise
        self.gated = np.zeros(self.N, int)   # consecutive DC samples rejected by the innovation gate
        self.ts = cp.ts
        n = self.nx
        # unscented transform - spread alpha, prior-distribution term beta = 2 for a Gaussian, secondary scaling kappa.
        alpha, beta, kappa = 0.5, 2.0, 0.0
        lam = alpha ** 2 * (n + kappa) - n
        # c = n + lambda scales the covariance whose square root spaces the sigma points.
        self.c = n + lam
        # mean and covariance weights 1/(2c) for the 2n outer points.
        self.wm = np.full(2 * n + 1, 1 / (2 * self.c))
        self.wc = self.wm.copy()
        # the centre point gets lambda/c, plus 1 - alpha^2 + beta in the covariance weight.
        self.wm[0] = lam / self.c
        self.wc[0] = lam / self.c + (1 - alpha ** 2 + beta)
        self.nis = np.zeros(self.N)
        self.nis_dc = np.zeros(self.N)
        # the detuning history covers one lock-in window of control updates.
        self.hist = deque(maxlen=int(round(cp.lockin_window / cp.ts)))

    # restart one ring's detuning and drift-rate estimates, and its DC scale when p is given, decorrelated from the other states.
    def helper_reset_ring_estimate(
        self: B4UKF,  # self = filter (mixed units) - state mean, covariance and noise settings of the ring estimator - type B4UKF
        i: int,  # i = i (1) - ring index - type int
        delta: float,  # delta = delta_i (GHz) - new detuning estimate - type float
        var: float = 9.0,  # var = sigma_delta^2 (GHz^2) - variance of the new detuning estimate - type float
        p: float | None = None,  # p = p_i (FS) - new DC scale, or None to keep the current one - type float or None
    ) -> None:  # return = None - rewrites the ring's states and their covariance rows and columns - type None
        # clear the detuning and drift-rate rows and columns so the restart carries no old correlation.
        for s in (i, self.N + i):
            self.P[s, :] = 0; self.P[:, s] = 0
        # detuning sits at entry i and its drift rate at entry N + i.
        self.x[i] = delta
        self.x[self.N + i] = 0.0
        self.P[i, i] = var
        # the drift rate restarts at zero with a 100 GHz/s standard deviation.
        self.P[self.N + i, self.N + i] = 1e4
        # a supplied DC scale restarts with a 3 % standard deviation.
        if p is not None:
            s = 2 * self.N + i                       # the DC scale sits at entry 2N + i
            self.P[s, :] = 0; self.P[:, s] = 0
            self.x[s] = p
            self.P[s, s] = (0.03 * p) ** 2

    # propagate the mean and covariance one control update - detuning integrates the drift rate plus the known heater shift.
    # axes - N = rings in the row
    def solver_predict_ring_states(
        self: B4UKF,  # self = filter (mixed units) - state mean, covariance and noise settings of the ring estimator - type B4UKF
        dh: np.ndarray,  # dh = Delta_h (GHz) - heater detuning change of this update from the thermal model - type float ndarray, shape (N,)
    ) -> None:  # return = None - stores the predicted mean x and covariance P - type None
        ts = self.ts
        # F adds T_s times the drift rate to each detuning and holds every other state.
        F = np.eye(self.nx)
        F[:self.N, self.N:2 * self.N] = ts * np.eye(self.N)
        self.x = F @ self.x
        self.x[:self.N] += dh
        # process noise - detuning random walk, shaped drift-rate walk scaled by sqrt(qm), relative DC-scale walk.
        Q = np.zeros((self.nx, self.nx))
        Q[:self.N, :self.N] = np.eye(self.N) * self.cp.ukf_q_delta ** 2
        dq = np.sqrt(self.qm)
        Q[self.N:2 * self.N, self.N:2 * self.N] = self.Qr_base * np.outer(dq, dq)
        Q[2 * self.N:, 2 * self.N:] = np.diag((self.cp.ukf_q_p * self.x[2 * self.N:]) ** 2)
        # P <- F P F^T + Q, symmetrized against rounding.
        self.P = F @ self.P @ F.T + Q
        self.P = 0.5 * (self.P + self.P.T)

    # sigma points x and x +/- the rows of chol(c P)^T, repairing P if it lost positive definiteness.
    # axes - X = state entries, 3 N, M = sigma points, 2 X + 1
    def _helper_sigma_points(
        self: B4UKF,  # self = filter (mixed units) - state mean, covariance and noise settings of the ring estimator - type B4UKF
    ) -> NDArray[np.float64]:  # return = sigma (mixed units) - sigma points as rows - type float64 ndarray, shape (M, X)
        n = self.nx
        try:
            # S S^T = c P gives the sigma-point offsets as the columns of S.
            S = np.linalg.cholesky(self.c * self.P)
        except np.linalg.LinAlgError:
            # clip negative eigenvalues to 1e-9 and add the same jitter so the factorization succeeds.
            w, v = np.linalg.eigh(self.P)
            self.P = (v * np.maximum(w, 1e-9)) @ v.T
            S = np.linalg.cholesky(self.c * self.P + np.eye(n) * 1e-9)
        # stack the mean, then the mean plus and minus each offset.
        return np.vstack([self.x, self.x + S.T, self.x - S.T])

    # correct the state with the lock-in ratio zeta and the block DC level, gating outliers and adapting the drift-rate noise.
    # m holds zeta, rz and ok_lock for the lock-in ratio, y0b, r0 and ok_dc for the block DC level, a_nom (wobble GHz
    # over the window), wob_blk (S, N) wobble detuning samples of the last block, lag_lock / lag_dc (N,) estimated
    # detuning change since the window centres, squelch (N,) bool and an optional sampled dither shape.
    # axes - N = rings in the row, S = monitor samples in the last block
    def solver_correct_ring_states(
        self: B4UKF,  # self = filter (mixed units) - state mean, covariance and noise settings of the ring estimator - type B4UKF
        m: dict,  # m = measurements (mixed units) - lock-in and block DC measurements with their noise and validity, keyed as listed above the definition - type dict of ndarray values, each of length N or shape (S, N)
    ) -> None:  # return = None - stores the corrected x and P, the innovation statistics and the adapted noise multiplier - type None
        il = np.where(m["ok_lock"])[0]
        idc = np.where(m["ok_dc"])[0]
        # without a valid measurement the predicted state stands.
        if len(il) == 0 and len(idc) == 0:
            return
        X = self._helper_sigma_points()
        # D and PS are the detuning and DC-scale entries of every sigma point.
        D, PS = X[:, :self.N], X[:, 2 * self.N:]
        # a squelched ring has no data modulation, so its lineshape uses zero modulation shift.
        mods = np.where(m["squelch"], 0.0, self.mod)
        cols = []
        # predict zeta = y2/y1 at each sigma point, shifted back by the lag to the window centre.
        if len(il):
            # dl is each sigma point's detuning at the lock-in window centre.
            dl = D[:, il] - m["lag_lock"][None, il]
            zz = np.empty_like(dl)
            # group rings by modulation shift so each group shares one lineshape call.
            for mv in np.unique(mods[il]):
                c = np.where(mods[il] == mv)[0]
                shp = m.get("shape")
                # pass these rings' sampled dither shape, or None for a sine dither.
                q1, q2 = physics_lockin_ratios(dl[:, c], m["a_nom"][il][c][None, :], self.hwhm[il][c][None, :], mv,
                                       None if shp is None else shp[il][c])
                # zeta = (y2/y0)/(y1/y0).
                zz[:, c] = q2 / q1
            cols.append(zz)
        # predict the block DC level p * mean L(delta + wobble) at each sigma point.
        if len(idc):
            # dd is each sigma point's detuning at the block centre.
            dd = D[:, idc] - m["lag_dc"][None, idc]
            wob = m["wob_blk"][None, :, idc]
            lv = physics_data_averaged_drop(dd[:, None, :] + wob, self.hwhm[idc][None, None, :], mods[idc][None, None, :])
            cols.append(PS[:, idc] * lv.mean(1))
        # Z holds the predicted measurements, z the measured ones and rr their noise variances.
        Z = np.hstack(cols)
        z = np.r_[m["zeta"][il], m["y0b"][idc]]
        rr = np.r_[m["rz"][il], m["r0"][idc]]
        # weighted predicted mean, spread and innovation variance of each measurement.
        zm = self.wm @ Z
        dZ = Z - zm
        var = (self.wc[:, None] * dZ * dZ).sum(0) + rr
        nis_all = (z - zm) ** 2 / var
        # robust (Huber-style) weighting: an innovation beyond the gate gets its noise inflated in
        # proportion, so squelch transients, glitches or a ring that has left its slope cannot drag
        # the shared state, while a genuine fast disturbance still gets through (and raises qm)
        nl = len(il)
        big = nis_all > self.cp.ukf_gate
        gd = np.zeros(self.N, bool)
        gd[idc[big[nl:]]] = True
        # count consecutive gated DC samples per ring, resetting on an accepted one.
        self.gated = np.where(gd, self.gated + 1, np.where(m["ok_dc"], 0, self.gated))
        nisd = np.zeros(self.N)
        nisd[idc] = nis_all[nl:]
        # smooth the DC innovation statistic, capped at 4 gates, as 0.7 old + 0.3 new.
        self.nis_dc = np.where(m["ok_dc"], 0.7 * self.nis_dc + 0.3 * np.minimum(nisd, 4 * self.cp.ukf_gate), self.nis_dc)
        nis = np.zeros(self.N)
        nis[il] = nis_all[:nl]
        # smooth the lock-in innovation statistic, capped at 50, as 0.9 old + 0.1 new.
        self.nis = np.where(m["ok_lock"], 0.9 * self.nis + 0.1 * np.minimum(nis, 50), self.nis)
        # adaptive drift-rate noise per ring: persistent large DC innovations -> faster disturbance
        target = np.clip(self.nis_dc / 3.0, 1.0, self.cp.ukf_q_adapt)
        # the multiplier rises at once and decays by 2 % per update.
        self.qm = np.where(target > self.qm, target, 0.98 * self.qm + 0.02 * target)
        # inflate each noise variance by its normalized innovation beyond the gate.
        rr = rr * np.maximum(1.0, nis_all / self.cp.ukf_gate)
        # innovation covariance, state-measurement cross covariance and gain K = Pxz Pzz^-1.
        dX = X - self.x
        Pzz = (self.wc[:, None] * dZ).T @ dZ + np.diag(rr)
        Pxz = (self.wc[:, None] * dX).T @ dZ
        K = np.linalg.solve(Pzz, Pxz.T).T
        # an outlying ring may only correct its own states, never its neighbours'
        rows_ring = np.r_[il, idc]
        state_ring = np.tile(np.arange(self.N), 3)
        # zero the gain from each gated measurement to the other rings' states.
        for j in np.where(big)[0]:
            K[state_ring != rows_ring[j], j] = 0.0
        # x <- x + K (z - z_mean).
        self.x = self.x + K @ (z - zm)
        # Joseph-free covariance update is only valid for the optimal gain; recompute generally
        self.P = self.P - K @ Pxz.T - Pxz @ K.T + K @ Pzz @ K.T
        self.P = 0.5 * (self.P + self.P.T)

    # largest adaptive drift-rate noise multiplier over the rings.
    @property
    def helper_largest_drift_noise_multiplier(
        self: B4UKF,  # self = filter (mixed units) - state mean, covariance and noise settings of the ring estimator - type B4UKF
    ) -> float:  # return = q_max (1) - largest drift-rate noise multiplier - type float
        # the controller compares the worst ring against its thresholds.
        return float(self.qm.max())

    # record the current detuning estimate in the one-window history used to correct the measurement lag.
    def helper_record_detuning_history(
        self: B4UKF,  # self = filter (mixed units) - state mean, covariance and noise settings of the ring estimator - type B4UKF
    ) -> None:  # return = None - appends a copy of the detuning estimate to hist - type None
        self.hist.append(self.x[:self.N].copy())

    # writable view of the detuning estimates in the state vector.
    # axes - N = rings in the row
    @property
    def packing_view_detuning(
        self: B4UKF,  # self = filter (mixed units) - state mean, covariance and noise settings of the ring estimator - type B4UKF
    ) -> NDArray[np.float64]:  # return = delta (GHz) - detuning of each ring from its laser - type float64 ndarray, shape (N,)
        return self.x[:self.N]

    # writable view of the drift-rate estimates in the state vector.
    # axes - N = rings in the row
    @property
    def packing_view_drift_rate(
        self: B4UKF,  # self = filter (mixed units) - state mean, covariance and noise settings of the ring estimator - type B4UKF
    ) -> NDArray[np.float64]:  # return = r (GHz/s) - drift rate of the unmeasured heat of each ring - type float64 ndarray, shape (N,)
        # the drift rates occupy entries N to 2N - 1 of the state.
        return self.x[self.N:2 * self.N]

    # writable view of the monitor DC-scale estimates in the state vector.
    # axes - N = rings in the row
    @property
    def packing_view_dc_scale(
        self: B4UKF,  # self = filter (mixed units) - state mean, covariance and noise settings of the ring estimator - type B4UKF
    ) -> NDArray[np.float64]:  # return = p (FS) - monitor DC scale of each ring - type float64 ndarray, shape (N,)
        # the DC scales occupy the last N entries of the state.
        return self.x[2 * self.N:]

    # standard deviation of each detuning estimate from the covariance diagonal.
    # axes - N = rings in the row
    @property
    def helper_detuning_standard_deviation(
        self: B4UKF,  # self = filter (mixed units) - state mean, covariance and noise settings of the ring estimator - type B4UKF
    ) -> NDArray[np.float64]:  # return = sigma_delta (GHz) - standard deviation of each detuning estimate - type float64 ndarray, shape (N,)
        # sigma = sqrt(P_ii), with rounding below zero clipped.
        return np.sqrt(np.maximum(np.diag(self.P)[:self.N], 0))
