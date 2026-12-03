# Estimate dark current and qualify activation using recent monitor and heater history.

from collections import deque

import numpy as np

from ..arm2 import _stiffen_scale
from ..core.b4_ukf import B4UKF
from ..core.optics import THETA, drop_avg


COS1 = np.cos(THETA)
COS2 = np.cos(2.0 * THETA)


def _moments(delta, amp, width, modulation, shape):
    wave = COS1 if shape is None else shape
    curve = drop_avg(delta[..., None] + amp[..., None] * wave, width[..., None], modulation[..., None])
    return curve.mean(axis=-1), 2.0 * (curve * COS1).mean(axis=-1), 2.0 * (curve * COS2).mean(axis=-1)


class DarkCurrentUKF(B4UKF):
    """Add one nonnegative ADC-full-scale offset state per ring with positive offset evidence."""

    def __init__(self, cp, width, modulation, p_nominal):
        super().__init__(cp, width, modulation, p_nominal)
        self.offset = np.zeros(self.N)
        self.offset_var = np.full(self.N, 0.01**2)
        self.offset_cov = np.zeros((self.nx, self.N))
        self.active = np.zeros(self.N, dtype=bool)
        self.evidence = np.zeros(self.N, dtype=int)
        self.candidate_snapshot = np.zeros((3, self.N))
        self.clear_steps = np.zeros(self.N, dtype=int)
        self.calibration = np.ones(self.N)
        self.calibration_count = np.zeros(self.N, dtype=int)
        self.raw_lockin = None
        self.base_update = super().update

    def init_ring(self, i, delta, var=9.0, p=None):
        super().init_ring(i, delta, var, p)
        self.offset_cov[i, :] = 0.0
        self.offset_cov[self.N + i, :] = 0.0
        if p is not None:
            self.offset_cov[2 * self.N + i, :] = 0.0

    def predict(self, dh):
        super().predict(dh)
        self.offset_cov[:self.N] += self.ts * self.offset_cov[self.N:2 * self.N]
        self.offset_var += np.where(self.active, 0.005**2, 0.0001**2)
        self.offset_var = np.minimum(self.offset_var, 0.08**2)

    def _qualify_new_offset(self, m, raw, moments, positive):
        return positive

    def _detect(self, m, raw):
        y0, y1, _, _, valid = raw
        modulation = np.where(m["squelch"], 0.0, self.mod)
        delta = self.delta - m["lag_lock"]
        F0, F1, F2 = _moments(delta, m["a_nom"], self.hwhm, modulation, m.get("shape"))
        red = (delta > 0.2 * self.hwhm) & (delta < self.hwhm)
        usable = valid & m["ok_lock"] & m["ok_dc"] & red & (F1 < -0.0005) & (y1 < -0.00005)
        usable &= (y0 > 0.03) & (y0 < 0.97)
        relative_gain = np.divide(y1 * F0, F1 * y0, out=np.zeros(self.N), where=usable)
        calibrate = usable & (self.calibration_count < 25) & ~self.active
        calibrate &= (relative_gain > 0.35) & (relative_gain < 2.0)
        counts = np.maximum(self.calibration_count, 1)
        self.calibration[calibrate] += (relative_gain[calibrate] - self.calibration[calibrate]) / counts[calibrate]
        self.calibration_count += calibrate
        predicted_optical = np.divide(y1 * F0, F1 * self.calibration, out=np.zeros(self.N), where=usable)
        excess = y0 - predicted_optical
        # The DC and tone amplitude share a window. A multiplicative power change moves both.
        positive = usable & (self.calibration_count >= 25) & (excess > np.maximum(0.018, 0.08 * y0))
        positive &= m["y0b"] > 0.9 * y0
        positive = self._qualify_new_offset(m, raw, (F1, F2), positive)
        first = positive & (self.evidence == 0) & ~self.active
        self.candidate_snapshot[:, first] = self.x.reshape(3, self.N)[:, first]
        self.evidence = np.where(positive, self.evidence + 1, 0)
        activate = ~self.active & (self.evidence >= 4)
        self.active |= activate
        if activate.any():
            # The unaugmented filter spent the confirmation interval ascribing this change to detuning.
            self.x.reshape(3, self.N)[:, activate] = self.candidate_snapshot[:, activate]
            expected = self.pscale[activate] * drop_avg(
                self.delta[None, activate] + m["wob_blk"][:, activate], self.hwhm[activate], modulation[activate]
            ).mean(axis=0)
            self.offset[activate] = np.clip(m["y0b"][activate] - expected, 0.0, 0.9)
        self.offset_var[activate] = 0.035**2
        self.offset_cov[:, activate] = 0.0

        clear = self.active & usable & (self.offset < 0.006) & (excess < 0.008)
        self.clear_steps = np.where(clear, self.clear_steps + 1, 0)
        release = self.active & (self.clear_steps * self.ts >= self.cp.lockin_window)
        self.active &= ~release
        self.offset[release] = 0.0
        self.offset_cov[:, release] = 0.0

    def _update_active_ring(self, i, m, raw):
        """Run a four-state UKF update with absolute harmonics and fast DC for this ring."""
        state = np.array([i, self.N + i, 2 * self.N + i])
        local = np.ix_(state, state)
        p = np.zeros((4, 4))
        p[:3, :3] = self.P[local]
        p[:3, 3] = p[3, :3] = self.offset_cov[state, i]
        p[3, 3] = self.offset_var[i]
        try:
            sqrt_p = np.linalg.cholesky(p + np.eye(4) * 1e-10)
        except np.linalg.LinAlgError:
            p[:3, 3] = p[3, :3] = 0.0
            sqrt_p = np.linalg.cholesky(p + np.eye(4) * 1e-8)
        x = np.r_[self.x[state], self.offset[i]]
        # n=4 and alpha=.5 give n+lambda=1: the sigma spread is sqrt(P).
        X = np.vstack((x, x + sqrt_p.T, x - sqrt_p.T))
        wm = np.r_[-3.0, np.full(8, 0.5)]
        wc = np.r_[-0.25, np.full(8, 0.5)]
        modulation = 0.0 if m["squelch"][i] else self.mod
        d_dc = X[:, 0, None] - m["lag_dc"][i] + m["wob_blk"][None, :, i]
        dc = X[:, 2] * drop_avg(d_dc, self.hwhm[i], modulation).mean(axis=-1) + X[:, 3]
        predicted = [dc]
        observed = [m["y0b"][i]]
        noise = [max(m["r0"][i], 0.001**2)]
        y0, y1, y2, _, valid = raw
        if valid[i] and m["ok_lock"][i]:
            shape = None if m.get("shape") is None else m["shape"][i]
            _, F1, F2 = _moments(X[:, 0] - m["lag_lock"][i], m["a_nom"][i], self.hwhm[i],
                                 np.asarray(modulation), shape)
            amplitude_cal = self.calibration[i]
            predicted.extend((X[:, 2] * amplitude_cal * F1, X[:, 2] * amplitude_cal**2 * F2))
            observed.extend((y1[i], y2[i]))
            # Overlapping windows and model/amplitude error dominate pure demodulator noise.
            noise.extend((max(0.10 * abs(y1[i]), 0.00004) ** 2,
                          max(0.003 * abs(y1[i]), 0.000015, 0.000025 * y0[i]) ** 2))
        Z = np.column_stack(predicted)
        innovation = np.asarray(observed) - wm @ Z
        dZ = Z - wm @ Z
        S = (wc[:, None] * dZ).T @ dZ + np.diag(noise)
        normalized = innovation**2 / np.maximum(np.diag(S), 1e-15)
        S += np.diag(np.asarray(noise) * np.maximum(0.0, normalized / self.cp.ukf_gate - 1.0))
        C = (wc[:, None] * (X - x)).T @ dZ
        K = np.linalg.solve(S, C.T).T
        x += K @ innovation
        posterior = p - K @ C.T
        posterior = 0.5 * (posterior + posterior.T)
        self.x[state] = x[:3]
        self.x[state[2]] = max(0.01, self.x[state[2]])
        self.offset[i] = np.clip(x[3], 0.0, 0.95)
        self.offset_var[i] = np.clip(posterior[3, 3], 1e-8, 0.08**2)
        self.offset_cov[state, i] = posterior[:3, 3]
        # Preserve positive semidefiniteness by retaining the prior conditional covariance of other rings.
        other = np.setdiff1d(np.arange(self.nx), state)
        cross = np.ix_(state, other)
        regression = np.linalg.solve(p[:3, :3] + np.eye(3) * 1e-9, self.P[cross])
        change = posterior[:3, :3] - p[:3, :3]
        self.P[np.ix_(other, other)] += regression.T @ change @ regression
        self.P[cross] += change @ regression
        self.P[np.ix_(other, state)] = self.P[cross].T
        self.P[local] = posterior[:3, :3]
        self.gated[i] = 0

    def update(self, m):
        if self.raw_lockin is None:
            return self.base_update(m)
        self._detect(m, self.raw_lockin)
        if not self.active.any():
            return self.base_update(m)
        unaffected = ~self.active
        nominal = dict(m, ok_lock=m["ok_lock"] & unaffected, ok_dc=m["ok_dc"] & unaffected)
        self.base_update(nominal)
        for i in np.flatnonzero(self.active & m["ok_dc"]):
            self._update_active_ring(i, m, self.raw_lockin)


class QualifiedDarkCurrentUKF(DarkCurrentUKF):
    def __init__(self, cp, width, modulation, p_nominal):
        super().__init__(cp, width, modulation, p_nominal)
        self.previous_dc = np.zeros(self.N)
        self.previous_dc_valid = np.zeros(self.N, dtype=bool)
        self.common_edge_steps = 0
        self.common_settle_steps = int(np.ceil(4 * cp.lockin_window / cp.ts))
        self.common_edge_quorum = max(2, (2 * self.N + 2) // 3)

    def _shared_dc_transition(self, m):
        dc = m["y0b"]
        valid = m["ok_dc"] & ~self.active & (dc > 0.03) & (dc < 0.97)
        comparable = valid & self.previous_dc_valid
        step = dc - self.previous_dc
        # A common step mixes optical conditions in the lock-in window and
        # the estimator needs time to settle after the window flushes.
        threshold = np.maximum(0.025, 0.04 * self.previous_dc)
        rising = np.count_nonzero(comparable & (step > threshold))
        falling = np.count_nonzero(comparable & (step < -threshold))
        if max(rising, falling) >= self.common_edge_quorum:
            self.common_edge_steps = self.common_settle_steps
        in_transition = self.common_edge_steps > 0
        self.common_edge_steps = max(0, self.common_edge_steps - 1)
        self.previous_dc[:] = dc
        self.previous_dc_valid[:] = valid
        return in_transition

    def _qualify_new_offset(self, m, raw, moments, positive):
        if self._shared_dc_transition(m):
            return positive & self.active

        new_candidate = positive & ~self.active
        _, first, second, _, _ = raw
        shape_first, shape_second = moments
        optical_scale = np.divide(first, self.calibration * shape_first,
                                  out=np.zeros(self.N), where=new_candidate)
        expected_second = optical_scale * self.calibration**2 * shape_second
        # Both currents are in fractions of ADC full scale. Allow for a weak
        # second tone and a relative model error on a strong fundamental.
        tolerance = np.maximum(0.000060, 0.04 * np.abs(first))
        consistent = np.abs(second - expected_second) <= tolerance
        return positive & (self.active | consistent)


class StableDarkCurrentUKF(QualifiedDarkCurrentUKF):
    def __init__(self, cp, width, modulation, p_nominal, heater_power):
        super().__init__(cp, width, modulation, p_nominal)
        window_steps = max(1, round(cp.lockin_window / cp.ts))
        self.monitor_history = deque(maxlen=window_steps + 1)
        self.heater_power = heater_power

    def _qualify_new_offset(self, m, raw, moments, positive):
        qualified = super()._qualify_new_offset(m, raw, moments, positive)
        dc = raw[0]
        power = self.heater_power()
        self.monitor_history.append((dc.copy(), m["y0b"].copy(), power.copy()))
        if len(self.monitor_history) < self.monitor_history.maxlen:
            return qualified & self.active
        if not np.any(qualified & ~self.active):
            return qualified

        previous_dc, _, previous_power = self.monitor_history[0]
        fast_dc = np.stack([level for _, level, _ in self.monitor_history])
        # If the fast monitor changed heavily during this harmonic window,
        # one local lineshape cannot describe the whole integration period.
        stable_window = np.ptp(fast_dc, axis=0) <= 0.04
        # Offset admission targets heating, so require a rising demodulated DC
        # level. Both thresholds are normalized to the existing ADC range.
        rising_dc = dc >= previous_dc + 0.00015
        # Large upward heater ramps make a local optical gain inference unsafe.
        heater_not_ramping_up = power <= previous_power + 0.002
        return qualified & (self.active | (stable_window & rising_dc & heater_not_ramping_up))


def attach(core):
    ctl = core.ctl
    source = ctl.ukf
    ukf = StableDarkCurrentUKF(ctl.cp, source.hwhm, source.mod, source.pscale.copy(), lambda: ctl.out.u_prev)
    ctl.ukf = ukf
    demod = ctl.lockin.demod

    def observe_harmonics(response):
        ukf.raw_lockin = demod(response)
        return ukf.raw_lockin

    ctl.lockin.demod = observe_harmonics
    if hasattr(ctl, "arm2"):
        options = ctl.arm2
        update = ukf.update

        def update_with_prior(m):
            if options.stiff_scale_rel > 0:
                settled = (ctl.t - ctl._track_since) >= options.stiff_settle_s
                free = (ctl.u_cmd <= options.stiff_min_u) | ctl.limit_flag | ~settled
                stiffen = ~free & ~ukf.active
                _stiffen_scale(ukf, options.stiff_scale_rel, stiffen)
                ukf.offset_cov[2 * ukf.N:][stiffen] = 0.0
            p0 = ukf.pscale.copy()
            update(m)
            step = options.scale_rate_max * ctl.cp.ts
            if step > 0:
                ukf.pscale[:] = np.clip(ukf.pscale, p0 * (1.0 - step), p0 * (1.0 + step))

        ukf.update = update_with_prior

    supervise = ctl._supervise

    def supervise_with_offset(z1, y0, valid, invalid):
        ctl.dark_offset = ukf.offset.copy()
        ctl.dark_active = ukf.active.copy()
        corrected = np.maximum(y0 - ukf.offset, 0.0)
        supervise(z1, corrected, valid, invalid)

    ctl._supervise = supervise_with_offset
    return core
