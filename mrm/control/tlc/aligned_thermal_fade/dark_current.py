# Estimate dark current and qualify activation using recent monitor and heater history.

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from functools import partial

import numpy as np

from ..arm2 import _helper_stiffen_dc_scale
from ..core.b4_ukf import B4UKF
from ..core.optics import THETA, physics_data_averaged_drop
from ..core.params import ControllerParams
from ..faithful_core import FaithfulCore
from .power_recovery import OpticalFadeCore


COS1 = np.cos(THETA)
COS2 = np.cos(2.0 * THETA)


# dither-averaged drop moments F0, F1 and F2 - the mean and the first and second cosine harmonics over one dither period.
# the dither is a cosine of amplitude amp in detuning unless a sampled waveform is given.
# axes - L = leading sample axes (rings or sigma points), Q = dither phases.
def _physics_lineshape_harmonic_moments(
    delta: np.ndarray,  # delta = delta (GHz) - detuning at the dither centre, broadcast to (L,) - type float64 ndarray
    amp: np.ndarray,  # amp = a (GHz) - dither amplitude in detuning, broadcast to (L,) - type float64 ndarray or numpy scalar
    width: np.ndarray,  # width = gamma (GHz) - Lorentzian half width at half maximum, broadcast to (L,) - type float64 ndarray or numpy scalar
    modulation: np.ndarray,  # modulation = delta_mod (GHz) - resonance shift of the data modulation, 0 when squelched, broadcast to (L,) - type float64 ndarray
    shape: np.ndarray | None,  # shape = w (1) - sampled dither waveform at the Q phases, broadcast to (L, Q), or None for cos(theta) - type float64 ndarray or None
) -> tuple[
    np.ndarray,  # return[0] = F0 (1) - mean drop over the dither period, shape (L,) - type float64 ndarray
    np.ndarray,  # return[1] = F1 (1) - first cosine harmonic 2 <D cos theta>, shape (L,) - type float64 ndarray
    np.ndarray,  # return[2] = F2 (1) - second cosine harmonic 2 <D cos 2 theta>, shape (L,) - type float64 ndarray
]:
    # without a sampled waveform the dither is the pure cosine cos(theta).
    wave = COS1 if shape is None else shape
    # D(delta + a w(theta)) at each of the Q phases, on a trailing phase axis.
    curve = physics_data_averaged_drop(delta[..., None] + amp[..., None] * wave, width[..., None], modulation[..., None])
    # F0 = <D>, F1 = 2 <D cos theta> and F2 = 2 <D cos 2 theta>, averaged over the Q phases.
    return (
        curve.mean(axis=-1),
        2.0 * (curve * COS1).mean(axis=-1),
        2.0 * (curve * COS2).mean(axis=-1),
    )


class DarkCurrentUKF(B4UKF):
    """Add one nonnegative ADC-full-scale offset state per ring with positive offset evidence."""

    # extend the filter with a per-ring dark offset, its covariance with the ring states, and the activation evidence.
    # axes - N = rings, X = filter states (3 N).
    def __init__(
        self: DarkCurrentUKF,  # self = filter (mixed units) - ring estimator with a dark-offset state per ring - type DarkCurrentUKF
        cp: ControllerParams,  # cp = settings (mixed units) - controller settings passed to the base filter - type ControllerParams
        width: np.ndarray,  # width = gamma (GHz) - Lorentzian half width at half maximum of each ring, shape (N,) - type float64 ndarray
        modulation: float,  # modulation = delta_mod (GHz) - resonance shift of the data modulation - type float
        p_nominal: np.ndarray,  # p_nominal = p_0 (FS) - nominal monitor DC scale of each ring, shape (N,) - type float64 ndarray
    ) -> None:  # return = None - stores zero offsets with their variance and covariance, cleared evidence and unit calibration on self - type None
        super().__init__(cp, width, modulation, p_nominal)
        # offsets start at zero with a 0.01 FS standard deviation and no correlation, and none is active.
        self.offset = np.zeros(self.N)
        self.offset_var = np.full(self.N, 0.01**2)
        self.offset_cov = np.zeros((self.nx, self.N))
        self.active = np.zeros(self.N, dtype=bool)
        self.evidence = np.zeros(self.N, dtype=int)
        self.candidate_snapshot = np.zeros((3, self.N))
        # the amplitude calibration starts at one, and the base correction is kept for rings without an offset.
        self.clear_steps = np.zeros(self.N, dtype=int)
        self.calibration = np.ones(self.N)
        self.calibration_count = np.zeros(self.N, dtype=int)
        self.raw_lockin = None
        self.base_update = super().solver_correct_ring_states

    # restart a ring as the base filter does and decorrelate its dark offset from the restarted states.
    def helper_reset_ring_estimate(
        self: DarkCurrentUKF,  # self = filter (mixed units) - ring estimator with a dark-offset state per ring - type DarkCurrentUKF
        i: int,  # i = i (1) - ring index - type int
        delta: float,  # delta = delta_i (GHz) - new detuning estimate - type float
        var: float = 9.0,  # var = sigma_delta^2 (GHz^2) - variance of the new detuning estimate - type float
        p: float | None = None,  # p = p_i (FS) - new DC scale, or None to keep the current one - type float or None
    ) -> None:  # return = None - rewrites the ring's states and clears their offset covariance - type None
        super().helper_reset_ring_estimate(i, delta, var, p)
        # rows i and N + i hold the offset covariance with detuning and drift rate.
        self.offset_cov[i, :] = 0.0
        self.offset_cov[self.N + i, :] = 0.0
        # a new DC scale is also decorrelated from the offset.
        if p is not None:
            # the DC scale's row is 2N + i.
            self.offset_cov[2 * self.N + i, :] = 0.0

    # predict as the base filter does, carry the offset covariance through the drift integration, and grow the offset variance.
    # axes - N = rings.
    def solver_predict_ring_states(
        self: DarkCurrentUKF,  # self = filter (mixed units) - ring estimator with a dark-offset state per ring - type DarkCurrentUKF
        dh: np.ndarray,  # dh = Delta_h (GHz) - heater detuning change of this update from the thermal model, shape (N,) - type float64 ndarray
    ) -> None:  # return = None - stores the predicted mean, covariance and offset variance and covariance - type None
        super().solver_predict_ring_states(dh)
        # detuning gains T_s times the drift rate, so its offset covariance gains T_s times the rate's.
        self.offset_cov[:self.N] += self.ts * self.offset_cov[self.N:2 * self.N]
        # the offset variance grows by (0.005 FS)^2 per update when active and (0.0001 FS)^2 otherwise, capped at (0.08 FS)^2.
        self.offset_var += np.where(self.active, 0.005**2, 0.0001**2)
        self.offset_var = np.minimum(self.offset_var, 0.08**2)

    # admit every positive offset candidate - subclasses add qualification tests.
    # axes - N = rings.
    def _validation_qualify_new_offset(
        self: DarkCurrentUKF,  # self = filter (mixed units) - ring estimator with a dark-offset state per ring - type DarkCurrentUKF
        m: dict,  # m = measurements (mixed units) - the filter's lock-in and block DC measurements, arrays of length N - type dict of ndarray values
        raw: tuple[np.ndarray, ...],  # raw = (y0, y1, y2, y1_all, valid) (FS) - lock-in outputs, y0, y1, y2 and valid of shape (N,) and y1_all of shape (N, N) - type tuple of ndarray
        moments: tuple[np.ndarray, np.ndarray],  # moments = (F1, F2) (1) - first and second lineshape harmonics, each shape (N,) - type tuple of float64 ndarray
        positive: np.ndarray,  # positive = evidence (1) - True for rings whose DC exceeds the slope prediction this step, shape (N,) - type bool ndarray
    ) -> np.ndarray:  # return = positive (1) - the evidence unchanged, shape (N,) - type bool ndarray
        # the base filter applies no further test.
        return positive

    # update the amplitude calibration and the evidence for a dark offset, activating or releasing offsets.
    # a positive step is a monitor DC above the optical DC predicted from the first harmonic.
    # axes - N = rings, S = monitor samples in the block.
    def _helper_detect_dark_offset(
        self: DarkCurrentUKF,  # self = filter (mixed units) - ring estimator with a dark-offset state per ring - type DarkCurrentUKF
        m: dict,  # m = measurements (mixed units) - the filter's lock-in and block DC measurements, arrays of length N or shape (S, N) - type dict of ndarray values
        raw: tuple[np.ndarray, ...],  # raw = (y0, y1, y2, y1_all, valid) (FS) - lock-in outputs, y0, y1, y2 and valid of shape (N,) and y1_all of shape (N, N) - type tuple of ndarray
    ) -> None:  # return = None - updates the calibration, evidence, active set, offsets and state in place - type None
        y0, y1, _, _, valid = raw
        # a squelched ring has no data modulation.
        modulation = np.where(m["squelch"], 0.0, self.mod)
        # delta is the detuning at the lock-in window centre.
        delta = self.packing_view_detuning - m["lag_lock"]
        F0, F1, F2 = _physics_lineshape_harmonic_moments(delta, m["a_nom"], self.hwhm, modulation, m.get("shape"))
        # usable rings sit 0.2-1 half-width on the red side with a negative slope and DC between 0.03 and 0.97 FS.
        red = (delta > 0.2 * self.hwhm) & (delta < self.hwhm)
        usable = valid & m["ok_lock"] & m["ok_dc"] & red & (F1 < -0.0005) & (y1 < -0.00005)
        usable &= (y0 > 0.03) & (y0 < 0.97)
        # relative_gain = (y1 / y0) / (F1 / F0), the measured over the modelled slope-to-DC ratio.
        relative_gain = np.divide(y1 * F0, F1 * y0, out=np.zeros(self.N), where=usable)
        # gains between 0.35 and 2 from the first 25 usable steps without an active offset update the calibration.
        calibrate = usable & (self.calibration_count < 25) & ~self.active
        calibrate &= (relative_gain > 0.35) & (relative_gain < 2.0)
        # each gain moves the calibration by 1 / max(count, 1) of the difference.
        counts = np.maximum(self.calibration_count, 1)
        self.calibration[calibrate] += (relative_gain[calibrate] - self.calibration[calibrate]) / counts[calibrate]
        self.calibration_count += calibrate
        # the optical DC predicted from the slope is y1 F0 / (F1 c), and the measured excess is offset evidence.
        predicted_optical = np.divide(y1 * F0, F1 * self.calibration, out=np.zeros(self.N), where=usable)
        excess = y0 - predicted_optical
        # The DC and tone amplitude share a window. A multiplicative power change moves both.
        positive = usable & (self.calibration_count >= 25) & (excess > np.maximum(0.018, 0.08 * y0))
        positive &= m["y0b"] > 0.9 * y0
        positive = self._validation_qualify_new_offset(m, raw, (F1, F2), positive)
        # the state at a ring's first positive step is kept, and consecutive positive steps are counted.
        first = positive & (self.evidence == 0) & ~self.active
        self.candidate_snapshot[:, first] = self.x.reshape(3, self.N)[:, first]
        self.evidence = np.where(positive, self.evidence + 1, 0)
        # four consecutive positive steps activate an offset.
        activate = ~self.active & (self.evidence >= 4)
        self.active |= activate
        # newly active rings roll back their state and take an initial offset.
        if activate.any():
            # The unaugmented filter spent the confirmation interval ascribing this change to detuning.
            self.x.reshape(3, self.N)[:, activate] = self.candidate_snapshot[:, activate]
            # the initial offset is the block DC minus p times the mean drop over the block's wobble, within [0, 0.9] FS.
            expected = self.packing_view_dc_scale[activate] * physics_data_averaged_drop(
                self.packing_view_detuning[None, activate] + m["wob_blk"][:, activate], self.hwhm[activate], modulation[activate]
            ).mean(axis=0)
            self.offset[activate] = np.clip(m["y0b"][activate] - expected, 0.0, 0.9)
        # a newly active offset starts with a 0.035 FS standard deviation and no correlation.
        self.offset_var[activate] = 0.035**2
        self.offset_cov[:, activate] = 0.0

        # an offset below 0.006 FS with excess below 0.008 FS for one lock-in window is released.
        clear = self.active & usable & (self.offset < 0.006) & (excess < 0.008)
        self.clear_steps = np.where(clear, self.clear_steps + 1, 0)
        release = self.active & (self.clear_steps * self.ts >= self.cp.lockin_window)
        self.active &= ~release
        self.offset[release] = 0.0
        self.offset_cov[:, release] = 0.0

    # run a four-state UKF update with absolute harmonics and fast DC for this ring.
    # the state x is the ring's detuning, drift rate and DC scale plus its dark offset, spread over nine sigma points X.
    # axes - N = rings, X = filter states (3 N), S = monitor samples in the block, M = measurements used (1 or 3).
    def _solver_correct_offset_ring(
        self: DarkCurrentUKF,  # self = filter (mixed units) - ring estimator with a dark-offset state per ring - type DarkCurrentUKF
        i: np.int64,  # i = i (1) - index of a ring with an active offset - type int64 scalar
        m: dict,  # m = measurements (mixed units) - the filter's lock-in and block DC measurements, arrays of length N or shape (S, N) - type dict of ndarray values
        raw: tuple[np.ndarray, ...],  # raw = (y0, y1, y2, y1_all, valid) (FS) - lock-in outputs, y0, y1, y2 and valid of shape (N,) and y1_all of shape (N, N) - type tuple of ndarray
    ) -> None:  # return = None - stores the ring's corrected states, offset and covariance, and adjusts the other rings' covariance - type None
        # the ring's states sit at entries i, N + i and 2N + i of the full state.
        state = np.array([i, self.N + i, 2 * self.N + i])
        local = np.ix_(state, state)
        # p is the 4 x 4 covariance of the three ring states and the offset.
        p = np.zeros((4, 4))
        p[:3, :3] = self.P[local]
        p[:3, 3] = p[3, :3] = self.offset_cov[state, i]
        p[3, 3] = self.offset_var[i]
        # factor p for the sigma spread, falling back when it is not positive definite.
        try:
            # a 1e-10 diagonal jitter keeps the Cholesky factor defined.
            sqrt_p = np.linalg.cholesky(p + np.eye(4) * 1e-10)
        except np.linalg.LinAlgError:
            # if it still fails, drop the offset correlation and use a 1e-8 jitter.
            p[:3, 3] = p[3, :3] = 0.0
            sqrt_p = np.linalg.cholesky(p + np.eye(4) * 1e-8)
        x = np.r_[self.x[state], self.offset[i]]
        # n=4 and alpha=.5 give n+lambda=1: the sigma spread is sqrt(P).
        X = np.vstack((x, x + sqrt_p.T, x - sqrt_p.T))
        wm = np.r_[-3.0, np.full(8, 0.5)]
        wc = np.r_[-0.25, np.full(8, 0.5)]
        # a squelched ring has no data modulation.
        modulation = 0.0 if m["squelch"][i] else self.mod
        # predicted block DC = p * mean drop over the block's wobble + offset, for each sigma point.
        d_dc = X[:, 0, None] - m["lag_dc"][i] + m["wob_blk"][None, :, i]
        dc = X[:, 2] * physics_data_averaged_drop(d_dc, self.hwhm[i], modulation).mean(axis=-1) + X[:, 3]
        predicted = [dc]
        observed = [m["y0b"][i]]
        # the DC noise variance has a floor of (0.001 FS)^2.
        noise = [max(m["r0"][i], 0.001**2)]
        y0, y1, y2, _, valid = raw
        # a valid lock-in window adds the absolute first and second harmonics.
        if valid[i] and m["ok_lock"][i]:
            # a sampled dither shape is taken per ring.
            shape = None if m.get("shape") is None else m["shape"][i]
            _, F1, F2 = _physics_lineshape_harmonic_moments(X[:, 0] - m["lag_lock"][i], m["a_nom"][i], self.hwhm[i],
                                                            np.asarray(modulation), shape)
            amplitude_cal = self.calibration[i]
            # the harmonics are p c F1 and p c^2 F2 with amplitude calibration c.
            predicted.extend((X[:, 2] * amplitude_cal * F1, X[:, 2] * amplitude_cal**2 * F2))
            observed.extend((y1[i], y2[i]))
            # Overlapping windows and model/amplitude error dominate pure demodulator noise.
            noise.extend((max(0.10 * abs(y1[i]), 0.00004) ** 2,
                          max(0.003 * abs(y1[i]), 0.000015, 0.000025 * y0[i]) ** 2))
        # Z holds each sigma point's M predicted measurements, and S is their innovation covariance.
        Z = np.column_stack(predicted)
        innovation = np.asarray(observed) - wm @ Z
        dZ = Z - wm @ Z
        S = (wc[:, None] * dZ).T @ dZ + np.diag(noise)
        # a normalized innovation above the gate inflates that measurement's noise in proportion.
        normalized = innovation**2 / np.maximum(np.diag(S), 1e-15)
        S += np.diag(np.asarray(noise) * np.maximum(0.0, normalized / self.cp.ukf_gate - 1.0))
        # C is the state-measurement cross covariance and K = C S^-1 the gain.
        C = (wc[:, None] * (X - x)).T @ dZ
        K = np.linalg.solve(S, C.T).T
        x += K @ innovation
        posterior = p - K @ C.T
        posterior = 0.5 * (posterior + posterior.T)
        # store the ring states with p at least 0.01 and the offset and its variance clipped to their ranges.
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
        # the mirrored cross block and the ring's own block complete the symmetric update.
        self.P[np.ix_(other, state)] = self.P[cross].T
        self.P[local] = posterior[:3, :3]
        self.gated[i] = 0

    # correct ring states - rings without an active offset take the base update, and active rings take the four-state update.
    # axes - N = rings, S = monitor samples in the block.
    def solver_correct_ring_states(
        self: DarkCurrentUKF,  # self = filter (mixed units) - ring estimator with a dark-offset state per ring - type DarkCurrentUKF
        m: dict,  # m = measurements (mixed units) - lock-in and block DC measurements with their noise and validity, arrays of length N or shape (S, N) - type dict of ndarray values
    ) -> None:  # return = None - stores the corrected states and the offset state in place - type None
        # without lock-in harmonics there is no offset evidence, so the base update applies.
        if self.raw_lockin is None:
            return self.base_update(m)
        self._helper_detect_dark_offset(m, self.raw_lockin)
        # with no active offset every ring takes the base update.
        if not self.active.any():
            return self.base_update(m)
        # the base update sees only the rings without an active offset.
        unaffected = ~self.active
        nominal = dict(m, ok_lock=m["ok_lock"] & unaffected, ok_dc=m["ok_dc"] & unaffected)
        self.base_update(nominal)
        # each active ring with a valid DC level takes the four-state update.
        for i in np.flatnonzero(self.active & m["ok_dc"]):
            self._solver_correct_offset_ring(i, m, self.raw_lockin)


# dark-offset filter that admits a new offset only outside shared DC transitions and with a consistent second harmonic.
class QualifiedDarkCurrentUKF(DarkCurrentUKF):

    # add the previous DC levels and the shared-edge settling count to the dark-offset filter.
    # axes - N = rings.
    def __init__(
        self: QualifiedDarkCurrentUKF,  # self = filter (mixed units) - dark-offset filter with shared-edge and harmonic checks - type QualifiedDarkCurrentUKF
        cp: ControllerParams,  # cp = settings (mixed units) - controller settings passed to the base filter - type ControllerParams
        width: np.ndarray,  # width = gamma (GHz) - Lorentzian half width at half maximum of each ring, shape (N,) - type float64 ndarray
        modulation: float,  # modulation = delta_mod (GHz) - resonance shift of the data modulation - type float
        p_nominal: np.ndarray,  # p_nominal = p_0 (FS) - nominal monitor DC scale of each ring, shape (N,) - type float64 ndarray
    ) -> None:  # return = None - stores the cleared DC history, settling count and quorum on self - type None
        super().__init__(cp, width, modulation, p_nominal)
        self.previous_dc = np.zeros(self.N)
        self.previous_dc_valid = np.zeros(self.N, dtype=bool)
        # a shared edge blocks new offsets for four lock-in windows of control steps.
        self.common_edge_steps = 0
        self.common_settle_steps = int(np.ceil(4 * cp.lockin_window / cp.ts))
        # an edge is shared when two thirds of the rings, rounded up and at least two, step together.
        self.common_edge_quorum = max(2, (2 * self.N + 2) // 3)

    # report whether a shared DC step is settling, and store this step's DC levels for the next comparison.
    # axes - N = rings, S = monitor samples in the block.
    def _helper_shared_dc_transition(
        self: QualifiedDarkCurrentUKF,  # self = filter (mixed units) - dark-offset filter with shared-edge and harmonic checks - type QualifiedDarkCurrentUKF
        m: dict,  # m = measurements (mixed units) - the filter's block DC level y0b and its validity ok_dc, arrays of length N or shape (S, N) - type dict of ndarray values
    ) -> bool:  # return = in_transition (1) - True while a shared DC step is settling - type bool
        dc = m["y0b"]
        # only in-range DC levels of rings without an active offset are compared with the previous step.
        valid = m["ok_dc"] & ~self.active & (dc > 0.03) & (dc < 0.97)
        comparable = valid & self.previous_dc_valid
        step = dc - self.previous_dc
        # A common step mixes optical conditions in the lock-in window and
        # the estimator needs time to settle after the window flushes.
        threshold = np.maximum(0.025, 0.04 * self.previous_dc)
        rising = np.count_nonzero(comparable & (step > threshold))
        falling = np.count_nonzero(comparable & (step < -threshold))
        # a quorum stepping the same way restarts the settling count.
        if max(rising, falling) >= self.common_edge_quorum:
            self.common_edge_steps = self.common_settle_steps
        # the transition lasts while the count is positive, and the count then decrements.
        in_transition = self.common_edge_steps > 0
        self.common_edge_steps = max(0, self.common_edge_steps - 1)
        self.previous_dc[:] = dc
        self.previous_dc_valid[:] = valid
        return in_transition

    # reject new offsets during a shared DC transition, or when the second harmonic disagrees with the first.
    # axes - N = rings.
    def _validation_qualify_new_offset(
        self: QualifiedDarkCurrentUKF,  # self = filter (mixed units) - dark-offset filter with shared-edge and harmonic checks - type QualifiedDarkCurrentUKF
        m: dict,  # m = measurements (mixed units) - the filter's lock-in and block DC measurements, arrays of length N - type dict of ndarray values
        raw: tuple[np.ndarray, ...],  # raw = (y0, y1, y2, y1_all, valid) (FS) - lock-in outputs, y0, y1, y2 and valid of shape (N,) and y1_all of shape (N, N) - type tuple of ndarray
        moments: tuple[np.ndarray, np.ndarray],  # moments = (F1, F2) (1) - first and second lineshape harmonics, each shape (N,) - type tuple of float64 ndarray
        positive: np.ndarray,  # positive = evidence (1) - True for rings whose DC exceeds the slope prediction this step, shape (N,) - type bool ndarray
    ) -> np.ndarray:  # return = qualified (1) - evidence kept for active rings and for new rings passing both tests, shape (N,) - type bool ndarray
        # during a shared DC transition only already active offsets stay positive.
        if self._helper_shared_dc_transition(m):
            return positive & self.active

        # new candidates are positive rings without an active offset.
        new_candidate = positive & ~self.active
        _, first, second, _, _ = raw
        shape_first, shape_second = moments
        # the optical scale s = y1 / (c F1) from the first harmonic predicts the second as y2 = s c^2 F2.
        optical_scale = np.divide(first, self.calibration * shape_first,
                                  out=np.zeros(self.N), where=new_candidate)
        expected_second = optical_scale * self.calibration**2 * shape_second
        # Both currents are in fractions of ADC full scale. Allow for a weak
        # second tone and a relative model error on a strong fundamental.
        tolerance = np.maximum(0.000060, 0.04 * np.abs(first))
        consistent = np.abs(second - expected_second) <= tolerance
        return positive & (self.active | consistent)


# qualified dark-offset filter that also requires a stable fast monitor, a rising lock-in DC and no upward heater ramp.
class StableDarkCurrentUKF(QualifiedDarkCurrentUKF):

    # add a history of one lock-in window of DC levels and heater powers.
    # axes - N = rings.
    def __init__(
        self: StableDarkCurrentUKF,  # self = filter (mixed units) - qualified dark-offset filter with a window of monitor and heater history - type StableDarkCurrentUKF
        cp: ControllerParams,  # cp = settings (mixed units) - controller settings passed to the base filter - type ControllerParams
        width: np.ndarray,  # width = gamma (GHz) - Lorentzian half width at half maximum of each ring, shape (N,) - type float64 ndarray
        modulation: float,  # modulation = delta_mod (GHz) - resonance shift of the data modulation - type float
        p_nominal: np.ndarray,  # p_nominal = p_0 (FS) - nominal monitor DC scale of each ring, shape (N,) - type float64 ndarray
        heater_power: Callable[[], np.ndarray],  # heater_power = u (1) - returns the last applied heater power fraction of each ring, shape (N,) - type callable returning float64 ndarray
    ) -> None:  # return = None - stores the empty history and the heater-power source on self - type None
        super().__init__(cp, width, modulation, p_nominal)
        # the history holds one lock-in window of steps plus the current one.
        window_steps = max(1, round(cp.lockin_window / cp.ts))
        self.monitor_history = deque(maxlen=window_steps + 1)
        self.heater_power = heater_power

    # keep the qualified evidence only where the window's monitor and heater history make a new offset credible.
    # axes - N = rings, W = steps in the history.
    def _validation_qualify_new_offset(
        self: StableDarkCurrentUKF,  # self = filter (mixed units) - qualified dark-offset filter with a window of monitor and heater history - type StableDarkCurrentUKF
        m: dict,  # m = measurements (mixed units) - the filter's lock-in and block DC measurements, arrays of length N - type dict of ndarray values
        raw: tuple[np.ndarray, ...],  # raw = (y0, y1, y2, y1_all, valid) (FS) - lock-in outputs, y0, y1, y2 and valid of shape (N,) and y1_all of shape (N, N) - type tuple of ndarray
        moments: tuple[np.ndarray, np.ndarray],  # moments = (F1, F2) (1) - first and second lineshape harmonics, each shape (N,) - type tuple of float64 ndarray
        positive: np.ndarray,  # positive = evidence (1) - True for rings whose DC exceeds the slope prediction this step, shape (N,) - type bool ndarray
    ) -> np.ndarray:  # return = qualified (1) - evidence kept for active rings and for new rings passing every test, shape (N,) - type bool ndarray
        qualified = super()._validation_qualify_new_offset(m, raw, moments, positive)
        dc = raw[0]
        power = self.heater_power()
        self.monitor_history.append((dc.copy(), m["y0b"].copy(), power.copy()))
        # until the history spans a full window, only active offsets stay positive.
        if len(self.monitor_history) < self.monitor_history.maxlen:
            return qualified & self.active
        # with no new candidate there is nothing further to test.
        if not np.any(qualified & ~self.active):
            return qualified

        # compare with the oldest entry, one lock-in window ago, and stack the fast DC levels to shape (W, N).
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
        # a new offset needs all three tests, and active offsets stay positive.
        return qualified & (self.active | (stable_window & rising_dc & heater_not_ramping_up))


# last applied heater power fraction of each ring, read when called.
# axes - N = rings.
def _helper_applied_heater_power(
    ctl: OpticalFadeCore,  # ctl = controller core (mixed units) - fade core whose output stage holds the applied command - type OpticalFadeCore
) -> np.ndarray:  # return = u (1) - applied heater command without dither, fraction of full scale, shape (N,) - type float64 ndarray
    # the output stage replaces u_prev every block, so it is read on each call.
    return ctl.out.u_prev


# route the core's lock-in, filter correction and supervisor through the dark-offset filter.
class DarkCurrentHooks:

    # keep the core, the new filter, and the lock-in, correction and supervisor steps they replace.
    def __init__(
        self: DarkCurrentHooks,  # self = hooks (mixed units) - the core, its dark-offset filter and the replaced steps - type DarkCurrentHooks
        ctl: OpticalFadeCore,  # ctl = controller core (mixed units) - fade core whose filter has been replaced - type OpticalFadeCore
        ukf: StableDarkCurrentUKF,  # ukf = filter (mixed units) - the core's new dark-offset filter - type StableDarkCurrentUKF
    ) -> None:  # return = None - stores the core, filter, second-arm options and replaced steps on self - type None
        self.ctl = ctl
        self.ukf = ukf
        self.demod = ctl.lockin.physics_demodulate_lockin_tones
        # a core without second-arm options has no scale prior to apply.
        self.options = getattr(ctl, "arm2", None)
        self.update = ukf.solver_correct_ring_states
        self.supervise = ctl._helper_supervise

    # demodulate as the lock-in does and keep the raw harmonics for the filter's offset detection.
    # axes - N = rings.
    def helper_record_lockin_harmonics(
        self: DarkCurrentHooks,  # self = hooks (mixed units) - the core, its dark-offset filter and the replaced steps - type DarkCurrentHooks
        response: np.ndarray,  # response = H (GHz) - complex detuning of ring i per unit command of tone j, shape (N, N) - type complex128 ndarray
    ) -> tuple[
        np.ndarray,  # return[0] = y0 (FS) - window-mean monitor level of each ring, shape (N,) - type float64 ndarray
        np.ndarray,  # return[1] = y1 (FS) - own-tone fundamental amplitude in phase with arg H_ii, shape (N,) - type float64 ndarray
        np.ndarray,  # return[2] = y2 (FS) - own-tone second-harmonic amplitude in phase with 2 arg H_ii, shape (N,) - type float64 ndarray
        np.ndarray,  # return[3] = y1_all (FS) - fundamental of ring i at tone j in phase with arg H_ij, shape (N, N) - type float64 ndarray
        np.ndarray,  # return[4] = valid (1) - True for a full, flag-free window with y_0 above 0.01, shape (N,) - type bool ndarray
    ]:
        self.ukf.raw_lockin = self.demod(response)
        # the core receives the same lock-in outputs the filter stored.
        return self.ukf.raw_lockin

    # correct the filter with the second-arm scale prior - stiffen settled scales before the update and limit their rate after it.
    # axes - N = rings, S = monitor samples in the block.
    def helper_correct_with_scale_prior(
        self: DarkCurrentHooks,  # self = hooks (mixed units) - the core, its dark-offset filter and the replaced steps - type DarkCurrentHooks
        m: dict,  # m = measurements (mixed units) - lock-in and block DC measurements with their noise and validity, arrays of length N or shape (S, N) - type dict of ndarray values
    ) -> None:  # return = None - updates the filter state in place - type None
        ctl, ukf, options = self.ctl, self.ukf, self.options
        # a stiff scale applies only to settled rings off the heater floor, not limited, and without an active offset.
        if options.stiff_scale_rel > 0:
            # a ring has settled once stiff_settle_s has passed since it entered TRACK.
            settled = (ctl.t - ctl._track_since) >= options.stiff_settle_s
            free = (ctl.u_cmd <= options.stiff_min_u) | ctl.limit_flag | ~settled
            stiffen = ~free & ~ukf.active
            _helper_stiffen_dc_scale(ukf, options.stiff_scale_rel, stiffen)
            # the stiffened scales, rows 2N onward, are also decorrelated from the dark offsets.
            ukf.offset_cov[2 * ukf.N:][stiffen] = 0.0
        # keep the scales before the wrapped correction.
        p0 = ukf.packing_view_dc_scale.copy()
        self.update(m)
        # step is the largest relative scale change in one update, scale_rate_max * T_s.
        step = options.scale_rate_max * ctl.cp.ts
        # a positive step enables the rate limit.
        if step > 0:
            # clip each scale to [p0 (1 - step), p0 (1 + step)].
            ukf.packing_view_dc_scale[:] = np.clip(ukf.packing_view_dc_scale, p0 * (1.0 - step), p0 * (1.0 + step))

    # record the offsets for telemetry and supervise with offset-corrected DC levels.
    # axes - N = rings.
    def helper_supervise_with_offset(
        self: DarkCurrentHooks,  # self = hooks (mixed units) - the core, its dark-offset filter and the replaced steps - type DarkCurrentHooks
        z1: np.ndarray,  # z1 = z_1 (1) - first-harmonic lock-in amplitude over the DC level of each ring, shape (N,) - type float64 ndarray
        y0: np.ndarray,  # y0 = y_0 (FS) - block-mean photodiode level of each ring as a fraction of full scale, shape (N,) - type float64 ndarray
        valid: np.ndarray,  # valid = valid (1) - True for rings whose lock-in window is usable, shape (N,) - type bool ndarray
        invalid: np.ndarray,  # invalid = invalid (1) - True for rings whose conditioner flagged this block's samples, shape (N,) - type bool ndarray
    ) -> None:  # return = None - stores the offsets on the core and runs the wrapped supervisor - type None
        ctl, ukf = self.ctl, self.ukf
        ctl.dark_offset = ukf.offset.copy()
        ctl.dark_active = ukf.active.copy()
        # the supervisor sees y0 - offset, floored at zero.
        corrected = np.maximum(y0 - ukf.offset, 0.0)
        self.supervise(z1, corrected, valid, invalid)


# replace the core's filter with the stable dark-offset filter and route the lock-in, correction and supervisor through it.
def assembly_dark_current_estimator(
    core: FaithfulCore,  # core = adapter (mixed units) - shipped adapter whose inner fade core is modified - type FaithfulCore
) -> FaithfulCore:  # return = core (mixed units) - the same adapter with the dark-offset filter installed - type FaithfulCore
    ctl = core.ctl
    source = ctl.ukf
    # the new filter takes the old filter's lineshape, modulation and current DC scales.
    ukf = StableDarkCurrentUKF(ctl.cp, source.hwhm, source.mod, source.packing_view_dc_scale.copy(),
                               partial(_helper_applied_heater_power, ctl))
    ctl.ukf = ukf
    hooks = DarkCurrentHooks(ctl, ukf)
    # the core calls these attributes by name, so the hooks replace them on the instances.
    ctl.lockin.physics_demodulate_lockin_tones = hooks.helper_record_lockin_harmonics
    # a second-arm core also applies its scale prior around the filter correction.
    if hasattr(ctl, "arm2"):
        ukf.solver_correct_ring_states = hooks.helper_correct_with_scale_prior
    ctl._helper_supervise = hooks.helper_supervise_with_offset
    return core
