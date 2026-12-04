# Vendored from msilve160/ECE496_project@ae9556b, thermal_control/tlc/b10_calibration.py (Apache-2.0, see LICENSE).
# Changes from the source are listed in mrm/control/tlc/core/README.md.
"""B10 Calibration store + recursive least squares refinement."""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .optics import physics_data_averaged_drop, solver_drop_inflection
from .params import ControllerParams, PlantParams, assembly_coupling_matrix


class B10Calibration:
    """Stores the controller's model of the device and refines it during normal operation.

    The stored values are the nominal design values (what an offline characterisation would
    give). The plant may differ (heater_eff_scale, coupling_scale); B10 learns:
      * heater efficiency per ring, from the UKF's dither-gain state (scalar RLS, forgetting)
      * one thermal-coupling scale, from the lock-in response of each ring to its neighbours'
        dither tones (the dither is an independent excitation, so this is not biased by the loop)
    """

    # copy the nominal device values and start the learned efficiency and coupling scales at 1.
    def __init__(
        self: B10Calibration,  # self = calibration (mixed units) - nominal device model and its learned corrections - type B10Calibration
        pp: PlantParams,  # pp = plant (mixed units) - nominal plant values, using kappa, the lineshape, laser, heater and coupling fields - type PlantParams
        cp: ControllerParams,  # cp = settings (mixed units) - controller settings, using n_rings, rls_lambda and the learning bounds - type ControllerParams
    ) -> None:  # return = None - stores the nominal model, unit learned scales and empty RLS states on self - type None
        self.N = cp.n_rings
        self.pp, self.cp = pp, cp
        self.kappa = pp.kappa
        self.hwhm = np.array(pp.hwhm)
        self.depth = np.array(pp.depth)
        self.p_laser = np.array(pp.laser_power)
        # the unheated offsets and nominal coupling matrix come from the design values.
        self.mod = pp.mod_shift
        self.unheated = np.array(pp.unheated_offset, float)
        self.cnom = assembly_coupling_matrix(pp.coupling, n=self.N)
        self.eff = np.ones(self.N)          # learned heater efficiency scale
        self.cpl = 1.0                 # learned coupling scale
        # RLS states
        self._eff_P = np.full(self.N, 0.01)
        self._eff_x = np.ones(self.N)
        self._c_num = 0.0
        self._c_den = 0.0
        self.version = 0
        # the long-wavelength inflection of each ring's modulation-averaged lineshape.
        self.targets_raw = np.array([solver_drop_inflection(h, self.mod, +1) for h in self.hwhm])

    # ---- thermal model gains (GHz per unit command) -----------------------------------

    # Complex closed-loop factor of optical self heating at detuning `delta`.
    # d(delta) = d(delta_lin) / (1 - K L'(delta) * F(omega)), with K = kappa * R_sh * abs * P.
    # On the long-wavelength side (delta > 0) L' < 0, so self heating is negative feedback.
    # axes - N = rings in the row
    def physics_self_heating_factor(
        self: B10Calibration,  # self = calibration (mixed units) - nominal device model and its learned corrections - type B10Calibration
        delta: np.ndarray,  # delta = delta (GHz) - detuning of each ring from its laser - type float ndarray, shape (N,)
        omega: float = 0.0,  # omega = omega (rad/s) - angular frequency of the heater excitation, 0 for DC - type float
    ) -> NDArray[np.complex128]:  # return = S (1) - closed-loop self-heating factor of each ring - type complex128 ndarray, shape (N,)
        pp = self.pp
        eps = 1e-3
        # L'(delta) per GHz by a central difference with step eps = 1e-3 GHz.
        dl = (physics_data_averaged_drop(delta + eps, self.hwhm, self.mod) - physics_data_averaged_drop(delta - eps, self.hwhm, self.mod)) / (2 * eps)
        # k is K in GHz - kappa (GHz/K) times absorbed peak power abs * P (mW to W) times R_shf + R_shs (K/W).
        k = self.kappa * pp.abs_frac * self.p_laser * 1e-3 * (pp.r_shf + pp.r_shs)
        # wf is the fast path's share of the total self-heating resistance.
        wf = pp.r_shf / (pp.r_shf + pp.r_shs)
        # F(omega) = wf/(1 + j omega tau_shf) + (1 - wf)/(1 + j omega tau_shs), normalized to F(0) = 1.
        frq = wf / (1 + 1j * omega * pp.tau_shf) + (1 - wf) / (1 + 1j * omega * pp.tau_shs)
        # closed-loop factor 1 / (1 - K L' F).
        return 1.0 / (1.0 - k * dl * frq)

    # Fast / slow self gains (4,), crosstalk gain matrix (4,4), all in GHz per unit u.
    # axes - N = rings in the row
    def physics_thermal_model_gains(
        self: B10Calibration,  # self = calibration (mixed units) - nominal device model and its learned corrections - type B10Calibration
        targets: np.ndarray,  # targets = delta_t (GHz) - operating detuning of each ring - type float ndarray, shape (N,)
    ) -> tuple[
        NDArray[np.float64],  # gf = g_f (GHz) - fast self-heater detuning per unit command - type float64 ndarray, shape (N,)
        NDArray[np.float64],  # ghs = g_hs (GHz) - heat-sink self-heater detuning per unit command - type float64 ndarray, shape (N,)
        NDArray[np.float64],  # gx = G_x (GHz) - detuning of ring i per unit command of heater j - type float64 ndarray, shape (N, N)
    ]:
        pp = self.pp
        # sh is the DC self-heating factor at the operating detuning.
        sh = np.real(self.physics_self_heating_factor(targets))
        # base = kappa * P_max * eff, in GHz per (K/W) of thermal resistance.
        base = self.kappa * pp.p_heater_max * self.eff
        # g_f = base * R_hf * sh.
        gf = base * pp.r_hf * sh
        # g_hs = base * R_hs * sh.
        ghs = base * pp.r_hs * sh
        # G_x[i, j] = kappa P_max (R_hf + R_hs) * cpl * C_ij * eff_j * sh_i - heater j's DC self heating times the coupling to ring i.
        gx = (self.kappa * pp.p_heater_max * (pp.r_hf + pp.r_hs)) * self.cpl * self.cnom \
            * self.eff[None, :] * sh[:, None]
        # the thermal model takes all three gains together.
        return (
            gf,
            ghs,
            gx,
        )

    # Self DC gain far from resonance (no self heating), GHz per unit u (used by Acquire).
    # axes - N = rings in the row
    def physics_open_loop_dc_gain(
        self: B10Calibration,  # self = calibration (mixed units) - nominal device model and its learned corrections - type B10Calibration
    ) -> NDArray[np.float64]:  # return = g_0 (GHz) - DC detuning per unit heater command without self heating - type float64 ndarray, shape (N,)
        pp = self.pp
        # g_0 = kappa * P_max * (R_hf + R_hs) * eff.
        return self.kappa * pp.p_heater_max * (pp.r_hf + pp.r_hs) * self.eff

    # Complex response H[i, j] of ring i's detuning to heater j's tone j (GHz per unit u).
    # axes - N = rings in the row, which equals the number of tones
    def physics_dither_response(
        self: B10Calibration,  # self = calibration (mixed units) - nominal device model and its learned corrections - type B10Calibration
        targets: np.ndarray,  # targets = delta_t (GHz) - operating detuning of each ring - type float ndarray, shape (N,)
        tones: np.ndarray | tuple,  # tones = f (Hz) - dither frequency applied by each heater - type float ndarray or tuple of float, length N
        delay: float,  # delay = tau_d (s) - delay of the applied dither behind its sample times - type float
    ) -> NDArray[np.complex128]:  # return = H (GHz) - complex detuning of ring i per unit command of tone j - type complex128 ndarray, shape (N, N)
        pp = self.pp
        h = np.zeros((self.N, self.N), complex)      # h is the response matrix H
        # each tone excites its own heater j, so fill column j.
        for j, f in enumerate(tones):
            w = 2 * np.pi * f                        # w is the tone angular frequency omega, rad/s
            # self-heating factor of every ring at this tone.
            sh = self.physics_self_heating_factor(targets, w)
            # the delay adds phase exp(-j omega tau_d).
            dly = np.exp(-1j * w * delay)
            # own response kappa P_max eff_j (R_hf/(1 + j omega tau_hf) + R_hs/(1 + j omega tau_hs)).
            own = self.kappa * pp.p_heater_max * self.eff[j] * (pp.r_hf / (1 + 1j * w * pp.tau_hf)
                                                               + pp.r_hs / (1 + 1j * w * pp.tau_hs))
            # H_jj is the own response with self heating and delay.
            h[j, j] = own * sh[j] * dly
            # every other ring sees heater j through the crosstalk lag.
            for i in range(self.N):
                # the diagonal is already set.
                if i != j:
                    # H_ij = kappa P_max (R_hf + R_hs) cpl C_ij eff_j / (1 + j omega tau_x) * sh_i * delay phase.
                    h[i, j] = (self.kappa * pp.p_heater_max * (pp.r_hf + pp.r_hs) * self.cpl * self.cnom[i, j]
                               * self.eff[j] / (1 + 1j * w * pp.tau_x)) * sh[i] * dly
        return h

    # ---- RLS refinement ----------------------------------------------------------------

    # Scalar RLS (random-constant model with forgetting) on the UKF's dither-gain estimate.
    # axes - N = rings in the row
    def solver_refine_heater_efficiency(
        self: B10Calibration,  # self = calibration (mixed units) - nominal device model and its learned corrections - type B10Calibration
        theta_obs: np.ndarray,  # theta_obs = theta (1) - observed dither gain relative to the current model - type float ndarray, shape (N,)
        ok: np.ndarray,  # ok = ok (1) - True for a ring whose observation may update its estimate - type bool ndarray, shape (N,)
    ) -> None:  # return = None - updates the efficiency estimates and their variances - type None
        lam = self.cp.rls_lambda
        # each ring's efficiency is an independent scalar estimate.
        for i in range(self.N):
            # a ring without a usable observation keeps its estimate.
            if not ok[i]:
                continue
            target = self.eff[i] * theta_obs[i]        # theta is relative to the current model
            # forgetting inflates the variance, then the unit-noise gain k = p / (p + 1) corrects the estimate.
            p = self._eff_P[i] / lam
            k = p / (p + 1.0)
            self._eff_x[i] += k * (target - self._eff_x[i])
            self._eff_P[i] = (1 - k) * p

    # Exponentially weighted least squares for the coupling scale: y ~ c * phi.
    # axes - M = neighbour pairs in this update
    def solver_accumulate_coupling_scale(
        self: B10Calibration,  # self = calibration (mixed units) - nominal device model and its learned corrections - type B10Calibration
        y: np.ndarray,  # y = y (FS) - measured cross-tone amplitudes - type float ndarray, shape (M,)
        phi: np.ndarray,  # phi = phi (FS) - cross-tone amplitudes predicted at the current coupling scale - type float ndarray, shape (M,)
        ok: bool,  # ok = ok (1) - the observations may update the sums - type bool
    ) -> None:  # return = None - updates the weighted sums of phi y and phi^2 - type None
        lam = self.cp.rls_lambda
        # an unusable update leaves the sums unchanged.
        if not ok:
            return
        # forget by lambda, then add sum(phi y) and sum(phi^2).
        self._c_num = lam * self._c_num + float(np.sum(phi * y))
        self._c_den = lam * self._c_den + float(np.sum(phi * phi))

    # Apply learned values (bounded) to the model. Returns True if anything changed.
    def helper_apply_learned_calibration(
        self: B10Calibration,  # self = calibration (mixed units) - nominal device model and its learned corrections - type B10Calibration
    ) -> bool:  # return = changed (1) - True if an efficiency moved by over 0.005 or the coupling scale by over 0.01 - type bool, a NumPy bool unless the coupling moved
        lo, hi = self.cp.eff_bounds
        new_eff = np.clip(self._eff_x, lo, hi)
        # a change below 0.005 does not count as a model change.
        changed = np.max(np.abs(new_eff - self.eff)) > 0.005
        self.eff = new_eff
        # the coupling scale needs a positive weighted sum of phi^2.
        if self._c_den > 0:
            # the least-squares fit c = sum(phi y) / sum(phi^2) scales the current coupling.
            c_hat = self.cpl * self._c_num / self._c_den
            lo, hi = self.cp.coupling_bounds
            c_new = float(np.clip(c_hat, lo, hi))
            # a move above 0.01 counts as a model change.
            if abs(c_new - self.cpl) > 0.01:
                changed = True
                # restart the accumulators relative to the new scale
                self._c_num *= self.cpl / c_new
            self.cpl = c_new
        # a changed model gets a new version number.
        if changed:
            self.version += 1
        return changed
