# Vendored from msilve160/ECE496_project@ae9556b, thermal_control/tlc/b7_pi.py (Apache-2.0, see LICENSE).
# Changes from the source are listed in mrm/control/tlc/core/README.md.
"""B7 PI fallback (also the baseline controller)."""
from __future__ import annotations

import numpy as np

from .params import ControllerParams


class PIController:
    """Per-ring PI on the lock-in slope error with back-calculation anti-windup.
    Used as the TLC fallback (B7) and as the baseline controller (App. C.3)."""

    # axes - N = rings.
    # store the gain normalisation and start the integrator and output at zero.
    def __init__(
        self: PIController,  # self = PI controller (mixed units) - per-ring integrator state and last output - type PIController
        cp: ControllerParams,  # cp = settings (mixed units) - controller settings supplying ring count, step time and PI gains - type ControllerParams
        dc_gain: np.ndarray,  # dc_gain = g (GHz) - detuning change per unit heater command of each ring, shape (N,) - type float ndarray
    ) -> None:  # return = None - the controller is initialized in place - type None
        self.N = cp.n_rings
        self.cp = cp
        self.g = dc_gain                     # GHz per unit u (for gain normalisation)
        self.integ = np.zeros(self.N)
        self.u = np.zeros(self.N)

    # axes - N = rings.
    # bumpless transfer - load the integrator and output with the command already applied.
    def helper_reset_integrator(
        self: PIController,  # self = PI controller (mixed units) - per-ring integrator state and last output - type PIController
        u: np.ndarray,  # u = u (1) - heater command of each ring as a fraction of full scale, shape (N,) - type float ndarray
    ) -> None:  # return = None - the integrator and output are set to u in place - type None
        self.integ = np.asarray(u, float).copy()
        self.u = self.integ.copy()

    # axes - N = rings.
    # advance the PI one control step on the detuning error and return the saturated command.
    def helper_pi_step(
        self: PIController,  # self = PI controller (mixed units) - per-ring integrator state and last output - type PIController
        err: np.ndarray,  # err = e (GHz) - detuning error of each ring, measured minus target, shape (N,) - type float ndarray
        valid: np.ndarray,  # valid = valid (1) - True for rings whose error is usable this step, shape (N,) - type bool ndarray
        hi: np.ndarray,  # hi = u_max (1) - upper limit on each ring's command, fraction of full scale, shape (N,) - type float ndarray
    ) -> np.ndarray:  # return = u (1) - heater command of each ring after this step, fraction of full scale, shape (N,) - type float ndarray
        cp = self.cp
        # divide by the GHz-per-u gain so kp and ki act in command units.
        kp = cp.pi_kp / self.g
        ki = cp.pi_ki / self.g
        e = np.where(valid, err, 0.0)
        u_un = self.integ - kp * e
        u_sat = np.clip(u_un, 0.0, hi)
        # integrate -ki*e and bleed back the saturation excess with time constant pi_tt (anti-windup).
        self.integ += cp.ts * (-ki * e) + (u_sat - u_un) * cp.ts / cp.pi_tt
        self.integ = np.where(valid, self.integ, self.u)     # freeze while invalid
        self.u = np.where(valid, u_sat, self.u)
        return self.u.copy()
