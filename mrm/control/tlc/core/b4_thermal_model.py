# Vendored from msilve160/ECE496_project@ae9556b, thermal_control/tlc/b4_thermal_model.py (Apache-2.0, see LICENSE).
# Changes from the source are listed in mrm/control/tlc/core/README.md.
"""Reduced-order thermal model (inside B4, also used by B7)."""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .params import N_RINGS


# reduced-order heater model - an instantaneous fast path plus first-order heat-sink and crosstalk lags.
class ThermalModel:
    # store the per-step decay of the heat-sink and crosstalk lags and start both lag states at zero.
    def __init__(
        self: ThermalModel,  # self = model (GHz) - reduced-order heater detuning model of the ring row - type ThermalModel
        ts: float,  # ts = T_s (s) - controller update period - type float
        tau_hs: float,  # tau_hs = tau_hs (s) - time constant of the slow heat-sink path - type float
        tau_x: float,  # tau_x = tau_x (s) - time constant of the neighbour crosstalk path - type float
        n: int = N_RINGS,  # n = N (1) - number of rings in the row - type int
    ) -> None:  # return = None - stores the decay factors and zero lag states on self - type None
        self.N = n
        # a = exp(-T_s/tau) is the one-step decay of a first-order lag sampled every T_s.
        self.a_hs = np.exp(-ts / tau_hs)
        self.a_x = np.exp(-ts / tau_x)
        # z_hs and z_x hold the lagged detuning shifts in GHz, zero before any heater input.
        self.z_hs = np.zeros(self.N)
        self.z_x = np.zeros(self.N)
        # gains stay unset until the calibration supplies them.
        self.gf = self.ghs = None
        self.gx = None

    # install the fast, heat-sink and crosstalk gains from the calibration.
    # axes - N = rings in the row
    def assembly_thermal_model_gains(
        self: ThermalModel,  # self = model (GHz) - reduced-order heater detuning model of the ring row - type ThermalModel
        gf: np.ndarray,  # gf = g_f (GHz) - fast self-heater detuning per unit command - type float ndarray, shape (N,)
        ghs: np.ndarray,  # ghs = g_hs (GHz) - heat-sink self-heater detuning per unit command - type float ndarray, shape (N,)
        gx: np.ndarray,  # gx = G_x (GHz) - detuning of ring i per unit command of heater j - type float ndarray, shape (N, N)
    ) -> None:  # return = None - stores the three gains on self - type None
        self.gf, self.ghs, self.gx = gf, ghs, gx

    # set both lag states to their steady values for a constant heater command.
    # axes - N = rings in the row
    def physics_settle_thermal_lags(
        self: ThermalModel,  # self = model (GHz) - reduced-order heater detuning model of the ring row - type ThermalModel
        u: np.ndarray,  # u = u (1) - constant heater command as a fraction of full-scale power - type float ndarray, shape (N,)
    ) -> None:  # return = None - stores the steady lag states z_hs and z_x on self - type None
        # a first-order lag at steady state equals its gain times the constant input - z_hs = g_hs * u.
        self.z_hs = self.ghs * u
        # crosstalk sums every heater's contribution - z_x = G_x @ u.
        self.z_x = self.gx @ u

    # advance both lags by one update period, then return the heater detuning at the end of the step.
    # axes - N = rings in the row
    def physics_advance_thermal_model(
        self: ThermalModel,  # self = model (GHz) - reduced-order heater detuning model of the ring row - type ThermalModel
        u_mean: np.ndarray,  # u_mean = u_bar (1) - heater command averaged over this step - type float ndarray, shape (N,)
        u_end: np.ndarray,  # u_end = u_end (1) - heater command held at the end of this step - type float ndarray, shape (N,)
    ) -> NDArray[np.float64]:  # return = h (GHz) - heater detuning shift of each ring at the end of the step - type float64 ndarray, shape (N,)
        # the slow lags see the step-mean command - z <- a*z + (1 - a)*g*u_bar for each lag.
        self.z_hs = self.a_hs * self.z_hs + (1 - self.a_hs) * self.ghs * u_mean
        # the crosstalk lag uses the same discrete update with the coupled input G_x @ u_bar.
        self.z_x = self.a_x * self.z_x + (1 - self.a_x) * (self.gx @ u_mean)
        # the fast path follows the end-of-step command, so the shift is read with u_end.
        return self.physics_heater_detuning(u_end)

    # heater detuning shift for the current lag states and an instantaneous fast-path command.
    # axes - N = rings in the row
    def physics_heater_detuning(
        self: ThermalModel,  # self = model (GHz) - reduced-order heater detuning model of the ring row - type ThermalModel
        u_end: np.ndarray,  # u_end = u_end (1) - heater command seen by the fast path - type float ndarray, shape (N,)
    ) -> NDArray[np.float64]:  # return = h (GHz) - heater detuning shift of each ring - type float64 ndarray, shape (N,)
        # the model treats the fast path as instantaneous, so h = g_f * u_end + z_hs + z_x.
        return self.gf * u_end + self.z_hs + self.z_x
