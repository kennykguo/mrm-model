"""Thermal response to a power ramp at times short or long compared with a pole."""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


# Integrate the unit-gain thermal step response from a power ramp's onset to the requested time.
def physics_integrated_unit_step(
    time_s: ArrayLike,  # time_s = t (s) - elapsed time since onset, scalar or array broadcast against the time constants - type ArrayLike
    tau_s: ArrayLike,  # tau_s = tau (s) - positive finite relaxation times broadcast against the elapsed times - type ArrayLike
) -> (
    NDArray[np.float64]  # return = integral (s) - time integral of the unit thermal step with the broadcast input shape - type NDArray[np.float64]
):
    # Negative query times precede application of any power and have zero accumulated response.
    time, tau = np.broadcast_arrays(np.maximum(0.0, np.asarray(time_s, dtype=float)), np.asarray(tau_s, dtype=float))
    # The ratio y = t/tau is the elapsed number of thermal time constants.
    ratio = time / tau
    # Integrating 1-exp(-t/tau) gives t+tau*expm1(-y). These terms nearly cancel when t is short.
    integral = np.array(time + tau * np.expm1(-ratio))
    # For y below 0.001 the next omitted term of the series is below double-precision roundoff relative to the leading term.
    early = ratio < 1e-3
    # Evaluate the polynomial only at early times so powers of a large ratio never overflow.
    y = ratio[early]
    # Expand the integral as t*y*(1/2 - y/6 + y²/24 - y³/120 + y⁴/720).
    integral[early] = time[early] * y * (0.5 + y * (-1.0 / 6.0 + y * (1.0 / 24.0 + y * (-1.0 / 120.0 + y / 720.0))))
    return integral
