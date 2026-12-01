# Convert a change in vacuum wavelength to the frequency offset applied by a laser scenario.
from __future__ import annotations

from numba import njit

from mrm.units import C0


# Subtract the two optical frequencies without losing small shifts to cancellation.
@njit(cache=True, inline="always")
def physics_frequency_shift_hz(
    wavelength_m: float,  # wavelength_m = lambda (m) - positive starting vacuum wavelength - type float scalar
    change_m: float,  # change_m = delta_lambda (m) - signed change in wavelength with a positive final wavelength - type float scalar
) -> (
    float  # return = delta_f (Hz) - final frequency minus initial frequency, positive for a shift to shorter wavelength - type float scalar
):
    # delta_f = -c * delta_lambda / (lambda * (lambda + delta_lambda)), where C0 is light speed c (m/s), from f = c / lambda.
    return -C0 * change_m / (wavelength_m * (wavelength_m + change_m))
