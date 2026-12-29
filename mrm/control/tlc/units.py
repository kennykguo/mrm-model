"""Unit laws between the TLC core (GHz, heater power fraction u in [0, 1]) and mrm (pm, DAC and ADC codes).

The LIGHTMATTER_2026 heater is driven by a voltage DAC, so heater power goes as code squared at fixed resistance: u = (code / code_max)^2 and code = round(code_max sqrt(u)). The core asks for a power fraction, as it
did on the ECE496 plant, and this law makes that true on LIGHTMATTER_2026.

Detuning sign: the source's delta (GHz) grows with heating (``thermal_control/plant.py``: delta = unheated +
kappa T - laser), as mrm's detuning (resonance minus line, pm) does, so pm = +pm_per_ghz * GHz.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

C_M_PER_S = 299_792_458.0


@dataclass(frozen=True)
class HeaterLaw:
    """Power fraction <-> heater DAC code for a voltage-mode DAC (power proportional to code squared)."""
    code_min: int
    code_max: int

    # reject a code range that cannot map power fractions onto distinct DAC codes.
    def __post_init__(
        self: HeaterLaw,  # self = law (codes) - heater DAC code range of a voltage-mode DAC - type HeaterLaw
    ) -> None:  # return = None - raises ValueError unless 0 <= code_min < code_max - type None
        # u = (code / code_max)^2 needs a positive code_max and a nonempty range below it.
        if not 0 <= self.code_min < self.code_max:
            raise ValueError(f"HeaterLaw: need 0 <= code_min < code_max, got {self.code_min}, {self.code_max}")

    # smallest power fraction the DAC can reach, at code_min.
    @property
    def physics_min_power_fraction(
        self: HeaterLaw,  # self = law (codes) - heater DAC code range of a voltage-mode DAC - type HeaterLaw
    ) -> float:  # return = u_min (1) - heater power at code_min as a fraction of full-scale power - type float
        # voltage DAC - power goes as code squared, so u_min = (code_min / code_max)^2.
        return (self.code_min / self.code_max) ** 2

    # heater power fraction delivered by each DAC code.
    def physics_power_fraction_from_code(
        self: HeaterLaw,  # self = law (codes) - heater DAC code range of a voltage-mode DAC - type HeaterLaw
        code: np.ndarray,  # code = code (codes) - heater DAC codes, any shape - type int or float ndarray, any shape
    ) -> np.ndarray:  # return = u (1) - heater power as a fraction of full-scale power - type float64 ndarray, same shape as code
        # voltage DAC - power goes as code squared, so u = (code / code_max)^2.
        return (np.asarray(code, dtype=np.float64) / self.code_max) ** 2

    # nearest DAC code for each commanded power fraction, clamped to the code range.
    def physics_code_from_power_fraction(
        self: HeaterLaw,  # self = law (codes) - heater DAC code range of a voltage-mode DAC - type HeaterLaw
        u: np.ndarray,  # u = u (1) - commanded heater power fraction, NaN for heater off - type float ndarray, any shape
    ) -> np.ndarray:  # return = code (codes) - nearest DAC code in [code_min, code_max], NaN mapped to code_min - type int64 ndarray, same shape as u
        # u is the commanded power fraction - NaN becomes 0, so it ends at code_min (heater off).
        u = np.nan_to_num(np.asarray(u, dtype=np.float64), nan=0.0)
        # invert u = (code / code_max)^2 - code = round(code_max sqrt(u)) with u limited to [0, 1].
        code = np.rint(self.code_max * np.sqrt(np.clip(u, 0.0, 1.0)))
        # u below u_min rounds under code_min, so clamp the code to the DAC range.
        return np.clip(code, self.code_min, self.code_max).astype(np.int64)

    # mark commands outside the reachable power range [u_min, 1].
    def validation_power_fraction_unreachable(
        self: HeaterLaw,  # self = law (codes) - heater DAC code range of a voltage-mode DAC - type HeaterLaw
        u: np.ndarray,  # u = u (1) - commanded heater power fraction - type float ndarray, any shape
    ) -> np.ndarray:  # return = saturated (1) - True where u < u_min or u > 1 - type bool ndarray, same shape as u
        u = np.asarray(u, dtype=np.float64)
        # u_min is the power at code_min and 1 is full scale, so values outside saturate the DAC.
        return (u < self.physics_min_power_fraction) | (u > 1.0)

    # mark commands that quantize onto, or beyond, a DAC rail.
    def validation_code_at_rail(
        self: HeaterLaw,  # self = law (codes) - heater DAC code range of a voltage-mode DAC - type HeaterLaw
        u: np.ndarray,  # u = u (1) - commanded heater power fraction - type float ndarray, any shape
    ) -> np.ndarray:  # return = at_rail (1) - True where the nearest code is code_min or code_max - type bool ndarray, same shape as u
        code = self.physics_code_from_power_fraction(u)
        # rounding can put an in-range voltage request on the last code; clipping also puts out-of-range requests there.
        return (code <= self.code_min) | (code >= self.code_max)


# express monitor ADC codes as a fraction of full scale, the core's normalised PD level.
def helper_normalize_monitor_codes(
    codes: np.ndarray,  # codes = y (codes) - monitor ADC readings, any shape - type int or float ndarray, any shape
    full_scale_codes: int,  # full_scale_codes = y_fs (codes) - ADC full-scale reading - type int
) -> np.ndarray:  # return = level (1) - readings as a fraction of full scale - type float64 ndarray, same shape as codes
    # the core's PD level is y / y_fs.
    return np.asarray(codes, dtype=np.float64) / float(full_scale_codes)


# wavelength step of a 1 GHz frequency step at each laser line - lambda^2 / c (5.72 pm at 1310 nm).
def physics_pm_per_ghz(
    line_hz: np.ndarray,  # line_hz = f (Hz) - optical frequency of each laser line - type float ndarray, any shape
) -> np.ndarray:  # return = dlambda_df (pm/GHz) - wavelength change per GHz of frequency change - type float64 ndarray, same shape as line_hz
    # vacuum wavelength lambda = c / f in metres.
    lam_m = C_M_PER_S / np.asarray(line_hz, dtype=np.float64)
    # |dlambda/df| = lambda^2 / c in m/Hz, times 1e9 Hz/GHz and 1e12 pm/m.
    return lam_m ** 2 / C_M_PER_S * 1e9 * 1e12
