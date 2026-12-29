# Responsivity and temperature-dependent dark current in a germanium detector.
from __future__ import annotations

from numpy.typing import ArrayLike

import numpy as np

from mrm.material_properties.source import (
    HC_EV_UM,
    K_B_EV,
    helper_material_array,
    validation_material_range,
    helper_material_coefficients,
    helper_material_corner,
    packing_material_value,
)


# germanium photodiode
# quantum-limited responsivity eta lam / (hc/q), A/W (derived) — 1.0566 A/W at 1310 nm and eta = 1.
# Lightmatter LIGHTMATTER_2025 — 0.88-1.04 A/W over 500 devices, 0.9 A/W printed worst case.
def physics_detector_quantum_limit(
    lam_m: ArrayLike,  # lam_m = wavelength (m) - vacuum wavelength of the incident light, broadcast over the supplied physical conditions - type ArrayLike
    eta: ArrayLike = 1.0,  # eta = efficiency (1) - fraction of incident photons collected as electron-hole pairs, broadcast over the supplied physical conditions - type ArrayLike
) -> (
    float | np.ndarray  # return = responsivity (A/W) - photocurrent per optical watt at the stated quantum efficiency, broadcast over the supplied physical conditions - type float | np.ndarray
):
    # Each collected photon contributes one electron charge. Divide quantum efficiency by photon energy in eV to obtain A/W.
    return packing_material_value(helper_material_array(eta) * helper_material_array(lam_m) * 1e6 / HC_EV_UM)


# Ge PD responsivity at temperature T, A/W — r0 (1 + tc (T - T0)).
# at 1310 nm absorption is far above Ge's
# direct edge, so the model is constant (tc = 0) with an assumed +/-3 % over 0-105 C (tc within +/-3.75e-4 /K).
# no 1310 nm measurement was found (materials notes, section 10, 'Germanium photodiode at 1310 nm').
def physics_germanium_responsivity(
    r0_a_per_w: ArrayLike,  # r0_a_per_w = responsivity (A/W) - current per optical watt at the reference temperature, broadcast over the supplied physical conditions - type ArrayLike
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
    t0_k: ArrayLike = 298.15,  # t0_k = reference (K) - temperature at which the input property was measured, broadcast over the supplied physical conditions - type ArrayLike
    tc_per_k: ArrayLike = 0.0,  # tc_per_k = slope (1/K) - fractional responsivity change per kelvin, broadcast over the supplied physical conditions - type ArrayLike
) -> (
    float | np.ndarray  # return = responsivity (A/W) - photocurrent per incident optical watt at the operating temperature, broadcast over the supplied physical conditions - type float | np.ndarray
):
    # Scale the reference responsivity by one plus its fractional temperature coefficient times the operating temperature rise.
    return packing_material_value(helper_material_array(r0_a_per_w) * (1.0 + helper_material_array(tc_per_k) * (helper_material_array(t_k) - helper_material_array(t0_k))))


GE_PD_DARK_I0_A_RANGE = tuple(helper_material_coefficients("ge_pd_dark_current")["i_d0_a_range_25C"])


# dark-current activation energy, eV — nominal 0.37, range 0.35-0.38 (Colace 2008 x1.6 per 10 C, Koester 2006 x10 to 85 C. inferred), corner 'stress' = 0.5 eV (Balbi 2009, x1.9 per 10 C. verification log, row 23).
def physics_dark_current_activation_energy(
    corner: str = 'nominal',  # corner = corner (1) - nominal value or an uncertainty endpoint listed in the source record - type str scalar
) -> (
    float  # return = energy (eV) - inferred activation energy of germanium dark current - type float scalar
):
    # The detector measurements constrain activation energy to a range; the corner chooses a value within that study.
    return helper_material_corner(helper_material_coefficients("ge_pd_dark_current")["ea_ev"], corner)


# compute photodiode current without incident light from an Arrhenius law.
# input - i0_a = I_0 (A) - dark current at the reference temperature
# input - t_k = T (K) - photodiode temperature
# input - t0_k = T_0 (K) - reference temperature
# input - ea_ev = E_a (eV) - activation energy, default 0.37 eV
# output - return = I_dark(T) (A)
# I_dark = I_0*exp[-(E_a/k_B)*(1/T-1/T_0)], with k_B in eV/K.
# the nominal law gives about 11.2 times the 25 C current at 85 C and 21 times at 105 C.
# source data cover 25-85 C - the 105 C result is an extrapolation.
def physics_germanium_dark_current(
    i0_a: ArrayLike,  # i0_a = dark current (A) - reference dark current of the detector, broadcast over the supplied physical conditions - type ArrayLike
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
    t0_k: ArrayLike = 298.15,  # t0_k = reference (K) - temperature at which the input property was measured, broadcast over the supplied physical conditions - type ArrayLike
    ea_ev: ArrayLike | None = None,  # ea_ev = energy (eV) - activation energy, broadcast over the diode conditions, or the inferred nominal value when absent - type ArrayLike | None
) -> (
    float | np.ndarray  # return = current (A) - detector current in the absence of light, broadcast over the supplied physical conditions - type float | np.ndarray
):
    # Use the energy inferred from detector data unless the device supplies its own activation energy.
    activation_ev = physics_dark_current_activation_energy() if ea_ev is None else ea_ev
    temperature_k, reference_k = helper_material_array(t_k), helper_material_array(t0_k)
    # The Arrhenius exponent uses reciprocal absolute temperatures.
    if np.any(temperature_k <= 0) or np.any(reference_k <= 0):
        # A zero or negative kelvin reading cannot define the rate.
        raise ValueError("dark-current temperatures must be positive in kelvin")
    validation_material_range("germanium dark current", np.broadcast_arrays(temperature_k, reference_k), 298.15, 358.15, "K")
    # Subtract reciprocal temperatures so the exponential scales the measured current by exactly one at the reference temperature.
    return packing_material_value(helper_material_array(i0_a) * np.exp(-helper_material_array(activation_ev) / K_B_EV * (1.0 / temperature_k - 1.0 / reference_k)))
