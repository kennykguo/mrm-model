# Optical index, dispersion and band-edge absorption of silicon.
from __future__ import annotations

from numpy.typing import ArrayLike

import math

import numpy as np

from mrm.material_properties.source import (
    helper_material_array,
    validation_material_range,
    helper_material_coefficients,
    packing_material_value,
    helper_wavelength_microns,
)


# Evaluate equation 22 of Li (1980) and its derivatives with respect to temperature and wavelength.
# u = n^2 = eps(T) + L(T) A(T) / lam^2, L = exp(-3 dLL(T)).
# returns n, dn/dT, d2n/dT2, dn/dlam (per um).
def physics_li_index_derivatives(
    lam_um: ArrayLike,  # lam_um = wavelength (um) - vacuum wavelength in the units of the published coefficients, broadcast over the supplied physical conditions - type ArrayLike
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
) -> tuple[
    float | np.ndarray,  # return[0] = index (1) - Li phase index, broadcast over the supplied physical conditions - type float | np.ndarray
    float | np.ndarray,  # return[1] = slope (1/K) - temperature derivative at fixed wavelength, broadcast over the supplied physical conditions - type float | np.ndarray
    float | np.ndarray,  # return[2] = curvature (1/K²) - second temperature derivative at fixed wavelength, broadcast over the supplied physical conditions - type float | np.ndarray
    float | np.ndarray,  # return[3] = dispersion (1/um) - wavelength derivative at fixed temperature, broadcast over the supplied physical conditions - type float | np.ndarray
]:
    coefficients = helper_material_coefficients("si_index_li1980")
    e0, e1, e2, e3 = coefficients["e"]
    a0, a1, a2 = coefficients["A"]
    d0, d1, d2, d3 = coefficients["dLL"]
    temperature_k = helper_material_array(t_k)
    lam_um = helper_material_array(lam_um)
    # The temperature polynomial gives the wavelength-independent part of the silicon permittivity.
    permittivity = e0 + e1 * temperature_k + e2 * temperature_k**2 + e3 * temperature_k**3
    # At fixed wavelength this derivative measures the change in background permittivity per kelvin.
    permittivity_t = e1 + 2 * e2 * temperature_k + 3 * e3 * temperature_k**2
    # The curvature follows by differentiating the cubic a second time.
    permittivity_tt = 2 * e2 + 6 * e3 * temperature_k
    # The remaining dispersion term has a temperature-dependent oscillator strength.
    oscillator = a0 + a1 * temperature_k + a2 * temperature_k**2
    # Differentiating the quadratic gives its contribution to the first temperature derivative.
    oscillator_t = a1 + 2 * a2 * temperature_k
    # Only the quadratic coefficient contributes to the second temperature derivative.
    oscillator_tt = 2 * a2
    # The fit uses the measured expansion relative to its reference length.
    relative_length = d0 + d1 * temperature_k + d2 * temperature_k**2 + d3 * temperature_k**3
    # The first derivative of the length polynomial supplies the change of the density correction per kelvin.
    relative_length_t = d1 + 2 * d2 * temperature_k + 3 * d3 * temperature_k**2
    # Its second derivative supplies the curvature of that correction.
    relative_length_tt = 2 * d2 + 6 * d3 * temperature_k
    # Expanding in three dimensions reduces density by the exponential of minus three times the relative length change.
    density_factor = np.exp(-3.0 * relative_length)
    # By the chain rule through relative length, the density derivative is minus three times the length slope times the density factor.
    density_factor_t = -3.0 * relative_length_t * density_factor
    # The second derivative has one term from the length curvature and one from the first derivative squared.
    density_factor_tt = (9.0 * relative_length_t**2 - 3.0 * relative_length_tt) * density_factor
    # The dispersive contribution to permittivity falls as inverse vacuum wavelength squared, in the source's micrometres.
    inverse_wavelength_squared = 1.0 / lam_um**2
    # Li's law adds the density-corrected oscillator term to the background permittivity to obtain the square of the phase index.
    index_squared = permittivity + density_factor * oscillator * inverse_wavelength_squared
    # Differentiate both factors in the density-times-oscillator product at fixed vacuum wavelength.
    index_squared_t = permittivity_t + (density_factor_t * oscillator + density_factor * oscillator_t) * inverse_wavelength_squared
    # The second product derivative includes twice the product of their first derivatives.
    index_squared_tt = permittivity_tt + (density_factor_tt * oscillator + 2 * density_factor_t * oscillator_t + density_factor * oscillator_tt) * inverse_wavelength_squared
    # The transparent material uses the positive square root of the permittivity for its phase index.
    index = np.sqrt(index_squared)
    # Since permittivity is index squared, its first derivative equals twice the index times its slope.
    index_t = index_squared_t / (2 * index)
    # Its second derivative includes twice the squared index slope. Subtract that term to isolate the curvature.
    index_tt = (index_squared_tt - 2 * index_t**2) / (2 * index)
    # At fixed temperature only inverse wavelength squared varies. Differentiating the square root gives the slope per micrometre.
    dispersion = -density_factor * oscillator / (lam_um**3 * index)
    return (
        index,
        index_t,
        index_tt,
        dispersion,
    )


# Frey 2006 Table 5 Sellmeier, n and dn/dlam (per um).
def physics_frey_index_dispersion(
    lam_um: ArrayLike,  # lam_um = wavelength (um) - vacuum wavelength in the units of the published coefficients, broadcast over the supplied physical conditions - type ArrayLike
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
) -> tuple[
    float | np.ndarray,  # return[0] = index (1) - Frey absolute vacuum phase index, broadcast over the supplied physical conditions - type float | np.ndarray
    float | np.ndarray,  # return[1] = dispersion (1/um) - derivative with respect to vacuum wavelength at fixed temperature, broadcast over the supplied physical conditions - type float | np.ndarray
]:
    coefficients = helper_material_coefficients("si_index_frey2006")
    lam_um, t_k = helper_material_array(lam_um), helper_material_array(t_k)
    # The Sellmeier law uses squared vacuum wavelengths in micrometres for the light and each resonance pole.
    wavelength_squared = lam_um**2
    index_squared = 1.0
    squared_index_slope = 0.0
    # Frey's fit contains three oscillators whose strengths and resonance wavelengths depend on temperature.
    for strength_key, pole_key in (("S1", "lam1"), ("S2", "lam2"), ("S3", "lam3")):
        # The first polynomial gives this oscillator's strength at the requested temperature.
        strength = sum(coefficient * t_k**power for power, coefficient in enumerate(coefficients[strength_key]))
        # The second gives its resonance wavelength in micrometres.
        pole_wavelength = sum(coefficient * t_k**power for power, coefficient in enumerate(coefficients[pole_key]))
        # Subtract the squared pole wavelength from the squared probe wavelength for the Sellmeier denominator.
        distance_to_pole = wavelength_squared - pole_wavelength**2
        # Add this pole's contribution to the dielectric permittivity, which equals the phase index squared.
        index_squared = index_squared + strength * wavelength_squared / distance_to_pole
        # Differentiate that same rational term with respect to wavelength while holding temperature and pole coefficients fixed.
        squared_index_slope = squared_index_slope + strength * (-2.0 * lam_um * pole_wavelength**2) / distance_to_pole**2
    # Use the positive real index for transparent silicon.
    index = np.sqrt(index_squared)
    # Convert the derivative of index squared to the derivative of index by dividing by twice the index.
    return (
        index,
        squared_index_slope / (2 * index),
    )


# This independent reference uses H. H. Li, Journal of Physical and Chemical Reference Data 9, 561 (1980), equation 22.
# Valid 1.2-14 um, 100-750 K.
# +/-2e-3 absolute, dn/dT +/-0.15e-4 /K.
# the printed dL/L293 constant '-0.071' is read as -0.071 % = -7.1e-4 (verification log, row 2).
# the 293-1600 K branch is used throughout.
# it reproduces Li Table 1 at 250 K to 1e-4.
# Li's level appears air-referenced.
# The operating model anchors the phase index to Frey’s independent vacuum measurements.
def physics_li_silicon_index(
    lam_m: ArrayLike,  # lam_m = wavelength (m) - vacuum wavelength of the incident light, broadcast over the supplied physical conditions - type ArrayLike
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
) -> (
    float | np.ndarray  # return = index (1) - phase refractive index on the reference scale of this calculation, broadcast over the supplied physical conditions - type float | np.ndarray
):
    lam = helper_wavelength_microns(lam_m, "n_si_li1980", 1.2, 14.0)
    temperature_k = helper_material_array(t_k)
    validation_material_range("n_si_li1980", temperature_k, 100.0, 750.0, "K")
    return packing_material_value(physics_li_index_derivatives(lam, temperature_k)[0])


# Si index, Frey, Leviton, Madison, Proc.
# SPIE 6273, 62732J (2006), Table 5 (printed).
# Absolute (vacuum).
# Valid 1.1-5.6 um and 20-300 K ONLY — the T polynomials diverge near 320 K, so this raises above 300 K.
# +/-1e-4 absolute.
# Reproduces Table 2 — 3.50616 at 1.3 um, 295 K.
def physics_frey_silicon_index(
    lam_m: ArrayLike,  # lam_m = wavelength (m) - vacuum wavelength of the incident light, broadcast over the supplied physical conditions - type ArrayLike
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
) -> (
    float | np.ndarray  # return = index (1) - phase refractive index on the reference scale of this calculation, broadcast over the supplied physical conditions - type float | np.ndarray
):
    lam = helper_wavelength_microns(lam_m, "n_si_frey2006", 1.1, 5.6)
    temperature_k = helper_material_array(t_k)
    # Frey's temperature polynomials are supported only between 20 and 300 K and diverge soon above that interval.
    if not np.all(np.isfinite(temperature_k)) or np.any(temperature_k > 300.0) or np.any(temperature_k < 20.0):
        # Extrapolating that polynomial would give a misleading absolute index.
        raise ValueError("Frey 2006 Sellmeier is valid only for 20-300 K (it diverges near 320 K)")
    return packing_material_value(physics_frey_index_dispersion(lam, temperature_k)[0])


# absolute-level offset n_Frey(lam, 295 K) - n_Li(lam, 295 K) (derived) — +4.62e-3 at 1260 nm, +4.085e-3 at 1310 nm, +3.67e-3 at 1360 nm.
# About 0.9e-3 of it is the air/vacuum convention (verification log, row 5).
def physics_silicon_index_offset(
    lam_m: ArrayLike,  # lam_m = wavelength (m) - vacuum wavelength of the incident light, broadcast over the supplied physical conditions - type ArrayLike
) -> (
    float | np.ndarray  # return = offset (1) - Frey vacuum index minus Li index at the reference temperature, broadcast over the supplied physical conditions - type float | np.ndarray
):
    lam = helper_wavelength_microns(lam_m, "si_index_offset_frey", 1.2, 5.6)
    reference_k = helper_material_coefficients("si_index_recommended")["t_level_k"]
    # Subtract the two published phase indices at the same temperature to isolate the wavelength-dependent level correction.
    return packing_material_value(physics_frey_index_dispersion(lam, reference_k)[0] - physics_li_index_derivatives(lam, reference_k)[0])


# Calculate the silicon phase index used by the model.
# input - lam_m = lambda (m) - vacuum wavelength
# input - t_k = T (K) - material temperature
# output - return = n_Si(lambda,T) (1) - refractive index
# use Li 1980 temperature dependence with the Frey 2006 absolute-level correction.
# the correction is n_Frey(lambda,295 K)-n_Li(lambda,295 K).
# the recommended design range is 1.26-1.36 um and 250-400 K.
# at 1310 nm and 300 K, the corrected index is 3.50570 with about +/-5e-4 uncertainty.
# Franta 2017 gives 3.50555, and the Li level is about 4.1e-3 lower.
def physics_silicon_index(
    lam_m: ArrayLike,  # lam_m = wavelength (m) - vacuum wavelength of the incident light, broadcast over the supplied physical conditions - type ArrayLike
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
) -> (
    float | np.ndarray  # return = index (1) - phase refractive index on the reference scale of this calculation, broadcast over the supplied physical conditions - type float | np.ndarray
):
    wavelength_um = helper_wavelength_microns(lam_m, "silicon index", 1.26, 1.36)
    temperature_k = helper_material_array(t_k)
    validation_material_range("silicon index", temperature_k, 250.0, 400.0, "K")
    reference_k = helper_material_coefficients("si_index_recommended")["t_level_k"]
    # Keep Li's temperature dependence and anchor the absolute index to Frey's vacuum measurement at 295 K.
    at_temperature = physics_li_index_derivatives(wavelength_um, temperature_k)[0]
    at_reference = physics_li_index_derivatives(wavelength_um, reference_k)[0]
    vacuum_reference = physics_frey_index_dispersion(wavelength_um, reference_k)[0]
    # Adding the vacuum reference and removing the Li reference changes the absolute level without changing Li's temperature dependence.
    return packing_material_value((at_temperature + vacuum_reference - at_reference))


# compute the analytic temperature derivative of the silicon index.
# input - lam_m = lambda (m) - vacuum wavelength
# input - t_k = T (K) - material temperature
# output - return = dn_Si/dT (1/K) - silicon thermo-optic coefficient
# both index levels share Li 1980 temperature dependence.
# at 1310 nm, the coefficient rises from 1.861e-4 at 273.15 K to 2.179e-4 at 400 K.
# at 300 K it is 1.938e-4, consistent with the Frey 2006 printed value of 1.94e-4.
# recommended uncertainty is +/-0.07e-4 at 300 K and +/-0.10e-4 at 375 K.
# the checked model range is 1.2-14 um and 100-750 K.
def physics_silicon_thermo_optic_slope(
    lam_m: ArrayLike,  # lam_m = wavelength (m) - vacuum wavelength of the incident light, broadcast over the supplied physical conditions - type ArrayLike
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
) -> (
    float | np.ndarray  # return = slope (1/K) - phase index change per kelvin at fixed wavelength, broadcast over the supplied physical conditions - type float | np.ndarray
):
    lam = helper_wavelength_microns(lam_m, "dn_dt_si_per_k", 1.2, 14.0)
    temperature_k = helper_material_array(t_k)
    validation_material_range("dn_dt_si_per_k", temperature_k, 100.0, 750.0, "K")
    return packing_material_value(physics_li_index_derivatives(lam, temperature_k)[1])


# second T-derivative of the Si index, 1/K^2 (analytic, Li 1980. derived). 2.78e-7 at 300 K and 2.22e-7 at 375 K (1310 nm).
# Sources span 1.7-2.8e-7 (Franta 1.88e-7, Cocorullo 2.58e-7 at 300 K).
def physics_silicon_thermo_optic_curvature(
    lam_m: ArrayLike,  # lam_m = wavelength (m) - vacuum wavelength of the incident light, broadcast over the supplied physical conditions - type ArrayLike
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
) -> (
    float | np.ndarray  # return = curvature (1/K²) - change in thermo-optic slope per kelvin at fixed wavelength, broadcast over the supplied physical conditions - type float | np.ndarray
):
    lam = helper_wavelength_microns(lam_m, "d2n_dt2_si_per_k2", 1.2, 14.0)
    temperature_k = helper_material_array(t_k)
    validation_material_range("d2n_dt2_si_per_k2", temperature_k, 100.0, 750.0, "K")
    return packing_material_value(physics_li_index_derivatives(lam, temperature_k)[2])


# a 1-sigma-like uncertainty of Si dn/dT at 1310 nm, 1/K — 0.07e-4 at 300 K, rising linearly to 0.10e-4 at 375 K.
# it is held at 0.07e-4 below 300 K.
# derived from the spread of the sources (materials notes, section 2.3, 'dn/dT at 1310 nm — every source side by side').
def physics_silicon_slope_uncertainty(
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
) -> (
    float | np.ndarray  # return = spread (1/K) - estimated uncertainty of the silicon thermo-optic slope near 1310 nm, broadcast over the supplied physical conditions - type float | np.ndarray
):
    coefficients = helper_material_coefficients("si_dn_dt")
    temperature_k = helper_material_array(t_k)
    # Interpolate the cited spread between 300 and 375 K. Use the 300 K floor below that range.
    uncertainty = coefficients["sigma_300K"] + (coefficients["sigma_375K"] - coefficients["sigma_300K"]) / 75.0 * np.maximum(temperature_k - 300.0, 0.0)
    return packing_material_value(uncertainty)


# normalized slope of Si dn/dT, beta = (d2n/dT2)/(dn/dT), 1/K (derived, Li 1980) — 1.434e-3 at 1310 nm, 300 K.
# this is the material part of the gain-schedule shape dlambda/dT(T) = s0 [1 + beta (T - T0)] (relation R1, mrm.params.relations).
# Range across sources 1.0e-3 (Franta 2017) to 1.45e-3 (Li).
# Souza 2018 gives 1.33e-3 (`data()['si_dn_dt_slope']`).
def physics_relative_silicon_slope_change(
    lam_m: ArrayLike,  # lam_m = wavelength (m) - vacuum wavelength of the incident light, broadcast over the supplied physical conditions - type ArrayLike
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
) -> (
    float | np.ndarray  # return = beta (1/K) - change of thermo-optic slope per kelvin divided by the local slope, broadcast over the supplied physical conditions - type float | np.ndarray
):
    # At fixed wavelength divide the second temperature derivative by the first for the fractional change in tuning slope.
    return packing_material_value(helper_material_array(physics_silicon_thermo_optic_curvature(lam_m, t_k)) / helper_material_array(physics_silicon_thermo_optic_slope(lam_m, t_k)))


# material dispersion dn/dlam of Si, 1/m (analytic derivative of the same index model as `n_si`).
# Recommended level — -0.1407 /um at 1310 nm, 300 K (Franta about -0.141 /um. Li -0.131 /um).
# at 1.3 um, 295 K it gives -0.1439 /um (n_g 3.693).
# Frey's Table 3 prints -0.148 /um there (n_g 3.699), inside the +/-0.02 n_g band.
def physics_silicon_dispersion(
    lam_m: ArrayLike,  # lam_m = wavelength (m) - vacuum wavelength of the incident light, broadcast over the supplied physical conditions - type ArrayLike
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
) -> (
    float | np.ndarray  # return = dispersion (1/m) - change in phase refractive index per metre of vacuum wavelength at fixed temperature, broadcast over the supplied physical conditions - type float | np.ndarray
):
    wavelength_um = helper_wavelength_microns(lam_m, "silicon dispersion", 1.26, 1.36)
    temperature_k = helper_material_array(t_k)
    validation_material_range("silicon dispersion", temperature_k, 250.0, 400.0, "K")
    reference_k = helper_material_coefficients("si_index_recommended")["t_level_k"]
    # Keep Li's temperature dependence and anchor the absolute wavelength derivative to Frey's vacuum measurement at 295 K.
    at_temperature = physics_li_index_derivatives(wavelength_um, temperature_k)[3]
    at_reference = physics_li_index_derivatives(wavelength_um, reference_k)[3]
    vacuum_reference = physics_frey_index_dispersion(wavelength_um, reference_k)[1]
    # Apply the wavelength derivative of the absolute level correction, then convert the slope per micrometre to the slope per metre.
    return packing_material_value((at_temperature + vacuum_reference - at_reference) * 1e6)


# compute the material group index from the same model as n_si.
# input - lam_m = lambda (m) - vacuum wavelength
# input - t_k = T (K) - material temperature
# output - return = n_g,Si (1), with n_g = n-lambda*dn/dlambda
# at 1310 nm and 300 K, the corrected value is 3.690 with about +/-0.02 uncertainty.
# the Li level gives 3.674.
def physics_silicon_group_index(
    lam_m: ArrayLike,  # lam_m = wavelength (m) - vacuum wavelength of the incident light, broadcast over the supplied physical conditions - type ArrayLike
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
) -> (
    float | np.ndarray  # return = group index (1) - vacuum light speed divided by the group velocity of light in this material, broadcast over the supplied physical conditions - type float | np.ndarray
):
    lam = helper_material_array(lam_m)
    # Group index is phase index minus wavelength times its derivative at fixed temperature on the same vacuum scale.
    return packing_material_value(helper_material_array(physics_silicon_index(lam_m, t_k)) - lam * helper_material_array(physics_silicon_dispersion(lam_m, t_k)))


# Si dn/dT at 1523 nm, Cocorullo, Della Corte, Rendina, APL 74, 3338 (1999) (printed formula) — 1.855e-4 at 300 K.
# Valid 300-550 K, 1523 nm only.
# Cross-check.
# the textbook's 1.86e-4 is this value.
def physics_silicon_slope_at_1523_nm(
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
) -> (
    float | np.ndarray  # return = slope (1/K) - phase index change per kelvin at fixed wavelength, broadcast over the supplied physical conditions - type float | np.ndarray
):
    polynomial = helper_material_coefficients("si_dn_dt_cocorullo1523")["a"]
    temperature_k = helper_material_array(t_k)
    validation_material_range("dn_dt_si_cocorullo1523_per_k", temperature_k, 300.0, 550.0, "K")
    # Evaluate the measured 1523 nm temperature polynomial to cross-check the thermo-optic slope.
    return packing_material_value(polynomial[0] + polynomial[1] * temperature_k + polynomial[2] * temperature_k**2)


# band-to-band absorption of Si at 300 K, 1/m (Green 2008 k, printed. alpha = 4 pi k / lam, inferred).
# Log-linear interpolation between the two printed points — 2.7e-3 /m (2.7e-5 /cm) at 1310 nm and 3.6e-2 /m at 1260 nm.
# Negligible against the ring loss.
# the ring's absorption comes from free carriers and defects.
def physics_silicon_band_absorption(
    lam_m: ArrayLike,  # lam_m = wavelength (m) - vacuum wavelength of the incident light, broadcast over the supplied physical conditions - type ArrayLike
) -> (
    float | np.ndarray  # return = absorption (1/m) - fractional power attenuation per metre from the band-edge absorption at 300 K, broadcast over the supplied physical conditions - type float | np.ndarray
):
    coefficients = helper_material_coefficients("si_absorption_band")
    lam = helper_wavelength_microns(lam_m, "alpha_band_si_per_m", 1.26, 1.31)
    # The imaginary part of the index gives power attenuation as 4*pi*k divided by the vacuum wavelength at 1260 nm.
    blue_absorption = 4 * math.pi * coefficients["k_1260nm"] / 1.26e-6
    # Use the independent loss datum at 1310 nm as the other end of the interpolation.
    red_absorption = 4 * math.pi * coefficients["k_1310nm"] / 1.31e-6
    # Express the probe position as a fraction of the 50 nm interval between those two measurements.
    fraction = (lam - 1.26) / 0.05
    # The absorption varies by orders of magnitude, so interpolate its logarithm before returning power loss per metre.
    return packing_material_value(np.exp(np.log(blue_absorption) + fraction * (np.log(red_absorption) - np.log(blue_absorption))))
