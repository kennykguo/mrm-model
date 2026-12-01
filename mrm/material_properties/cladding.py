# Optical indices and group velocities of oxide, cladding and silicon nitride.
from __future__ import annotations

from numpy.typing import ArrayLike

import numpy as np

from mrm.material_properties.source import (
    LAM_REF_M,
    helper_material_array,
    validation_material_range,
    helper_material_coefficients,
    packing_material_value,
    helper_wavelength_microns,
    io_material_data,
)


# Evaluate a transparent dielectric's Sellmeier phase index together with its analytic dispersion at fixed temperature.
def physics_dielectric_sellmeier_response(
    wavelength_um: ArrayLike,  # wavelength_um = wavelength (um) - vacuum wavelengths in the units of the tabulated poles, broadcast over probe wavelengths - type ArrayLike
    coefficients: dict,  # coefficients = fit (mixed units) - oscillator strengths and pole wavelengths in micrometres - type dict
) -> tuple[
    float | np.ndarray,  # return[0] = index (1) - phase refractive index on the source scale, broadcast over probe wavelengths - type float | np.ndarray
    float | np.ndarray,  # return[1] = dispersion (1/um) - change in phase index per unit wavelength at fixed temperature, same shape as the index - type float | np.ndarray
]:
    wavelength = helper_material_array(wavelength_um)
    # Each oscillator has a pole in squared vacuum wavelength, in the source's squared micrometres.
    wavelength_squared = wavelength**2
    permittivity = np.ones_like(wavelength)
    permittivity_slope = np.zeros_like(wavelength)
    # Sum all of the oscillator strengths and poles recorded by the same measurement.
    for strength, pole in zip(coefficients["B"], coefficients["C"], strict=True):
        # The dielectric susceptibility increases as the probe approaches this oscillator's resonance.
        denominator = wavelength_squared - pole**2
        # Each pole adds strength times the ratio of probe wavelength squared to its distance from the pole.
        permittivity = permittivity + strength * wavelength_squared / denominator
        # Differentiating this same ratio with the pole held fixed supplies its contribution per micrometre.
        permittivity_slope = permittivity_slope - 2.0 * strength * wavelength * pole**2 / denominator**2
    # Transparent materials use the positive square root of the dielectric permittivity.
    index = np.sqrt(permittivity)
    # The derivative of index squared equals twice the index times its wavelength slope.
    return (
        packing_material_value(index),
        packing_material_value(permittivity_slope / (2.0 * index)),
    )


# oxide and nitride
# fused silica index, Malitson, JOSA 55, 1205 (1965) (printed), air-referenced, 20 C, 0.21-3.71 um.
# 1.44680 at 1310 nm.
# material n_g 1.4616.
def physics_malitson_silica_index(
    lam_m: ArrayLike,  # lam_m = wavelength (m) - vacuum wavelength of the incident light, broadcast over the supplied physical conditions - type ArrayLike
) -> (
    float | np.ndarray  # return = index (1) - phase refractive index on the reference scale of this calculation, broadcast over the supplied physical conditions - type float | np.ndarray
):
    wavelength = helper_wavelength_microns(lam_m, "Malitson silica index", 0.21, 3.71)
    # Malitson's fused-silica measurements give the relative-to-air phase index at 20 °C.
    return physics_dielectric_sellmeier_response(wavelength, helper_material_coefficients("sio2_index_malitson"))[0]


_SIO2_KINDS = {"thermal": "thermal", "box": "thermal", "fused": "fused", "pecvd": "pecvd", "beol": "pecvd"}


# the SiO2 model behind a kind name — 'thermal' (also box), 'fused' or 'pecvd' (also beol).
def helper_oxide_process(
    kind: str,  # kind = process (1) - material identity or deposition process named in the source table - type str scalar
) -> (
    str  # return = process (1) - fabrication process used to look up oxide properties - type str scalar
):
    # Resolve layer names such as buried oxide to the oxide process that supplies their optical constants.
    try:
        # Use one coefficient set for every layer with the same oxide fabrication process.
        return _SIO2_KINDS[kind]
    except KeyError:
        # Unknown deposition processes have no measured optical constants in this table.
        raise ValueError(f"SiO2 kind must be one of {sorted(_SIO2_KINDS)} (got {kind!r})") from None


# thermo-optic coefficient of SiO2, 1/K — base + 2.4e-8 (T - 295 K).
# thermal/fused/box — base 8.45e-6 (Leviton & Frey, Corning 7980, 1.2-1.5 um, printed).
# pecvd/beol — 0.95e-5 (Arbabi & Goddard 2013, Elshaari 2016, printed).
# Slope from the 275-300 K rows (inferred).
# measured 30-310 K, the linear extension above 300 K is assumed.
# +/-15 %.
# worth < 1 pm/K on the ring.
def physics_oxide_thermo_optic_slope(
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
    kind: str = 'thermal',  # kind = process (1) - material identity or deposition process named in the source table - type str scalar
) -> (
    float | np.ndarray  # return = slope (1/K) - phase index change per kelvin at fixed wavelength, broadcast over the supplied physical conditions - type float | np.ndarray
):
    process = helper_oxide_process(kind)
    coefficients = helper_material_coefficients("sio2_dn_dt")
    temperature_k = helper_material_array(t_k)
    validation_material_range("dn_dt_sio2_per_k", temperature_k, 30.0, 400.0, "K")
    # Deposited oxide uses a different measured room-temperature slope from fused or thermal oxide.
    base = coefficients["base_295K_pecvd"] if process == "pecvd" else coefficients["base_295K_thermal"]
    # Apply the estimated slope of the thermo-optic coefficient relative to its reference temperature.
    return packing_material_value(base + coefficients["slope_per_k2"] * (temperature_k - coefficients["t0_k"]))


# SiO2 index on the absolute (vacuum) level, matching `n_si`.
# n(lam, T) = n_Malitson(lam) * n_air + [film offset] + integral_{295 K}^{T} dn/dT dT, with n_air = 1.00027
# (Malitson x n_air reproduces the absolute CHARMS index to 1e-5 at 295 K, derived).
# kinds — `fused`.
# `thermal` (= `box`) at the fused-silica level, 1.4472 at 1310 nm (the materials notes recommend 1.447, +/-3e-3).
# `pecvd` (= `beol`) shifted to 1.450 at 1310 nm, 295 K (+/-0.01, assumed spread).
# Film dispersion is taken as fused silica's.
def physics_oxide_index(
    lam_m: ArrayLike,  # lam_m = wavelength (m) - vacuum wavelength of the incident light, broadcast over the supplied physical conditions - type ArrayLike
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
    kind: str = 'thermal',  # kind = process (1) - material identity or deposition process named in the source table - type str scalar
) -> (
    float | np.ndarray  # return = index (1) - phase refractive index on the reference scale of this calculation, broadcast over the supplied physical conditions - type float | np.ndarray
):
    oxide_kind = helper_oxide_process(kind)
    lam = helper_wavelength_microns(lam_m, "n_sio2", 0.21, 3.71)
    temperature_k = helper_material_array(t_k)
    validation_material_range("n_sio2", temperature_k, 30.0, 400.0, "K")
    index_coefficients = helper_material_coefficients("sio2_index_malitson")
    thermal_coefficients = helper_material_coefficients("sio2_dn_dt")
    # Malitson's tabulated index is relative to air. Multiply by the reference air index to obtain the vacuum scale.
    index = helper_material_array(physics_malitson_silica_index(lam * 1e-6)) * index_coefficients["n_air"]
    # Deposited films have a measured reference index distinct from bulk fused silica.
    if oxide_kind == "pecvd":
        # Use the same vacuum conversion on the reference wavelength before applying the film offset.
        reference_index = float(physics_malitson_silica_index(LAM_REF_M)) * index_coefficients["n_air"]
        # Add the measured film-to-silica offset at 1310 nm and retain the assumed common dispersion.
        index = index + (helper_material_coefficients("sio2_index_films")["pecvd_level_1310nm"] - reference_index)
    # The reference thermo-optic slope depends on which oxide was deposited.
    base = thermal_coefficients["base_295K_pecvd"] if oxide_kind == "pecvd" else thermal_coefficients["base_295K_thermal"]
    # Integrate the slope starting at its calibration temperature.
    temperature_rise = temperature_k - thermal_coefficients["t0_k"]
    # A linearly changing thermo-optic coefficient contributes a linear plus one-half quadratic temperature term to the index.
    return packing_material_value(index + base * temperature_rise + 0.5 * thermal_coefficients["slope_per_k2"] * temperature_rise**2)


# material dispersion of SiO2, 1/m (analytic derivative of Malitson x n_air. all kinds share it).
def physics_oxide_dispersion(
    lam_m: ArrayLike,  # lam_m = wavelength (m) - vacuum wavelength of the incident light, broadcast over the supplied physical conditions - type ArrayLike
) -> (
    float | np.ndarray  # return = dispersion (1/m) - change in phase refractive index per metre of vacuum wavelength at fixed temperature, broadcast over the supplied physical conditions - type float | np.ndarray
):
    wavelength = helper_wavelength_microns(lam_m, "oxide dispersion", 0.21, 3.71)
    coefficients = helper_material_coefficients("sio2_index_malitson")
    # The base fit gives slope per micrometre on the air scale, shared by the oxide films.
    dispersion = physics_dielectric_sellmeier_response(wavelength, coefficients)[1]
    # Multiply by the refractive index of air for the vacuum scale and by one million for inverse metres.
    return packing_material_value(dispersion * coefficients["n_air"] * 1e6)


# material group index of SiO2 (derived) — 1.4621 for thermal oxide at 1310 nm, 300 K (Malitson alone — 1.4616).
def physics_oxide_group_index(
    lam_m: ArrayLike,  # lam_m = wavelength (m) - vacuum wavelength of the incident light, broadcast over the supplied physical conditions - type ArrayLike
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
    kind: str = 'thermal',  # kind = process (1) - material identity or deposition process named in the source table - type str scalar
) -> (
    float | np.ndarray  # return = group index (1) - vacuum light speed divided by the group velocity of light in this material, broadcast over the supplied physical conditions - type float | np.ndarray
):
    # Subtract wavelength times the index slope from the phase index to obtain the group index for this oxide process.
    return packing_material_value(helper_material_array(physics_oxide_index(lam_m, t_k, kind))
                           - helper_material_array(lam_m) * helper_material_array(physics_oxide_dispersion(lam_m)))


# LPCVD Si3N4 index, Luke et al., Opt.
# Lett. 40, 4823 (2015) (printed), 0.31-5.5 um, room temperature, +/-3e-3.
# 2.0031 at 1310 nm.
# only needed if a nitride layer sits in the mode.
def physics_nitride_index(
    lam_m: ArrayLike,  # lam_m = wavelength (m) - vacuum wavelength of the incident light, broadcast over the supplied physical conditions - type ArrayLike
) -> (
    float | np.ndarray  # return = index (1) - phase refractive index on the reference scale of this calculation, broadcast over the supplied physical conditions - type float | np.ndarray
):
    wavelength = helper_wavelength_microns(lam_m, "nitride index", 0.31, 5.5)
    # The first solution quantity is the phase index of the LPCVD nitride film measured by Luke et al.
    return physics_dielectric_sellmeier_response(wavelength, helper_material_coefficients("si3n4_index_luke"))[0]


# material dispersion of LPCVD Si3N4 (Luke 2015), 1/m (analytic).
def physics_nitride_dispersion(
    lam_m: ArrayLike,  # lam_m = wavelength (m) - vacuum wavelength of the incident light, broadcast over the supplied physical conditions - type ArrayLike
) -> (
    float | np.ndarray  # return = dispersion (1/m) - change in phase refractive index per metre of vacuum wavelength at fixed temperature, broadcast over the supplied physical conditions - type float | np.ndarray
):
    wavelength = helper_wavelength_microns(lam_m, "nitride dispersion", 0.31, 5.5)
    slope_per_um = physics_dielectric_sellmeier_response(wavelength, helper_material_coefficients("si3n4_index_luke"))[1]
    # Convert the wavelength slope of the measured nitride fit from inverse micrometres to inverse metres.
    return packing_material_value(slope_per_um * 1e6)


# material group index of LPCVD Si3N4 (derived) — 2.042 at 1310 nm.
def physics_nitride_group_index(
    lam_m: ArrayLike,  # lam_m = wavelength (m) - vacuum wavelength of the incident light, broadcast over the supplied physical conditions - type ArrayLike
) -> (
    float | np.ndarray  # return = group index (1) - vacuum light speed divided by the group velocity of light in this material, broadcast over the supplied physical conditions - type float | np.ndarray
):
    # Group index subtracts wavelength times the local wavelength slope from the phase index measured for this nitride.
    return packing_material_value(helper_material_array(physics_nitride_index(lam_m)) - helper_material_array(lam_m) * helper_material_array(physics_nitride_dispersion(lam_m)))


DN_DT_SI3N4_PER_K = float(io_material_data()["si3n4_dn_dt"]["coefficients"]["value"])
