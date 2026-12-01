# Thermal expansion and the silicon wavelength-shift limit.
from __future__ import annotations

from numpy.typing import ArrayLike

import numpy as np

from mrm.material_properties.silicon import (
    physics_silicon_thermo_optic_slope,
    physics_silicon_group_index,
    physics_silicon_index,
)
from mrm.material_properties.source import (
    helper_material_array,
    validation_material_range,
    helper_material_coefficients,
    packing_material_value,
)
from mrm.material_properties.thermal import (
    helper_measured_range,
)


# expansion
# linear CTE of Si, 1/K — Okada & Tokumaru, J.
# Appl.
# Phys. 56, 314 (1984) (printed), 120-1500 K, +/-2e-7 /K.
# alpha = [3.725 (1 - exp(-5.88e-3 (T - 124))) + 5.548e-4 T] 1e-6 — 2.327e-6 (273 K), 2.568e-6 (300 K), 3.082e-6
# (375 K), 3.212e-6 (400 K).
# the thick Si substrate clamps the in-plane strain of the whole stack, so the ring length follows this alpha.
# Cross-check — Souza 2018 2.5e-6 at 300 K, net +27 %/100 K.
def physics_silicon_expansion_coefficient(
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
) -> (
    float | np.ndarray  # return = expansion (1/K) - instantaneous fractional length increase per kelvin, broadcast over the supplied physical conditions - type float | np.ndarray
):
    coefficients = helper_material_coefficients("si_alpha_l")
    temperature_k = helper_material_array(t_k)
    validation_material_range("alpha_l_si_per_k", temperature_k, 120.0, 1500.0, "K")
    # The silicon fit combines a saturating exponential and a linear temperature term, with ppm converted to fractional change per kelvin.
    return packing_material_value((coefficients["a"] * (1.0 - np.exp(-coefficients["b"] * (temperature_k - coefficients["t0_k"]))) + coefficients["c"] * temperature_k) * 1e-6)


# thermal strain of the substrate-clamped ring, integral_{t_ref}^{T} alpha_Si dT (analytic, Okada & Tokumaru).
# the ring length is L(T) = L(T_ref) * exp(strain) (about 1 + strain).
def physics_silicon_thermal_strain(
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
    t_ref_k: ArrayLike,  # t_ref_k = reference (K) - temperature that defines the unstrained ring length, broadcast over the supplied physical conditions - type ArrayLike
) -> (
    float | np.ndarray  # return = strain (1) - integral of the expansion coefficient between the reference and final temperature, broadcast over the supplied physical conditions - type float | np.ndarray
):
    coefficients = helper_material_coefficients("si_alpha_l")
    temperature_k, reference_k = helper_material_array(t_k), helper_material_array(t_ref_k)
    validation_material_range("expansion_strain_si", np.concatenate([np.ravel(temperature_k), np.ravel(reference_k)]), 120.0, 1500.0, "K")

    # Integrate between the actual endpoints. expm1 preserves the exponential difference for tiny temperature changes.
    delta_k = temperature_k - reference_k
    # Evaluate the exponential at the unstrained reference temperature so the small interval can be integrated directly.
    exponential = np.exp(-coefficients["b"] * (reference_k - coefficients["t0_k"]))
    # Integrate the exponential correction using expm1 to retain precision when the temperature endpoints are nearly equal.
    integral = delta_k + exponential * np.expm1(-coefficients["b"] * delta_k) / coefficients["b"]
    # Write the difference of squared temperatures as their difference times their sum to retain small strains.
    return packing_material_value((coefficients["a"] * integral + 0.5 * coefficients["c"] * delta_k * (temperature_k + reference_k)) * 1e-6)


# linear CTE of SiO2 (fused silica. thermal oxide assumed similar), 1/K.
# alpha = 0.52e-6 + 6.25e-10 (T - 293.15 K) — the instantaneous CTE that reproduces both printed Corning 7980 means, 0.52 ppm/K over 5-35 C and 0.57 ppm/K over 0-200 C (inferred).
# Valid 273-473 K, +/-0.05e-6.
# PECVD oxide is process dependent.
def physics_oxide_expansion_coefficient(
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
) -> (
    float | np.ndarray  # return = expansion (1/K) - instantaneous fractional length increase per kelvin, broadcast over the supplied physical conditions - type float | np.ndarray
):
    coefficients = helper_material_coefficients("sio2_alpha_l")
    temperature_k = helper_material_array(t_k)
    validation_material_range("alpha_l_sio2_per_k", temperature_k, *helper_measured_range("sio2_alpha_l", "t_k"), unit="K")
    # Propagate the fitted silica expansion coefficient from its reference temperature using its measured linear slope.
    return packing_material_value(coefficients["a293"] + coefficients["slope_per_k2"] * (temperature_k - coefficients["t0_k"]))


# upper bound on dlambda/dT of any Si-core, SiO2-clad ring, pm/K (derived. materials notes, section 3, 'What the material data imply for the ring's thermal shift').
# ceiling = lam (dn_Si/dT) / n_g,Si + lam (n_eff/n_g) alpha_Si — all electric energy in Si (exact first-order perturbation bound with material dispersion) plus the substrate-clamped expansion.
# returns (total, thermo_optic, expansion).
# The optional all_si geometry sets the phase-to-group-index ratio to that of bulk silicon.
def physics_ring_thermal_shift_ceiling(
    lam_m: ArrayLike,  # lam_m = wavelength (m) - vacuum wavelength of the incident light, broadcast over the supplied physical conditions - type ArrayLike
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
    neff_over_ng: ArrayLike | str = 0.6,  # neff_over_ng = ratio (1) - phase index divided by group index, broadcast over the device, or all_si for bulk silicon - type ArrayLike | str
) -> tuple[
    float | np.ndarray,  # return[0] = ceiling (pm/K) - upper estimate of the total resonance shift per kelvin, broadcast over the supplied physical conditions - type float | np.ndarray
    float | np.ndarray,  # return[1] = optical (pm/K) - contribution from the silicon thermo-optic response, broadcast over the supplied physical conditions - type float | np.ndarray
    float | np.ndarray,  # return[2] = expansion (pm/K) - contribution from ring length expansion, broadcast over the supplied physical conditions - type float | np.ndarray
]:
    # Use the same vacuum-referenced silicon phase index and group index as the working ring model.
    return physics_thermal_shift_components(lam_m, t_k, neff_over_ng, physics_silicon_index(lam_m, t_k),
                                            physics_silicon_group_index(lam_m, t_k))


# Calculate the material bound from a paired phase and group index. The source-comparison study supplies Li's pair here.
def physics_thermal_shift_components(
    lam_m: ArrayLike,  # lam_m = wavelength (m) - vacuum wavelength of the incident light, broadcast over the supplied physical conditions - type ArrayLike
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
    neff_over_ng: ArrayLike | str,  # neff_over_ng = ratio (1) - phase index divided by group index, broadcast over the device, or all_si for bulk silicon - type ArrayLike | str
    phase_index: ArrayLike,  # phase_index = index (1) - silicon phase index at the supplied wavelength and temperature, broadcast over the supplied physical conditions - type ArrayLike
    group_index: ArrayLike,  # group_index = index (1) - silicon group index from the same dispersion fit, broadcast over the supplied physical conditions - type ArrayLike
) -> tuple[
    float | np.ndarray,  # return[0] = ceiling (pm/K) - upper estimate of the total resonance shift per kelvin, broadcast over the supplied physical conditions - type float | np.ndarray
    float | np.ndarray,  # return[1] = optical (pm/K) - contribution from the silicon thermo-optic response, broadcast over the supplied physical conditions - type float | np.ndarray
    float | np.ndarray,  # return[2] = expansion (pm/K) - contribution from ring length expansion, broadcast over the supplied physical conditions - type float | np.ndarray
]:
    lam = helper_material_array(lam_m)
    silicon_group_index = helper_material_array(group_index)
    # A named all-silicon geometry requests a material bound in place of a supplied waveguide ratio.
    if isinstance(neff_over_ng, str):
        # Only the all-silicon limit defines that ratio without waveguide measurements.
        if neff_over_ng != "all_si":
            # Require either the physical ratio or the named limit so the expansion term is well defined.
            raise ValueError("neff_over_ng must be a number or 'all_si'")
        # In bulk silicon the waveguide ratio becomes the silicon phase index divided by the silicon group index.
        neff_over_ng = helper_material_array(phase_index) / silicon_group_index
    # With all optical energy in silicon, wavelength times its thermo-optic coefficient divided by group index bounds the index contribution.
    thermo_optic = lam * helper_material_array(physics_silicon_thermo_optic_slope(lam_m, t_k)) / silicon_group_index * 1e12
    # Substrate expansion changes the optical path by the thermal strain times the phase-to-group index ratio; convert metres to picometres.
    expansion = lam * helper_material_array(neff_over_ng) * helper_material_array(physics_silicon_expansion_coefficient(t_k)) * 1e12
    # The resonance follows both the material index and ring length, so their first-order slopes add.
    return (
        packing_material_value(thermo_optic + expansion),
        packing_material_value(thermo_optic),
        packing_material_value(expansion),
    )
