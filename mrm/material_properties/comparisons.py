"""Reproduce independent material fits used in the source tables and offline solver studies."""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from mrm.units import Q_E
from .expansion import physics_thermal_shift_components
from .junction import physics_masetti_mobility
from .silicon import physics_li_index_derivatives, physics_li_silicon_index
from .source import helper_material_array, helper_wavelength_microns, packing_material_value, validation_material_range


# Take Li's wavelength derivative at fixed temperature, on the native index scale of the 1980 tables.
def physics_li_silicon_dispersion(
    lam_m: ArrayLike,  # lam_m = wavelength (m) - vacuum wavelength of the incident light, broadcast over the supplied physical conditions - type ArrayLike
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
) -> (
    float | np.ndarray  # return = dispersion (1/m) - change in phase refractive index per metre of vacuum wavelength at fixed temperature, broadcast over the supplied physical conditions - type float | np.ndarray
):
    wavelength_um = helper_wavelength_microns(lam_m, "Li silicon dispersion", 1.2, 14.0)
    temperature_k = helper_material_array(t_k)
    validation_material_range("Li silicon dispersion", temperature_k, 100.0, 750.0, "K")
    # Li's source equation differentiates with respect to micrometres. Multiply by one million for inverse metres.
    return packing_material_value(physics_li_index_derivatives(wavelength_um, temperature_k)[3] * 1e6)


# Calculate the group index entirely from Li's original phase index and its dispersion.
def physics_li_silicon_group_index(
    lam_m: ArrayLike,  # lam_m = wavelength (m) - vacuum wavelength of the incident light, broadcast over the supplied physical conditions - type ArrayLike
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
) -> (
    float | np.ndarray  # return = group index (1) - vacuum light speed divided by the group velocity of light in this material, broadcast over the supplied physical conditions - type float | np.ndarray
):
    index = helper_material_array(physics_li_silicon_index(lam_m, t_k))
    dispersion = helper_material_array(physics_li_silicon_dispersion(lam_m, t_k))
    # At fixed temperature, material dispersion reduces the phase index by wavelength times its slope to give the group index.
    return packing_material_value(index - helper_material_array(lam_m) * dispersion)


# Reproduce the thermal-shift ceiling in the historical material study, which used the uncorrected Li index.
def physics_li_shift_ceiling(
    lam_m: ArrayLike,  # lam_m = wavelength (m) - vacuum wavelength of the incident light, broadcast over the supplied physical conditions - type ArrayLike
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
    neff_over_ng: ArrayLike | str = 0.6,  # neff_over_ng = ratio (1) - phase index divided by group index, broadcast over the device, or all_si for bulk silicon - type ArrayLike | str
) -> tuple[
    float | np.ndarray,  # return[0] = ceiling (pm/K) - upper estimate of the total resonance shift per kelvin, broadcast over the supplied physical conditions - type float | np.ndarray
    float | np.ndarray,  # return[1] = optical (pm/K) - contribution from the silicon thermo-optic response, broadcast over the supplied physical conditions - type float | np.ndarray
    float | np.ndarray,  # return[2] = expansion (pm/K) - contribution from ring length expansion, broadcast over the supplied physical conditions - type float | np.ndarray
]:
    # Use the Li phase and group indices together to reproduce the published comparison on a single index scale.
    return physics_thermal_shift_components(lam_m, t_k, neff_over_ng, physics_li_silicon_index(lam_m, t_k),
                                            physics_li_silicon_group_index(lam_m, t_k))


# Compare the room-temperature Masetti mobility fit with measured resistivity on a fully ionized silicon sample.
def physics_masetti_resistivity(
    n_per_cm3: ArrayLike,  # n_per_cm3 = density (1/cm³) - ionized dopant concentration, broadcast over the supplied physical conditions - type ArrayLike
    carrier: str = 'n',  # carrier = carrier (1) - n for electrons or p for holes - type str scalar
) -> (
    float | np.ndarray  # return = resistivity (ohm m) - resistivity of fully ionized silicon at the specified doping, broadcast over the supplied physical conditions - type float | np.ndarray
):
    density = helper_material_array(n_per_cm3)
    mobility = helper_material_array(physics_masetti_mobility(density, carrier))
    # Charge times density and mobility gives conductivity in S/cm. Its inverse is in ohm cm, and 0.01 m equals one cm.
    return packing_material_value(1e-2 / (Q_E * density * mobility))
