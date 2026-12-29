# material properties shared by the optical, electrical, and thermal models.
# functions return a property from wavelength, temperature, carrier density, or an uncertainty corner.
# coefficients come from mrm/data/materials.json.
# individual comments retain source references, supported ranges, and assumptions.
# range checks issue MaterialRangeWarning when a result is extrapolated.
# wavelength arguments use vacuum metres, temperatures use K, and carrier or doping densities use cm^-3 as in the sources.
# results use SI unless their names specify another unit.
# array arguments broadcast with NumPy rules.
# The working silicon index uses Li's temperature dependence anchored at 295 K to Frey's absolute vacuum measurements.
# Its dispersion uses the derivative of that same correction. Independent source comparisons live in material_properties/comparisons.py.
# Use `mrm params table lightmatter_2026_eight_ring_transmitter` to read the values, uncertainties, supported ranges and sources.
from __future__ import annotations

from mrm.material_properties.carriers import (
    physics_kerr_index,
    physics_carrier_index_and_loss,
    physics_carrier_index_and_loss_change,
    physics_carrier_sensitivities,
    physics_carrier_temperature_factor,
    physics_two_photon_absorption,
)
from mrm.material_properties.catalog import (
    packing_material_rows,
    packing_material_reference,
    packing_material_uncertainties,
)
from mrm.material_properties.cladding import (
    DN_DT_SI3N4_PER_K,
    physics_nitride_dispersion,
    physics_oxide_dispersion,
    physics_oxide_thermo_optic_slope,
    physics_nitride_group_index,
    physics_oxide_group_index,
    physics_nitride_index,
    physics_oxide_index,
    physics_malitson_silica_index,
)
from mrm.material_properties.expansion import (
    physics_silicon_expansion_coefficient,
    physics_oxide_expansion_coefficient,
    physics_ring_thermal_shift_ceiling,
    physics_silicon_thermal_strain,
)
from mrm.material_properties.junction import (
    HEATER_FAMILIES,
    HEATER_ROM_FAMILY_MAP,
    physics_builtin_voltage_slope,
    physics_silicon_band_gap,
    physics_heater_resistance_ratio,
    physics_heater_temperature_coefficient,
    physics_arora_mobility,
    physics_masetti_mobility,
    physics_intrinsic_carrier_density,
    physics_doped_silicon_resistivity,
    physics_doped_silicon_resistance_slope,
    physics_junction_builtin_voltage,
)
from mrm.material_properties.photodiode import (
    GE_PD_DARK_I0_A_RANGE,
    physics_germanium_dark_current,
    physics_dark_current_activation_energy,
    physics_germanium_responsivity,
    physics_detector_quantum_limit,
)
from mrm.material_properties.silicon import (
    physics_silicon_band_absorption,
    physics_silicon_thermo_optic_curvature,
    physics_silicon_dispersion,
    physics_silicon_slope_at_1523_nm,
    physics_silicon_thermo_optic_slope,
    physics_silicon_slope_uncertainty,
    physics_silicon_group_index,
    physics_silicon_index,
    physics_frey_silicon_index,
    physics_li_silicon_index,
    physics_relative_silicon_slope_change,
    physics_silicon_index_offset,
)
from mrm.material_properties.source import (
    HC_EV_UM,
    K_B_EV,
    LAM_REF_M,
    MODEL_ID,
    MaterialRangeWarning,
    io_material_data,
    io_material_digest,
    packing_material_sources,
)
from mrm.material_properties.thermal import (
    RHO_SI_KG_PER_M3,
    RHO_SIO2_KG_PER_M3,
    THERMAL_MATERIALS,
    physics_silicon_specific_heat,
    physics_oxide_specific_heat,
    physics_dielectric_conductivity,
    physics_metal_conductivity,
    physics_bulk_silicon_conductivity,
    physics_silicon_film_conductivity,
    physics_oxide_conductivity,
    physics_volumetric_heat_capacity,
    physics_interface_heat_resistance,
    physics_thermal_properties,
)

__all__ = [
    'DN_DT_SI3N4_PER_K',
    'GE_PD_DARK_I0_A_RANGE',
    'HC_EV_UM',
    'HEATER_FAMILIES',
    'HEATER_ROM_FAMILY_MAP',
    'K_B_EV',
    'LAM_REF_M',
    'MODEL_ID',
    'MaterialRangeWarning',
    'RHO_SIO2_KG_PER_M3',
    'RHO_SI_KG_PER_M3',
    'THERMAL_MATERIALS',
    'physics_silicon_band_absorption',
    'physics_silicon_expansion_coefficient',
    'physics_oxide_expansion_coefficient',
    'physics_silicon_specific_heat',
    'physics_oxide_specific_heat',
    'physics_silicon_thermo_optic_curvature',
    'io_material_data',
    'io_material_digest',
    'physics_ring_thermal_shift_ceiling',
    'physics_nitride_dispersion',
    'physics_silicon_dispersion',
    'physics_oxide_dispersion',
    'physics_silicon_slope_at_1523_nm',
    'physics_silicon_thermo_optic_slope',
    'physics_silicon_slope_uncertainty',
    'physics_oxide_thermo_optic_slope',
    'physics_builtin_voltage_slope',
    'physics_silicon_band_gap',
    'physics_silicon_thermal_strain',
    'physics_germanium_dark_current',
    'physics_dark_current_activation_energy',
    'physics_germanium_responsivity',
    'physics_detector_quantum_limit',
    'physics_heater_resistance_ratio',
    'physics_heater_temperature_coefficient',
    'physics_dielectric_conductivity',
    'physics_metal_conductivity',
    'physics_bulk_silicon_conductivity',
    'physics_silicon_film_conductivity',
    'physics_oxide_conductivity',
    'physics_kerr_index',
    'packing_material_rows',
    'packing_material_reference',
    'packing_material_uncertainties',
    'packing_material_sources',
    'physics_arora_mobility',
    'physics_masetti_mobility',
    'physics_silicon_group_index',
    'physics_nitride_group_index',
    'physics_oxide_group_index',
    'physics_silicon_index',
    'physics_nitride_index',
    'physics_frey_silicon_index',
    'physics_li_silicon_index',
    'physics_oxide_index',
    'physics_malitson_silica_index',
    'physics_intrinsic_carrier_density',
    'physics_carrier_index_and_loss',
    'physics_carrier_index_and_loss_change',
    'physics_carrier_sensitivities',
    'physics_carrier_temperature_factor',
    'physics_doped_silicon_resistivity',
    'physics_volumetric_heat_capacity',
    'physics_relative_silicon_slope_change',
    'physics_silicon_index_offset',
    'physics_doped_silicon_resistance_slope',
    'physics_interface_heat_resistance',
    'physics_thermal_properties',
    'physics_two_photon_absorption',
    'physics_junction_builtin_voltage',
]


if __name__ == "__main__":
    print(packing_material_reference())
