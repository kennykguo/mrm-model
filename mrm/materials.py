# material properties shared by the optical, electrical, and thermal models.
# functions return a property from wavelength, temperature, carrier density, or an uncertainty corner.
# coefficients come from mrm/data/materials.json.
# individual comments retain source references, supported ranges, and assumptions.
# range checks issue MaterialRangeWarning when a result is extrapolated.
# wavelength arguments use vacuum metres, temperatures use K, and carrier or doping densities use cm^-3 as in the sources.
# results use SI unless their names specify another unit.
# array arguments broadcast with NumPy rules.
# `n_si` combines Li's temperature dependence with a temperature-independent offset to the Frey absolute vacuum level.
# thermal and wavelength derivatives come from that same model.
# `level="li"` selects the alternative absolute level.
# keep one level throughout each ring calculation.
# functions are grouped by optics, expansion, heat transport, free carriers, junctions, heaters, and photodiodes.
# `thermal_properties` bundles heat-flow inputs.
# `material_table` and `material_uncertainties` provide reference summaries.
# provenance and verification references point to docs/research/02_materials.md.
from __future__ import annotations

from mrm.material_properties.carriers import (
    PLASMA_MODELS,
    kerr_n2_m2_per_w,
    plasma_dispersion,
    plasma_dispersion_change,
    plasma_dispersion_derivatives,
    plasma_temperature_factor,
    tpa_beta_m_per_w,
)
from mrm.material_properties.catalog import (
    material_table,
    material_table_markdown,
    material_uncertainties,
)
from mrm.material_properties.cladding import (
    DN_DT_SI3N4_PER_K,
    dn_dlam_si3n4_per_m,
    dn_dlam_sio2_per_m,
    dn_dt_sio2_per_k,
    n_g_si3n4,
    n_g_sio2,
    n_si3n4_luke,
    n_sio2,
    n_sio2_malitson,
)
from mrm.material_properties.expansion import (
    alpha_l_si_per_k,
    alpha_l_sio2_per_k,
    dlambda_dt_ceiling_pm_per_k,
    expansion_strain_si,
)
from mrm.material_properties.junction import (
    HEATER_FAMILIES,
    HEATER_ROM_FAMILY_MAP,
    dvbi_dt_v_per_k,
    eg_si_ev,
    heater_resistance_ratio,
    heater_tcr_per_k,
    mobility_arora_cm2_per_v_s,
    mobility_masetti_cm2_per_v_s,
    ni_si_per_cm3,
    resistivity_doped_si_ohm_m,
    tcr_doped_si_per_k,
    vbi_v,
)
from mrm.material_properties.photodiode import (
    GE_PD_DARK_I0_A_RANGE,
    ge_pd_dark_current_a,
    ge_pd_dark_ea_ev,
    ge_pd_responsivity_a_per_w,
    ge_pd_responsivity_limit_a_per_w,
)
from mrm.material_properties.silicon import (
    alpha_band_si_per_m,
    d2n_dt2_si_per_k2,
    dn_dlam_si_per_m,
    dn_dt_si_cocorullo1523_per_k,
    dn_dt_si_per_k,
    dn_dt_si_sigma_per_k,
    n_g_si,
    n_si,
    n_si_frey2006,
    n_si_li1980,
    si_dn_dt_slope_per_k,
    si_index_offset_frey,
)
from mrm.material_properties.source import (
    HC_EV_UM,
    K_B_EV,
    LAM_REF_M,
    MODEL_ID,
    MaterialRangeWarning,
    data,
    data_sha256,
    materials_provenance,
)
from mrm.material_properties.thermal import (
    RHO_SI_KG_PER_M3,
    RHO_SIO2_KG_PER_M3,
    THERMAL_MATERIALS,
    cp_si_j_per_kg_k,
    cp_sio2_j_per_kg_k,
    k_low_k_w_per_m_k,
    k_metal_w_per_m_k,
    k_si_bulk_w_per_m_k,
    k_si_film_w_per_m_k,
    k_sio2_w_per_m_k,
    rho_c_j_per_m3_k,
    thermal_boundary_resistance_m2_k_per_w,
    thermal_properties,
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
    'PLASMA_MODELS',
    'RHO_SIO2_KG_PER_M3',
    'RHO_SI_KG_PER_M3',
    'THERMAL_MATERIALS',
    'alpha_band_si_per_m',
    'alpha_l_si_per_k',
    'alpha_l_sio2_per_k',
    'cp_si_j_per_kg_k',
    'cp_sio2_j_per_kg_k',
    'd2n_dt2_si_per_k2',
    'data',
    'data_sha256',
    'dlambda_dt_ceiling_pm_per_k',
    'dn_dlam_si3n4_per_m',
    'dn_dlam_si_per_m',
    'dn_dlam_sio2_per_m',
    'dn_dt_si_cocorullo1523_per_k',
    'dn_dt_si_per_k',
    'dn_dt_si_sigma_per_k',
    'dn_dt_sio2_per_k',
    'dvbi_dt_v_per_k',
    'eg_si_ev',
    'expansion_strain_si',
    'ge_pd_dark_current_a',
    'ge_pd_dark_ea_ev',
    'ge_pd_responsivity_a_per_w',
    'ge_pd_responsivity_limit_a_per_w',
    'heater_resistance_ratio',
    'heater_tcr_per_k',
    'k_low_k_w_per_m_k',
    'k_metal_w_per_m_k',
    'k_si_bulk_w_per_m_k',
    'k_si_film_w_per_m_k',
    'k_sio2_w_per_m_k',
    'kerr_n2_m2_per_w',
    'material_table',
    'material_table_markdown',
    'material_uncertainties',
    'materials_provenance',
    'mobility_arora_cm2_per_v_s',
    'mobility_masetti_cm2_per_v_s',
    'n_g_si',
    'n_g_si3n4',
    'n_g_sio2',
    'n_si',
    'n_si3n4_luke',
    'n_si_frey2006',
    'n_si_li1980',
    'n_sio2',
    'n_sio2_malitson',
    'ni_si_per_cm3',
    'plasma_dispersion',
    'plasma_dispersion_change',
    'plasma_dispersion_derivatives',
    'plasma_temperature_factor',
    'resistivity_doped_si_ohm_m',
    'rho_c_j_per_m3_k',
    'si_dn_dt_slope_per_k',
    'si_index_offset_frey',
    'tcr_doped_si_per_k',
    'thermal_boundary_resistance_m2_k_per_w',
    'thermal_properties',
    'tpa_beta_m_per_w',
    'vbi_v',
]


if __name__ == "__main__":
    print(material_table_markdown())
