"""Compare the measured resonance tuning with the maximum contribution from silicon."""
from __future__ import annotations

import numpy as np
from mrm.params import relations
from .evidence import Derived


# Check whether the measured thermal tuning could come from a silicon mode at the reference temperature.
def assembly_material_diagnostics(
    view: Derived,  # view = view (display units) - nominal device with writable diagnostics, input paths and warnings - type Derived
) -> (
    None  # return = None - record the inferred silicon weight, its material ceiling and any discrepancy - type None
):
    params = view.params
    diagnostics, inputs = view.diagnostics, view.inputs
    optics_params, thermal_params, values = params.optics, params.thermal, params.values
    line_wavelength_m = optics_params.lambda_line_m[0]
    n_rings = params.n_rings
    warnings = view.warnings

    # can the stated resonance slope fit the material limit?
    # subtract length expansion and the oxide contribution to infer dn_eff/dn_Si.
    # compare with n_g/n_g,Si, the limit with all electric energy in silicon.
    from mrm import materials
    t0 = float(thermal_params.dlambda_dt_t0_k[0, 0])
    silicon_thermo_optic = np.asarray(materials.physics_silicon_thermo_optic_slope(line_wavelength_m, t0), float)
    silicon_group_index = np.asarray(materials.physics_silicon_group_index(line_wavelength_m, t0), float)
    oxide_thermo_optic = float(materials.physics_oxide_thermo_optic_slope(t0))
    oxide_index_weight = np.broadcast_to(np.asarray(values.get("ring.optics.index_weight_oxide", 0.0), float), (1,
        n_rings))[0]
    # The measured resonance slope sets the index change required after length expansion and cladding contributions are removed.
    s0 = thermal_params.dlambda_dt_s0_m_per_k[0]
    gamma_si = (s0 * optics_params.n_g[0] / line_wavelength_m - optics_params.n_eff[0] * optics_params.alpha_l_per_k[0, 0]
                - oxide_index_weight * oxide_thermo_optic) / silicon_thermo_optic
    ceiling = optics_params.n_g[0] / silicon_group_index
    diagnostics["implied_index_weight"] = gamma_si
    diagnostics["index_weight_ceiling"] = ceiling
    diagnostics["index_weight_ratio"] = gamma_si / ceiling
    # Trace the inferred index weight to the actual wavelength, phase index and temperature of the measurement.
    inputs["implied_index_weight"] = [relations.P_S0, relations.P_NG, "derived.optics.n_eff_phase", relations.P_ALPHA_L,
                                      relations.P_T0, "derived.optics.lambda_line_m", "ring.optics.index_weight_oxide"]
    inputs["index_weight_ceiling"] = [relations.P_NG, relations.P_T0, "derived.optics.lambda_line_m"]
    inputs["index_weight_ratio"] = inputs["implied_index_weight"]
    # Without an oxide participation measurement the inferred silicon contribution omits that correction.
    if "ring.optics.index_weight_oxide" not in values:
        warnings.append("implied_index_weight: ring.optics.index_weight_oxide is absent; the oxide term (about 1 %) "
                     "is neglected")
    # A ratio above one needs more silicon response than the all-silicon modal limit permits.
    if np.any(diagnostics["index_weight_ratio"] > 1.0):
        # Report the measured slope in pm/K and the size of the inconsistency so the input can be investigated.
        ring = int(np.argmax(diagnostics["index_weight_ratio"]))
        # Quote the slope of the same ring that exceeded the ceiling by the largest factor.
        warnings.append(f"ring {ring}: dlambda/dT = {s0[ring] * 1e12:.1f} pm/K needs an index weight above the materials ceiling "
                        f"(ratio {diagnostics['index_weight_ratio'][ring]:.3f}, docs/research/02_materials.md section 3)")
