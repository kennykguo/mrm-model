"""Inspect one nominal device. Run mrm params table or explain to follow the physical diagnostics to their inputs."""
from __future__ import annotations

from typing import Any
import numpy as np

from mrm.params import relations
from mrm.params.config import Config, helper_weakest_evidence
from mrm.params.realize import assembly_device_worlds
from mrm.params.inspection.evidence import BISTABILITY_FACTOR, DIAGNOSTIC_UNITS, Derived, helper_value_evidence
from mrm.params.inspection.hardware_gains import assembly_hardware_diagnostics
from mrm.params.inspection.heating import assembly_heating_diagnostics
from mrm.params.inspection.material_limit import assembly_material_diagnostics

__all__ = ["Derived", "assembly_nominal_diagnostics", "helper_value_evidence",
           "BISTABILITY_FACTOR", "DIAGNOSTIC_UNITS"]


# Calculate the reference device with manufacturing spread off and record the evidence behind each diagnostic.
def assembly_nominal_diagnostics(
    cfg: Config,  # cfg = preset (declared units) - resolved device properties, settings and source labels - type Config
    *,
    thermal_hook: Any = 'auto',  # thermal_hook = heat model (1) - auto for the live thermal assembly, None for its parameter-only check or a supplied assembly - type Any
) -> (
    Derived  # return = view (mixed units) - nominal plant in SI and derived diagnostics in their published display units - type Derived
):
    params = assembly_device_worlds(cfg, 1, 0, uncertainty="nominal", variation="off", thermal_hook=thermal_hook)
    view = Derived(params)
    assembly_material_diagnostics(view)
    assembly_heating_diagnostics(view)
    assembly_hardware_diagnostics(view)
    diagnostics, inputs, warnings = view.diagnostics, view.inputs, view.warnings
    # can another resonance order approach a different laser line?
    # use the plant phase model so heating and dispersion move the order locations.
    from mrm.params.inspection.orders import solver_adjacent_order_distances
    dist_hz, dist_fwhm, _ = solver_adjacent_order_distances(params)
    diagnostics["next_order_distance_ghz"] = dist_hz / 1e9
    diagnostics["next_order_distance_fwhm"] = dist_fwhm
    inputs["next_order_distance_ghz"] = ["derived.optics.fsr_hz", relations.P_NG, "ring.optics.dn_g_dlambda_per_nm",
                                         relations.P_OFFSET, "channel_plan.spacing_ghz", "channel_plan.lines"]
    inputs["next_order_distance_fwhm"] = inputs["next_order_distance_ghz"] + [
        relations.P_QL, relations.P_XD, "ring.optics.dln_kappa2_through_dlambda_per_nm",
        "ring.optics.dln_kappa2_drop_dlambda_per_nm"]
    # The channel-spacing target requires every ring's next resonance to stay at least two local linewidths away.
    if np.any(diagnostics["next_order_distance_fwhm"] < 2.0):
        warnings.append(f"next order within {diagnostics['next_order_distance_fwhm'].min():.2f} FWHM of another line "
                     f"(BND-1 wants >= 2 FWHM)")

    # Products of measurements inherit the least certain contributing source.
    for name, diagnostic_inputs in inputs.items():
        input_provenance = [helper_value_evidence(i, cfg,
            params.derivations) for i in diagnostic_inputs if i in cfg.leaves or i in params.derivations]
        # A diagnostic inherits the weakest source used by its calculation. Missing source information counts as an assumption.
        view.provenance[name] = helper_weakest_evidence(input_provenance) if input_provenance else "assumed"
    return view
