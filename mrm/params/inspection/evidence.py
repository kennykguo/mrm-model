"""Keep the nominal quantities, display units and source of each diagnostic."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any
from mrm.params.config import Config, helper_weakest_evidence
from mrm.params.realization.properties import PlantParams


# Lorentzian bistability threshold — G*P_abs,max / FWHM = 4*sqrt(3)/9 this dimensionless factor is about 0.770.
BISTABILITY_FACTOR = 4.0 * math.sqrt(3.0) / 9.0
# display unit of each diagnostic (values are stored in these units)
DIAGNOSTIC_UNITS = {
    "implied_index_weight": "", "index_weight_ceiling": "", "index_weight_ratio": "",
    "self_heating_gain_pm_per_mw": "pm/mW", "bistability_ratio": "", "p_abs_peak_mw": "mW",
    "p_in_ring_dbm": "dBm", "t_ring_lock_c": "degC", "t_amb_order_hop_c": "degC", "next_order_distance_ghz": "GHz",
    "next_order_distance_fwhm": "FWHM", "monitor_codes_per_uw_at_drop": "codes/uW", "heater_pm_per_code": "pm/code",
    "heater_code_grid": "code", "fwhm_pm": "pm", "disturbance_pm_per_k": "pm/K", "selfheat_pm_per_mw_in": "pm/mW",
    "heater_efficiency_nm_per_mw": "nm/mW", "z_heater_ring_k_per_mw": "K/mW", "fsr_nm": "nm", "fsr_thz": "THz",
    "radius_um": "um", "rom_dc_scale": "",
}


# result record and provenance

# nominal plant parameters plus diagnostics, provenance, and warnings.
# `params` has one world.
# diagnostic arrays usually have one value per ring, or shape `(codes, N)` for heater slopes.
# `inputs` lists the paths used by each diagnostic.
# values use the display units in `DIAGNOSTIC_UNITS`.
@dataclass
class Derived:
    params: PlantParams
    diagnostics: dict[str, Any] = field(default_factory=dict)
    inputs: dict[str, list[str]] = field(default_factory=dict)
    provenance: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


# follow a quantity's inputs and return their weakest provenance.
# A supplied value retains its original source until a relation replaces it.
# Trace any actual derivation before falling back to the declared leaf.
# missing records or a dependency cycle fall back to assumed.
def helper_value_evidence(
    path: str,  # path = key (1) - full device, derived, diagnostic or uncertainty name to inspect - type str scalar
    cfg: 'Config',  # cfg = preset (declared units) - resolved device properties, settings and source labels - type Config
    derivations: dict,  # derivations = equations (1) - source records keyed by the solved physical quantity - type dict
    _seen: frozenset[str] | None = None,  # _seen = ancestors (1) - keys already visited on this branch, or None at the root - type frozenset[str] | None
) -> (
    str  # return = evidence (1) - weakest contributing source label for the actual value - type str scalar
):
    stack = _seen if _seen is not None else frozenset()     # the recursion path (guards cycles only)
    # Encountering an ancestor again means the source chain does not reach an independent measurement on this branch.
    if path in stack:
        return "assumed"
    # Keep ancestors local to this branch so two independent paths can reach the same measurement.
    stack = stack | {path}
    leaf = cfg.leaves.get(path)
    derivation = derivations.get(path)
    # A quantity with no derivation may still have its own supplied measurement.
    if derivation is None:
        # Use the explicit source label of the leaf. A quantity without either kind of record has assumed evidence.
        return "assumed" if leaf is None else leaf.provenance
    # Only physical inputs with stored records have an evidence chain that can be followed.
    input_provenance = [helper_value_evidence(i, cfg, derivations, stack) for i in derivation.inputs
             if i in cfg.leaves or i in derivations]
    # A derived value cannot have stronger evidence than any of the measurements it needs.
    return helper_weakest_evidence(input_provenance) if input_provenance else "assumed"
