# load documented design parameters and realize SI arrays for the plant.
# a preset states independent numbers with units in key suffixes and provenance describing their sources.
# load returns Config in those config units.
# realize draws uncertain worlds and device variation, converts to SI, solves derived relations, and returns PlantParams arrays such as (B, N), (B, 1), or (B, L).
# derive gives a nominal single-world view with diagnostics.
# see docs/PARAMETERS_FORMAT.md.
# units.py parses suffix units.
# schema.py defines permitted keys, bounds, levels, and fidelity rules.
# config.py loads YAML inheritance, alternatives, and overrides, then checks schema/provenance.
# relations.py defines thermo-optic tuning, heater efficiency, geometry/FSR/order, loss/Q, and tick timing.
# realize.py samples and assembles plant parameters.
# derive.py adds nominal diagnostics.
# symbols.py maps quantities to LaTeX.
# table.py renders parameter views and serves params CLI commands.
# example —
# from mrm import params
# cfg = params.io_load_device("g26")
# pp = params.realize(cfg, batch=64, seeds=0)
# nominal = params.derive(cfg)
# the parameter views expose the rendering functions defined in table.py.
from mrm.params.config import (ArtefactError, Config, ConfigError, Leaf, UncertaintyEntry, VariationEntry, io_load_device,
                               helper_evidence_rank, helper_weakest_evidence)
from mrm.params.derive import Derived, derive, effective_provenance
from mrm.params.realize import PlantParams, RealizeError, realize
from mrm.params.relations import OverdeterminedError, UnderdeterminedError, validation_relation_residuals
from mrm.params.table import diff, explain, show, table, validate
from mrm.params.units import helper_from_si, helper_split_unit_suffix, helper_to_si

__all__ = ["io_load_device", "Config", "Leaf", "UncertaintyEntry", "VariationEntry", "ConfigError", "ArtefactError", "realize",
           "PlantParams", "RealizeError", "derive", "Derived", "effective_provenance", "OverdeterminedError",
           "UnderdeterminedError", "validation_relation_residuals", "helper_to_si", "helper_from_si", "helper_split_unit_suffix", "helper_evidence_rank", "helper_weakest_evidence",
           "explain", "table", "show", "diff", "validate"]
