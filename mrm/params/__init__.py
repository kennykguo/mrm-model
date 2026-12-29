# load documented design parameters and realize SI arrays for the plant.
# a preset states independent numbers with units in key suffixes and provenance describing their sources.
# io_load_device returns Config in the units declared by the preset.
# assembly_device_worlds resolves the chosen devices and converts their independent and derived quantities to SI.
# derive gives a nominal single-world view with diagnostics.
# see docs/how-to/DESCRIBE-A-DEVICE.md.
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
# cfg = params.io_load_device("lightmatter_2026_eight_ring_transmitter")
# pp = params.assembly_device_worlds(cfg, batch=64, seeds=0)
# nominal = params.assembly_nominal_diagnostics(cfg)
# the parameter views expose the rendering functions defined in table.py.
from mrm.params.config import (ArtefactError, Config, ConfigError, Leaf, UncertaintyEntry, VariationEntry, io_load_device,
                               helper_evidence_rank, helper_weakest_evidence)
from mrm.params.derive import Derived, assembly_nominal_diagnostics, helper_value_evidence
from mrm.params.realize import PlantParams, RealizeError, assembly_device_worlds
from mrm.params.relations import OverdeterminedError, UnderdeterminedError, validation_relation_residuals
from mrm.params.table import packing_parameter_differences, packing_parameter_explanation, packing_device_inputs, packing_parameter_reference, validation_preset_worlds
from mrm.params.units import helper_from_si, helper_split_unit_suffix, helper_to_si

__all__ = ["io_load_device", "Config", "Leaf", "UncertaintyEntry", "VariationEntry", "ConfigError", "ArtefactError", "assembly_device_worlds",
           "PlantParams", "RealizeError", "assembly_nominal_diagnostics", "Derived", "helper_value_evidence", "OverdeterminedError",
           "UnderdeterminedError", "validation_relation_residuals", "helper_to_si", "helper_from_si", "helper_split_unit_suffix", "helper_evidence_rank", "helper_weakest_evidence",
           "packing_parameter_explanation", "packing_parameter_reference", "packing_device_inputs", "packing_parameter_differences", "validation_preset_worlds"]
