# Check the distribution and device targets for each property shared by all rings in a world.
from __future__ import annotations

from mrm.params import schema
from mrm.params.configuration.definitions import _UNCERTAINTY_FIELDS
from mrm.params.configuration.entry_evidence import _validation_entry_evidence, _validation_entry_fields
from mrm.params.configuration.hypothesis_checks import _validation_device_hypothesis
from mrm.params.configuration.numeric_checks import _validation_numeric_uncertainty
from mrm.params.configuration.records import Config


# Distinguish physical inputs a world can draw from values determined by other inputs.
def _validation_world_uncertainty(
    cfg: Config,  # cfg = device (mixed units) - nominal device and the registry of its physical inputs - type Config
    strict: bool,  # strict = required (1) - whether the preset must supply complete provenance - type bool scalar
    errs: list[str],  # errs = problems (1) - destination for diagnostics from this preset - type list[str]
) -> (
    None  # return = None - append problems found in this declaration to the device diagnostics - type None
):
    # Each entry draws one shared physical quantity or one group of alternatives per world.
    for name, entry in cfg.uncertainty.items():
        where = f"uncertainty.{name}"
        kind = entry.fields.get("kind")
        # The kind determines which fields specify a distribution.
        if kind not in _UNCERTAINTY_FIELDS:
            errs.append(f"{where}: kind {kind!r} must be one of {sorted(_UNCERTAINTY_FIELDS)}")
            # Continue with the next entry because this one has no known sampling rule.
            continue
        # The loader records explicit override paths beside the fields supplied by the preset.
        _validation_entry_fields(entry.fields, _UNCERTAINTY_FIELDS[kind] | {"_override_paths"}, where, errs)
        _validation_entry_evidence(entry.fields, where, strict, cfg, errs)
        target = entry.fields.get("target")
        # Untargeted entries may supply a shared quantity for other calculations.
        if target is not None:
            key = schema.SCHEMA.get(target)
            # A targeted draw needs a known physical key or setting.
            if key is None:
                sugg = schema.helper_suggest_fields(target)
                # Include a nearby known key when it helps the user locate a spelling error.
                errs.append(f"{where}: target {target!r} is not a schema key"
                            + (f" (did you mean {', '.join(sugg)}?)" if sugg else ""))
                # The unknown key has no physical units, bounds or device level to validate.
                continue
            # Sampling a derived value would bypass the physical relation that determines it.
            if key.derived_only:
                errs.append(f"{where}: target {target!r} is derived; vary an input instead")
            # A numeric draw needs a base value in the selected device.
            if kind != "hypothesis" and key.physical and target not in cfg.leaves:
                errs.append(f"{where}: target {target!r} is not set in this config")
            # A free relation member is solved after the independent inputs are drawn.
            if kind != "hypothesis" and cfg.validation_input_is_given(target) is False and target in cfg.leaves:
                errs.append(f"{where}: target {target!r} is a free relation member (null or derived); vary an input")
        # A named hypothesis selects one consistent set of physical alternatives.
        if kind == "hypothesis":
            _validation_device_hypothesis(cfg, entry, where, strict, errs)
        else:
            # An interval or distribution defines numerical values in native, offset or scale units.
            _validation_numeric_uncertainty(cfg, entry, where, errs)
