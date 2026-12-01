# Check the origin of a distribution independently of the physical quantity it describes.
from __future__ import annotations

import difflib
from collections.abc import Collection

from mrm.params.configuration.definitions import GENERATIONS, _validation_evidence_label
from mrm.params.configuration.records import Config


# Report unrecognized fields without changing the device document.
def _validation_entry_fields(
    fields: dict,  # fields = declaration (mixed units) - settings and provenance of this distribution - type dict
    allowed: Collection[str],  # allowed = names (1) - fields accepted for this kind of entry - type Collection[str]
    where: str,  # where = location (1) - path of the entry in the device document - type str scalar
    errs: list[str],  # errs = problems (1) - destination for diagnostics from this preset - type list[str]
) -> (
    None  # return = None - append problems found in this declaration to the device diagnostics - type None
):
    # A field outside the declared set will have no meaning to the world sampler.
    unknown = fields.keys() - allowed
    # Report each typo so the experiment author can repair them together.
    for name in sorted(unknown, key=str):
        similar = difflib.get_close_matches(str(name), sorted(allowed), n=1)
        # Suggest an alternative only when a valid field is close to the supplied spelling.
        hint = f" (did you mean {similar[0]!r}?)" if similar else ""
        errs.append(f"{where}: unknown field {name!r}{hint}")


# Check which device generation and evidence source support this uncertainty or variation entry.
def _validation_entry_evidence(
    fields: dict,  # fields = declaration (mixed units) - settings and provenance of this distribution - type dict
    where: str,  # where = location (1) - path of the entry in the device document - type str scalar
    strict: bool,  # strict = required (1) - whether the preset must supply complete provenance - type bool scalar
    cfg: Config,  # cfg = device (mixed units) - nominal device and the registry of its physical inputs - type Config
    errs: list[str],  # errs = problems (1) - destination for diagnostics from this preset - type list[str]
) -> (
    None  # return = None - append problems found in this declaration to the device diagnostics - type None
):
    prov = fields.get("provenance")
    # Absent provenance cannot identify the supporting device generation or source.
    if prov is None:
        # A shipped preset must identify its evidence, even when the quantity is assumed.
        if strict:
            errs.append(f"{where}: entry has no provenance")
        # With no provenance label its evidence category cannot be checked.
        return
    _validation_evidence_label(prov, where, errs)
    # An explicit experiment override records the author’s choice instead of a device measurement.
    if strict and prov != "override":
        # Both generation and citation are needed to trace a claim to the device it describes.
        for f in ("generation", "source"):
            # A missing reference breaks the chain from this entry to the evidence.
            if fields.get(f) is None:
                errs.append(f"{where}: entry has no {f}")
    generation = fields.get("generation")
    # A supplied generation must identify one of the recognized device generations.
    if generation is not None and generation not in GENERATIONS:
        errs.append(f"{where}: generation {generation!r} not in {sorted(GENERATIONS)}")
    source = fields.get("source")
    # When a source register is available a citation must resolve to an entry in it.
    if source is not None and cfg.sources is not None and str(source) not in cfg.sources:
        errs.append(f"{where}: source {source!r} is not a known source key")
