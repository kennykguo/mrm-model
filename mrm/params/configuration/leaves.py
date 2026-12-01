# Read the physical value and evidence for one device property.
from __future__ import annotations

from mrm.params.configuration.artifacts import io_read_solver_value
from mrm.params.configuration.definitions import _ALTERNATIVE_FIELDS, ARTEFACT_FALLBACK_ALT, ArtefactError, MissingArtefactError
from mrm.params.configuration.records import Config, Leaf


# build a physical leaf, resolve its artefact, and collect its alternatives.
# add a default alternative for the original value when other alternatives exist.
# a missing artefact file can use the declared fallback.
# an invalid checksum, sidecar, or dotted key remains an error.
def _assembly_device_leaf(
    path: str,  # path = key (1) - dotted name of the input or uncertainty entry in the preset - type str scalar
    d: dict,  # d = declaration (mixed units) - input value, source and alternatives in the declared device units - type dict
    origin: list[str],  # origin = files (1) - preset changes that led to this declaration, in order - type list[str]
    cfg: Config,  # cfg = device (mixed units) - resolved device whose inputs and selection history are being assembled - type Config
    errs: list[str],  # errs = problems (1) - destination for diagnostics across the whole device - type list[str]
) -> (
    Leaf  # return = leaf (input units) - physical value with evidence, alternatives and its loading history - type Leaf
):
    d = dict(d)
    artefact = None
    value = d.get("value")
    from_spec = d.get("from")
    at = d.get("at")
    fell_back = False
    # A table reference can be the value of a leaf or a field beside it.
    if isinstance(value, dict) and "from" in value:
        from_spec = value["from"]
        at = value.get("at", at)
    # A literal physical input needs no offline solver output.
    if from_spec is not None:
        # Keep the source checksum and selected table coordinate beside the resolved value.
        try:
            value, artefact = io_read_solver_value(from_spec, at, cfg.data_root)
        except ArtefactError as e:
            # use a fallback only while the artefact file is missing.
            # report invalid existing files.
            fallback = (d.get("alternatives") or {}).get(ARTEFACT_FALLBACK_ALT)
            # Only a missing source file justifies using the preset’s explicit fallback value.
            if isinstance(e, MissingArtefactError) and isinstance(fallback, dict) and "value" in fallback:
                value = fallback["value"]
                # The fallback carries its own evidence about the device.
                for f in ("provenance", "generation", "source"):
                    # A field explicitly declared on the fallback replaces the original evidence field.
                    if fallback.get(f) is not None:
                        d[f] = fallback[f]
                # The run must disclose that its input came from the substitute value.
                fell_back = True
                cfg.warnings.append(f"{path}: {e}; using its '{ARTEFACT_FALLBACK_ALT}' alternative {value!r} "
                                    f"({d.get('provenance')}) until the artefact exists")
            else:
                # An invalid existing source has supplied no defensible physical value.
                errs.append(f"{path}: {e}")
                value = None
        # A successful solver lookup supplies its own evidence label unless the preset gave one.
        if not fell_back:
            # Sidecar assumptions propagate into an otherwise unlabelled solver result.
            if "provenance" not in d:
                # A failed lookup already has a diagnostic. A successful one can supply a qualified solver label.
                d["provenance"] = artefact["provenance"] if artefact is not None else "solver"
            # A number read from a solver file cannot acquire measurement provenance from the preset.
            elif artefact is not None and not str(d.get("provenance", "")).startswith("solver"):
                errs.append(f"{path}: a value taken from a solver artefact must have provenance 'solver' "
                            f"(got {d.get('provenance')!r})")
    provenance = d.get("provenance")
    # Without a source category the evidence ranking would have no defined input.
    if provenance is None:
        errs.append(f"{path}: leaf has no provenance (a number without a provenance word is a bug)")
        provenance = "assumed"
    alternatives = {}
    # Normalize each named choice so the sampler can distinguish a literal from a full declaration.
    for name, alternative in (d.get("alternatives") or {}).items():
        # A null alternative can remove an inherited choice during merging, but cannot supply a device value here.
        if alternative is None:
            errs.append(f"{path}: alternative {name!r} is null; null only removes an inherited alternative in a child "
                        f"preset")
            # There is no physical choice to store for a null entry.
            continue
        # A full alternative declares either its physical value or where to read it.
        if isinstance(alternative, dict) and ("value" in alternative or "from" in alternative):
            # Only keys outside the alternative schema indicate malformed metadata.
            bad = set(alternative) - _ALTERNATIVE_FIELDS
            # Unknown fields can hide a misspelled source or interpolation coordinate.
            if bad:
                errs.append(f"{path}: alternative {name!r} has unknown fields {sorted(bad)}")
            alternatives[str(name)] = dict(alternative)
        else:
            # Keep a marker so strict device validation can report a missing evidence declaration.
            alternatives[str(name)] = {"value": alternative, "_bare": True}
    # A named default lets a hypothesis switch back to the original physical input.
    if alternatives and "default" not in alternatives:
        alternatives["default"] = {"value": value, "provenance": provenance, "generation": d.get("generation"),
                           "source": d.get("source"), "_resolved_artefact": artefact}
    # Keep the permitted range and provenance with the value that enters realization.
    leaf_range = d.get("range")
    # Store a comparable pair of endpoints for a list or tuple, leaving invalid range declarations for validation.
    leaf = Leaf(path=path, value=value, provenance=provenance, generation=d.get("generation"), source=d.get("source"),
                range=tuple(leaf_range) if isinstance(leaf_range, (list, tuple)) else leaf_range,
                alternatives=alternatives, inherited_evidence={"provenance": provenance, "generation": d.get("generation"), "source": d.get("source")},
                note=d.get("note"), textbook=d.get("textbook"), disagrees=d.get("disagrees"), targets=d.get("targets"),
                residual=d.get("residual"), identifiable=d.get("identifiable"), origin=list(origin), artefact=artefact)
    # Record the substitute by name so the resolved experiment exposes which input was actually used.
    if fell_back:
        leaf.selected_alt = ARTEFACT_FALLBACK_ALT
        leaf.origin.append(f"artefact {from_spec!r} missing: alternative {ARTEFACT_FALLBACK_ALT!r}")
    return leaf


# make alternative `name` the value of leaf `path`.
# `why` is recorded in the leaf's origin.
def _helper_select_leaf_alternative(
    cfg: Config,  # cfg = device (mixed units) - resolved device whose inputs and selection history are being assembled - type Config
    path: str,  # path = key (1) - dotted name of the input or uncertainty entry in the preset - type str scalar
    name: str,  # name = choice (1) - alternative or corner named by the experiment - type str scalar
    why: str,  # why = reason (1) - request or dependent choice responsible for the selection - type str scalar
    errs: list[str],  # errs = problems (1) - destination for diagnostics across the whole device - type list[str]
) -> (
    None  # return = None - update the resolved device and record any inconsistent selections - type None
):
    leaf = cfg.leaves[path]
    # A leaf can only select a named alternative declared on that same physical input.
    if name not in leaf.alternatives:
        errs.append(f"alts: {path} has no alternative {name!r}; known: {sorted(leaf.alternatives)}")
        # Retain the previous value when no such alternative exists.
        return
    # Resolve any referenced table before changing the current device value.
    try:
        alternative = cfg.packing_input_alternative(path, name)
    except ArtefactError as e:
        # An invalid solver source has no usable value for this selection.
        errs.append(f"{path}: alternative {name!r}: {e}")
        # Preserve the previous selection on a failed lookup.
        return
    # Copy the evidence actually supporting the newly selected value.
    leaf.value = alternative["value"]
    leaf.provenance = alternative["provenance"]
    leaf.generation = alternative["generation"]
    leaf.source = alternative["source"]
    # A selected inline value carries no checksum from the previously active solver table.
    leaf.artefact = alternative["artefact"]
    leaf.selected_alt = name
    leaf.origin.append(f"{why}: alternative {name!r}")
