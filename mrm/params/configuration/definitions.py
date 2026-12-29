# Configuration paths, admissible fields and evidence labels.
from __future__ import annotations

import difflib
import re
from pathlib import Path
from typing import Any, Iterable

PACKAGE_DIR = Path(__file__).resolve().parents[1]


PRESET_DIR = PACKAGE_DIR / "presets"


DATA_ROOT = PACKAGE_DIR.parent / "data"           # "extracted/<file>" resolves under mrm/data/


SOURCES_FILE = PACKAGE_DIR / "sources.yaml"


# the closed set of provenance words, ranked strongest first.
# `private` (NDA answers from Lightmatter) ranks with measured data, just below printed.
# `override` has no supporting source.
# `derived` is not ranked — it takes the weakest rank of its inputs.
PROVENANCE_RANK = ("printed", "private", "read-off", "calibrated", "inferred", "solver", "literature", "assumed",
                   "override")


PROVENANCE_WORDS = frozenset(PROVENANCE_RANK) | {"derived"}


# hardware-generation tags a leaf may carry ("none" for no generation)
GENERATIONS = frozenset({"LIGHTMATTER_2025", "LIGHTMATTER_2026", "EVK100", "L20", "M1000", "Guide", "OCP", "OCI", "GF", "PAT", "none"})


# fields a provenance leaf mapping may have
LEAF_FIELDS = frozenset({"value", "from", "at", "provenance", "generation", "source", "range", "alternatives", "note",
                         "textbook", "disagrees", "targets", "residual", "identifiable"})


# allowed fields for a leaf alternative
_ALTERNATIVE_FIELDS = frozenset({"value", "from", "at", "provenance", "generation", "source", "note"})


# these file kinds need provenance, generation, and source for physical values.
# experiment files are not strict
_STRICT_KINDS = ("preset", "corner", "private", "test")


# name of the leaf alternative that a missing `from:` artefact falls back to, until the extraction has made it
ARTEFACT_FALLBACK_ALT = "fallback"


# provenance string — a word with an optional qualifier in parentheses
_PROVENANCE_RE = re.compile(r"^([a-z-]+)(?:\((.*)\))?$")


# allowed fields of an uncertainty entry, by kind
_UNCERTAINTY_COMMON_FIELDS = {"kind", "provenance", "generation", "source", "note", "textbook", "disagrees"}


_UNCERTAINTY_FIELDS = {
    "hypothesis": _UNCERTAINTY_COMMON_FIELDS | {"choices", "target", "nominal", "weights", "select", "follows", "map"},
    "interval": _UNCERTAINTY_COMMON_FIELDS | {"target", "mode", "low", "high", "dist", "nominal", "corners", "select"},
    "dist": _UNCERTAINTY_COMMON_FIELDS | {"target", "mode", "dist", "mean", "sigma", "truncate", "nominal", "corners",
                                          "select"},
}


# allowed fields of a path-keyed variation entry
_VARIATION_FIELDS = {"level", "dist", "mode", "die_sigma", "ring_sigma", "line_sigma", "rel_sigma", "corr_length_um",
                     "truncate", "provenance", "generation", "source", "note"}


# the correlated geometry errors of variation.geometry, and the fields of each one and of the whole block
_GEOMETRY_DIMS = ("width", "thickness", "slab", "gap_through", "gap_drop")


_GEOMETRY_DIM_FIELDS = {"die_sigma_nm", "ring_sigma_nm", "corr_length_um"}


_GEOMETRY_FIELDS = set(_GEOMETRY_DIMS) | {"jacobians", "width_closes_gaps", "provenance", "generation", "source",
                                          "note"}


# one or more problems in a config.
# `errors` lists them all.
class ConfigError(ValueError):
    # Preserve each problem separately so the experiment author can correct all reported fields together.
    def __init__(
        self: ConfigError,  # self = error (1) - exception holding the detected configuration problems - type ConfigError
        errors: list[str] | str,  # errors = messages (1) - one explanation or a list of explanations - type list[str] or str
    ) -> (
        None  # return = None - initialize the exception message and keep the individual problems - type None
    ):
        # A single message is already complete and must stay together when building the list.
        self.errors = [errors] if isinstance(errors, str) else list(errors)
        # Several independent faults get one line each in the command-line diagnostic.
        super().__init__("\n  - " + "\n  - ".join(self.errors) if len(self.errors) > 1 else self.errors[0])


# a `from:` artefact is missing, has no sidecar, or fails its sha256 check.
class ArtefactError(ConfigError):
    pass


# Only a missing physical table permits a preset to substitute its declared fallback value.
class MissingArtefactError(ArtefactError):
    pass


# return the provenance rank, where zero is strongest.
# use the weakest word found in the base word or its qualifier.
# for example, `solver(assumed-geometry)` has the rank of `assumed`.
def helper_evidence_rank(
    prov: str,  # prov = label (1) - source category with optional parenthesized assumptions - type str scalar
) -> (
    int  # return = rank (1) - index of the weakest evidence in the label, zero is strongest - type int scalar
):
    match = _PROVENANCE_RE.match(prov or "")
    # An unreadable label has no evidence to compare with a known source.
    if not match:
        return len(PROVENANCE_RANK)
    word, qualifier = match.group(1), match.group(2)
    # An unknown base word can claim no more authority than an explicit override.
    rank = PROVENANCE_RANK.index(word) if word in PROVENANCE_RANK else len(PROVENANCE_RANK) - 1
    # The geometry or material assumption inside a solver label can limit its authority.
    if qualifier:
        # Each independent input can contribute its own evidence label.
        for token in re.split(r"[^a-z-]+", qualifier):
            # Source labels may include a hyphenated input name such as assumed-geometry.
            for candidate in PROVENANCE_RANK:
                # Taking the larger index keeps the least certain contributing source.
                if token == candidate or token.startswith(candidate + "-"):
                    rank = max(rank, PROVENANCE_RANK.index(candidate))
    return rank


# Assign a derived quantity the evidence label of its weakest documented input.
def helper_weakest_evidence(
    provs: Iterable[str],  # provs = labels (1) - source labels attached to the inputs of a calculation - type Iterable[str]
) -> (
    str  # return = label (1) - least certain input label, or assumed for unlabelled inputs - type str scalar
):
    labels = [label for label in provs if label]
    # An unlabelled derivation has no stronger support than an assumption.
    if not labels:
        return "assumed"
    return max(labels, key=helper_evidence_rank)


# Collect malformed source labels so the device author can fix their field paths together.
def _validation_evidence_label(
    prov: Any,  # prov = label (1) - source value read from an unvalidated YAML field - type Any
    where: str,  # where = path (1) - location of the field in the device document - type str scalar
    errs: list[str],  # errs = problems (1) - destination for diagnostics from this document - type list[str]
) -> (
    None  # return = None - append an explanation when the field cannot identify its source - type None
):
    # Only text can name a source category and its optional qualifier.
    if not isinstance(prov, str):
        errs.append(f"{where}: provenance must be a string, got {prov!r}")
        # A nontext value has no spelling to check further.
        return
    match = _PROVENANCE_RE.match(prov)
    # Reject unknown base categories while allowing free text inside a qualifier.
    if not match or match.group(1) not in PROVENANCE_WORDS:
        suggestions = difflib.get_close_matches(prov, sorted(PROVENANCE_WORDS), n=1)
        # A close spelling helps locate a typo without silently changing the evidence.
        hint = f" (did you mean {suggestions[0]!r}?)" if suggestions else ""
        errs.append(f"{where}: provenance {prov!r} is not one of {sorted(PROVENANCE_WORDS)}{hint}")
