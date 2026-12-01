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
GENERATIONS = frozenset({"G25", "G26", "EVK100", "L20", "M1000", "Guide", "OCP", "OCI", "GF", "PAT", "none"})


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
    def __init__(self, errors: list[str] | str):
        self.errors = [errors] if isinstance(errors, str) else list(errors)
        super().__init__("\n  - " + "\n  - ".join(self.errors) if len(self.errors) > 1 else self.errors[0])


# a `from:` artefact is missing, has no sidecar, or fails its sha256 check.
class ArtefactError(ConfigError):
    pass


# return the provenance rank, where zero is strongest.
# use the weakest word found in the base word or its qualifier.
# for example, `solver(assumed-geometry)` has the rank of `assumed`.
def provenance_rank(prov: str) -> int:
    match = _PROVENANCE_RE.match(prov or "")
    if not match:
        return len(PROVENANCE_RANK)
    word, qualifier = match.group(1), match.group(2)
    rank = PROVENANCE_RANK.index(word) if word in PROVENANCE_RANK else len(PROVENANCE_RANK) - 1
    if qualifier:
        for token in re.split(r"[^a-z-]+", qualifier):
            for candidate in PROVENANCE_RANK:
                if token == candidate or token.startswith(candidate + "-"):
                    rank = max(rank, PROVENANCE_RANK.index(candidate))
    return rank


# return the weakest input provenance, or `assumed` if no input is known.
def weakest(provs: Iterable[str]) -> str:
    provs = [p for p in provs if p]
    if not provs:
        return "assumed"
    return max(provs, key=provenance_rank)


# append an error when `prov` is not a known provenance word (with an optional `(qualifier)`).
def _check_provenance_word(prov: Any, where: str, errs: list[str]) -> None:
    if not isinstance(prov, str):
        errs.append(f"{where}: provenance must be a string, got {prov!r}")
        return
    match = _PROVENANCE_RE.match(prov)
    if not match or match.group(1) not in PROVENANCE_WORDS:
        suggestions = difflib.get_close_matches(prov, sorted(PROVENANCE_WORDS), n=1)
        hint = f" (did you mean {suggestions[0]!r}?)" if suggestions else ""
        errs.append(f"{where}: provenance {prov!r} is not one of {sorted(PROVENANCE_WORDS)}{hint}")
