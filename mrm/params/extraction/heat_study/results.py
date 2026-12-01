# Save a named auxiliary study result in the temporary study cache.
from __future__ import annotations

import json
import pathlib
import tempfile

from mrm.params.extraction.heat_study.artifacts import _jsonable


# Stage results are recorded in the sidecars.
# this keeps a copy outside the artefact folder for debugging.
def _write_aux(out, name: str, payload: dict):
    d = pathlib.Path(tempfile.gettempdir()) / "mrm_thermal_stage_cache"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.json").write_text(json.dumps(_jsonable(payload), indent=1))
