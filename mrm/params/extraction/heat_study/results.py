# Store a complete thermal comparison with the outputs of the study that produced it.
from __future__ import annotations

import json
from pathlib import Path

from mrm.params.extraction.heat_study.artifacts import _helper_jsonable


# Save the named comparison alongside the per-device response files so independent studies keep independent results.
def io_write_comparison(
    out: Path,  # out = directory (1) - output directory selected for this thermal study - type Path
    name: str,  # name = comparison (1) - name identifying the independent calculation - type str scalar
    payload: dict,  # payload = result (mixed units) - source settings, predictions and residuals - type dict
) -> (
    None  # return = None - write the comparison as readable JSON in the selected study directory - type None
):
    # The study can run a comparison before generating any per-device response files.
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    # Include the comparison name so the analytic and three-dimensional checks can coexist.
    (out / f"{name}.json").write_text(json.dumps(_helper_jsonable(payload), indent=2) + "\n")
