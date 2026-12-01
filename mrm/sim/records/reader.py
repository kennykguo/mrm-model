"""Open the trace, scores and resolved experiment in one saved run directory."""
from __future__ import annotations

import json
from pathlib import Path
from .trace import io_read_trace


MANIFEST_SCHEMA = "mrm.run/1"


# reading and comparing runs
# load manifest, optional metrics, HDF5 data, and resolved YAML from a run directory.
# require manifest.json.
# return missing optional metrics or YAML as None and missing HDF5 content as an empty mapping.
def io_read_run(
    run_dir: str | Path,  # run_dir = directory (1) - saved experiment directory containing its completed manifest - type str | Path
) -> (
    dict  # return = run (native units) - directory, manifest, scores, trace and resolved experiment text when present - type dict
):
    directory = Path(run_dir)
    # The runner publishes its manifest after it finishes writing the other run records.
    if not (directory / "manifest.json").exists():
        # A directory without that marker may be an interrupted or still-running experiment.
        raise FileNotFoundError(f"{directory}: not a run directory (no manifest.json)")
    # Read the exact case and world selections the writer recorded.
    with open(directory / "manifest.json") as stream:
        manifest = json.load(stream)
    metrics = None
    # Some historical or partial results contain trace data without a human-readable metrics summary.
    if (directory / "metrics.json").exists():
        # Read the stored summary when present to retain its original score representation.
        with open(directory / "metrics.json") as stream:
            metrics = json.load(stream)
    # An absent trace is an empty record and cannot establish that a repeat reproduced the physics.
    trace = io_read_trace(directory / "trace.h5") if (directory / "trace.h5").exists() else {}
    # Preserve the actual resolved YAML text when the original run saved it.
    resolved_yaml = (directory / "experiment.resolved.yaml").read_text() if (directory / "experiment.resolved.yaml").exists() else None
    return {"dir": directory, "manifest": manifest, "metrics": metrics, "trace": trace, "resolved_yaml": resolved_yaml}
