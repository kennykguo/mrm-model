# Import the controller ranking from a saved comparison experiment.
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Callable

from mrm.validation.reporting.definitions import (
    COMPARE_FILE,
)
from mrm.validation.reporting.provenance import (
    _io_log_to_stderr,
    _packing_part_meta,
    io_validation_input_hashes,
)


# computed part - ranking (section 5)
# compute controller rank stability across worlds with the compare experiment.
# run experiments/study-compare-locks.yaml on `preset` with `n_mc` Latin-hypercube worlds.
# if `compare_run` is supplied, read that existing run's summary instead.
def assembly_controller_ranking(
    preset: str,  # preset = device (1) - preset name or device file that the compare experiment extends - type str
    *,
    n_mc: int = 256,  # n_mc = worlds (1) - Latin-hypercube worlds in a new compare run - type int scalar
    compare_run: str | Path | None = None,  # compare_run = run (1) - saved compare run directory to import, or None to run the experiment - type str | Path | None
    n_threads: int = 4,  # n_threads = threads (1) - kernel threads for a new compare run - type int scalar
    log: Callable[[str], None] = _io_log_to_stderr,  # log = progress (1) - callback that receives progress messages - type Callable[[str], None]
) -> dict:  # return = ranking (mixed units) - meta, rank_metrics, rank_stability and a summary for each controller - type dict
    t0 = time.perf_counter()
    # read the existing run's summary when compare_run is supplied.
    if compare_run is not None:
        run_dir = Path(compare_run)
        # read the run's metrics and manifest from its directory.
        metrics = json.loads((run_dir / "metrics.json").read_text())
        manifest = json.loads((run_dir / "manifest.json").read_text())
        # only a run of kind compare holds the controller ranking summary.
        if metrics.get("kind") != "compare" or manifest.get("kind") != "compare":
            raise ValueError(f"{run_dir} is not a compare run")
        # Each saved case belongs to the run that produced it. Use its inputs even when imported into another study.
        inputs = manifest.get("source") or {}
        files = [entry["file"] for entry in inputs.get("chain", ()) if entry.get("file")] or manifest.get("files", [])
        summary = metrics["summary"]
        run_git = manifest.get("git") or {}
        source = {"run_dir": str(run_dir), "run_id": manifest.get("run_id"),
                  "experiment_hash": manifest.get("experiment_hash"),
                  "run_git": {"commit": run_git.get("commit"), "dirty": run_git.get("dirty")},
                  "run_wall_s": manifest.get("wall_s"), "files": files,
                  "run_config_hash": manifest.get("config_hash")}
        # Reading an old result today must preserve its simulation date, revision and cost.
        metadata = {"computed_utc": manifest.get("created_utc"), "git": run_git, "wall_s": manifest.get("wall_s"),
                    "config_hash": {"source run": manifest.get("config_hash")}, "source": source, "imported": True}
    else:
        # otherwise run compare_locks.yaml on the preset with n_mc worlds.
        import yaml

        from mrm.sim import experiment
        doc = yaml.safe_load(COMPARE_FILE.read_text())
        # The temporary experiment lives elsewhere. Anchor an explicitly supplied preset file to its original folder.
        doc["extends"] = str(Path(preset).resolve()) if Path(preset).is_file() else preset
        doc.setdefault("meta", {})["name"] = f"report_compare_{preset}"
        doc["experiment"]["n_mc"] = int(n_mc)
        # write the re-based experiment to a temporary file and run it without saving a run directory.
        with tempfile.TemporaryDirectory(prefix="mrm_report_") as td:
            # place the experiment file inside the temporary directory.
            f = Path(td) / "compare.yaml"
            f.write_text(yaml.safe_dump(doc, sort_keys=False))
            res = experiment.io_run_experiment(str(f), write=False, log=log, options={"n_threads": int(n_threads)})
        summary = res.summary
        source = {"experiment": "experiments/study-compare-locks.yaml re-based on the preset", "n_mc": int(n_mc),
                  "experiment_hash": res.experiment_hash[:16]}
        metadata = _packing_part_meta({"LIGHTMATTER_2026": preset}, t0, source=source, code_sha256=io_validation_input_hashes("ranking"))
    controllers = {}
    # copy the nominal, worst-corner and quantile summaries of each controller.
    for label, ctrl in summary.get("controllers", {}).items():
        controllers[label] = {"nominal": ctrl.get("nominal"), "worst_corner_overall": ctrl.get("worst_corner_overall"),
                              "worst_corner": {k: v for k, v in (ctrl.get("worst_corner") or {}).items()},
                              "quantiles": {k: v for k, v in (ctrl.get("quantiles") or {}).items()}}
    return {"meta": metadata, "rank_metrics": summary.get("rank_metrics"),
            "rank_stability": summary.get("rank_stability"), "controllers": controllers}
