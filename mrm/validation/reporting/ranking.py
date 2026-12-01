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
    _log_to_stderr,
    _part_meta,
)


# computed part - ranking (section 5)
# compute controller rank stability across worlds with the compare experiment.
# run experiments/examples/compare_locks.yaml on `preset` with `n_mc` Latin-hypercube worlds.
# if `compare_run` is supplied, read that existing run's summary instead.
def compute_ranking(preset: str, *, n_mc: int = 256, compare_run: str | Path | None = None, n_threads: int = 4,
                    log: Callable[[str], None] = _log_to_stderr) -> dict:
    t0 = time.perf_counter()
    if compare_run is not None:
        run_dir = Path(compare_run)
        metrics = json.loads((run_dir / "metrics.json").read_text())
        manifest = json.loads((run_dir / "manifest.json").read_text())
        if metrics.get("kind") != "compare":
            raise ValueError(f"{run_dir} is not a compare run")
        files = [str(x) for x in (manifest.get("files") or [])]
        summary = metrics["summary"]
        run_git = manifest.get("git") or {}
        source = {"run_dir": str(run_dir), "run_id": manifest.get("run_id"),
                  "experiment_hash": manifest.get("experiment_hash"),
                  "run_git": {"commit": run_git.get("commit"), "dirty": run_git.get("dirty")},
                  "run_wall_s": manifest.get("wall_s"), "files": files}
    else:
        import yaml

        from mrm.sim import experiment
        doc = yaml.safe_load(COMPARE_FILE.read_text())
        doc["extends"] = preset
        doc.setdefault("meta", {})["name"] = f"report_compare_{preset}"
        doc["experiment"]["n_mc"] = int(n_mc)
        with tempfile.TemporaryDirectory(prefix="mrm_report_") as td:
            f = Path(td) / "compare.yaml"
            f.write_text(yaml.safe_dump(doc, sort_keys=False))
            res = experiment.run(str(f), write=False, log=log, options={"n_threads": int(n_threads)})
        summary = res.summary
        source = {"experiment": "experiments/examples/compare_locks.yaml re-based on the preset", "n_mc": int(n_mc),
                  "experiment_hash": res.experiment_hash[:16]}
    controllers = {}
    for label, ctrl in summary.get("controllers", {}).items():
        controllers[label] = {"nominal": ctrl.get("nominal"), "worst_corner_overall": ctrl.get("worst_corner_overall"),
                              "worst_corner": {k: v for k, v in (ctrl.get("worst_corner") or {}).items()},
                              "quantiles": {k: v for k, v in (ctrl.get("quantiles") or {}).items()}}
    return {"meta": _part_meta({"G26": preset}, t0, source=source), "rank_metrics": summary.get("rank_metrics"),
            "rank_stability": summary.get("rank_stability"), "controllers": controllers}
