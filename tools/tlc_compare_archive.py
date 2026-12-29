"""Compare archived ring rows with the latest plant, using the same score window in each trace."""

from pathlib import Path
import argparse
import csv
import json
import numpy as np
import h5py
import yaml
from tools.tlc_report import _detuning_trace


def main():
    """Write one row per completed run, paired with its archived result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/tlc-matrix"))
    parser.add_argument("--out", type=Path, default=Path("local/tlc/matrix-comparison.csv"))
    args = parser.parse_args()
    old = json.loads(Path("archive/tlc/ca25c5e/docs/tlc/results.json").read_text())[
        "runs"
    ]
    index = {(r["experiment"], r["controller"]): r for r in old}
    out = []
    for item in sorted(args.runs_dir.glob("*/tlc_run.json")):
        run = item.parent
        info = json.loads(item.read_text())
        cfg = yaml.safe_load((run / "experiment.resolved.yaml").read_text())
        result = json.loads((run / "metrics.json").read_text())
        name = result["name"]
        if info.get("corner"):
            name += "@" + info["corner"]
            if info.get("knowledge") == "nominal":
                name += " (nominal priors)"
        controller = cfg["controller"]["name"]
        r = index[name, controller]
        m = result["cases"]["main"]
        with h5py.File(run / "trace.h5") as f:
            t, d = _detuning_trace(f)
        # World zero follows the fork's per-ring summary. Campaign counts include all worlds.
        err = (
            d[t >= float(cfg["experiment"].get("score_from_s") or 0), 0, :]
            - np.asarray(m["lock_reference_pm"])[0]
        )
        rms = float(np.mean(np.sqrt(np.mean(err**2, axis=0))))
        r0 = r["rings"]
        campaign = r.get("campaign")
        if campaign:
            n = int(campaign["unlocked"]["ring_trials"][1])
            old_unlocked = int(campaign["unlocked"]["ring_trials"][0])
            old_wrong = int(campaign["wrong_line"]["ring_trials"][0])
        else:
            n = len(r0)
            old_unlocked = sum(not x["locked_final"] for x in r0)
            old_wrong = sum(bool(x["wrong_line_final"]) for x in r0)
        current = np.asarray(m["locked_final"], dtype=bool)
        wrong = np.asarray(m["wrong_line_final"], dtype=bool)
        assert n == current.size
        out.append(
            dict(
                experiment=name,
                controller=controller,
                old_run=r["run"],
                current_run=run.name,
                ring_trials=n,
                old_unlocked=old_unlocked,
                current_unlocked=int((~current).sum()),
                old_wrong=old_wrong,
                current_wrong=int(wrong.sum()),
                old_rms_pm=round(float(np.mean([x["rms_err_pm"] for x in r0])), 4),
                current_rms_pm=round(rms, 4),
            )
        )
    assert len(set((r["experiment"], r["controller"]) for r in out)) == len(out)
    if out:
        dest = args.out
        with dest.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=out[0].keys())
            w.writeheader()
            w.writerows(out)
        print(
            len(out),
            "matched input cases;",
            sum(
                r["old_unlocked"] != r["current_unlocked"]
                or r["old_wrong"] != r["current_wrong"]
                for r in out
            ),
            "with changed final counts",
        )


if __name__ == "__main__":
    main()
