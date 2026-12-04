"""Repeat one saved thermal-fade experiment with its original settings and compare every saved score.

Run from the repository root. The input is a saved run containing tlc_run.json and metrics.json.
The output is a timestamped v2 replay, with comparison.json linking its scores to the earlier run.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml

from tools.tlc_run import run_with_telemetry

FADE = "tlc_software_strict_aligned_thermal_fade"


def read(directory, file):
    return json.loads((directory / file).read_text())


def compare_scores(previous, current):
    """Compare each saved value, including every ring of each sampled bank."""
    mismatches = []

    def compare(key, left, right):
        if isinstance(left, dict) and isinstance(right, dict):
            for child in sorted(left.keys() | right.keys()):
                path = f"{key}.{child}" if key else child
                if child not in left or child not in right:
                    mismatches.append(path)
                else:
                    compare(path, left[child], right[child])
        elif left != right:
            a, b = np.asarray(left), np.asarray(right)
            if a.dtype.kind not in "fiu" or b.dtype.kind not in "fiu" or not np.array_equal(a, b, equal_nan=True):
                mismatches.append(key)

    compare("", previous, current)
    return mismatches


def repeat(source, output):
    old = read(source, "manifest.json")
    settings = read(source, "tlc_run.json")
    overrides = settings["overrides"]
    controllers = [s for s in overrides if s.startswith("controller.name=")]
    if controllers != ["controller.name=" + FADE]:
        raise ValueError(f"{source}: expected the thermal-fade controller")
    # Earlier manifests keep the experiment name used when the scores were recorded.
    previous_names = {'tlc_a1': 'tlc_nearby_heater_cycle', 'tlc_a1_pd_adjacent': 'tlc_monitor_heater_cycle'}
    name = previous_names.get(old["name"], old["name"])
    setups = [p for p in Path("experiments").glob("*.yaml")
              if yaml.safe_load(p.read_text())["meta"]["name"] == name]
    if len(setups) != 1:
        raise ValueError(f"{old['name']}: expected one current experiment, found {setups}")
    slug = source.parent.name
    parent = output / slug
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=parent) as staging:
        new = run_with_telemetry(str(setups[0]), staging, overrides, settings["alts"],
                                 {"corner": settings["corner"]} if "corner" in settings else {},
                                 knowledge=settings.get("knowledge", "corner"))
        manifest = read(new, "manifest.json")
        cases = read(new, "metrics.json")["cases"]
        scores = cases["worlds" if manifest["kind"] == "mc" else "main"]
        prior = read(source, "metrics.json")["cases"]["main"]
        differences = compare_scores(prior, scores)
        locked = np.asarray(scores["locked_final"]) & ~np.asarray(scores["wrong_line_final"])
        result = dict(original=old["run_id"], current=manifest["run_id"], score_fields=len(prior),
                      different_fields=differences, rings_locked_per_bank=locked.sum(axis=1).tolist())
        (new / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
        stamp = datetime.fromisoformat(manifest["created_utc"]).strftime("%Y-%m-%d_%H-%M-%S_UTC")
        destination = parent / f"{slug}__{stamp}__{old['run_id'][-8:]}"
        new.rename(destination)
    print(destination, flush=True)
    return bool(differences)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/experiments/thermal-fade-v2"))
    args = parser.parse_args()
    raise SystemExit(repeat(args.source, args.output))
