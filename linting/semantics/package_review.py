"""Review package functions in isolation and save a resumable report for each definition."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

from linting.structure.check import ROOT, TARGETS
from . import excerpt, model_review


def run(paths, output, model, jobs=1):
    reviewer = (Path(model_review.__file__).read_bytes() + Path(excerpt.__file__).read_bytes()
                + model_review.PROMPT.encode() + model.encode())

    def review_module(path):
        path = path.resolve()
        relative = path.relative_to(ROOT)
        source = path.read_bytes()
        fingerprint = hashlib.sha256(reviewer + source).hexdigest()
        lines = source.decode().splitlines()
        directory = output / relative.with_suffix("")
        directory.mkdir(parents=True, exist_ok=True)
        failures = 0
        for name, node in excerpt.definitions(ast.parse(source)).items():
            destination = directory / f"{name}.json"
            if destination.exists():
                saved = json.loads(destination.read_text())
                if saved.get("fingerprint") == fingerprint and "steps" in saved:
                    continue
            print(f"{relative}:{node.lineno} {name}", flush=True)
            report = {"file": str(relative), "function": name, "line": node.lineno,
                      "model": model, "fingerprint": fingerprint}
            try:
                report["steps"] = model_review.review_function(
                    model, excerpt.function_lines(lines, node), [], target=(path, name))
            except (ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as error:
                # Leave failed responses eligible for retry. Preserve the source location and reason.
                report["error"] = str(error)
                failures += 1
                print(f"  review failed - {error}", flush=True)
            with NamedTemporaryFile(mode="w", dir=directory, delete=False) as stream:
                json.dump(report, stream, indent=2)
                stream.write("\n")
            Path(stream.name).replace(destination)
        return failures

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return sum(pool.map(review_module, paths))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="*", default=TARGETS)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/checks/semantics")
    parser.add_argument("--model", default="gpt-6-luna")
    parser.add_argument("--jobs", type=int, default=1, help="number of source files to review concurrently")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    try:
        failures = run(args.paths, args.output, args.model, args.jobs)
    except (OSError, ValueError) as error:
        parser.exit(2, f"review interrupted - {error}\n")
    if failures:
        parser.exit(2, f"{failures} function reviews require another attempt\n")


if __name__ == "__main__":
    main()
