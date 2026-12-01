"""Review package functions in isolation and save a resumable report for each definition."""
import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

from linting.structure.check import ROOT, TARGETS
from . import excerpt, model_review


def reviewer_signature(model):
    return (Path(model_review.__file__).read_bytes() + Path(excerpt.__file__).read_bytes()
            + model_review.PROMPT.encode() + model.encode())


def report_state(destination, fingerprint):
    try:
        saved = json.loads(destination.read_text())
    except FileNotFoundError:
        return "missing"
    except (UnicodeError, json.JSONDecodeError):
        return "unreadable"
    if not isinstance(saved, dict):
        return "unreadable"
    if saved.get("fingerprint") != fingerprint:
        return "stale"
    if isinstance(saved.get("steps"), list):
        return "complete"
    return "failed" if "error" in saved else "unreadable"


def status(paths, output, model):
    reviewer = reviewer_signature(model)
    counts = Counter()
    for path in paths:
        path = path.resolve()
        source = path.read_bytes()
        fingerprint = hashlib.sha256(reviewer + source).hexdigest()
        directory = output / path.relative_to(ROOT).with_suffix("")
        for name in excerpt.definitions(ast.parse(source)):
            counts[report_state(directory / f"{name}.json", fingerprint)] += 1
    return counts


def run(paths, output, model, jobs=1, attempts=1):
    reviewer = reviewer_signature(model)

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
            if report_state(destination, fingerprint) == "complete":
                continue
            print(f"{relative}:{node.lineno} {name}", flush=True)
            report = {"file": str(relative), "function": name, "line": node.lineno,
                      "model": model, "fingerprint": fingerprint}
            for attempt in range(attempts):
                try:
                    report["steps"] = model_review.review_function(
                        model, excerpt.function_lines(lines, node), [], target=(path, name))
                    break
                except (ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as error:
                    print(f"  review failed - {error}", flush=True)
                    if attempt + 1 == attempts:
                        report["error"] = str(error)
            # An edited module needs a fresh isolated reading from its current source.
            if path.read_bytes() != source:
                print(f"  {relative} changed during review; rerun this module", flush=True)
                return failures + 1
            if report_state(destination, fingerprint) == "complete":
                continue
            failures += int("error" in report)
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
    parser.add_argument("--attempts", type=int, default=2, help="maximum review attempts per function in this run")
    parser.add_argument("--status", action="store_true", help="count current and outstanding reviews without running a model")
    args = parser.parse_args()
    if args.jobs < 1 or args.attempts < 1:
        parser.error("--jobs and --attempts must be positive")
    try:
        if args.status:
            counts = status(args.paths, args.output, args.model)
            print(f"{counts['complete']}/{counts.total()} current function reviews complete")
            for state in ("missing", "stale", "failed", "unreadable"):
                print(f"{state}: {counts[state]}")
            return
        failures = run(args.paths, args.output, args.model, args.jobs, args.attempts)
    except (OSError, ValueError) as error:
        parser.exit(2, f"review interrupted - {error}\n")
    if failures:
        parser.exit(2, f"{failures} function reviews require another attempt\n")


if __name__ == "__main__":
    main()
