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
from . import claude_review, excerpt, model_review

REVIEWERS = ("openai", "claude")


def reviewer_signature(model, reviewer="openai"):
    signature = (Path(model_review.__file__).read_bytes() + Path(excerpt.__file__).read_bytes()
                 + model_review.PROMPT.encode() + model.encode())
    if reviewer not in REVIEWERS:
        raise ValueError(f"unknown reviewer {reviewer}")
    if reviewer == "claude":
        # A Claude review also depends on the transport that ran it. OpenAI fingerprints keep their original inputs.
        signature += b"\0" + claude_review.TRANSPORT.encode() + b"\0" + Path(claude_review.__file__).read_bytes()
    return signature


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


def status(paths, output, model, reviewer="openai"):
    reviewer = reviewer_signature(model, reviewer)
    counts = Counter()
    for path in paths:
        path = path.resolve()
        source = path.read_bytes()
        fingerprint = hashlib.sha256(reviewer + source).hexdigest()
        directory = output / path.relative_to(ROOT).with_suffix("")
        for name in excerpt.definitions(ast.parse(source)):
            counts[report_state(directory / f"{name}.json", fingerprint)] += 1
    return counts


def review_paths(requested, targets):
    """Expand package directories once so scoped retries and status use the same definitions."""
    selected = []
    for path in requested:
        path = path.resolve()
        if path.is_dir():
            matches = [source for source in targets if source.resolve().is_relative_to(path)]
            if not matches:
                raise ValueError(f"no package modules under {path}")
            selected.extend(matches)
        else:
            selected.append(path)
    return list(dict.fromkeys(selected))


def retry_response(model, payload, ask=None):
    """Remind the reviewer how to cite its own inputs after a response failed validation."""
    function = payload["function"].splitlines()
    first = int(function[0].split(maxsplit=1)[0])
    last = int(function[-1].split(maxsplit=1)[0])
    instructions = [f"Use printed function lines {first} through {last} for line and evidence_lines.",
                    "Use each reviewed line once. A clear step needs local evidence and empty relationship and comment."]
    if payload["pass"] == "verification":
        requested = [step["line"] for step in payload["candidates"]]
        instructions.append(f"Return one judgment for each of these candidate lines, exactly: {requested}.")
    return (ask or model_review.ask_codex)(model, dict(payload, response_format_reminder=instructions))


def foreign_report(destination):
    """A readable report without the Claude transport came from the OpenAI reviewer."""
    try:
        saved = json.loads(destination.read_text())
    except (FileNotFoundError, UnicodeError, json.JSONDecodeError):
        return False
    return isinstance(saved, dict) and saved.get("transport") != claude_review.TRANSPORT


def run(paths, output, model, jobs=1, attempts=1, reviewer="openai"):
    transport = reviewer
    reviewer = reviewer_signature(model, transport)
    # Every Claude attempt, including the retry, stays on the Claude CLI.
    first, again = {}, {"ask": retry_response}
    if transport == "claude":
        ask = claude_review.ask_claude
        first, again = {"ask": ask}, {"ask": lambda model, payload: retry_response(model, payload, ask)}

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
            if transport == "claude" and foreign_report(destination):
                raise ValueError(f"{destination} holds an OpenAI review - choose another --output")
            print(f"{relative}:{node.lineno} {name}", flush=True)
            report = {"file": str(relative), "function": name, "line": node.lineno,
                      "model": model, "fingerprint": fingerprint}
            if transport == "claude":
                report["transport"] = claude_review.TRANSPORT
            for attempt in range(attempts):
                try:
                    retry = again if attempt else first
                    report["steps"] = model_review.review_function(
                        model, excerpt.function_lines(lines, node), [], target=(path, name), **retry)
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
    parser.add_argument("--reviewer", choices=REVIEWERS, default="openai",
                        help="openai runs the Codex CLI. claude runs the Claude Code CLI with no tools")
    parser.add_argument("--output", type=Path, help="defaults to runs/verification-reports-and-replays/semantics, or semantics-claude for claude")
    parser.add_argument("--model", help="defaults to gpt-6-luna. claude needs the full name its CLI reports")
    parser.add_argument("--jobs", type=int, default=1, help="number of source files to review concurrently")
    parser.add_argument("--attempts", type=int, default=2, help="maximum review attempts per function in this run")
    parser.add_argument("--status", action="store_true", help="count current and outstanding reviews without running a model")
    args = parser.parse_args()
    if args.jobs < 1 or args.attempts < 1:
        parser.error("--jobs and --attempts must be positive")
    if args.reviewer == "claude" and not args.model:
        parser.error("--reviewer claude needs --model")
    model = args.model or "gpt-6-luna"
    output = args.output or ROOT / ("runs/verification-reports-and-replays/semantics-claude" if args.reviewer == "claude" else "runs/verification-reports-and-replays/semantics")
    try:
        paths = review_paths(args.paths, TARGETS)
        if args.status:
            counts = status(paths, output, model, args.reviewer)
            print(f"{counts['complete']}/{counts.total()} current function reviews complete")
            for state in ("missing", "stale", "failed", "unreadable"):
                print(f"{state}: {counts[state]}")
            return
        failures = run(paths, output, model, args.jobs, args.attempts, args.reviewer)
    except (OSError, ValueError) as error:
        parser.exit(2, f"review interrupted - {error}\n")
    if failures:
        parser.exit(2, f"{failures} function reviews require another attempt\n")


if __name__ == "__main__":
    main()
