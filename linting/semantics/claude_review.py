# send the same review passes through a Claude Code CLI session that has no tools, files or instructions of its own.
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
import shutil
import subprocess
import tempfile

from . import model_review

TRANSPORT = "claude-cli"
EXECUTABLE = "CLAUDE_REVIEW_CLI"
# the CLI may deliver the schema response through this tool. any other tool call voids the review.
STRUCTURED_OUTPUT = "StructuredOutput"
MESSAGE_BLOCKS = ("text", "thinking", "redacted_thinking", "tool_use")


def claude_executable():
    # an explicit executable overrides PATH. an unusable explicit choice never falls back to another install.
    requested = os.environ.get(EXECUTABLE)
    found = shutil.which(requested if requested is not None else "claude")
    if not found:
        raise ValueError(f"{EXECUTABLE}={requested!r} is not an executable" if requested is not None
                         else f"no claude executable on PATH - install it or set {EXECUTABLE}")
    return os.path.abspath(found)


def response_schema(payload):
    # the Codex route's schema. only the verification pass can mark a suspected gap as unsupported by its context.
    schema = deepcopy(model_review.SCHEMA)
    if payload["pass"] == "isolated":
        judgment = schema["properties"]["steps"]["items"]["properties"]["judgment"]
        judgment["enum"] = [verdict for verdict in model_review.VERDICTS if verdict != "unverified"]
    return schema


def claude_command(executable, model, schema):
    # safe mode drops CLAUDE.md, memory, hooks, plugins and MCP servers. the reviewer prompt replaces the default system prompt.
    return [executable, "--print", "--no-session-persistence", "--safe-mode", "--strict-mcp-config",
            "--disable-slash-commands", "--no-chrome", "--tools", "", "--permission-prompts", "none",
            "--model", model, "--effort", "medium", "--system-prompt", model_review.PROMPT,
            "--json-schema", json.dumps(schema), "--output-format", "stream-json", "--verbose"]


def ask_claude(model, payload):
    # an empty working directory and unsaved session prevent repo instructions and prior answers from entering the evidence.
    command = claude_command(claude_executable(), model, response_schema(payload))
    with tempfile.TemporaryDirectory(prefix="function-review-") as directory:
        result = subprocess.run(command, cwd=directory, input=json.dumps(payload),
                                text=True, capture_output=True, timeout=150)
    return strict_steps(session_response(result, model), payload["pass"] == "verification")


def tool_blocks(value):
    if isinstance(value, dict):
        if str(value.get("type", "")).endswith(("tool_use", "tool_result")):
            yield value
        for child in value.values():
            yield from tool_blocks(child)
    elif isinstance(value, list):
        for child in value:
            yield from tool_blocks(child)


def session_response(result, model):
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    if result.returncode:
        detail = (result.stderr.strip().splitlines() or lines or ["no output"])[-1]
        raise ValueError(f"Claude CLI exited with status {result.returncode} - {detail[:300]}")
    events = [json.loads(line) for line in lines]
    if not all(isinstance(event, dict) for event in events):
        raise ValueError("Claude CLI printed a malformed event")
    starts = [e for e in events if e.get("type") == "system" and e.get("subtype") == "init"]
    results = [e for e in events if e.get("type") == "result"]
    if len(starts) != 1 or len(results) != 1 or events[-1] is not results[0]:
        raise ValueError("Claude CLI session lacks one start and one final result")
    start, final = starts[0], results[0]
    # check what the session reports it had, not only the flags it was given.
    if start.get("model") != model:
        raise ValueError(f"Claude CLI ran {start.get('model')!r} instead of {model!r}")
    tools = start.get("tools")
    if not isinstance(tools, list) or set(tools) - {STRUCTURED_OUTPUT} or start.get("mcp_servers") != []:
        raise ValueError("discarded a review whose session exposed tools or MCP servers")
    answers = set()
    for event in events:
        if event.get("type") == "assistant":
            message = event.get("message")
            if not isinstance(message, dict) or message.get("model") != model:
                raise ValueError(f"an assistant message did not come from {model}")
            if not isinstance(message.get("content"), list) or any(
                    not isinstance(block, dict) or block.get("type") not in MESSAGE_BLOCKS for block in message["content"]):
                raise ValueError("discarded a review with unexpected message content")
        for block in tool_blocks(event):
            if block["type"] == "tool_use" and block.get("name") == STRUCTURED_OUTPUT and "id" in block:
                answers.add(block["id"])
            elif block["type"] != "tool_result" or block.get("tool_use_id") not in answers:
                raise ValueError("discarded a review that used a tool or outside context")
    if final.get("subtype") != "success" or final.get("is_error") is not False or final.get("permission_denials"):
        raise ValueError(f"Claude CLI review failed - {str(final.get('result') or final.get('subtype'))[:300]}")
    if "structured_output" not in final:
        raise ValueError("Claude CLI returned no structured review")
    return final["structured_output"]


def strict_steps(response, verifying):
    # reject anything the schema forbids before the shared checks read the steps.
    verdicts = model_review.VERDICTS if verifying else tuple(v for v in model_review.VERDICTS if v != "unverified")
    if not isinstance(response, dict) or set(response) != {"steps"} or not isinstance(response["steps"], list):
        raise ValueError("Claude response is not an object holding only steps")
    for step in response["steps"]:
        if (not isinstance(step, dict) or set(step) != set(model_review.FIELDS)
                or type(step["line"]) is not int or step["judgment"] not in verdicts
                or not all(isinstance(step[key], str) for key in ("question", "relationship", "comment"))
                or not isinstance(step["evidence_lines"], list)
                or any(type(number) is not int for number in step["evidence_lines"])):
            raise ValueError("Claude response step does not match the review schema")
    return response["steps"]


def main():
    parser = argparse.ArgumentParser(description="Score the three calibration cases with a Claude model through the Claude Code CLI.")
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--model", required=True, help="full model name, as the CLI reports it for the session")
    args = parser.parse_args()
    if not args.calibrate:
        parser.error("this entry point runs --calibrate. use package_review --reviewer claude for package functions")
    try:
        report = dict(model_review.calibration(args.model, ask_claude), transport=TRANSPORT)
        print(json.dumps(report, indent=2))
    except (ValueError, KeyError, TypeError, OSError, subprocess.TimeoutExpired) as error:
        parser.exit(2, f"review unavailable - {error}\n")


if __name__ == "__main__":
    main()
