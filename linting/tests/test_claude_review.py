"""Isolation, strict parsing, identity and reuse of the Claude CLI review route, using a recorded fake CLI."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from linting.semantics import claude_review, excerpt, model_review, package_review

MODEL = "claude-test-model"
SOURCE = "def heat():\n    return 1\n"


def step(line, judgment="clear", **changes):
    gap = judgment != "clear"
    return dict({"line": line, "question": "why one?", "evidence_lines": [line], "judgment": judgment,
                 "relationship": "the unit gain is unstated" if gap else "",
                 "comment": "# the gain is one by definition." if gap else ""}, **changes)


def session(response, model=MODEL, tools=("StructuredOutput",), extra=(), **final):
    events = [{"type": "system", "subtype": "init", "model": model, "tools": list(tools), "mcp_servers": []},
              {"type": "assistant", "message": {"model": model, "content": [
                  {"type": "thinking", "thinking": "check the return"},
                  {"type": "tool_use", "id": "answer", "name": "StructuredOutput", "input": response}]}},
              {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "answer", "content": "ok"}]}},
              *extra,
              dict({"type": "result", "subtype": "success", "is_error": False, "permission_denials": [],
                    "structured_output": response}, **final)]
    return "\n".join(json.dumps(event) for event in events) + "\n"


class FakeCLI:
    """Record every subprocess call. Each reply is stdout text or a (returncode, stdout, stderr) triple."""

    def __init__(self, monkeypatch, tmp_path, *replies):
        self.executable = tmp_path / "bin" / "claude-custom"
        self.executable.parent.mkdir()
        self.executable.write_text("#!/bin/sh\nexit 99\n")
        self.executable.chmod(0o755)
        monkeypatch.setenv(claude_review.EXECUTABLE, str(self.executable))
        monkeypatch.setattr(subprocess, "run", self)
        self.replies = list(replies)
        self.calls = []

    def __call__(self, command, **options):
        self.calls.append(dict(options, command=command, workspace=sorted(os.listdir(options["cwd"]))))
        reply = self.replies.pop(0)
        code, stdout, stderr = reply if isinstance(reply, tuple) else (0, reply, "")
        return subprocess.CompletedProcess(command, code, stdout, stderr)


def option(command, flag):
    return command[command.index(flag) + 1]


def test_a_call_sends_only_the_prompt_payload_and_codex_schema_to_a_toolless_session(tmp_path, monkeypatch):
    payload = {"pass": "isolated", "function": "    1  def heat():\n    2      return 1", "focus_line": 2}
    codex_schemas = []
    def codex(command, **options):
        codex_schemas.append(json.loads((Path(options["cwd"]) / "schema.json").read_text()))
        raise subprocess.TimeoutExpired(command, 0)
    monkeypatch.setattr(subprocess, "run", codex)
    with pytest.raises(subprocess.TimeoutExpired):
        model_review.ask_codex("gpt", payload)
    cli = FakeCLI(monkeypatch, tmp_path, session({"steps": [step(2)]}))
    assert claude_review.ask_claude(MODEL, payload) == [step(2)]
    call, = cli.calls
    command = call["command"]
    assert command[0] == str(cli.executable)
    assert call["workspace"] == [] and not Path(call["cwd"]).exists()
    assert not Path(call["cwd"]).resolve().is_relative_to(excerpt.ROOT)
    assert call["input"] == json.dumps(payload)
    assert option(command, "--system-prompt") == model_review.PROMPT
    assert json.loads(option(command, "--json-schema")) == codex_schemas[0]
    assert "unverified" not in codex_schemas[0]["properties"]["steps"]["items"]["properties"]["judgment"]["enum"]
    assert option(command, "--tools") == "" and option(command, "--model") == MODEL
    assert option(command, "--output-format") == "stream-json"
    assert {"--print", "--safe-mode", "--strict-mcp-config", "--no-session-persistence",
            "--disable-slash-commands", "--no-chrome"} <= set(command)
    assert not {"--mcp-config", "--add-dir", "--fallback-model", "--resume", "--continue", "--chrome",
                "--allowed-tools", "--settings", "--dangerously-skip-permissions"} & set(command)
    assert option(command, "--permission-prompts") == "none"


def test_the_executable_comes_from_the_override_or_path_and_never_falls_back(tmp_path, monkeypatch):
    install = tmp_path / "path"
    install.mkdir()
    (install / "claude").write_text("#!/bin/sh\n")
    (install / "claude").chmod(0o755)
    monkeypatch.setenv("PATH", str(install))
    monkeypatch.delenv(claude_review.EXECUTABLE, raising=False)
    assert claude_review.claude_executable() == str(install / "claude")
    monkeypatch.setenv(claude_review.EXECUTABLE, str(tmp_path / "absent"))
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: calls.append(args))
    with pytest.raises(ValueError, match=claude_review.EXECUTABLE):
        claude_review.ask_claude(MODEL, {"pass": "isolated", "function": "    1  pass"})
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.delenv(claude_review.EXECUTABLE)
    with pytest.raises(ValueError, match="PATH"):
        claude_review.claude_executable()
    assert calls == []


@pytest.mark.parametrize("stdout", [
    session({"steps": []}, tools=("StructuredOutput", "Read")),
    session({"steps": []}).replace('"mcp_servers": []', '"mcp_servers": [{"name": "web", "status": "connected"}]'),
    session({"steps": []}).replace('"name": "StructuredOutput"', '"name": "WebFetch"'),
    session({"steps": []}, extra=[{"type": "assistant", "message": {"model": MODEL, "content": [
        {"type": "server_tool_use", "id": "s", "name": "web_search", "input": {}}]}}]),
    session({"steps": []}, extra=[{"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": "unknown", "content": "file text"}]}}]),
    session({"steps": []}, permission_denials=[{"tool_name": "Bash"}]),
])
def test_any_tool_or_outside_context_voids_the_review(tmp_path, monkeypatch, stdout):
    FakeCLI(monkeypatch, tmp_path, stdout)
    with pytest.raises(ValueError):
        claude_review.ask_claude(MODEL, {"pass": "isolated", "function": "    1  pass"})


@pytest.mark.parametrize("reply", [
    (1, "", "authentication required"),
    (0, "not json\n", ""),
    (0, "", ""),
    session({"steps": []}).rsplit("\n", 2)[0] + "\n",
    session({"steps": []}, model="claude-other"),
    session({"steps": []}, subtype="error_max_structured_output_retries", is_error=True),
    session({"steps": []}).replace(', "structured_output": {"steps": []}', ""),
    session({"steps": [step(1)], "notes": "extra"}),
    session({"steps": [dict(step(1), line="1")]}),
    session({"steps": [step(1, evidence_lines=[True])]}),
    session({"steps": [dict(step(1), source="outside")]}),
    session({"steps": [step(1, "unverified", comment="")]}),
])
def test_cli_errors_and_malformed_or_missing_responses_fail_closed(tmp_path, monkeypatch, reply):
    FakeCLI(monkeypatch, tmp_path, reply)
    with pytest.raises(ValueError):
        claude_review.ask_claude(MODEL, {"pass": "isolated", "function": "    1  pass"})


def test_both_passes_run_on_claude_with_the_shared_checks(tmp_path, monkeypatch):
    source = tmp_path / "physics.py"
    source.write_text("def gain():\n    return 1\n# report a gain.\ndef heat():\n    return gain()\n")
    lines = source.read_text().splitlines()
    cli = FakeCLI(monkeypatch, tmp_path, session({"steps": [step(5, "vague")]}),
                  session({"steps": [step(5, "unverified", relationship="", comment="")]}))
    steps = model_review.review_function(MODEL, (3, lines[2:5]), [], ask=claude_review.ask_claude,
                                         target=(source, "heat"))
    isolated, verification = (json.loads(call["input"]) for call in cli.calls)
    assert isolated == {"pass": "isolated", "function": model_review.numbered((3, lines[2:5]))}
    assert [c["function"] for c in verification["model_context"]] == ["gain"]
    assert "unverified" in json.loads(option(cli.calls[1]["command"], "--json-schema")
                                      )["properties"]["steps"]["items"]["properties"]["judgment"]["enum"]
    assert steps[0]["judgment"] == "unverified" and steps[0]["evidence"] == ["return gain()"]


def test_package_review_retries_on_claude_without_falling_back_to_codex(tmp_path, monkeypatch):
    module = tmp_path / "physics.py"
    module.write_text(SOURCE)
    monkeypatch.setattr(package_review, "ROOT", tmp_path)
    monkeypatch.setattr(model_review, "ask_codex", lambda *args: pytest.fail("the Claude route called Codex"))
    cli = FakeCLI(monkeypatch, tmp_path, (1, "", "rate limited"), session({"steps": [dict(step(1), line=99)]}))
    assert package_review.run([module], tmp_path / "audit", MODEL, attempts=2, reviewer="claude") == 1
    assert [call["command"][0] for call in cli.calls] == [str(cli.executable)] * 2
    assert "response_format_reminder" in json.loads(cli.calls[1]["input"])
    report = json.loads((tmp_path / "audit/physics/heat.json").read_text())
    assert report["transport"] == "claude-cli" and report["model"] == MODEL
    assert report["error"] == "invalid or duplicate source line 99"


def test_claude_identity_keeps_openai_fingerprints_and_reuses_its_own_reports(tmp_path, monkeypatch):
    original = (Path(model_review.__file__).read_bytes() + Path(excerpt.__file__).read_bytes()
                + model_review.PROMPT.encode() + b"gpt-6-luna")
    assert package_review.reviewer_signature("gpt-6-luna") == original
    claude = package_review.reviewer_signature(MODEL, "claude")
    assert claude != package_review.reviewer_signature(MODEL)
    assert claude != package_review.reviewer_signature("claude-other", "claude")
    module = tmp_path / "physics.py"
    module.write_text(SOURCE)
    monkeypatch.setattr(package_review, "ROOT", tmp_path)
    cli = FakeCLI(monkeypatch, tmp_path, session({"steps": [step(1)]}))
    output = tmp_path / "audit"
    assert package_review.run([module], output, MODEL, reviewer="claude") == 0
    assert package_review.run([module], output, MODEL, reviewer="claude") == 0
    assert len(cli.calls) == 1
    saved = json.loads((output / "physics/heat.json").read_text())
    assert saved["fingerprint"] == hashlib.sha256(claude + SOURCE.encode()).hexdigest()
    assert package_review.status([module], output, MODEL, "claude") == {"complete": 1}
    assert package_review.status([module], output, MODEL) == {"stale": 1}


def test_claude_never_replaces_an_openai_report(tmp_path, monkeypatch):
    module = tmp_path / "physics.py"
    module.write_text(SOURCE)
    monkeypatch.setattr(package_review, "ROOT", tmp_path)
    existing = tmp_path / "audit/physics/heat.json"
    existing.parent.mkdir(parents=True)
    existing.write_text(json.dumps({"model": "gpt-6-luna", "fingerprint": "openai", "steps": []}))
    cli = FakeCLI(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="OpenAI"):
        package_review.run([module], tmp_path / "audit", MODEL, reviewer="claude")
    assert cli.calls == [] and json.loads(existing.read_text())["fingerprint"] == "openai"


def test_reviewer_selection_and_claude_calibration_entry_point(tmp_path, monkeypatch, capsys):
    selected = []
    monkeypatch.setattr(package_review, "review_paths", lambda paths, targets: [])
    monkeypatch.setattr(package_review, "run", lambda *args: selected.append(args) or 0)
    for argv in (["--reviewer", "claude", "--model", MODEL], []):
        monkeypatch.setattr(sys, "argv", ["package_review", *argv])
        package_review.main()
    assert selected[0][1:] == (package_review.ROOT / "runs/verification-reports-and-replays/semantics-claude", MODEL, 1, 2, "claude")
    assert selected[1][1:] == (package_review.ROOT / "runs/verification-reports-and-replays/semantics", "gpt-6-luna", 1, 2, "openai")
    monkeypatch.setattr(sys, "argv", ["package_review", "--reviewer", "claude"])
    with pytest.raises(SystemExit):
        package_review.main()
    asks = []
    monkeypatch.setattr(model_review, "calibration", lambda model, ask: asks.append(ask) or {"model": model})
    monkeypatch.setattr(sys, "argv", ["claude_review", "--calibrate", "--model", MODEL])
    claude_review.main()
    assert asks == [claude_review.ask_claude]
    assert json.loads(capsys.readouterr().out) == {"model": MODEL, "transport": "claude-cli"}
