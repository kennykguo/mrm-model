"""Scope, identity and resume behavior of the package-wide advisory review."""
import ast
import json

from linting.semantics import excerpt, package_review


def test_nested_definitions_and_property_setters_have_unique_reports():
    source = """class Ring:
    @property
    def heat(self):
        return 0
    @heat.setter
    def heat(self, value):
        if value:
            def measure():
                return value
            measure()
"""
    names = excerpt.definitions(ast.parse(source))
    assert list(names) == ["Ring.heat@3", "Ring.heat@6", "Ring.heat.measure"]
    assert excerpt.isolated_function(source, "Ring.heat.measure")[1][-1].strip() == "return value"


def test_errors_are_retried_without_repeating_completed_reviews(tmp_path, monkeypatch):
    module = tmp_path / "physics.py"
    module.write_text("def heat():\n    return 1\ndef power():\n    return 2\n")
    monkeypatch.setattr(package_review, "ROOT", tmp_path)
    visited = []
    def review(model, lines, references, target):
        name = target[1]
        visited.append(name)
        if visited == ["heat"]:
            raise ValueError("invalid citation")
        return []
    monkeypatch.setattr(package_review.model_review, "review_function", review)
    output = tmp_path / "audit"
    assert package_review.run([module], output, "test") == 1
    assert json.loads((output / "physics/heat.json").read_text())["error"] == "invalid citation"
    assert package_review.run([module], output, "test") == 0
    assert visited == ["heat", "power", "heat"]
    assert json.loads((output / "physics/heat.json").read_text())["steps"] == []
    module.write_text(module.read_text().replace("return 2", "return 3"))
    assert package_review.run([module], output, "test") == 0
    assert visited[-2:] == ["heat", "power"]


def test_status_counts_only_current_definitions_and_recovers_incomplete_reports(tmp_path, monkeypatch):
    module = tmp_path / "device.py"
    module.write_text("def heat():\n    return 1\n")
    monkeypatch.setattr(package_review, "ROOT", tmp_path)
    calls = []
    def review(*args, **kwargs):
        calls.append(1)
        if len(calls) < 3:
            raise ValueError("invalid citation")
        return []
    monkeypatch.setattr(package_review.model_review, "review_function", review)
    args = ([module], tmp_path / "audit", "test")
    assert package_review.status(*args) == {"missing": 1}
    assert package_review.run(*args) == 1
    assert package_review.status(*args) == {"failed": 1}
    report = tmp_path / "audit/device/heat.json"
    report.write_text("{")
    assert package_review.status(*args) == {"unreadable": 1}
    assert package_review.run(*args, attempts=2) == 0
    assert package_review.status(*args) == {"complete": 1}
    module.write_text(module.read_text() + "def power():\n    return 3\n")
    assert package_review.status(*args) == {"stale": 1, "missing": 1}
    assert len(calls) == 3
