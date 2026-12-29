"""Checks that the held-out validation targets stay out of reach of the calibration code.

The rule (docs/reference/ARCHITECTURE.md, accuracy rule 4): calibration may read only targets/calibration.yaml, and the
held-out targets are frozen by SHA-256. The tests check three things:

1. Nothing under mrm/calibration/** may reference validation.yaml, bounds.yaml or docs/results/HARDWARE-COMPARISON.md, or load a
   target role other than "calibration" (static text and AST scan, ``targets_io.validation_calibration_isolation``).
2. The scanner is not vacuous: synthetic violations are detected and clean calibration code passes.
3. The sha256 of validation.yaml and bounds.yaml equals the frozen hashes in the header of docs/results/HARDWARE-COMPARISON.md.
"""
from __future__ import annotations

import re
import textwrap
from pathlib import Path

import pytest

from mrm.validation import targets_io


def test_calibration_package_cannot_reach_held_out_targets():
    assert targets_io.CALIBRATION_DIR.is_dir(), "mrm/calibration must exist"
    violations = targets_io.validation_calibration_isolation(targets_io.CALIBRATION_DIR)
    assert violations == [], "\n".join(violations)


@pytest.mark.parametrize("name,code", [
    ("path_string.py", 'P = "mrm/validation/targets/validation.yaml"\n'),
    ("bounds_string.py", "open('bounds.yml')\n"),
    ("report_doc.py", 'DOC = "docs/results/HARDWARE-COMPARISON.md"\n'),
    pytest.param("role_literal.py", "from mrm.validation.targets_io import io_load_targets\nT = io_load_targets('validation')\n",
                 id="role_literal.py-from mrm.validation.targets_io import load_targets\\nT = load_targets('validation')\\n"),
    pytest.param("role_keyword.py", "from mrm.validation import targets_io\nT = targets_io.io_load_targets(role='bounds')\n",
                 id="role_keyword.py-from mrm.validation import targets_io\\nT = targets_io.load_targets(role='bounds')\\n"),
    pytest.param("role_variable.py", "from mrm.validation.targets_io import io_load_targets\nr = 'cal' + 'ibration'\n"
                                     "T = io_load_targets(r)\n",
                 id="role_variable.py-from mrm.validation.targets_io import load_targets\\nr = 'cal' + 'ibration'\\n"
                    "T = load_targets(r)\\n"),
    pytest.param("load_all.py", "from mrm.validation import targets_io\nA = targets_io.io_load_all()\n",
                 id="load_all.py-from mrm.validation import targets_io\\nA = targets_io.load_all()\\n"),
    ("import_name.py", "from mrm.validation.targets_io import HELD_OUT_ROLES\n"),
    ("targets_dir.py", "from mrm.validation import targets_io\nfiles = list(targets_io.TARGETS_DIR.glob('*'))\n"),
    ("report_import.py", "import mrm.validation.report\n"),
    pytest.param("split_report.py", "from ..validation.reporting.predictions import _helper_jacobian_targets\n",
                 id="split_report.py-from ..validation.reporting.predictions import _jacobian_targets\\n"),
    ("reporting_from.py", "from ..validation import reporting\n"),
    ("report_from.py", "from mrm.validation import report\n"),
    pytest.param("read_raw.py", "from mrm.validation.targets_io import io_read_raw\nd = io_read_raw('excluded')\n",
                 id="read_raw.py-from mrm.validation.targets_io import read_raw\\nd = read_raw('excluded')\\n"),
    ("config.yaml", "targets: mrm/validation/targets/bounds.yaml\n"),
    # routes found by the review of the split: aliases, indirect references, string lookups, star imports
    pytest.param("alias.py", "from mrm.validation.targets_io import io_load_targets as lt\nT = lt('validation')\n",
                 id="alias.py-from mrm.validation.targets_io import load_targets as lt\\nT = lt('validation')\\n"),
    pytest.param("alias_relative.py", "from ..validation.targets_io import io_read_raw as rr\nD = rr('bounds')\n",
                 id="alias_relative.py-from ..validation.targets_io import read_raw as rr\\nD = rr('bounds')\\n"),
    pytest.param("indirect.py", "from mrm.validation import targets_io\nf = targets_io.io_load_targets\nT = f('calibration')\n",
                 id="indirect.py-from mrm.validation import targets_io\\nf = targets_io.load_targets\\nT = f('calibration')\\n"),
    pytest.param("indirect_name.py", "from mrm.validation.targets_io import io_load_targets\nLOADERS = [io_load_targets]\n",
                 id="indirect_name.py-from mrm.validation.targets_io import load_targets\\nLOADERS = [load_targets]\\n"),
    pytest.param("getattr.py", "from mrm.validation import targets_io\nA = getattr(targets_io, 'io_load_all')()\n",
                 id="getattr.py-from mrm.validation import targets_io\\nA = getattr(targets_io, 'load_all')()\\n"),
    ("importlib_report.py", "import importlib\nR = importlib.import_module('mrm.validation.report')\n"),
    ("star.py", "from mrm.validation.targets_io import *\n"),
    pytest.param("excluded_loader.py", "from mrm.validation.targets_io import io_load_excluded\nX = io_load_excluded()\n",
                 id="excluded_loader.py-from mrm.validation.targets_io import load_excluded\\nX = load_excluded()\\n"),
    # an alias of a role function re-exported by the package mrm.validation
    pytest.param("package_alias.py", "from mrm.validation import io_load_targets as lt\nT = lt('bounds')\n",
                 id="package_alias.py-from mrm.validation import load_targets as lt\\nT = lt('bounds')\\n"),
    pytest.param("package_alias_relative.py", "from ..validation import io_load_targets as lt\nT = lt('validation')\n",
                 id="package_alias_relative.py-from ..validation import load_targets as lt\\nT = lt('validation')\\n"),
])
def test_scanner_detects_violations(tmp_path: Path, name: str, code: str):
    pkg = tmp_path / "calibration"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / name).write_text(code)
    violations = targets_io.validation_calibration_isolation(pkg)
    assert violations, f"scanner missed a violation in {name}"
    assert all(name in v for v in violations)


def test_scanner_accepts_clean_calibration_code(tmp_path: Path):
    pkg = tmp_path / "calibration"
    (pkg / "sub").mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "sub" / "fit_er.py").write_text(textwrap.dedent('''
        """Fit the extinction mechanism to the calibration targets only."""
        from mrm.validation.targets_io import io_load_calibration_targets, io_load_targets, validation_score_prediction

        def targets():
            a = io_load_calibration_targets()
            b = io_load_targets("calibration")
            c = io_load_targets(role="calibration")
            return [t for t in a + b + c if t.id.startswith("CAL-2")]
    '''))
    assert targets_io.validation_calibration_isolation(pkg) == []


def test_absent_or_unreadable_fit_source_cannot_pass_isolation(tmp_path):
    missing = tmp_path / "calibration"
    assert targets_io.validation_calibration_isolation(missing)
    missing.mkdir()
    (missing / "fit.py").write_bytes(b"\xff")
    assert any("cannot read source" in issue for issue in targets_io.validation_calibration_isolation(missing))


def test_header_records_the_frozen_hashes():
    """docs/results/HARDWARE-COMPARISON.md carries the sha256 of the two held-out files, with an ISO date."""
    header = targets_io.io_read_frozen_header(targets_io.DOC_VALIDATION)
    for role in targets_io.FROZEN_ROLES:
        name = f"{role}.yaml"
        assert name in header, f"no frozen row for {name}"
        sha, date = header[name]
        assert re.fullmatch(r"[0-9a-f]{64}", sha)
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", date)
    errs = targets_io.validation_header_errors(targets_io.DOC_VALIDATION)
    assert errs == [], "\n".join(errs)


def test_header_check_detects_a_changed_file(tmp_path: Path):
    """Editing a frozen file (even a comment) breaks the hash check."""
    root = tmp_path / "targets"
    root.mkdir()
    for role in targets_io.ROLES:
        (root / f"{role}.yaml").write_bytes(targets_io.io_targets_path(role).read_bytes())
    doc = tmp_path / "HARDWARE-COMPARISON.md"
    doc.write_text("# Validation\n\n" + targets_io.io_frozen_header_block("2026-10-09", root) + "\n")
    assert targets_io.validation_header_errors(doc, root) == []
    with (root / "bounds.yaml").open("a") as fh:
        fh.write("# an innocent-looking comment\n")
    errs = targets_io.validation_header_errors(doc, root)
    assert len(errs) == 1 and "bounds.yaml" in errs[0]


def test_header_hash_ignores_only_crlf(tmp_path: Path):
    """A Windows checkout (core.autocrlf) must not look like a re-freeze; any other byte change still must."""
    root = tmp_path / "targets"
    root.mkdir()
    for role in targets_io.ROLES:
        (root / f"{role}.yaml").write_bytes(targets_io.io_targets_path(role).read_bytes())
    doc = tmp_path / "HARDWARE-COMPARISON.md"
    doc.write_text(targets_io.io_frozen_header_block("2026-10-09", root) + "\n")
    raw = (root / "validation.yaml").read_bytes()
    (root / "validation.yaml").write_bytes(raw.replace(b"\n", b"\r\n"))
    assert targets_io.validation_header_errors(doc, root) == []
    (root / "validation.yaml").write_bytes(raw.replace(b"value: 13.0", b"value: 13.1"))
    assert len(targets_io.validation_header_errors(doc, root)) == 1


def test_frozen_files_name_their_freeze_date():
    header = targets_io.io_read_frozen_header(targets_io.DOC_VALIDATION)
    for role in targets_io.FROZEN_ROLES:
        assert str(targets_io.io_read_raw(role)["frozen_on"]) == header[f"{role}.yaml"][1]
