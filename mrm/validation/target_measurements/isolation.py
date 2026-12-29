# Check that a parameter fit cannot accidentally read the evidence reserved for validation.
from __future__ import annotations

import ast
import re
from pathlib import Path

CALIBRATION_DIR = Path(__file__).resolve().parents[2] / "calibration"


# isolation scan
# Text in any file under mrm/calibration that points at a held-out file or the report.
_FORBIDDEN_TEXT = re.compile(r"(?:validation|bounds)\.ya?ml|VALIDATION\.md|hardware-comparison\.md|targets[/\\](?:validation|bounds)"
                             r"|mrm[./\\]validation[./\\]report")
# Functions that take a role - calibration code may call them only with the literal role "calibration".
_ROLE_FUNCS = frozenset({"io_load_targets", "io_read_raw", "io_targets_path", "io_file_sha256", "validation_schema_errors"})
# Names that reach a file other than calibration.yaml (every role, the held-out or excluded files, the frozen header of docs/results/HARDWARE-COMPARISON.md) - calibration code must not use them at all.
_FORBIDDEN_NAMES = frozenset({"io_load_all", "HELD_OUT_ROLES", "FROZEN_ROLES", "TARGETS_DIR", "DOC_VALIDATION",
                              "io_read_frozen_header", "validation_header_errors", "io_frozen_header_block", "io_load_excluded"})
_REPORT_MODULE = re.compile(r"^(?:mrm\.)?validation\.report(?:ing)?(?:\.|$)")


# true for `mrm.validation.targets_io`, for the package `mrm.validation` (it re-exports io_load_targets), and for relative spellings of both (`..validation.targets_io`, `..validation`).
def _validation_is_targets_io_module(
    mod: str | None,  # mod = module (1) - dotted module portion of a Python import - type str or None
    level: int,  # level = depth (1) - number of dots preceding a relative import - type int
) -> bool:  # return = match (1) - whether the import names the target register or its facade - type bool
    # A bare relative import has no module name to match.
    if not mod:
        return False
    # The package and its targets_io module both expose the same target loaders.
    if mod in ("mrm.validation.targets_io", "mrm.validation"):
        return True
    # A leading dot lets the calibration package reach the same module without spelling its full name.
    return level > 0 and (mod.endswith("targets_io") or mod.split(".")[-1] == "validation")


# find accidental references from calibration code to held-out targets.
# scan text for held-out filenames and the validation report.
# in Python, also check imports, aliases, dynamic name strings, and role-taking calls.
# those calls must state the literal calibration role.
# return path and line messages.
# the guard rejects indirect references and broad imports that could bypass the intended loader.
# deliberately obfuscated code can evade this static scan.
def validation_calibration_isolation(
    directory: Path | None = None,  # directory = source (1) - tree to check, defaulting to the calibration package - type Path or None
) -> (
    list[str]  # return = findings (1) - file and line for each reference to held-out evidence - type list[str]
):
    # A caller can check an isolated source tree before applying the same check to the installed calibration package.
    base = Path(directory) if directory is not None else CALIBRATION_DIR
    out: list[str] = []
    # A missing source tree supplies no evidence about which measurements a fit used.
    if not base.is_dir():
        return [f"{base}: calibration source directory missing; isolation not verifiable"]
    # Check every source and configuration file so a fit cannot acquire target paths through a separate input file.
    for path in sorted(p for p in base.rglob("*") if p.is_file()):
        # Compiled bytecode repeats the Python source and cannot be inspected as text.
        if "__pycache__" in path.parts or path.suffix in (".pyc", ".pyo"):
            continue
        # Read as text to catch target filenames in both code and configuration.
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError) as error:
            # An unreadable source file leaves a gap in the evidence. Binary solver artifacts are outside this text check.
            if path.suffix in {".py", ".yaml", ".yml", ".json", ".toml"} or isinstance(error, OSError):
                out.append(f"{path}: cannot read source ({error}); isolation not verifiable")
            # There is no decoded text to inspect in this file.
            continue
        # Report paths from the package root when the selected tree has a parent.
        rel = path.relative_to(base.parent) if base.parent in path.parents else path
        # Text references are relevant in comments, string values and configuration as well as imports.
        for n, line in enumerate(text.splitlines(), 1):
            # A literal held-out path is enough to identify which measurement set the file references.
            if _FORBIDDEN_TEXT.search(line):
                out.append(f"{rel}:{n}: references a held-out file: {line.strip()[:80]}")
        # Only Python files can contain imports or calls to the target loader.
        if path.suffix != ".py":
            continue
        # Parse Python source to identify calls that reach measurements through the target API.
        try:
            tree = ast.parse(text, filename=str(path))
        # An invalid module cannot certify which functions its code calls.
        except SyntaxError as exc:
            # Report the first invalid line so the fit source can be repaired and checked again.
            out.append(f"{rel}:{exc.lineno}: cannot parse ({exc.msg}); isolation not verifiable")
            # The failed parse provided no tree for the API check.
            continue
        out.extend(_validation_python_target_access(tree, rel))
    return out


# Inspect the imported names and calls in one fit module for access to held-out measurements.
def _validation_python_target_access(
    tree: ast.Module,  # tree = module (1) - parsed Python source for this part of the fit - type ast.Module
    rel: Path,  # rel = file (1) - source path printed beside each relevant line - type Path
) -> list[str]:  # return = findings (1) - accesses that could use held-out targets during fitting - type list[str]
    out: list[str] = []
    # Import aliases of the role functions (from mrm.validation.targets_io import io_load_targets as lt - also from the package mrm.validation, which re-exports io_load_targets).
    role_alias: dict[str, str] = {f: f for f in _ROLE_FUNCS}
    # Associate imported aliases with their original target loaders before inspecting calls.
    for node in ast.walk(tree):
        # Only the target API can supply loader aliases relevant to this check.
        if isinstance(node, ast.ImportFrom) and _validation_is_targets_io_module(node.module, node.level):
            # A single import statement can introduce several different local names.
            for a in node.names:
                # Keep the original loader identity when the importer chooses a shorter name.
                if a.name in _ROLE_FUNCS and a.asname:
                    role_alias[a.asname] = a.name
    # The function expression of a direct call can be checked against its role argument.
    call_funcs = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    # Inspect calls, references and imports even when they occur in a nested function.
    for node in ast.walk(tree):
        # Only a direct call exposes its arguments at the point of use.
        if isinstance(node, ast.Call):
            # An imported function uses its local name. A module-qualified call exposes the attribute name.
            fname = (role_alias.get(node.func.id) if isinstance(node.func, ast.Name)
                     else node.func.attr if isinstance(node.func, ast.Attribute) else None)
            # Role-specific loaders can reach calibration or held-out data through the same callable.
            if fname in _ROLE_FUNCS:
                # The loader accepts the target role as its first argument or by keyword.
                role_node = node.args[0] if node.args else next(
                    (k.value for k in node.keywords if k.arg == "role"), None)
                # Without an explicit role the source does not establish which measurements are available.
                if role_node is None:
                    out.append(f"{rel}:{node.lineno}: {fname}() without an explicit role")
                # A computed role can change at runtime and cannot establish fit isolation.
                elif not (isinstance(role_node, ast.Constant) and role_node.value == "calibration"):
                    out.append(f"{rel}:{node.lineno}: {fname}() with a role other than the literal "
                               f"'calibration'")
        # An unqualified name can refer to an imported target function or a protected register.
        elif isinstance(node, ast.Name):
            # These names provide direct access to the combined or held-out targets.
            if node.id in _FORBIDDEN_NAMES:
                out.append(f"{rel}:{node.lineno}: uses {node.id}")
            # Passing the loader as a value hides the target role at its eventual call site.
            elif node.id in role_alias and id(node) not in call_funcs and isinstance(node.ctx, ast.Load):
                out.append(f"{rel}:{node.lineno}: refers to {role_alias[node.id]} outside a direct call")
        # A module-qualified reference can expose the same protected APIs as a direct import.
        elif isinstance(node, ast.Attribute):
            # Access through a module attribute still reaches the protected register.
            if node.attr in _FORBIDDEN_NAMES:
                out.append(f"{rel}:{node.lineno}: uses .{node.attr}")
            # A later caller could invoke the stored function on any target group.
            elif node.attr in _ROLE_FUNCS and id(node) not in call_funcs and isinstance(node.ctx, ast.Load):
                out.append(f"{rel}:{node.lineno}: refers to .{node.attr} outside a direct call")
        # A string can name a loader for attribute lookup or a dynamically imported module.
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # Match full API or module names to distinguish references from ordinary prose.
            if node.value in _FORBIDDEN_NAMES or node.value in _ROLE_FUNCS or _REPORT_MODULE.match(node.value):
                out.append(f"{rel}:{node.lineno}: string literal {node.value!r} names a held-out route")
        # A from-import can make a held-out route available under a different local name.
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            # Report builders deliberately combine calibration and validation results.
            if _REPORT_MODULE.match(mod) or any(a.name in _FORBIDDEN_NAMES for a in node.names):
                out.append(f"{rel}:{node.lineno}: imports a held-out route from {mod}")
            # Importing the report through its parent package provides the same route.
            if mod in ("mrm.validation", "validation") and any(a.name in {"report", "reporting"} for a in node.names):
                out.append(f"{rel}:{node.lineno}: imports mrm.validation.report")
            # A star import exposes held-out readers along with the calibration reader.
            if _validation_is_targets_io_module(node.module, node.level) and any(a.name == "*" for a in node.names):
                out.append(f"{rel}:{node.lineno}: star import from {node.module}")
        # A plain module import can bypass the named-loader checks.
        elif isinstance(node, ast.Import):
            # Each imported module can independently expose the validation report.
            for a in node.names:
                # The report package has access to validation measurements.
                if _REPORT_MODULE.match(a.name):
                    out.append(f"{rel}:{node.lineno}: imports {a.name}")
    return out
