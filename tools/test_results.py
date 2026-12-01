"""Find a pytest result in saved JUnit reports and print the test to rerun."""
import argparse
import ast
from pathlib import Path
import shlex
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


def pytest_node_id(case):
    parts = [part for part in case.get("classname", "").split(".") if part]
    # JUnit includes the pytest class after its module. Keep the class in the node ID.
    for end in range(len(parts), 0, -1):
        path = Path(*parts[:end]).with_suffix(".py")
        if (ROOT / path).is_file():
            return "::".join([path.as_posix(), *parts[end:], case.get("name", "")])
    return (case.get("classname", "") + "::" + case.get("name", "")).lstrip(":")


def outcomes(report):
    document = ET.parse(report).getroot()
    for suite in document.iter("testsuite"):
        for case in suite.findall("testcase"):
            status = next((name for name in ("error", "failure", "skipped") if case.find(name) is not None), "passed")
            yield suite.get("timestamp", "unknown time"), status, pytest_node_id(case)


def explain_test(node_id):
    # The bracketed suffix chooses the inputs. All those cases use the same test definition.
    parts = node_id.partition("[")[0].split("::")
    path = (ROOT / parts[0]).resolve()
    if len(parts) < 2 or not path.is_relative_to(ROOT) or path.suffix != ".py" or not path.is_file():
        raise ValueError("use the pytest identifier printed beside a result, including the file and test name")
    source = path.read_text()
    lines = source.splitlines()
    tree = ast.parse(source)
    scope = tree
    for name in parts[1:]:
        scope = next((item for item in scope.body if getattr(item, "name", None) == name), None)
        if scope is None:
            raise ValueError(f"cannot find {name} in {parts[0]}")
    if not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
        raise ValueError("the identifier must name an individual test")
    print(f"{path.relative_to(ROOT)}:{scope.lineno}")
    def comments_before(line):
        comments = []
        while line >= 0 and lines[line].lstrip().startswith("# "):
            comments.append(lines[line].strip()[2:])
            line -= 1
        return " ".join(reversed(comments))

    first_line = min([scope.lineno, *(item.lineno for item in scope.decorator_list)])
    reason = ast.get_docstring(scope) or comments_before(first_line - 2)
    if reason:
        print(" ".join(reason.split()))
    else:
        module_note = ast.get_docstring(tree)
        if not module_note:
            head = []
            for line in lines:
                if not line.startswith("# "):
                    break
                head.append(line[2:])
            module_note = " ".join(head)
        if module_note:
            print("Module purpose — " + " ".join(module_note.split("\n\n", 1)[0].split()))
        print("Open the test at this line for its inputs and assertions.")
    print(f"Run this case with .venv/bin/python -m pytest -q {shlex.quote(node_id)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?", default="", help="part of a path, class, test name or parameter ID")
    parser.add_argument("--explain", metavar="NODEID", help="show one test's source, stated purpose and rerun command")
    parser.add_argument("--under", type=Path, default=ROOT / "runs/checks", help="report directory or one XML file")
    parser.add_argument("--status", choices=("passed", "failure", "error", "skipped"))
    args = parser.parse_args()
    if args.explain:
        try:
            explain_test(args.explain)
        except (ValueError, OSError) as error:
            parser.error(str(error))
        return
    if not args.under.exists():
        parser.error(f"report location does not exist: {args.under}")
    paths = [args.under] if args.under.is_file() else sorted(args.under.rglob("*.xml"))
    matches = 0
    for report in paths:
        try:
            for timestamp, status, node_id in outcomes(report):
                if args.query.casefold() in node_id.casefold() and (args.status is None or args.status == status):
                    print(f"{timestamp}  {status:7}  {node_id}  [{report}]")
                    matches += 1
        except (OSError, ET.ParseError) as error:
            parser.exit(2, f"could not read {report}: {error}\n")
    if not matches:
        parser.exit(1, "No matching saved test results.\n")


if __name__ == "__main__":
    main()
