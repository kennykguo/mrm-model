"""Find a pytest result in saved JUnit reports and print the test to rerun."""
import argparse
from pathlib import Path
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?", default="", help="part of a path, class, test name or parameter ID")
    parser.add_argument("--under", type=Path, default=ROOT / "runs/checks", help="report directory or one XML file")
    parser.add_argument("--status", choices=("passed", "failure", "error", "skipped"))
    args = parser.parse_args()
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
