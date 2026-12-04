"""Check the descriptions readers see when choosing an experiment."""
from pathlib import Path
import re

import yaml


def main():
    failures = []
    for path in sorted(Path("experiments").rglob("*.yaml")):
        document = yaml.safe_load(path.read_text())
        meta = document.get("meta", {})
        if meta.get("kind") != "experiment":
            continue
        parent = document.get("extends", document.get("device"))
        if isinstance(parent, str) and (path.parent / parent).is_file():
            source = yaml.safe_load((path.parent / parent).read_text())
            if source.get("meta", {}).get("kind") == "experiment":
                failures.append(f"{path}: put the full experiment here instead of inheriting {parent}")
        description = meta.get("description", "")
        if len(description.split()) < 5 or re.search(r"\b\w+_\w+\b|\b(?:EXTENSION|[AB]\d+)\b", description):
            failures.append(f"{path}: describe what changes or what is measured in plain words")
    for failure in failures:
        print(failure)
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
