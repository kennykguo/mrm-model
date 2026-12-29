# run every required check and return a failing status when any one fails.
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def main():
    failed = False
    for name, command in (
        ("ruff", [sys.executable, "-m", "ruff", "check", "."]),
        ("experiment descriptions", [sys.executable, str(HERE / "experiment_descriptions.py")]),
        ("function documentation", [sys.executable, str(HERE / "structure" / "check.py")]),
        ("folder READMEs", [sys.executable, str(HERE / "folder_readmes.py")]),
        ("repository layout", [sys.executable, str(HERE / "repository_layout.py")]),
    ):
        print(f"checking {name}", flush=True)
        result = subprocess.run(command, cwd=HERE.parent)
        failed |= result.returncode != 0
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
