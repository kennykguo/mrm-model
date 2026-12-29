"""Delete numba disk-cache files so that the next run recompiles from the current sources.

Usage:
    .venv/bin/python tools/clear_numba_cache.py                 # every model and tool module
    .venv/bin/python tools/clear_numba_cache.py kernel optics    # only these modules (by file stem)
    .venv/bin/python tools/clear_numba_cache.py --all            # also clear compiled tests
    .venv/bin/python tools/clear_numba_cache.py --dry-run ...    # list only

Read this first. numba checks a cached function against its OWN source file only (numba/core/caching.py,
get_source_stamp: the modification time and size of the .py file that defines it). So an edit to an njit function
in a leaf module (mrm/plant/*.py, mrm/sim/metrics.py, mrm/scenarios/generators.py, mrm/core/*.py) does NOT
invalidate the cached kernel in mrm/sim/kernel.py. The kernel then keeps running the old compiled code (see
docs/reference/HOW-A-RUN-WORKS.md, "Changing the physics code"). Run this tool after every edit of njit code and
before any timing or "exact" comparison.

The default set is the kernel, every module whose njit functions the kernel inlines or calls, and
tools/perf_profile.py. The next process then recompiles the whole plant (5-8 min, about 2.3 GB peak RSS: run it
through tools/memguard.py --heavy).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
def main(argv: list[str]) -> int:
    dry = "--dry-run" in argv
    stems = {arg for arg in argv if not arg.startswith("--")}
    # A caller can retain machine code from any imported leaf. Include every model module by default.
    roots = [ROOT / "mrm", ROOT / "tools"]
    if "--all" in argv:
        roots.append(ROOT / "tests")
    files = sorted(
        path for root in roots for path in root.rglob("__pycache__/*")
        if path.suffix in {".nbi", ".nbc"} and (not stems or path.name.split(".", 1)[0] in stems)
    )
    n = 0
    size = 0
    for p in files:
        size += p.stat().st_size
        n += 1
        if not dry:
            p.unlink()
    print(f"[clear_numba_cache] {'would delete' if dry else 'deleted'} {n} files ({size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
