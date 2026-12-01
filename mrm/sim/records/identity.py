"""Identify the source, data and numerical backend used by an experiment."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import os
import platform
import subprocess
import sys
from importlib import import_module

from mrm.core.files import io_sha256_file


# the repository root (the directory that holds the `mrm` package)
REPO_ROOT = Path(__file__).resolve().parents[3]
# data root of the solver artefacts (`extracted/<file>` in a config resolves under it)
DATA_ROOT = REPO_ROOT / "mrm" / "data"

# The certificate conservatively covers these complete packages, including their offline helpers.
# The resolved device and world settings have a separate fingerprint.
CODE_PACKAGES = ("core", "plant", "sim", "control", "scenarios", "params", "material_properties")
CODE_MODULES = ("__init__.py", "units.py", "materials.py")
# the environment entries that change floating-point results
CODE_ENVIRONMENT = ("python", "implementation", "numpy", "scipy", "numba", "llvmlite", "machine", "byteorder",
                    "platform", "processor", "numba_disable_jit", "numba_cpu_name", "numba_cpu_features")


# (return code, stdout) of `git <args>` in `root`.
# (1, b"") when git is missing or hangs.
def io_git_output(
    args: list[str],  # args = arguments (1) - Git command and its flags, without the executable name - type list[str]
    root: Path,  # root = checkout (1) - working directory in which Git reads its repository - type Path
) -> tuple[
    int,  # return[0] = exit status (1) - zero on successful Git inspection - type int scalar
    bytes,  # return[1] = output (1) - Git standard output in its original byte representation - type bytes
]:
    # An installed copy may have no Git executable. The simulation can still record its numerical results.
    try:
        process = subprocess.run(["git", *args], cwd=root, capture_output=True, timeout=60)
        # Keep raw bytes so unusual filenames survive the round trip to disk.
        return (
            process.returncode,
            process.stdout,
        )
    except (OSError, subprocess.TimeoutExpired):
        # A missing or stalled Git process supplies no usable repository identity.
        return (
            1,
            b"",
        )


# Identify all tracked differences and untracked file contents, including paths with newlines, quotes or non-ASCII bytes.
def io_git_identity(
    root: str | Path | None = None,  # root = checkout (1) - location of the model checkout, or the installed model root by default - type str | Path | None
) -> (
    dict  # return = identity (1) - commit, branch, dirty state, tracked and untracked content digest, and recent status - type dict
):
    # Start from the requested checkout, or the one containing the imported simulator.
    root = Path(root) if root is not None else REPO_ROOT
    unavailable = {"available": False, "commit": None, "dirty": None, "diff_sha256": None, "branch": None, "status": []}
    rc, top = io_git_output(["rev-parse", "--show-toplevel"], root)
    # A packaged installation may have no enclosing worktree.
    if rc:
        # Leave the Git fields unknown so they cannot be mistaken for a clean checkout.
        return unavailable
    root = Path(os.fsdecode(top.removesuffix(b"\n")))
    rc, commit = io_git_output(["rev-parse", "HEAD"], root)
    # A newly initialized repository can have a root but no first commit.
    if rc:
        # Without a revision there is no committed baseline for the diff.
        return unavailable
    _, branch = io_git_output(["rev-parse", "--abbrev-ref", "HEAD"], root)
    diff_rc, diff = io_git_output(["diff", "--no-ext-diff", "--binary", "HEAD"], root)
    status_rc, raw = io_git_output(["status", "--porcelain=v1", "-z", "--untracked-files=all"], root)
    status = []
    digest = hashlib.sha256(diff)
    # A partial status listing or diff cannot identify all inputs to this run.
    complete = not (status_rc or diff_rc)
    entries = iter(raw.split(b"\0"))
    # Git separates records with NUL because a filename can itself contain a newline.
    for entry in entries:
        # A final delimiter leaves an empty record at the end of the stream.
        if not entry:
            # There is no filename or status code to record for that delimiter.
            continue
        code = entry[:2]
        filename = entry[3:]
        label = os.fsdecode(filename)
        # Rename and copy statuses consume two filenames, destination first.
        if b"R" in code or b"C" in code:
            original = next(entries, b"")
            label = f"{os.fsdecode(original)} -> {label}"
        status.append(f"{code.decode('ascii')} {label}")
        # Git's binary diff already covers tracked files.
        if code != b"??":
            # Adding a second tracked-file digest would mix two definitions of the same change.
            continue
        # Resolve Git's raw pathname under the repository to hash the untracked input.
        path = root / os.fsdecode(filename)
        digest.update(b"\0untracked\0" + filename + b"\0")
        # A file may disappear between listing and hashing on a busy checkout.
        try:
            # A symlink identifies a target pathname, which can point outside the checkout.
            if path.is_symlink():
                # Include a type marker so a link and a plain text file cannot produce the same record.
                digest.update(b"link\0" + os.fsencode(os.readlink(path)))
            # A regular untracked file contributes its full content digest.
            elif path.is_file():
                digest.update(io_sha256_file(path).encode("ascii"))
            else:
                # A directory or special file has no regular-file checksum in this record.
                complete = False
        except OSError:
            # An unreadable input prevents a complete fingerprint even if the listing succeeded.
            complete = False
    # The commit still identifies the baseline when uncommitted changes cannot all be read.
    return {"available": True, "commit": commit.decode().strip(), "branch": os.fsdecode(branch.removesuffix(b"\n")) or None,
            "dirty": bool(status) if not status_rc else None, "diff_sha256": digest.hexdigest() if complete else None,
            "status": status[:200], "complete": complete}



# Record the actual imported library version used by this Python process, with None for an unavailable version.
def helper_package_version(
    mod: str,  # mod = library (1) - import name of the Python package used by the numerical engine - type str scalar
) -> (
    str | None  # return = version (1) - imported package version or None if unavailable - type str | None
):
    # A run can be inspected in an environment where one of the recorded libraries is absent.
    try:
        # Read the version of the module Python actually imports in this process.
        return getattr(import_module(mod), "__version__", None)
    except ImportError:
        # An unavailable library leaves its version field empty in the manifest.
        return None



# versions and platform (recorded because numba, llvmlite and numpy versions change floating-point results).
def io_numerical_environment(
) -> (
    dict  # return = environment (1) - runtime, numerical libraries, execution backend and machine identifiers - type dict
):
    from numba import config
    return {"python": sys.version.split()[0], "implementation": platform.python_implementation(),
            "numpy": helper_package_version("numpy"), "scipy": helper_package_version("scipy"), "numba": helper_package_version("numba"), "llvmlite": helper_package_version("llvmlite"),
            "h5py": helper_package_version("h5py"), "pyyaml": helper_package_version("yaml"), "mrm": helper_package_version("mrm"),
            "platform": platform.platform(), "machine": platform.machine(), "processor": platform.processor(),
            "cpu_count": os.cpu_count(), "byteorder": sys.byteorder,
            "numba_disable_jit": str(int(config.DISABLE_JIT)),
            "numba_cpu_name": config.CPU_NAME, "numba_cpu_features": config.CPU_FEATURES,
            "numba_num_threads": os.environ.get("NUMBA_NUM_THREADS")}


# List the source and data inputs that enter the engine fingerprint.
def io_engine_input_files(
) -> (
    list[Path]  # return = inputs (1) - sorted paths whose contents identify the engine used in a run - type list[Path]
):
    # Resolve inputs against the imported package independently of the experiment's working directory.
    package_root = REPO_ROOT / "mrm"
    files = [package_root / module for module in CODE_MODULES if (package_root / module).is_file()]
    # Include all Python sources in each listed package, including files reached through optional paths.
    for package in CODE_PACKAGES:
        # Compiled caches vary with the checkout and interpreter and are excluded.
        files += [p for p in (package_root / package).rglob("*.py") if "__pycache__" not in p.parts]
    files += [p for p in DATA_ROOT.rglob("*") if p.is_file() and "__pycache__" not in p.parts
              and not p.name.startswith(".")]
    return sorted(set(files))


# hash the source, data, and numerical environment used by a run.
# include each selected file's relative path and byte checksum in sorted order.
# compression certificates require this identity.
# any byte edit counts, including comments, because the checksum cannot judge its effect on convergence.
def io_engine_fingerprint(
) -> (
    str  # return = identity (1) - SHA-256 of the selected engine code, model data and numerical environment - type str scalar
):
    digest = hashlib.sha256()
    # Stable path order makes equivalent checkouts yield the same sequence of digest inputs.
    for path in io_engine_input_files():
        # Include both relative name and content so moving a file also changes this identity.
        digest.update(str(path.relative_to(REPO_ROOT)).encode() + b"\0" + io_sha256_file(path).encode() + b"\n")
    versions = io_numerical_environment()
    digest.update(json.dumps({k: versions.get(k) for k in CODE_ENVIRONMENT}, sort_keys=True, default=str).encode())
    return digest.hexdigest()
