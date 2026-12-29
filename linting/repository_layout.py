"""Check that every tracked file is in a folder that accepts it.

Source code has its own checks. This one covers everything else: which folders exist, which kinds of file each folder
holds, how files are named, how large they are, and whether each picture is shown by a page. The rules are the tables
below. To accept a new kind of file, change a table in the same commit and say why in the commit message.
"""
from fnmatch import fnmatch
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent

# files that may sit in the repository root.
ROOT_FILES = {".gitignore", "AGENTS.md", "CONTRIBUTING.md", "LICENSE", "README.md", "pyproject.toml"}

# every top-level folder, with the file patterns it accepts anywhere below it. a pattern matches the path inside the
# folder ("pictures/*.png") or, without a slash, the file name in any subfolder ("*.py").
FOLDERS = {
    ".github": ["workflows/*.yml"],
    "docs": ["*.md", "pictures/*", "slides/*/figures/*.png", "slides/*/*/figures/*.png", "reference/variables/*",
             "research/02_materials.json"],
    "examples": ["*.md", "*.py", "*.ipynb"],
    "experiments": ["README.md", "*.yaml"],
    "linting": ["*.md", "*.py", "*.toml"],
    "mrm": ["*.md", "*.py", "*.yaml", "*.json", "*.npz", ".gitignore", "control/tlc/core/LICENSE"],
    "spice": ["*.md", "*.py", "*.cir", "*.lib", "*.inc", "*.asc", "*.asy", "*.png", ".gitignore"],
    "tests": ["*.md", "*.py", "*.mjs", "*.yaml", "*.npz", "hdl/*.v"],
    "tools": ["*.md", "*.py", "*.mjs", "*.sh", "katex/*"],
    "viewer": ["*.md", "*.py", "package.json", "scripts/*.mjs", "site/*.html", "site/*.css", "site/*.js",
               "site/js/*.js", "site/data/*.json", "site/vendor/*", "site/variables"],
}

# folders that hold exactly one kind of thing: no file may sit below their first level.
FLAT_FOLDERS = {"experiments"}

# a folder README is required in each of these.
README_FOLDERS = set(FOLDERS) - {".github"}

# names that mark a stray working file.
STRAY_NAMES = ["*.log", "*.tmp", "*.bak", "*.orig", "*.swp", ".DS_Store", "Thumbs.db", "*~", "* copy*", "* (1)*",
               "*.pyc", "Untitled*"]

# a tracked file larger than this needs a line in LARGE_FILES.
SIZE_LIMIT_BYTES = 5 * 1024 * 1024
LARGE_FILES = {"docs/pictures/chip-demo.gif", "docs/pictures/chip-demo.mp4"}

# pictures in docs must be shown by a page. these are read by a test or a tool and are not shown.
PICTURE_SUFFIXES = {".png", ".svg", ".gif", ".jpg", ".jpeg", ".mp4"}
UNSHOWN_PICTURES = {"docs/pictures/architecture.svg"}
PICTURE_LINK = re.compile(r"(?:\]\(|src=\")([^)\"\s#?]+)")


# list the files git tracks, as paths from the repository root with forward slashes.
def tracked_files(root):
    listing = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, text=True, check=True).stdout
    return [path for path in listing.split("\0") if path]


# list tracked files that an ignore rule also matches, which means the rule and the index disagree.
def tracked_but_ignored(root):
    listing = subprocess.run(["git", "ls-files", "-z", "-ci", "--exclude-standard"], cwd=root, capture_output=True,
                             text=True, check=True).stdout
    return [path for path in listing.split("\0") if path]


# say whether one path inside a top-level folder matches any of that folder's patterns.
def accepted(inside, patterns):
    name = PurePosixPath(inside).name
    for pattern in patterns:
        # a pattern with a slash describes a place. a trailing "/*" accepts everything below that place.
        if "/" in pattern:
            if fnmatch(inside, pattern) or (pattern.endswith("/*") and inside.startswith(pattern[:-1])):
                return True
        elif fnmatch(name, pattern):
            return True
    return False


# collect the docs pictures that the given Markdown files show, as paths from the repository root.
def shown_pictures(root, markdown_files):
    shown = set()
    for page in markdown_files:
        text = (root / page).read_text(errors="replace")
        for target in PICTURE_LINK.findall(text):
            if "://" in target:
                continue
            # resolve the link from the page's folder, without touching the file system.
            parts = []
            for part in (PurePosixPath(page).parent / target).parts:
                if part == "..":
                    if parts:
                        parts.pop()
                elif part != ".":
                    parts.append(part)
            shown.add("/".join(parts))
    return shown


# check a list of tracked paths against the tables above and return one message per problem.
def check_paths(paths, root=ROOT, sizes=None, shown=None):
    failures = []
    present = set(paths)
    for path in paths:
        parts = PurePosixPath(path).parts
        name = parts[-1]

        # where the file sits.
        if len(parts) == 1:
            if name not in ROOT_FILES:
                failures.append(f"{path}: not a root file. move it into a folder, or add it to ROOT_FILES")
            continue
        top, inside = parts[0], "/".join(parts[1:])
        if top not in FOLDERS:
            failures.append(f"{path}: `{top}/` is not a known top-level folder. use an existing folder, "
                            "or add the folder and its file kinds to FOLDERS")
            continue
        if not accepted(inside, FOLDERS[top]):
            failures.append(f"{path}: `{top}/` does not hold this kind of file. move it, ignore it, "
                            "or add a pattern to FOLDERS")
        if top in FLAT_FOLDERS and len(parts) > 2:
            failures.append(f"{path}: `{top}/` has no subfolders. put helper code in examples/ or tools/")

        # how the file is named. vendored files keep the names their project gave them.
        if "vendor" in parts:
            continue
        if any(fnmatch(name, pattern) for pattern in STRAY_NAMES):
            failures.append(f"{path}: looks like a stray working file. delete it or ignore it")
        if " " in path:
            failures.append(f"{path}: has a space in its name. use a hyphen")
        if name.endswith(".md") and name[:-3] != name[:-3].upper():
            failures.append(f"{path}: Markdown file names are capitals, for example `{name[:-3].upper()}.md`")

    # a README in every top-level folder.
    for folder in sorted(README_FOLDERS):
        if any(path.startswith(folder + "/") for path in paths) and f"{folder}/README.md" not in present:
            failures.append(f"{folder}/README.md: missing. say what the folder holds and where to start")

    # size.
    for path, size in (sizes or {}).items():
        if size > SIZE_LIMIT_BYTES and path not in LARGE_FILES:
            failures.append(f"{path}: {size / 1024 / 1024:.1f} MB is over the "
                            f"{SIZE_LIMIT_BYTES // 1024 // 1024} MB limit. shrink it, ignore it, or add it to LARGE_FILES")

    # pictures nobody shows.
    if shown is not None:
        for path in paths:
            if path.startswith("docs/") and PurePosixPath(path).suffix in PICTURE_SUFFIXES \
                    and path not in shown and path not in UNSHOWN_PICTURES:
                failures.append(f"{path}: no Markdown page shows this picture. show it or remove it")
    return failures


# run the check on the repository and print each problem.
def main():
    paths = tracked_files(ROOT)
    existing = [path for path in paths if (ROOT / path).is_file() or (ROOT / path).is_symlink()]
    sizes = {path: (ROOT / path).lstat().st_size for path in existing}
    markdown = [path for path in existing if path.endswith(".md") and "vendor" not in PurePosixPath(path).parts]
    failures = check_paths(existing, ROOT, sizes, shown_pictures(ROOT, markdown))
    failures += [f"{path}: tracked, but an ignore rule matches it. run `git rm --cached` on it or fix the rule"
                 for path in tracked_but_ignored(ROOT)]
    for failure in failures:
        print(failure)
    print(f"{len(failures)} layout problems")
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
