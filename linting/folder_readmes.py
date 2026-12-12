"""Check that every package folder has a README and that it still matches the code beside it."""
import ast
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = "mrm"
CATEGORIES = ("physics", "solver", "cache", "packing", "validation", "assembly", "io", "helper")
# functions whose equations a reader expects to find in the folder README.
REQUIRED_CATEGORIES = ("physics", "solver")
NAME = re.compile(rf"`(?:[A-Za-z_][A-Za-z0-9_]*\.)*(_?(?:{'|'.join(CATEGORIES)})_[a-z0-9_]+)`")
LINK = re.compile(r"\]\(([^)#\s]+)(?:#[^)]*)?\)")
INLINE_MATH = re.compile(r"\$`[^`]*`\$")
BARE_MATH = re.compile(r"(?<![\w`$])\$[^$`\s][^$`]*\$(?![\w`])")


# list the package folders that hold Python source and are not ignored by git.
def package_folders(root):
    folders = sorted({path.parent for path in (root / PACKAGE).rglob("*.py") if "__pycache__" not in path.parts})
    if not folders:
        return []
    ignored = subprocess.run(
        ["git", "check-ignore", "--stdin"], cwd=root, input="\n".join(str(f.relative_to(root)) for f in folders),
        capture_output=True, text=True,
    ).stdout.split("\n")
    return [folder for folder in folders if str(folder.relative_to(root)) not in ignored]


# collect every function and method name defined in one Python file.
def defined_names(path):
    tree = ast.parse(path.read_text())
    return {node.name for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}


# drop fenced blocks and code spans so the text checks see prose, links and inline math only.
def prose_lines(text):
    lines, fenced = [], False
    for number, line in enumerate(text.split("\n"), start=1):
        if re.match(r"\s*```", line):
            fenced = not fenced
            continue
        if not fenced:
            lines.append((number, line))
    return lines


def check_folder(folder, root, all_names):
    readme = folder / "README.md"
    shown = readme.relative_to(root)
    if not readme.is_file():
        return [f"{shown}: missing. add a README that lists each file and the equations its functions implement"]
    failures = []
    text = readme.read_text()
    lines = prose_lines(text)
    links, mentioned = set(), set()
    for number, line in lines:
        mentioned.update(NAME.findall(line))
        without_code = re.sub(r"`[^`]*`", "", INLINE_MATH.sub("", line))
        if "$$" in without_code or BARE_MATH.search(without_code):
            failures.append(f"{shown}:{number}: write inline math as $`...`$ and display math in a ```math block")
        for target in LINK.findall(without_code):
            if re.match(r"[a-z]+:", target):
                continue
            if not (folder / target).exists():
                failures.append(f"{shown}:{number}: link to {target} does not resolve")
            links.add((folder / target).resolve())
    # every Python file and every documented subfolder must be named so a reader can find it.
    for path in sorted(folder.glob("*.py")):
        if path.name != "__init__.py" and not re.search(rf"(?<![\w/]){re.escape(path.name)}", text):
            failures.append(f"{shown}: {path.name} is not listed. add it to the table of files")
    for child in sorted(p for p in folder.iterdir() if (p / "README.md").is_file()):
        if child.resolve() not in links and (child / "README.md").resolve() not in links:
            failures.append(f"{shown}: subfolder {child.name}/ is not listed. link its README")
    # a name in the README must still exist in the package, and each equation-bearing function must be named.
    for name in sorted(mentioned - all_names):
        failures.append(f"{shown}: `{name}` is no longer defined under {PACKAGE}/. rename or remove it")
    local = set().union(*(defined_names(path) for path in folder.glob("*.py")))
    for name in sorted(local - mentioned):
        if name.lstrip("_").split("_")[0] in REQUIRED_CATEGORIES:
            failures.append(f"{shown}: `{name}` is not documented. add its row and equation")
    return failures


def main(root=ROOT):
    root = Path(root)
    folders = package_folders(root)
    all_names = set().union(*(defined_names(path) for folder in folders for path in folder.glob("*.py")))
    failures = [failure for folder in folders for failure in check_folder(folder, root, all_names)]
    for failure in failures:
        print(failure)
    if failures:
        print(f"{len(failures)} README problems")
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:2]))
